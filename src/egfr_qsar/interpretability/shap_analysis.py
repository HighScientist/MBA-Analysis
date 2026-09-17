"""Interpretabilidade por valores de Shapley (SHAP).

SHAP atribui a cada atributo a sua contribuição para o desvio da predição em relação ao
valor esperado, com a propriedade de que as contribuições somam exatamente a diferença.
É a razão de ser preferível à importância por impureza de árvores, que é enviesada em
favor de atributos de alta cardinalidade e não tem sinal — não diz se o atributo empurra
a predição para cima ou para baixo.

Duas cautelas atravessam o módulo, e as duas custam credibilidade se ignoradas:

**SHAP explica o modelo, não a natureza.** Um descritor com alta atribuição é um
descritor de que o modelo depende; se o modelo aprendeu um atalho, a atribuição descreve
fielmente o atalho. Por isso a leitura farmacológica das atribuições só é feita para
modelos cujo desempenho sobrevive à partição por esqueleto.

**Atributos correlacionados dividem crédito.** Em matrizes com centenas de descritores
correlacionados, dois descritores quase redundantes recebem, cada um, metade da
atribuição — e ambos parecem menos importantes do que a informação que carregam. O
ranking é lido por famílias de descritor, não por posições individuais.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = [
    "TRANSLATABLE_FINGERPRINTS",
    "ShapResult",
    "aggregate_by_bit_environment",
    "compute_shap",
    "top_features",
]


@dataclass
class ShapResult:
    """Resultado de uma análise SHAP."""

    values: np.ndarray
    feature_names: list[str]
    base_value: float
    explainer: str
    n_samples: int
    sample_index: np.ndarray

    def mean_absolute(self) -> pd.Series:
        """Atribuição média absoluta por atributo, ordenada de forma decrescente."""
        return pd.Series(np.abs(self.values).mean(axis=0), index=self.feature_names).sort_values(
            ascending=False
        )

    def signed_mean(self) -> pd.Series:
        """Atribuição média com sinal: indica a direção do efeito."""
        return pd.Series(self.values.mean(axis=0), index=self.feature_names)


def _extract_final_estimator(pipeline: Any) -> tuple[Any, Any]:  # noqa: ANN401
    """Separa o pré-processamento do estimador final de um pipeline scikit-learn."""
    from sklearn.pipeline import Pipeline

    if not isinstance(pipeline, Pipeline):
        return None, pipeline
    steps = list(pipeline.named_steps.items())
    model = steps[-1][1]
    preprocessing = Pipeline(steps[:-1]) if len(steps) > 1 else None
    return preprocessing, model


def compute_shap(
    pipeline: Any,  # noqa: ANN401
    X: pd.DataFrame,
    *,
    sample_size: int = 2000,
    background_size: int = 100,
    permutation_samples: int = 120,
    task: str = "classification",
    seed: int = 42,
) -> ShapResult:
    """Calcula valores SHAP para um pipeline ajustado.

    Escolhe automaticamente o explicador: ``TreeExplainer`` para modelos baseados em
    árvore, que é exato e rápido, e ``KernelExplainer`` para os demais, que é uma
    aproximação por amostragem e custa ordens de grandeza mais.

    Parameters
    ----------
    pipeline : sklearn Pipeline | estimator
        Modelo já ajustado.
    X : pandas.DataFrame
        Matriz de atributos na escala **de entrada do pipeline** (não pré-processada).
    sample_size : int, optional
        Amostra sobre a qual explicar. Com dezenas de milhares de compostos, explicar
        tudo não muda o ranking e multiplica o custo.
    background_size : int, optional
        Amostras de fundo do ``KernelExplainer`` e da referência do modo interventional.
    permutation_samples : int, optional
        Amostras explicadas no recuo por permutação, que custa cerca de um segundo cada.
    task : str, optional
        ``classification`` ou ``regression``.
    seed : int, optional
        Semente da amostragem.

    Returns
    -------
    ShapResult
        Valores, nomes de atributo e metadados.

    Raises
    ------
    RuntimeError
        Se o SHAP não conseguir explicar o modelo.
    """
    import shap

    rng = np.random.default_rng(seed)
    sample_index = (
        rng.choice(len(X), size=min(sample_size, len(X)), replace=False)
        if len(X) > sample_size
        else np.arange(len(X))
    )
    sample_index = np.sort(sample_index)
    X_sample = X.iloc[sample_index]

    preprocessing, model = _extract_final_estimator(pipeline)
    if preprocessing is not None:
        transformed = preprocessing.transform(X_sample)
        names = (
            list(preprocessing.get_feature_names_out())
            if hasattr(preprocessing, "get_feature_names_out")
            else list(X_sample.columns)
        )
        matrix = pd.DataFrame(
            np.asarray(transformed), columns=names[: np.asarray(transformed).shape[1]]
        )
    else:
        matrix = X_sample.reset_index(drop=True)

    base_override: float | None = None
    tree_families = ("Forest", "Boosting", "XGB", "LGBM", "CatBoost", "ExtraTrees", "Tree")
    is_tree = any(family in type(model).__name__ for family in tree_families)

    try:
        if is_tree:
            # Modo `interventional` com distribuição de fundo explícita, e não o
            # `tree_path_dependent` padrão. O padrão devolveu atribuições da ordem de
            # 10^13 para um alvo que varia entre 3 e 11, com erro de aditividade de 10^15
            # — a decomposição não fechava com a predição. Além de funcionar, o modo
            # interventional é o teoricamente preferível: devolve valores de Shapley em
            # relação a uma referência declarada, enquanto o dependente de caminho devolve
            # esperanças condicionais que não são valores de Shapley no sentido usual.
            fundo = matrix.sample(n=min(background_size, len(matrix)), random_state=seed).astype(
                float
            )
            explainer = shap.TreeExplainer(model, data=fundo, feature_perturbation="interventional")
            # A checagem de aditividade confere se a soma das atribuições reproduz a
            # predição. Ela estava desligada, e foi isso que deixou um resultado inválido
            # chegar à tabela do documento parecendo válido.
            try:
                values = explainer.shap_values(matrix.astype(float), check_additivity=True)
                explainer_name = "TreeExplainer (interventional)"
            except Exception as falha:  # noqa: BLE001 — o SHAP levanta exceções heterogêneas
                # A checagem reprovou. Em vez de desligá-la — que foi o que deixou passar
                # uma decomposição inválida —, recua para o explicador por permutação, que
                # é agnóstico ao modelo e exato. Custa mais, e o nome do explicador vai
                # para o documento, de modo que a troca fica declarada.
                logger.warning(
                    "Aditividade reprovada em %s (%s); recuando para o explicador por permutação.",
                    type(model).__name__,
                    str(falha).split(".")[0][:120],
                )
                amostra_permutacao = matrix.sample(
                    n=min(permutation_samples, len(matrix)), random_state=seed
                ).astype(float)
                alvo = model.predict_proba if task == "classification" else model.predict
                explainer = shap.PermutationExplainer(alvo, fundo.to_numpy())
                saida = explainer(amostra_permutacao.to_numpy(), max_evals=2 * matrix.shape[1] + 1)
                values = saida.values
                # O explicador por permutação não expõe `expected_value`; o valor de base
                # vem na própria explicação. Guardá-lo aqui evita o acesso incondicional
                # ao atributo que não existe.
                base_override = float(np.asarray(saida.base_values).ravel()[-1])
                matrix = amostra_permutacao.reset_index(drop=True)
                sample_index = sample_index[: len(matrix)]
                explainer_name = "PermutationExplainer"
        else:
            background = shap.kmeans(matrix, min(background_size, len(matrix)))
            predict = model.predict_proba if task == "classification" else model.predict
            explainer = shap.KernelExplainer(predict, background)
            values = explainer.shap_values(matrix, nsamples=100, silent=True)
            explainer_name = "KernelExplainer"
    except Exception as exc:  # noqa: BLE001 — o SHAP levanta exceções heterogêneas
        raise RuntimeError(f"SHAP não conseguiu explicar {type(model).__name__}: {exc}") from exc

    array = np.asarray(values)
    # Classificadores binários devolvem, conforme a versão, (n, p, 2) ou uma lista de
    # duas matrizes. Em ambos os casos interessa a classe positiva.
    if array.ndim == 3:
        array = array[..., -1]
    elif isinstance(values, list) and len(values) == 2:
        array = np.asarray(values[1])

    if base_override is not None:
        base_value = base_override
    else:
        base = getattr(explainer, "expected_value", None)
        base_value = float(np.asarray(base).ravel()[-1]) if base is not None else 0.0

    logger.info(
        "SHAP (%s): %d amostras x %d atributos.", explainer_name, array.shape[0], array.shape[1]
    )
    return ShapResult(
        values=array,
        feature_names=list(matrix.columns),
        base_value=base_value,
        explainer=explainer_name,
        n_samples=int(array.shape[0]),
        sample_index=sample_index,
    )


def top_features(result: ShapResult, n: int = 20) -> pd.DataFrame:
    """Tabela dos ``n`` atributos de maior atribuição média absoluta.

    Parameters
    ----------
    result : ShapResult
        Saída de :func:`compute_shap`.
    n : int, optional
        Quantidade de atributos.

    Returns
    -------
    pandas.DataFrame
        Colunas ``atributo``, ``shap_medio_absoluto``, ``shap_medio_com_sinal`` e
        ``direcao`` (``aumenta`` ou ``reduz`` a predição).
    """
    absolute = result.mean_absolute().head(n)
    signed = result.signed_mean()
    return pd.DataFrame(
        {
            "atributo": absolute.index,
            "shap_medio_absoluto": absolute.to_numpy(),
            "shap_medio_com_sinal": signed[absolute.index].to_numpy(),
            "direcao": np.where(signed[absolute.index].to_numpy() >= 0, "aumenta", "reduz"),
        }
    )


def _bit_atom_sets(mol: Any, generator: Any, family: str) -> dict[int, set[int]]:  # noqa: ANN401
    """Mapeia cada bit aceso pelo conjunto de átomos que o acendeu, numa molécula.

    As três famílias expõem a informação de formas diferentes, e é isso que impedia um
    tradutor único: o Morgan devolve ``(átomo central, raio)``; a fingerprint de caminhos
    do RDKit devolve índices de **ligação**; a de torções, índices de **átomo**.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molécula já sanitizada.
    generator : rdkit fingerprint generator
        Gerador correspondente à representação.
    family : str
        ``morgan``, ``path`` ou ``atoms``.

    Returns
    -------
    dict[int, set[int]]
        Bit aceso para o conjunto de índices de átomo que o originou.
    """
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    output = rdFingerprintGenerator.AdditionalOutput()
    if family == "morgan":
        output.AllocateBitInfoMap()
    else:
        output.AllocateBitPaths()
    generator.GetFingerprint(mol, additionalOutput=output)

    mapping: dict[int, set[int]] = {}
    if family == "morgan":
        for bit, environments in (output.GetBitInfoMap() or {}).items():
            if not environments:
                continue
            atom, radius = environments[0]
            env = Chem.FindAtomEnvironmentOfRadiusN(mol, max(int(radius), 1), int(atom))
            atoms = {int(atom)}
            for bond in env:
                obj = mol.GetBondWithIdx(bond)
                atoms.update({obj.GetBeginAtomIdx(), obj.GetEndAtomIdx()})
            mapping[int(bit)] = atoms
        return mapping

    for bit, paths in (output.GetBitPaths() or {}).items():
        if not paths:
            continue
        indices = paths[0]
        if family == "path":
            atoms = set()
            for bond in indices:
                obj = mol.GetBondWithIdx(int(bond))
                atoms.update({obj.GetBeginAtomIdx(), obj.GetEndAtomIdx()})
        else:
            atoms = {int(i) for i in indices}
        if atoms:
            mapping[int(bit)] = atoms
    return mapping


def _generator_for(representation: str, *, n_bits: int, radius: int, max_path: int) -> Any:  # noqa: ANN401
    """Devolve ``(gerador, família)`` para uma representação traduzível, ou ``None``.

    A fingerprint de pares de átomos não popula os caminhos por bit no RDKit instalado, e
    a de Avalon e as chaves MACCS não expõem origem nenhuma. Para essas, a tradução não é
    possível e a interpretabilidade o declara em vez de inventar uma leitura.
    """
    from rdkit.Chem import rdFingerprintGenerator

    if representation in {"ecfp4", "ecfp6", "fcfp4"}:
        return (
            rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits),
            "morgan",
        )
    if representation == "rdkitfp":
        return (
            rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=max_path, fpSize=n_bits),
            "path",
        )
    if representation == "torsion":
        return (
            rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=n_bits),
            "atoms",
        )
    return None


#: Representações cujos bits podem ser traduzidos em subestrutura.
TRANSLATABLE_FINGERPRINTS: frozenset[str] = frozenset(
    {"ecfp4", "ecfp6", "fcfp4", "rdkitfp", "torsion"}
)


def aggregate_by_bit_environment(
    result: ShapResult,
    smiles: list[str],
    *,
    representation: str = "ecfp4",
    radius: int = 2,
    max_path: int = 7,
    n_bits: int = 2048,
    top_n: int = 20,
) -> pd.DataFrame:
    """Traduz bits de fingerprint de maior atribuição em subestruturas legíveis.

    Um bit sozinho não diz nada a um químico medicinal. Esta função recupera, para cada bit
    de maior atribuição, o fragmento que o acendeu em pelo menos uma molécula do conjunto
    explicado, e devolve o SMILES correspondente — que é o que permite ler a
    interpretabilidade como hipótese de relação estrutura-atividade em vez de como número.

    Parameters
    ----------
    result : ShapResult
        Saída de :func:`compute_shap` sobre uma representação de fingerprint.
    smiles : list[str]
        SMILES **na mesma ordem** da matriz explicada.
    representation : str, optional
        Nome da representação; define o gerador e a forma de leitura dos bits.
    radius : int, optional
        Raio, para as fingerprints de Morgan.
    max_path : int, optional
        Caminho máximo, para a fingerprint de caminhos do RDKit.
    n_bits : int, optional
        Número de bits.
    top_n : int, optional
        Bits a traduzir.

    Returns
    -------
    pandas.DataFrame
        Colunas ``bit``, ``shap_medio_absoluto``, ``direcao``, ``subestrutura`` e
        ``exemplo_smiles``. A coluna de subestrutura fica vazia quando a representação não
        é traduzível ou quando o bit não foi aceso em nenhuma molécula da amostra.
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    absolute = result.mean_absolute().head(top_n)
    signed = result.signed_mean()

    built = _generator_for(representation, n_bits=n_bits, radius=radius, max_path=max_path)
    wanted = {int(name.split("_")[-1]) for name in absolute.index if name.split("_")[-1].isdigit()}
    found: dict[int, tuple[str, str]] = {}

    if built is not None and wanted:
        generator, family = built
        for position in result.sample_index:
            if len(found) == len(wanted):
                break
            mol = Chem.MolFromSmiles(smiles[position])
            if mol is None:
                continue
            for bit, atoms in _bit_atom_sets(mol, generator, family).items():
                if bit not in wanted or bit in found:
                    continue
                try:
                    fragment = Chem.MolFragmentToSmiles(
                        mol, atomsToUse=sorted(atoms), canonical=True
                    )
                except (ValueError, RuntimeError):
                    continue
                found[bit] = (fragment, smiles[position])
    elif built is None:
        logger.info(
            "Representação '%s' não tem tradução de bit para subestrutura; "
            "a interpretabilidade reporta os bits sem leitura estrutural.",
            representation,
        )

    rows = []
    for name in absolute.index:
        suffix = name.split("_")[-1]
        if not suffix.isdigit():
            continue
        bit = int(suffix)
        fragment, example = found.get(bit, ("", ""))
        rows.append(
            {
                "bit": bit,
                "shap_medio_absoluto": float(absolute[name]),
                "direcao": "aumenta" if signed[name] >= 0 else "reduz",
                "subestrutura": fragment,
                "exemplo_smiles": example,
            }
        )
    return pd.DataFrame(rows)
