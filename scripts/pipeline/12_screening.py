"""Etapa 12 — triagem virtual prospectiva sobre a biblioteca externa de diversidade.

Aplica os melhores modelos a uma biblioteca externa de compostos que **não** têm
atividade conhecida contra EGFR, produzindo uma lista priorizada de candidatos com toda
a evidência anexada por composto.

O funil tem uma ordem deliberada, e ela não é a mais barata: os filtros de druglikeness
vêm **antes** da predição, porque prever para depois descartar desperdiça a parte cara;
mas o **domínio de aplicabilidade** vem depois, porque só faz sentido perguntar se uma
predição é confiável depois de existir uma predição.

Antes de qualquer coisa, o funil roda sobre três **controles positivos** — erlotinibe,
gefitinibe e lapatinibe. Se um inibidor aprovado de EGFR não sobrevive aos filtros, o
conjunto de critérios está errado e a triagem não deve prosseguir. É a checagem que
transformou o filtro de Brenk, neste projeto, de critério duro em anotação.

Uso
---
    python scripts/pipeline/12_screening.py [--limit 5000] [--top-n 500]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from egfr_qsar.curation import standardize_structure
from egfr_qsar.descriptors.featurizers import REGISTRY, featurize
from egfr_qsar.modeling.models import build_estimator
from egfr_qsar.screening import (
    FilterCriteria,
    TanimotoDomain,
    apply_filters,
    brenk_alert_names,
    compute_filter_properties,
)
from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.io import ensure_dir, read_table, write_table
from egfr_qsar.utils.logging import get_logger
from egfr_qsar.utils.seeds import set_global_seed

logger = get_logger(__name__)


def check_positive_controls(controls: dict[str, str], criteria: FilterCriteria) -> pd.DataFrame:
    """Roda o funil de filtros nos fármacos de referência e devolve o resultado.

    Parameters
    ----------
    controls : dict[str, str]
        Mapa nome para SMILES dos controles positivos.
    criteria : FilterCriteria
        Critérios a aplicar.

    Returns
    -------
    pandas.DataFrame
        Uma linha por controle com o resultado de cada critério.

    Raises
    ------
    RuntimeError
        Se algum controle positivo for reprovado pelos filtros.
    """
    names, smiles = list(controls.keys()), list(controls.values())
    properties = compute_filter_properties(smiles, n_jobs=1)
    masks = apply_filters(properties, criteria)
    masks.insert(0, "controle", names)
    # O alerta de Brenk entra como **anotação**, esteja ou não sendo aplicado como
    # critério. É essa coluna que sustenta a afirmação do texto sobre quantos fármacos
    # aprovados o catálogo eliminaria; sem ela, a afirmação não tem artefato que a
    # confirme nem que a desminta.
    masks["alerta_brenk"] = properties["brenk_hit"].fillna(False).to_numpy(dtype=bool)
    # Qual alerta dispara, e não só que houve alerta: o texto afirma o mecanismo — cadeia
    # alifática casando com a cadeia solubilizante desses fármacos — e um booleano não
    # sustenta afirmação sobre mecanismo.
    masks["alertas_brenk"] = ["; ".join(n) for n in brenk_alert_names(smiles)]

    rejected = masks[~masks["aprovado"]]
    if not rejected.empty:
        failing = {
            str(row["controle"]): [
                c
                for c in masks.columns
                if c not in {"controle", "aprovado", "alerta_brenk"} and not row[c]
            ]
            for _, row in rejected.iterrows()
        }
        raise RuntimeError(
            "Controle positivo reprovado pelos filtros de triagem — os critérios estão "
            f"errados para este alvo: {failing}"
        )
    logger.info("Controles positivos aprovados: %s", ", ".join(names))
    return masks


def main() -> None:
    """Executa a triagem prospectiva de ponta a ponta."""
    parser = argparse.ArgumentParser(
        description="Triagem virtual sobre a biblioteca externa de diversidade."
    )
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--limit", type=int, default=None, help="Limita o nº de compostos (teste).")
    parser.add_argument("--top-n", type=int, default=None)
    parser.add_argument(
        "--scheme", default="scaffold", help="Esquema usado para escolher o modelo."
    )
    parser.add_argument(
        "--controls-only",
        action="store_true",
        help=(
            "Roda apenas o controle positivo e grava a tabela de controles. Os números "
            "não dependem da biblioteca nem dos modelos, então valem antes da triagem."
        ),
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg.seed)
    set_global_seed(seed)

    screening = cfg.screening.to_dict()
    filters_cfg = screening["filters"]
    criteria = FilterCriteria(
        lipinski_max_violations=int(filters_cfg["lipinski_max_violations"]),
        exclude_pains=bool(filters_cfg["exclude_pains"]),
        exclude_brenk=bool(filters_cfg["exclude_brenk"]),
        qed_min=float(filters_cfg["qed_min"]),
        sascore_max=float(filters_cfg["sascore_max"]),
        mw_max=float(filters_cfg["mw_max"]),
        rotatable_max=int(filters_cfg["rotatable_max"]),
        tpsa_max=float(filters_cfg["tpsa_max"]),
    )
    output_dir = ensure_dir(Path(screening["output_dir"]))
    tables_dir = Path(cfg.reporting["tables_dir"])

    # --- controle positivo, antes de tudo ---
    controls = check_positive_controls(dict(filters_cfg["positive_controls"]), criteria)
    write_table(controls, output_dir / "controles_positivos.csv")
    if args.controls_only:
        flagged = sorted(controls.loc[controls["alerta_brenk"], "controle"].astype(str))
        logger.info(
            "Alerta de Brenk sobre os controles positivos: %d de %d (%s).",
            len(flagged),
            len(controls),
            ", ".join(flagged) or "nenhum",
        )
        return

    # --- biblioteca ---
    # O caminho vem por variável de ambiente e não no arquivo versionado: o valor absoluto
    # publicava o nome de usuário da máquina e a localização de uma coleção de terceiros
    # que o trabalho declara não redistribuir.
    bruto = str(screening["source_csv"])
    expandido = os.path.expandvars(bruto)
    if "$" in expandido:
        logger.error(
            "A variável de ambiente do caminho da biblioteca não está definida: %s. "
            "Defina EGFR_SCREENING_CSV com o caminho do CSV da coleção externa.",
            bruto,
        )
        return
    source = Path(expandido)
    if not source.is_file():
        logger.error("Biblioteca de triagem não encontrada: %s", source)
        return
    library = pd.read_csv(source)
    if args.limit:
        library = library.head(args.limit)
    smiles_col, source_id_col = screening["smiles_col"], screening["id_col"]
    # O identificador do arquivo externo ganha um nome neutro, de modo que nenhuma tabela
    # derivada carregue o nome da coluna de origem.
    id_col = "library_id"
    library = library.rename(columns={source_id_col: id_col})
    logger.info("Biblioteca carregada: %d compostos de %s.", len(library), source.name)

    funnel: list[dict[str, object]] = [
        {
            "chave": "biblioteca",
            "etapa": "Biblioteca externa de diversidade",
            "n": int(len(library)),
            "criterio": "arquivo de terceiros não redistribuído",
        }
    ]

    # --- padronização, com a mesma rotina do conjunto de treino ---
    from joblib import Parallel, delayed

    standardized = Parallel(n_jobs=-1, batch_size=256)(
        delayed(standardize_structure)(s) for s in library[smiles_col].astype(str)
    )
    library["smiles"] = [s for s, _ in standardized]
    library["inchikey"] = [k for _, k in standardized]
    library = library.dropna(subset=["smiles", "inchikey"]).reset_index(drop=True)
    funnel.append(
        {
            "chave": "padronizacao",
            "etapa": "Padronização estrutural",
            "n": int(len(library)),
            "criterio": "mesma rotina do treino",
        }
    )

    # --- remoção de compostos já conhecidos contra EGFR ---
    curated = read_table(Path(cfg.curation["interim_output"]))
    known = set(curated["inchikey"].astype(str))
    library = library[~library["inchikey"].isin(known)].reset_index(drop=True)
    funnel.append(
        {
            "chave": "remocao_conhecidos",
            "etapa": "Remoção de compostos já ensaiados contra EGFR",
            "n": int(len(library)),
            "criterio": "InChIKey presente no conjunto curado do ChEMBL",
        }
    )

    # --- filtros de druglikeness e alerta estrutural ---
    properties = compute_filter_properties(library["smiles"].astype(str).tolist())
    masks = apply_filters(properties, criteria)
    for column in masks.columns:
        if column == "aprovado":
            continue
        funnel.append(
            {
                "chave": f"filtro:{column}",
                "etapa": f"Filtro: {column}",
                "n": int(masks[column].sum()),
                "criterio": "cumulativo não",
            }
        )
    library = pd.concat([library, properties.drop(columns=["valido"], errors="ignore")], axis=1)
    library = library[masks["aprovado"].to_numpy()].reset_index(drop=True)
    funnel.append(
        {
            "chave": "aprovados_todos",
            "etapa": "Aprovados em todos os filtros",
            "n": int(len(library)),
            "criterio": "conjunção",
        }
    )
    if library.empty:
        logger.error("Nenhum composto sobreviveu aos filtros.")
        return

    # --- modelos: o melhor de cada tarefa sob a partição escolhida ---
    summary_path = tables_dir / "cv_resultados_resumo.csv"
    if not summary_path.is_file():
        logger.error("Resumo de CV ausente. Rode a etapa 10 antes.")
        return
    summary = read_table(summary_path)

    predictions = pd.DataFrame({id_col: library[id_col], "inchikey": library["inchikey"]})
    used_models: dict[str, dict[str, object]] = {}
    representation_cache: dict[str, pd.DataFrame] = {}

    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    mols = [Chem.MolFromSmiles(s) for s in library["smiles"].astype(str)]

    for task, metric in (("classification", "roc_auc"), ("regression", "r2")):
        subset = summary[
            (summary["task"] == task)
            & (summary["scheme"] == args.scheme)
            & (summary["metric"] == metric)
            & (summary["family"] == "classica")
        ]
        # Representações 3D exigiriam gerar confôrmeros para a biblioteca inteira; a
        # triagem se restringe às que dependem só de topologia, e isso fica declarado.
        subset = subset[
            ~subset["representation"].map(
                lambda r: REGISTRY[r].requires_3d if r in REGISTRY else True
            )
        ]
        if subset.empty:
            logger.warning("Sem modelo utilizável para %s/%s.", task, args.scheme)
            continue

        best = subset.sort_values("mean", ascending=False).iloc[0]
        representation, model_name = str(best["representation"]), str(best["model"])
        spec = REGISTRY[representation]

        if representation not in representation_cache:
            logger.info(
                "Calculando '%s' para %d compostos da biblioteca...", representation, len(library)
            )
            params = cfg.descriptors.to_dict().get(representation)
            representation_cache[representation] = featurize(
                representation, mols, params=params if isinstance(params, dict) else None
            )
        X_library = representation_cache[representation]

        X_train = pd.read_parquet(
            Path(cfg.descriptors["output_dir"]) / f"{representation}.parquet"
        ).drop(columns=["inchikey"])
        y_train = (
            curated["active"].to_numpy()
            if task == "classification"
            else curated["pIC50"].to_numpy(float)
        )

        estimator = build_estimator(
            model_name,
            task=task,
            binary_features=spec.binary,
            seed=seed,
            n_jobs=-1,
            cleaning=None if spec.binary else cfg.descriptors["cleaning"].to_dict(),
        )
        estimator.fit(X_train, y_train)

        absent = X_train.columns.difference(X_library.columns)
        if len(absent):
            # Preencher com zero é correto para bits de fingerprint e arbitrário para
            # descritor contínuo; a contagem fica no log para não passar em silêncio.
            logger.warning(
                "%d de %d colunas do treino ausentes na biblioteca; preenchidas com zero.",
                len(absent),
                X_train.shape[1],
            )
        aligned = X_library.reindex(columns=X_train.columns, fill_value=0)
        if task == "classification":
            predictions["prob_ativo"] = estimator.predict_proba(aligned)[:, 1]
        else:
            predictions["pic50_previsto"] = np.asarray(estimator.predict(aligned)).ravel()

        used_models[task] = {
            "representacao": representation,
            "modelo": model_name,
            f"{metric}_cv": round(float(best["mean"]), 4),
            "esquema": args.scheme,
        }
        logger.info(
            "%s: %s × %s (%s = %.4f).",
            task,
            representation,
            model_name,
            metric,
            float(best["mean"]),
        )

    # --- domínio de aplicabilidade e novidade química, sobre ECFP4 ---
    ad_cfg = cfg.applicability_domain.to_dict()
    train_fp = (
        pd.read_parquet(Path(cfg.descriptors["output_dir"]) / f"{ad_cfg['fingerprint']}.parquet")
        .drop(columns=["inchikey"])
        .to_numpy(dtype=np.float32)
    )
    library_fp = featurize(ad_cfg["fingerprint"], mols).to_numpy(dtype=np.float32)

    domain = TanimotoDomain(
        k=int(ad_cfg["k"]), percentile=float(ad_cfg["similarity_percentile"])
    ).fit(train_fp)
    assessment = domain.evaluate(library_fp)
    predictions["similaridade_ao_treino"] = assessment.score
    predictions["dentro_do_dominio"] = assessment.inside
    criterio_dominio = f"similaridade média aos {ad_cfg['k']} vizinhos ≥ {assessment.threshold:.3f}"
    funnel.append(
        {
            "chave": "dominio",
            "etapa": "Dentro do domínio de aplicabilidade",
            "n": int(assessment.inside.sum()),
            "criterio": criterio_dominio,
        }
    )

    # Novidade: similaridade ao vizinho MAIS PRÓXIMO, e não a média. Um composto pode
    # estar dentro do domínio (média alta) e ainda assim não ser análogo direto de nada.
    nearest = TanimotoDomain(k=1, percentile=5.0).fit(train_fp)
    predictions["tanimoto_max_ao_treino"] = nearest.evaluate(library_fp).score
    novelty_threshold = float(screening["novelty"]["max_tanimoto_to_training"])
    predictions["quimiotipo_novo"] = predictions["tanimoto_max_ao_treino"] < novelty_threshold
    funnel.append(
        {
            "chave": "novidade",
            "etapa": "Quimiotipo novo",
            "n": int(predictions["quimiotipo_novo"].sum()),
            "criterio": f"Tanimoto máximo ao treino < {novelty_threshold:g}",
        }
    )

    # --- consolidação e priorização ---
    extra = [
        c
        for c in ("smiles", "mw", "logp", "qed", "sascore", "pains_hit", "brenk_hit")
        if c in library
    ]
    candidates = pd.concat([predictions, library[extra]], axis=1)
    # `library` já recebeu as propriedades por concatenação; sem esta remoção, colunas
    # como `qed` apareceriam duas vezes na tabela final.
    candidates = candidates.loc[:, ~candidates.columns.duplicated()]

    # A tensão entre novidade e confiabilidade é estrutural, não um artefato: um
    # composto só é "quimiotipo novo" por estar longe do treino, que é exatamente o que
    # o coloca fora do domínio de aplicabilidade. Quantificar a interseção é o que
    # impede a leitura ingênua de que as duas contagens do funil se somam.
    both = int((candidates["dentro_do_dominio"] & candidates["quimiotipo_novo"]).sum())
    funnel.append(
        {
            "chave": "dominio_e_novidade",
            "etapa": "No domínio E quimiotipo novo",
            "n": both,
            "criterio": "interseção; novidade e confiabilidade são antagônicas",
        }
    )
    if "prob_ativo" in candidates:
        eligible = candidates[candidates["dentro_do_dominio"]].copy()
        eligible = eligible.sort_values("prob_ativo", ascending=False)
        # A contagem de priorizáveis é, por construção, a mesma de "dentro do domínio":
        # a priorização ordena, não filtra. Uma linha de funil que repete a contagem
        # anterior sugere uma etapa de seleção que não existe, então ela sai — a ordenação
        # está descrita no critério da linha de seleção para ancoragem.
        top_n = args.top_n or int(screening["top_n_for_docking"])
        shortlist = eligible.head(top_n)
        write_table(shortlist, output_dir / "candidatos_priorizados.csv")
        funnel.append(
            {
                "chave": "selecionados_docking",
                "etapa": "Selecionados para ancoragem",
                "n": int(len(shortlist)),
                "criterio": f"top {top_n}",
            }
        )
    else:
        shortlist = candidates.head(0)

    write_table(candidates, output_dir / "triagem_completa.csv")
    funnel_frame = pd.DataFrame(funnel)
    write_table(funnel_frame, output_dir / "funil_triagem.csv")

    report = {
        "biblioteca": source.name,
        "modelos": used_models,
        "limiar_dominio": round(float(assessment.threshold), 4),
        # O limiar é o percentil declarado da distribuição interna ao treino: por
        # construção, essa mesma fração do conjunto de treino fica do lado de fora. Os
        # métodos prometem "a fração é conhecida e declarada"; é aqui que ela é declarada.
        "percentil_dominio": float(ad_cfg["similarity_percentile"]),
        "fracao_treino_atipica": float(ad_cfg["similarity_percentile"]) / 100.0,
        "vizinhos_dominio": int(ad_cfg["k"]),
        "limiar_novidade": novelty_threshold,
        "funil": funnel,
        "brenk_reportado_nao_aplicado": not criteria.exclude_brenk,
        "brenk_controles_alertados": int(controls["alerta_brenk"].sum()),
        "brenk_controles_total": int(len(controls)),
        "brenk_controles_alertas": sorted(
            {
                alerta
                for texto in controls.loc[controls["alerta_brenk"], "alertas_brenk"]
                for alerta in str(texto).split("; ")
                if alerta
            }
        ),
        "brenk_controles_nomes": sorted(
            controls.loc[controls["alerta_brenk"], "controle"].astype(str)
        ),
    }
    (output_dir / "relatorio_triagem.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    print("\n=== Funil de triagem ===")
    print(funnel_frame.to_string(index=False))
    if not shortlist.empty:
        print("\n=== Dez candidatos mais bem classificados ===")
        columns = [
            c
            for c in (
                "library_id",
                "prob_ativo",
                "pic50_previsto",
                "tanimoto_max_ao_treino",
                "qed",
                "sascore",
                "quimiotipo_novo",
            )
            if c in shortlist
        ]
        print(shortlist[columns].head(10).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
