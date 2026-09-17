"""Registro único de representações moleculares (1D, 2D, 3D e fingerprints).

Toda representação do projeto é declarada aqui, com uma função de cálculo e os
metadados que o restante do pipeline precisa saber sobre ela: se é binária (e portanto
não deve ser escalonada nem filtrada por correlação) e se exige coordenadas 3D.

O eixo de **dimensionalidade** é uma das perguntas de pesquisa, então a separação entre
famílias é deliberada e não apenas organizacional:

- **1D — constitucional.** Só a composição: quantos átomos de cada elemento, quantas
  ligações de cada tipo, quantos anéis. Não sabe como os átomos estão conectados. É o
  piso de informação estrutural, e serve de controle: qualquer representação que não
  supere o constitucional não está agregando topologia útil.
- **2D — topológica.** O grafo molecular: conectividade, índices topológicos,
  propriedades derivadas de contribuições atômicas. É onde vive a maior parte da
  literatura de QSAR.
- **3D — conformacional.** Depende de coordenadas, e portanto herda a incerteza da
  geração de confôrmeros (ver :mod:`egfr_qsar.descriptors.conformers`).
- **Fingerprints.** Vetores binários de presença de subestrutura. Tecnicamente 2D
  (exceto o E3FP), mas tratados como família própria porque a sua estatística — esparsa,
  binária, alta dimensão — exige tratamento diferente dos descritores contínuos.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["RepresentationSpec", "REGISTRY", "featurize", "list_representations"]


@dataclass(frozen=True)
class RepresentationSpec:
    """Metadados de uma representação molecular.

    Parameters
    ----------
    name : str
        Chave usada em ``config.yaml`` e nos nomes de arquivo.
    dimensionality : str
        ``1D``, ``2D``, ``3D`` ou ``FP``.
    binary : bool
        Se ``True``, a matriz é binária: não recebe escalonamento nem limpeza por
        correlação/variância.
    requires_3d : bool
        Se ``True``, exige moléculas com confôrmero embutido.
    description : str
        Descrição em pt-BR, usada nas tabelas do TCC.
    """

    name: str
    dimensionality: str
    binary: bool
    requires_3d: bool
    description: str


# ---------------------------------------------------------------------------------
# 1D — descritores constitucionais
# ---------------------------------------------------------------------------------

_CONSTITUTIONAL_ELEMENTS: tuple[str, ...] = (
    "C",
    "N",
    "O",
    "S",
    "F",
    "Cl",
    "Br",
    "I",
    "P",
    "B",
    "Si",
)


def _constitutional(mols: Sequence[Any], **_: Any) -> pd.DataFrame:
    """Calcula descritores constitucionais (composição, sem topologia)."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors

    rows: list[dict[str, float]] = []
    for mol in mols:
        if mol is None:
            rows.append({})
            continue
        symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
        bonds = [str(bond.GetBondType()) for bond in mol.GetBonds()]
        heavy = mol.GetNumHeavyAtoms()
        row: dict[str, float] = {
            "n_heavy_atoms": float(heavy),
            "n_atoms_total": float(mol.GetNumAtoms(onlyExplicit=False)),
            "n_bonds": float(mol.GetNumBonds()),
            "molecular_weight": float(Descriptors.MolWt(mol)),
            "exact_mass": float(Descriptors.ExactMolWt(mol)),
            "heavy_atom_mol_wt": float(Descriptors.HeavyAtomMolWt(mol)),
            "n_valence_electrons": float(Descriptors.NumValenceElectrons(mol)),
            "formal_charge": float(Chem.GetFormalCharge(mol)),
            "n_heteroatoms": float(rdMolDescriptors.CalcNumHeteroatoms(mol)),
            "n_rings": float(rdMolDescriptors.CalcNumRings(mol)),
            "n_aromatic_rings": float(rdMolDescriptors.CalcNumAromaticRings(mol)),
            "n_aliphatic_rings": float(rdMolDescriptors.CalcNumAliphaticRings(mol)),
            "n_saturated_rings": float(rdMolDescriptors.CalcNumSaturatedRings(mol)),
            "n_spiro_atoms": float(rdMolDescriptors.CalcNumSpiroAtoms(mol)),
            "n_bridgehead_atoms": float(rdMolDescriptors.CalcNumBridgeheadAtoms(mol)),
            "n_rotatable_bonds": float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
            "n_stereocenters": float(rdMolDescriptors.CalcNumAtomStereoCenters(mol)),
            "fraction_csp3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
            "n_amide_bonds": float(rdMolDescriptors.CalcNumAmideBonds(mol)),
        }
        for element in _CONSTITUTIONAL_ELEMENTS:
            count = float(symbols.count(element))
            row[f"n_{element}"] = count
            row[f"frac_{element}"] = count / heavy if heavy else 0.0
        for bond_type in ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"):
            row[f"n_bond_{bond_type.lower()}"] = float(bonds.count(bond_type))
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------
# 2D — descritores físico-químicos e topológicos
# ---------------------------------------------------------------------------------


def _rdkit_2d(mols: Sequence[Any], **_: Any) -> pd.DataFrame:
    """Calcula o conjunto completo de descritores 2D do RDKit."""
    from rdkit.Chem import Descriptors

    rows = [dict(Descriptors.CalcMolDescriptors(mol)) if mol is not None else {} for mol in mols]
    frame = pd.DataFrame(rows)
    # Ipc cresce exponencialmente com o tamanho e satura em inf; a versão média é a
    # forma numericamente utilizável e é o que o próprio RDKit recomenda.
    return frame.replace([np.inf, -np.inf], np.nan)


def _mordred(mols: Sequence[Any], *, only_3d: bool, n_jobs: int = 1, **_: Any) -> pd.DataFrame:
    """Calcula descritores Mordred, separando as famílias 2D e 3D.

    Parameters
    ----------
    mols : Sequence
        Moléculas RDKit. Para ``only_3d=True`` precisam ter confôrmero.
    only_3d : bool
        Se ``True``, retorna apenas os descritores que exigem coordenadas; se
        ``False``, apenas os que não exigem.
    n_jobs : int, optional
        Processos do Mordred.
    """
    from mordred import Calculator
    from mordred import descriptors as mordred_descriptors

    calc = Calculator(mordred_descriptors, ignore_3D=not only_3d)
    if only_3d:
        calc = Calculator([d for d in calc.descriptors if d.require_3D])

    # O Mordred levanta TypeError diante de um None em vez de devolver uma linha vazia,
    # e basta uma molécula sem confôrmero para derrubar o lote inteiro. Calculamos só
    # sobre as válidas e reinserimos as faltantes como NaN, preservando a ordem.
    valid_positions = [i for i, mol in enumerate(mols) if mol is not None]
    valid_mols = [mols[i] for i in valid_positions]
    if not valid_mols:
        raise ValueError("Nenhuma molécula válida para o cálculo Mordred.")

    computed = calc.pandas(valid_mols, nproc=n_jobs, quiet=True)
    computed = computed.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)

    if len(valid_mols) == len(mols):
        return computed.reset_index(drop=True)

    frame = pd.DataFrame(np.nan, index=range(len(mols)), columns=computed.columns)
    frame.iloc[valid_positions] = computed.to_numpy()
    logger.warning(
        "Mordred (%s): %d de %d moléculas sem valor (entrada nula).",
        "3D" if only_3d else "2D",
        len(mols) - len(valid_mols),
        len(mols),
    )
    return frame


def _admet(mols: Sequence[Any], **_: Any) -> pd.DataFrame:
    """Calcula os proxies ADMET locais a partir dos SMILES das moléculas."""
    from rdkit import Chem

    from egfr_qsar.descriptors.admet import compute_admet_descriptors

    smiles = pd.Series([Chem.MolToSmiles(m) if m is not None else "" for m in mols])
    return compute_admet_descriptors(smiles)


# ---------------------------------------------------------------------------------
# 3D — descritores dependentes de conformação
# ---------------------------------------------------------------------------------


def _shape_3d(mols: Sequence[Any], **_: Any) -> pd.DataFrame:
    """Calcula descritores de forma 3D e o USRCAT.

    Os momentos principais de inércia normalizados (NPR1, NPR2) posicionam a molécula
    no triângulo forma — bastão, disco, esfera —, que é a leitura de forma 3D mais
    usada em quimioinformática. O USRCAT acrescenta a distribuição de distâncias
    ponderada por tipo de farmacóforo.
    """
    from rdkit.Chem import Descriptors3D, rdMolDescriptors

    scalar_functions: dict[str, Callable[[Any], float]] = {
        "pmi1": Descriptors3D.PMI1,
        "pmi2": Descriptors3D.PMI2,
        "pmi3": Descriptors3D.PMI3,
        "npr1": Descriptors3D.NPR1,
        "npr2": Descriptors3D.NPR2,
        "radius_of_gyration": Descriptors3D.RadiusOfGyration,
        "inertial_shape_factor": Descriptors3D.InertialShapeFactor,
        "eccentricity": Descriptors3D.Eccentricity,
        "asphericity": Descriptors3D.Asphericity,
        "spherocity_index": Descriptors3D.SpherocityIndex,
        "plane_of_best_fit": rdMolDescriptors.CalcPBF,
    }

    rows: list[dict[str, float]] = []
    for mol in mols:
        if mol is None or mol.GetNumConformers() == 0:
            rows.append({})
            continue
        row: dict[str, float] = {}
        for key, func in scalar_functions.items():
            try:
                row[key] = float(func(mol))
            except Exception:  # noqa: BLE001 — moléculas lineares quebram alguns momentos
                row[key] = float("nan")
        try:
            for i, value in enumerate(rdMolDescriptors.GetUSRCAT(mol)):
                row[f"usrcat_{i:02d}"] = float(value)
        except Exception:  # noqa: BLE001
            pass
        rows.append(row)
    return pd.DataFrame(rows)


def _e3fp(
    mols: Sequence[Any],
    *,
    bits: int = 1024,
    level: int = 5,
    radius_multiplier: float = 1.718,
    **_: Any,
) -> pd.DataFrame:
    """Calcula o Extended 3D FingerPrint (E3FP) dobrado em ``bits`` posições.

    O E3FP (Axen et al., 2017) é o análogo tridimensional do ECFP: em vez de percorrer
    vizinhanças no grafo, percorre cascas esféricas ao redor de cada átomo no espaço.
    É a única fingerprint deste projeto que enxerga estereoquímica e conformação.
    """
    import logging as _logging

    from e3fp.fingerprint.fprint import Fingerprint
    from e3fp.pipeline import fprints_from_mol

    # O E3FP emite duas linhas de INFO por molécula no logger raiz; em 9 mil moléculas
    # isso são 18 mil linhas que afogam o log real do pipeline.
    _logging.getLogger("e3fp").setLevel(_logging.WARNING)
    _logging.getLogger().setLevel(_logging.WARNING)

    params = {
        "bits": bits,
        "level": level,
        "radius_multiplier": radius_multiplier,
        "first": 1,
        "rdkit_invariants": True,
    }
    matrix = np.zeros((len(mols), bits), dtype=np.uint8)
    n_failed = 0
    for i, mol in enumerate(mols):
        if mol is None or mol.GetNumConformers() == 0:
            n_failed += 1
            continue
        try:
            fprints = fprints_from_mol(mol, fprint_params=params)
            if not fprints:
                n_failed += 1
                continue
            fold: Fingerprint = fprints[0].fold(bits)
            matrix[i, list(fold.indices)] = 1
        except Exception as exc:  # noqa: BLE001 — o E3FP falha em geometrias degeneradas
            logger.debug("E3FP falhou no índice %d: %s", i, exc)
            n_failed += 1
    if n_failed:
        logger.warning("E3FP: %d de %d moléculas sem fingerprint.", n_failed, len(mols))
    return pd.DataFrame(matrix, columns=[f"e3fp_{i}" for i in range(bits)])


# ---------------------------------------------------------------------------------
# Fingerprints 2D
# ---------------------------------------------------------------------------------


def _fingerprint_matrix(
    mols: Sequence[Any],
    generator: Any,  # noqa: ANN401
    n_bits: int,
    prefix: str,
) -> pd.DataFrame:
    """Converte um gerador de fingerprint do RDKit em matriz binária densa."""
    from rdkit import DataStructs

    matrix = np.zeros((len(mols), n_bits), dtype=np.uint8)
    for i, mol in enumerate(mols):
        if mol is None:
            continue
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol), matrix[i])
    return pd.DataFrame(matrix, columns=[f"{prefix}_{i}" for i in range(n_bits)])


def _morgan(
    mols: Sequence[Any],
    *,
    radius: int = 2,
    n_bits: int = 2048,
    features: bool = False,
    prefix: str = "ecfp4",
    **_: Any,
) -> pd.DataFrame:
    """Calcula fingerprints circulares de Morgan (ECFP/FCFP)."""
    from rdkit.Chem import rdFingerprintGenerator

    invariants = rdFingerprintGenerator.GetMorganFeatureAtomInvGen() if features else None
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=n_bits, atomInvariantsGenerator=invariants
    )
    return _fingerprint_matrix(mols, generator, n_bits, prefix)


def _maccs(mols: Sequence[Any], **_: Any) -> pd.DataFrame:
    """Calcula as 167 chaves MACCS."""
    from rdkit import DataStructs
    from rdkit.Chem import MACCSkeys

    n_bits = 167
    matrix = np.zeros((len(mols), n_bits), dtype=np.uint8)
    for i, mol in enumerate(mols):
        if mol is None:
            continue
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), matrix[i])
    return pd.DataFrame(matrix, columns=[f"maccs_{i}" for i in range(n_bits)])


def _rdkit_fp(
    mols: Sequence[Any], *, n_bits: int = 2048, max_path: int = 7, **_: Any
) -> pd.DataFrame:
    """Calcula a fingerprint de caminhos do RDKit."""
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=max_path, fpSize=n_bits)
    return _fingerprint_matrix(mols, generator, n_bits, "rdkitfp")


def _atom_pair(mols: Sequence[Any], *, n_bits: int = 2048, **_: Any) -> pd.DataFrame:
    """Calcula a fingerprint de pares de átomos."""
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=n_bits)
    return _fingerprint_matrix(mols, generator, n_bits, "atompair")


def _torsion(mols: Sequence[Any], *, n_bits: int = 2048, **_: Any) -> pd.DataFrame:
    """Calcula a fingerprint de torções topológicas."""
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=n_bits)
    return _fingerprint_matrix(mols, generator, n_bits, "torsion")


def _avalon(mols: Sequence[Any], *, n_bits: int = 1024, **_: Any) -> pd.DataFrame:
    """Calcula a fingerprint Avalon."""
    from rdkit import DataStructs
    from rdkit.Avalon import pyAvalonTools

    matrix = np.zeros((len(mols), n_bits), dtype=np.uint8)
    for i, mol in enumerate(mols):
        if mol is None:
            continue
        DataStructs.ConvertToNumpyArray(pyAvalonTools.GetAvalonFP(mol, nBits=n_bits), matrix[i])
    return pd.DataFrame(matrix, columns=[f"avalon_{i}" for i in range(n_bits)])


# ---------------------------------------------------------------------------------
# Registro
# ---------------------------------------------------------------------------------

_FUNCTIONS: dict[str, Callable[..., pd.DataFrame]] = {
    "constitutional": _constitutional,
    "rdkit": _rdkit_2d,
    "mordred2d": lambda mols, **kw: _mordred(mols, only_3d=False, **kw),
    "admet": _admet,
    "mordred3d": lambda mols, **kw: _mordred(mols, only_3d=True, **kw),
    "shape3d": _shape_3d,
    "e3fp": _e3fp,
    # O raio e o número de bits vêm do config.yaml quando declarados; os valores
    # embutidos aqui são apenas o padrão para quando o bloco não existir.
    "ecfp4": lambda mols, **kw: _morgan(
        mols, features=False, prefix="ecfp4", **{"radius": 2, **kw}
    ),
    "ecfp6": lambda mols, **kw: _morgan(
        mols, features=False, prefix="ecfp6", **{"radius": 3, **kw}
    ),
    "fcfp4": lambda mols, **kw: _morgan(mols, features=True, prefix="fcfp4", **{"radius": 2, **kw}),
    "maccs": _maccs,
    "rdkitfp": _rdkit_fp,
    "atompair": _atom_pair,
    "torsion": _torsion,
    "avalon": _avalon,
}

REGISTRY: dict[str, RepresentationSpec] = {
    "constitutional": RepresentationSpec(
        "constitutional",
        "1D",
        False,
        False,
        "Contagens atômicas e de ligação, frações elementares e contagens de anel",
    ),
    "rdkit": RepresentationSpec(
        "rdkit", "2D", False, False, "Conjunto completo de descritores fisico-químicos 2D do RDKit"
    ),
    "mordred2d": RepresentationSpec(
        "mordred2d",
        "2D",
        False,
        False,
        "Descritores topológicos e constitucionais do Mordred que não exigem 3D",
    ),
    "admet": RepresentationSpec(
        "admet", "2D", False, False, "Proxies ADMET e regras de druglikeness calculados localmente"
    ),
    "mordred3d": RepresentationSpec(
        "mordred3d",
        "3D",
        False,
        True,
        "Descritores Mordred dependentes de conformação (WHIM, GETAWAY, MORSE, RDF)",
    ),
    "shape3d": RepresentationSpec(
        "shape3d",
        "3D",
        False,
        True,
        "Momentos principais de inércia, descritores de forma e USRCAT",
    ),
    "e3fp": RepresentationSpec(
        "e3fp",
        "3D",
        True,
        True,
        "Extended 3D FingerPrint: cascas esféricas no espaço, sensível à estereoquímica",
    ),
    "ecfp4": RepresentationSpec("ecfp4", "FP", True, False, "Morgan raio 2, 2048 bits"),
    "ecfp6": RepresentationSpec("ecfp6", "FP", True, False, "Morgan raio 3, 2048 bits"),
    "fcfp4": RepresentationSpec(
        "fcfp4", "FP", True, False, "Morgan raio 2 com invariantes de farmacóforo, 2048 bits"
    ),
    "maccs": RepresentationSpec("maccs", "FP", True, False, "167 chaves estruturais MACCS"),
    "rdkitfp": RepresentationSpec(
        "rdkitfp", "FP", True, False, "Fingerprint de caminhos do RDKit, 2048 bits"
    ),
    "atompair": RepresentationSpec(
        "atompair", "FP", True, False, "Pares de átomos com distância topológica, 2048 bits"
    ),
    "torsion": RepresentationSpec(
        "torsion", "FP", True, False, "Torções topológicas de quatro átomos, 2048 bits"
    ),
    "avalon": RepresentationSpec("avalon", "FP", True, False, "Fingerprint Avalon, 1024 bits"),
}


def list_representations(dimensionality: str | None = None) -> list[str]:
    """Lista as representações registradas, opcionalmente filtrando por dimensionalidade."""
    if dimensionality is None:
        return list(REGISTRY)
    return [n for n, spec in REGISTRY.items() if spec.dimensionality == dimensionality]


def featurize(
    name: str,
    mols: Sequence[Any],
    *,
    params: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Calcula uma representação molecular pelo nome.

    Parameters
    ----------
    name : str
        Chave registrada em :data:`REGISTRY`.
    mols : Sequence
        Moléculas RDKit. Para representações com ``requires_3d``, precisam carregar
        um confôrmero.
    params : dict | None, optional
        Parâmetros específicos da representação (bits, raio etc.), vindos do
        ``config.yaml``.

    Returns
    -------
    pandas.DataFrame
        Matriz de atributos, uma linha por molécula, na mesma ordem da entrada.

    Raises
    ------
    KeyError
        Se ``name`` não estiver registrado.
    ValueError
        Se a representação exigir 3D e nenhuma molécula tiver confôrmero.
    """
    if name not in REGISTRY:
        raise KeyError(f"Representação desconhecida: '{name}'. Disponíveis: {list(REGISTRY)}")

    spec = REGISTRY[name]
    if spec.requires_3d:
        with_conf = sum(1 for m in mols if m is not None and m.GetNumConformers() > 0)
        if with_conf == 0:
            raise ValueError(
                f"A representação '{name}' exige confôrmeros e nenhuma molécula tem um. "
                "Rode scripts/pipeline/02_conformers.py antes."
            )

    logger.info(
        "Calculando representação '%s' (%s) para %d moléculas...",
        name,
        spec.dimensionality,
        len(mols),
    )
    frame = _FUNCTIONS[name](mols, **(params or {}))
    frame = frame.reset_index(drop=True)
    logger.info("Representação '%s': matriz %d x %d.", name, frame.shape[0], frame.shape[1])
    return frame
