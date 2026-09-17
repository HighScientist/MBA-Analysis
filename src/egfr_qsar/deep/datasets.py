"""Conversão de moléculas para as entradas exigidas por cada arquitetura profunda.

Cada família de modelo profundo enxerga a molécula de um jeito, e a conversão é parte
da representação — não um detalhe de implementação:

- **Sequência (1D).** SMILES canônico tokenizado caractere a caractere, com tratamento
  dos átomos de duas letras (``Cl``, ``Br``) e dos átomos entre colchetes. Tokenizar
  ingenuamente por caractere quebra ``Cl`` em ``C`` e ``l``, o que introduz um cloro
  fantasma e um token inexistente.
- **Grafo 2D.** Átomos como nós com atributos categóricos codificados em *one-hot*,
  ligações como arestas com o seu tipo. É a entrada do GIN, do AttentiveFP e do D-MPNN.
- **Grafo 3D.** Números atômicos e coordenadas cartesianas do confôrmero. O SchNet
  constrói a vizinhança por raio de corte a partir das posições, então não recebe
  arestas prontas.

Os vocabulários e as listas de categorias são fixos e versionados: derivá-los do
conjunto de treino a cada execução tornaria dois treinos incomparáveis.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import torch

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = [
    "SMILES_TOKEN_PATTERN",
    "build_smiles_vocabulary",
    "encode_smiles",
    "mol_to_graph",
    "mol_to_graph_3d",
    "ATOM_FEATURE_DIM",
    "BOND_FEATURE_DIM",
]

#: Expressão que separa um SMILES em tokens químicos válidos.
#: A ordem das alternativas importa: ``Cl`` e ``Br`` precisam vir antes de ``C`` e ``B``.
SMILES_TOKEN_PATTERN = re.compile(
    r"(\[[^\]]+\]|Br|Cl|Si|Se|se|@@|@|=|#|\+|-|\\|/|\.|\(|\)|%\d{2}|\d|[A-Za-z])"
)

#: Categorias fixas dos atributos atômicos.
_ATOM_SYMBOLS: tuple[str, ...] = (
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
    "Se",
    "OUTRO",
)
_DEGREES: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
_FORMAL_CHARGES: tuple[int, ...] = (-2, -1, 0, 1, 2)
_NUM_HS: tuple[int, ...] = (0, 1, 2, 3, 4)
_HYBRIDIZATIONS: tuple[str, ...] = ("SP", "SP2", "SP3", "SP3D", "SP3D2", "OUTRO")
_BOND_TYPES: tuple[str, ...] = ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC")

#: Dimensão do vetor de atributos por átomo e por ligação (fixas, para comparabilidade).
ATOM_FEATURE_DIM: int = (
    len(_ATOM_SYMBOLS)
    + len(_DEGREES)
    + len(_FORMAL_CHARGES)
    + len(_NUM_HS)
    + len(_HYBRIDIZATIONS)
    + 3  # aromático, em anel, massa normalizada
)
BOND_FEATURE_DIM: int = len(_BOND_TYPES) + 2  # conjugada, em anel


def _one_hot(value: Any, categories: tuple[Any, ...], *, fallback_last: bool = True) -> list[float]:  # noqa: ANN401
    """Codifica ``value`` em *one-hot* sobre ``categories``."""
    vector = [0.0] * len(categories)
    if value in categories:
        vector[categories.index(value)] = 1.0
    elif fallback_last:
        vector[-1] = 1.0
    return vector


def build_smiles_vocabulary(smiles: list[str], *, min_count: int = 1) -> dict[str, int]:
    """Constrói o vocabulário de tokens a partir de um conjunto de SMILES.

    Parameters
    ----------
    smiles : list[str]
        SMILES canônicos.
    min_count : int, optional
        Frequência mínima para um token entrar no vocabulário. Tokens abaixo disso
        viram ``<unk>``.

    Returns
    -------
    dict[str, int]
        Mapa token para índice, com ``<pad>``=0 e ``<unk>``=1 reservados.
    """
    from collections import Counter

    counter: Counter[str] = Counter()
    for text in smiles:
        counter.update(SMILES_TOKEN_PATTERN.findall(text))

    vocabulary = {"<pad>": 0, "<unk>": 1}
    for token, count in sorted(counter.items(), key=lambda item: (-item[1], item[0])):
        if count >= min_count:
            vocabulary[token] = len(vocabulary)
    logger.info(
        "Vocabulário de SMILES: %d tokens sobre %d moléculas.", len(vocabulary), len(smiles)
    )
    return vocabulary


def encode_smiles(
    smiles: list[str], vocabulary: dict[str, int], max_len: int = 200
) -> torch.Tensor:
    """Converte SMILES em uma matriz de índices com preenchimento à direita.

    Parameters
    ----------
    smiles : list[str]
        SMILES a codificar.
    vocabulary : dict[str, int]
        Vocabulário de :func:`build_smiles_vocabulary`.
    max_len : int, optional
        Comprimento máximo. Sequências maiores são truncadas — o que é registrado,
        porque truncar silenciosamente remove parte da molécula.

    Returns
    -------
    torch.Tensor
        Tensor inteiro de forma ``(n_moleculas, max_len)``.
    """
    unknown = vocabulary["<unk>"]
    matrix = np.zeros((len(smiles), max_len), dtype=np.int64)
    n_truncated = 0
    for i, text in enumerate(smiles):
        tokens = SMILES_TOKEN_PATTERN.findall(text)
        if len(tokens) > max_len:
            n_truncated += 1
            tokens = tokens[:max_len]
        for j, token in enumerate(tokens):
            matrix[i, j] = vocabulary.get(token, unknown)
    if n_truncated:
        logger.warning("%d de %d SMILES truncados em %d tokens.", n_truncated, len(smiles), max_len)
    return torch.from_numpy(matrix)


def _atom_features(atom: Any) -> list[float]:  # noqa: ANN401
    """Monta o vetor de atributos de um átomo."""
    return (
        _one_hot(atom.GetSymbol(), _ATOM_SYMBOLS)
        + _one_hot(atom.GetTotalDegree(), _DEGREES)
        + _one_hot(atom.GetFormalCharge(), _FORMAL_CHARGES)
        + _one_hot(atom.GetTotalNumHs(), _NUM_HS)
        + _one_hot(str(atom.GetHybridization()), _HYBRIDIZATIONS)
        + [
            float(atom.GetIsAromatic()),
            float(atom.IsInRing()),
            atom.GetMass() * 0.01,  # escala para a mesma ordem de grandeza dos demais
        ]
    )


def _bond_features(bond: Any) -> list[float]:  # noqa: ANN401
    """Monta o vetor de atributos de uma ligação."""
    return _one_hot(str(bond.GetBondType()), _BOND_TYPES, fallback_last=False) + [
        float(bond.GetIsConjugated()),
        float(bond.IsInRing()),
    ]


def mol_to_graph(mol: Any, y: float) -> Any:  # noqa: ANN401
    """Converte uma molécula RDKit em um objeto ``Data`` do PyTorch Geometric.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molécula (2D basta).
    y : float
        Valor-alvo associado.

    Returns
    -------
    torch_geometric.data.Data | None
        Grafo com ``x``, ``edge_index``, ``edge_attr`` e ``y``; ``None`` se a molécula
        for inválida ou não tiver átomos.
    """
    from torch_geometric.data import Data

    if mol is None or mol.GetNumAtoms() == 0:
        return None

    x = torch.tensor([_atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)

    sources: list[int] = []
    targets: list[int] = []
    edge_features: list[list[float]] = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        features = _bond_features(bond)
        # O grafo é não direcionado: cada ligação vira duas arestas simétricas.
        sources += [i, j]
        targets += [j, i]
        edge_features += [features, features]

    if not sources:  # molécula de um único átomo
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, BOND_FEATURE_DIM), dtype=torch.float)
    else:
        edge_index = torch.tensor([sources, targets], dtype=torch.long)
        edge_attr = torch.tensor(edge_features, dtype=torch.float)

    return Data(
        x=x, edge_index=edge_index, edge_attr=edge_attr, y=torch.tensor([y], dtype=torch.float)
    )


def mol_to_graph_3d(mol: Any, y: float) -> Any:  # noqa: ANN401
    """Converte uma molécula com confôrmero em entrada para modelos 3D (SchNet).

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molécula com ao menos um confôrmero embutido.
    y : float
        Valor-alvo associado.

    Returns
    -------
    torch_geometric.data.Data | None
        Objeto com ``z`` (números atômicos) e ``pos`` (coordenadas), ou ``None``.
    """
    from torch_geometric.data import Data

    if mol is None or mol.GetNumConformers() == 0:
        return None

    positions = mol.GetConformer().GetPositions()
    numbers = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
    return Data(
        z=torch.tensor(numbers, dtype=torch.long),
        pos=torch.tensor(np.asarray(positions), dtype=torch.float),
        y=torch.tensor([y], dtype=torch.float),
    )
