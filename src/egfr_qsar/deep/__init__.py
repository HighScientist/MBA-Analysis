"""Arquiteturas e treino de modelos profundos para QSAR.

O eixo de dimensionalidade das representações clássicas (1D, 2D, 3D, fingerprint) é
espelhado aqui pelas arquiteturas: sequência, grafo, coordenadas e vetor de bits. É essa
correspondência que permite perguntar se aprender a representação supera usar uma
representação fixa, e em qual dimensionalidade.
"""

from egfr_qsar.deep.architectures import (
    DMPNN,
    FPMLP,
    GIN,
    ChemBERTaRegressor,
    SmilesCNN,
    build_attentivefp,
    build_schnet,
)
from egfr_qsar.deep.datasets import (
    build_smiles_vocabulary,
    encode_smiles,
    mol_to_graph,
    mol_to_graph_3d,
)
from egfr_qsar.deep.training import TrainConfig, TrainOutcome, evaluate_model, train_model

__all__ = [
    "ChemBERTaRegressor",
    "DMPNN",
    "FPMLP",
    "GIN",
    "SmilesCNN",
    "TrainConfig",
    "TrainOutcome",
    "build_attentivefp",
    "build_schnet",
    "build_smiles_vocabulary",
    "encode_smiles",
    "evaluate_model",
    "mol_to_graph",
    "mol_to_graph_3d",
    "train_model",
]
