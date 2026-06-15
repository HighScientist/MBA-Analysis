"""Controle de aleatoriedade para reprodutibilidade.

Toda fonte de aleatoriedade do projeto (NumPy, ``random``, PYTHONHASHSEED) deve
ser inicializada por :func:`set_global_seed`. Estimadores scikit-learn/XGBoost
recebem ``random_state`` explicitamente em :mod:`egfr_qsar.modeling.models`.
"""

from __future__ import annotations

import os
import random

import numpy as np


def set_global_seed(seed: int = 42) -> None:
    """Fixa a semente global para reprodutibilidade.

    Parameters
    ----------
    seed : int, optional
        Valor da semente (padrão ``42``, conforme ``config.yaml``).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
