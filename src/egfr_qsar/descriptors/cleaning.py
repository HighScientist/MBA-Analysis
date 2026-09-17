"""Limpeza de matrizes de descritores contínuos, sem vazamento de informação.

Este módulo expõe duas interfaces para a mesma operação, e a diferença entre elas é
metodológica, não estilística:

:class:`DescriptorCleaner`
    Transformador scikit-learn. Aprende o que remover e com que mediana imputar
    **apenas no fold de treino**, e aplica a mesma decisão ao fold de teste. É a
    interface correta para usar dentro de validação cruzada, e é a única usada pelo
    pipeline de modelagem.

:func:`clean_descriptor_matrix`
    Função aplicada à matriz inteira de uma vez. Usar isso antes de particionar os
    dados vaza informação do teste para o treino: a mediana de imputação e a matriz de
    correlação passam a conhecer as amostras de teste. Fica disponível apenas para
    inspeção exploratória e para dimensionar a matriz nos relatórios — nunca para
    produzir uma métrica reportada.

As etapas são as consolidadas na literatura de QSAR: remoção por excesso de ausentes,
imputação, remoção de variância nula e remoção de descritores redundantes por
correlação (Fourches et al., 2010; Chandrasekaran et al., 2018).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["DescriptorCleaner", "clean_descriptor_matrix"]


class DescriptorCleaner(BaseEstimator, TransformerMixin):
    """Limpa descritores contínuos aprendendo os parâmetros só no conjunto de treino.

    Parameters
    ----------
    missing_threshold : float, optional
        Fração máxima de valores ausentes tolerada por coluna.
    impute_strategy : str, optional
        ``median`` ou ``mean``.
    variance_threshold : float, optional
        Remove colunas com variância menor ou igual a este valor.
    correlation_threshold : float, optional
        Remove uma coluna de cada par com correlação absoluta acima deste valor.
        Passe ``None`` para desativar — em matrizes muito largas o cálculo da matriz
        de correlação é o passo mais caro da limpeza.

    Attributes
    ----------
    columns_ : list[str]
        Colunas retidas após o ajuste.
    fill_values_ : pandas.Series
        Valores de imputação aprendidos no treino.
    n_features_in_ : int
        Número de colunas vistas no ajuste.
    """

    def __init__(
        self,
        missing_threshold: float = 0.30,
        impute_strategy: str = "median",
        variance_threshold: float = 0.0,
        correlation_threshold: float | None = 0.95,
    ) -> None:
        self.missing_threshold = missing_threshold
        self.impute_strategy = impute_strategy
        self.variance_threshold = variance_threshold
        self.correlation_threshold = correlation_threshold

    def fit(self, X: pd.DataFrame, y: object = None) -> DescriptorCleaner:  # noqa: ARG002
        """Aprende colunas a manter e valores de imputação a partir de ``X``.

        Parameters
        ----------
        X : pandas.DataFrame
            Matriz de descritores do fold de treino.
        y : object, optional
            Ignorado; existe para compatibilidade com a API do scikit-learn.

        Returns
        -------
        DescriptorCleaner
            O próprio objeto, ajustado.

        Raises
        ------
        ValueError
            Se ``impute_strategy`` for inválido ou se nenhuma coluna sobreviver.
        """
        if self.impute_strategy not in {"median", "mean"}:
            raise ValueError("impute_strategy deve ser 'median' ou 'mean'.")

        work = pd.DataFrame(X).select_dtypes(include=[np.number]).copy()
        work = work.replace([np.inf, -np.inf], np.nan)
        self.n_features_in_ = work.shape[1]

        # 1. Excesso de ausentes.
        work = work.loc[:, work.isna().mean() <= self.missing_threshold]

        # 2. Valores de imputação (aprendidos só aqui).
        fill = work.median() if self.impute_strategy == "median" else work.mean()
        self.fill_values_ = fill.fillna(0.0)
        work = work.fillna(self.fill_values_)

        # 3. Variância nula.
        work = work.loc[:, work.var(axis=0) > self.variance_threshold]

        # 4. Redundância por correlação.
        if self.correlation_threshold is not None and work.shape[1] > 1:
            corr = work.corr().abs().to_numpy()
            upper = np.triu(corr, k=1)
            redundant = (upper > self.correlation_threshold).any(axis=0)
            work = work.loc[:, ~redundant]

        self.columns_ = list(work.columns)
        if not self.columns_:
            raise ValueError("A limpeza removeu todas as colunas — revise os limiares.")
        self.fill_values_ = self.fill_values_[self.columns_]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Aplica a limpeza aprendida a uma matriz nova.

        Parameters
        ----------
        X : pandas.DataFrame
            Matriz a transformar (treino ou teste).

        Returns
        -------
        pandas.DataFrame
            Matriz com as colunas retidas no ajuste, sem ausentes.
        """
        work = pd.DataFrame(X).replace([np.inf, -np.inf], np.nan)
        # Colunas ausentes na matriz nova recebem o valor de imputação do treino, em
        # vez de derrubar a transformação — é o comportamento correto para uma
        # biblioteca externa de screening, que pode não ter todos os descritores.
        missing = [c for c in self.columns_ if c not in work.columns]
        for column in missing:
            work[column] = np.nan
        return work[self.columns_].fillna(self.fill_values_)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:  # noqa: ARG002
        """Retorna os nomes das colunas de saída (API do scikit-learn)."""
        return np.asarray(self.columns_, dtype=object)


def clean_descriptor_matrix(
    df: pd.DataFrame,
    *,
    missing_threshold: float = 0.30,
    impute_strategy: str = "median",
    variance_threshold: float = 0.0,
    correlation_threshold: float = 0.95,
) -> pd.DataFrame:
    """Limpa uma matriz de descritores inteira, para uso exploratório.

    .. warning::
       Não use antes de particionar treino/teste em um experimento cujo resultado
       será reportado: a mediana de imputação e a matriz de correlação passam a
       depender das amostras de teste. Para isso existe :class:`DescriptorCleaner`.

    Parameters
    ----------
    df : pandas.DataFrame
        Matriz de descritores.
    missing_threshold, impute_strategy, variance_threshold, correlation_threshold
        Ver :class:`DescriptorCleaner`.

    Returns
    -------
    pandas.DataFrame
        Matriz limpa.
    """
    cleaner = DescriptorCleaner(
        missing_threshold=missing_threshold,
        impute_strategy=impute_strategy,
        variance_threshold=variance_threshold,
        correlation_threshold=correlation_threshold,
    )
    out = cleaner.fit_transform(df)
    logger.info(
        "Limpeza exploratória: %d -> %d colunas (ausentes/variância/correlação).",
        cleaner.n_features_in_,
        out.shape[1],
    )
    return out
