"""Domínio de aplicabilidade de modelos QSAR.

Um modelo QSAR prevê dentro do espaço químico em que foi treinado. Fora dele, continua
produzindo um número — com a mesma aparência de confiança — que não tem base empírica
nenhuma. Declarar o domínio de aplicabilidade é o terceiro dos princípios da OCDE para
validação de QSAR, e é o que separa uma predição de uma extrapolação disfarçada.

Dois critérios são implementados, porque eles medem coisas diferentes e falham em
situações diferentes:

**Similaridade aos k vizinhos mais próximos (Tanimoto sobre ECFP4).** Mede se existe
precedente estrutural para o composto no conjunto de treino. É o critério natural para
fingerprints e o mais interpretável: "os cinco compostos de treino mais parecidos com
este têm similaridade média de 0,18" é uma frase que um químico medicinal consegue
avaliar.

**Leverage (matriz chapéu).** Mede se o composto está longe do centro da nuvem de
descritores contínuos, no sentido da geometria da regressão. Captura extrapolação em
uma direção de descritor mesmo quando existe um análogo estrutural próximo.

O limiar de similaridade não é escolhido a dedo: é calibrado em um percentil da
distribuição intra-treino, de modo que a fração de compostos de treino que seria
considerada "fora do domínio" seja conhecida e declarada.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["ApplicabilityDomain", "TanimotoDomain", "LeverageDomain"]


@dataclass(frozen=True)
class ApplicabilityDomain:
    """Resultado da avaliação de domínio para um conjunto de compostos.

    Parameters
    ----------
    inside : numpy.ndarray
        Máscara booleana: ``True`` para compostos dentro do domínio.
    score : numpy.ndarray
        Valor contínuo do critério (similaridade média ou leverage).
    threshold : float
        Limiar aplicado.
    method : str
        Critério usado.
    """

    inside: np.ndarray
    score: np.ndarray
    threshold: float
    method: str

    @property
    def coverage(self) -> float:
        """Fração de compostos dentro do domínio."""
        return float(np.mean(self.inside)) if self.inside.size else float("nan")

    def to_frame(self, identifiers: pd.Series | None = None) -> pd.DataFrame:
        """Converte para tabela, opcionalmente indexada por identificador."""
        frame = pd.DataFrame(
            {f"ad_{self.method}_score": self.score, f"ad_{self.method}_inside": self.inside}
        )
        if identifiers is not None:
            frame.insert(0, identifiers.name or "id", identifiers.to_numpy())
        return frame


class TanimotoDomain:
    """Domínio por similaridade média de Tanimoto aos ``k`` vizinhos mais próximos.

    Parameters
    ----------
    k : int, optional
        Número de vizinhos considerados.
    percentile : float, optional
        Percentil da distribuição intra-treino usado para calibrar o limiar. Com 5, o
        limiar é o valor abaixo do qual estão 5% dos próprios compostos de treino —
        ou seja, aceita-se descartar 5% do treino como "atípico".

    Attributes
    ----------
    threshold_ : float
        Limiar calibrado.
    train_scores_ : numpy.ndarray
        Similaridades médias intra-treino, guardadas para a figura de distribuição.
    """

    def __init__(self, k: int = 5, percentile: float = 5.0) -> None:
        self.k = k
        self.percentile = percentile

    def fit(self, train_fingerprints: np.ndarray) -> TanimotoDomain:
        """Calibra o limiar a partir da distribuição intra-treino.

        Parameters
        ----------
        train_fingerprints : numpy.ndarray
            Matriz binária ``(n_treino, n_bits)``.

        Returns
        -------
        TanimotoDomain
            O próprio objeto, calibrado.

        Raises
        ------
        ValueError
            Se houver menos compostos que ``k + 1``.
        """
        matrix = np.asarray(train_fingerprints, dtype=np.float32)
        if matrix.shape[0] <= self.k:
            raise ValueError(f"São necessários mais que k={self.k} compostos de treino.")
        self.train_ = matrix
        self.train_popcount_ = matrix.sum(axis=1)
        # Similaridade de cada composto de treino aos seus vizinhos, excluindo ele mesmo.
        self.train_scores_ = self._mean_neighbor_similarity(matrix, exclude_self=True)
        self.threshold_ = float(np.percentile(self.train_scores_, self.percentile))
        logger.info(
            "Domínio de aplicabilidade (Tanimoto-%dNN): limiar=%.4f "
            "(percentil %.0f da distribuição intra-treino; mediana intra-treino=%.4f).",
            self.k,
            self.threshold_,
            self.percentile,
            float(np.median(self.train_scores_)),
        )
        return self

    def _mean_neighbor_similarity(self, query: np.ndarray, *, exclude_self: bool) -> np.ndarray:
        """Similaridade média de Tanimoto aos ``k`` vizinhos mais próximos do treino."""
        query = np.asarray(query, dtype=np.float32)
        query_popcount = query.sum(axis=1)
        scores = np.empty(query.shape[0], dtype=float)

        # O processamento em blocos evita materializar uma matriz n_consulta x n_treino
        # inteira, que para 85 mil compostos contra 9 mil passaria de 3 GB.
        block = max(1, int(2e7 // max(self.train_.shape[0], 1)))
        neighbors = self.k + (1 if exclude_self else 0)
        for start in range(0, query.shape[0], block):
            chunk = query[start : start + block]
            intersection = chunk @ self.train_.T
            union = (
                query_popcount[start : start + block, None]
                + self.train_popcount_[None, :]
                - intersection
            )
            similarity = np.divide(
                intersection, union, out=np.zeros_like(intersection), where=union > 0
            )
            if exclude_self:
                # O composto é o seu próprio vizinho perfeito; remove-se a diagonal.
                for row in range(chunk.shape[0]):
                    similarity[row, start + row] = -1.0
            top = np.partition(similarity, -neighbors, axis=1)[:, -neighbors:]
            if exclude_self:
                top = np.sort(top, axis=1)[:, -self.k :]
            scores[start : start + block] = top.mean(axis=1)
        return scores

    def evaluate(self, fingerprints: np.ndarray) -> ApplicabilityDomain:
        """Avalia compostos novos contra o domínio calibrado.

        Parameters
        ----------
        fingerprints : numpy.ndarray
            Matriz binária dos compostos a avaliar.

        Returns
        -------
        ApplicabilityDomain
            Máscara, escores e limiar.

        Raises
        ------
        RuntimeError
            Se ``fit`` não tiver sido chamado.
        """
        if not hasattr(self, "threshold_"):
            raise RuntimeError("Chame fit() antes de evaluate().")
        scores = self._mean_neighbor_similarity(
            np.asarray(fingerprints, dtype=np.float32), exclude_self=False
        )
        return ApplicabilityDomain(
            inside=scores >= self.threshold_,
            score=scores,
            threshold=self.threshold_,
            method="tanimoto",
        )


class LeverageDomain:
    """Domínio por *leverage* (diagonal da matriz chapéu) sobre descritores contínuos.

    Parameters
    ----------
    alpha : float, optional
        Multiplicador do limiar clássico ``h* = alpha (p + 1) / n``, com ``p``
        descritores e ``n`` compostos de treino. O valor convencional é 3.
    """

    def __init__(self, alpha: float = 3.0) -> None:
        self.alpha = alpha

    def fit(self, train_descriptors: np.ndarray) -> LeverageDomain:
        """Calcula a inversa da matriz de covariância do conjunto de treino.

        Parameters
        ----------
        train_descriptors : numpy.ndarray
            Matriz ``(n_treino, p)`` já padronizada.

        Returns
        -------
        LeverageDomain
            O próprio objeto, ajustado.
        """
        X = np.asarray(train_descriptors, dtype=float)
        n, p = X.shape
        # Pseudoinversa: com descritores colineares a matriz é singular, e uma inversa
        # comum falharia ou devolveria valores absurdos sem aviso.
        self.inverse_ = np.linalg.pinv(X.T @ X)
        self.threshold_ = self.alpha * (p + 1) / n
        self.n_features_ = p
        logger.info(
            "Domínio de aplicabilidade (leverage): h* = %.5f para n=%d e p=%d.",
            self.threshold_,
            n,
            p,
        )
        return self

    def evaluate(self, descriptors: np.ndarray) -> ApplicabilityDomain:
        """Calcula o leverage de compostos novos.

        Parameters
        ----------
        descriptors : numpy.ndarray
            Matriz ``(n, p)`` na mesma escala do treino.

        Returns
        -------
        ApplicabilityDomain
            Máscara, leverages e limiar.

        Raises
        ------
        RuntimeError
            Se ``fit`` não tiver sido chamado.
        ValueError
            Se o número de descritores não bater com o do ajuste.
        """
        if not hasattr(self, "threshold_"):
            raise RuntimeError("Chame fit() antes de evaluate().")
        X = np.asarray(descriptors, dtype=float)
        if X.shape[1] != self.n_features_:
            raise ValueError(f"Esperados {self.n_features_} descritores, recebidos {X.shape[1]}.")
        leverage = np.einsum("ij,jk,ik->i", X, self.inverse_, X)
        return ApplicabilityDomain(
            inside=leverage <= self.threshold_,
            score=leverage,
            threshold=self.threshold_,
            method="leverage",
        )
