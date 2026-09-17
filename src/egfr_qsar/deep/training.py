"""Laço de treino comum a todas as arquiteturas profundas.

O objetivo do trabalho é comparar arquiteturas, não implementações. Por isso o
andaime — otimizador, agenda de taxa de aprendizado, parada antecipada, normalização
do alvo, tratamento de desbalanceamento — é **idêntico** para todas elas. Sem isso,
parte da diferença medida seria diferença de infraestrutura.

Três decisões merecem justificativa:

**Parada antecipada sobre uma partição de validação retirada do treino.** O fold externo
de teste nunca é usado para decidir quando parar — isso seria a mesma forma de vazamento
que a nested CV existe para evitar, só que disfarçada de "early stopping".

**Alvo padronizado em regressão, com a média e o desvio aprendidos no treino.** Redes
neurais treinam mal com alvos fora da escala unitária, e padronizar com estatísticas do
conjunto inteiro vazaria informação do teste.

**Semente derivada do fold.** Cada fold externo parte de uma inicialização própria
(``semente_global + índice_do_fold``). A dispersão entre folds passa a conter tanto a
variação dos dados quanto a variação de inicialização, que em redes profundas é grande o
bastante para inverter rankings entre arquiteturas próximas. Reportar um único treino,
com semente fixa, esconderia metade dessa incerteza.

**A época é escolhida pela métrica da tarefa, não pela perda.** Em um conjunto com 73%
de ativos, a entropia cruzada ponderada por ``pos_weight`` atinge o mínimo muito antes da
AUC-ROC: selecionar pela perda parava o treino na primeira época e entregava um modelo
subtreinado que *parecia* convergido.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn

from egfr_qsar.modeling.metrics import classification_metrics, regression_metrics
from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["TrainConfig", "TrainOutcome", "train_model", "evaluate_model"]


def _validation_score(y_true: np.ndarray, y_score: np.ndarray, task: str) -> float:
    """Métrica de validação usada para escolher a época, sempre "maior é melhor".

    Parameters
    ----------
    y_true : numpy.ndarray
        Alvos da partição de validação (padronizados, em regressão).
    y_score : numpy.ndarray
        Saída bruta do modelo (logito ou valor padronizado).
    task : str
        ``classification`` ou ``regression``.

    Returns
    -------
    float
        AUC-ROC em classificação; erro quadrático médio negativo em regressão.
        Retorna ``-inf`` quando a partição não permite calcular a métrica — por
        exemplo, validação com uma única classe.
    """
    if y_true.size == 0:
        return float("-inf")
    if task == "classification":
        labels = np.unique(y_true)
        if labels.size < 2:
            return float("-inf")
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(y_true, y_score))
    return -float(np.mean((y_true - y_score) ** 2))


@dataclass
class TrainConfig:
    """Hiperparâmetros do laço de treino, comuns a todas as arquiteturas."""

    task: str = "classification"
    max_epochs: int = 200
    patience: int = 25
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 64
    val_fraction: float = 0.10
    device: str = "cuda"
    seed: int = 42
    grad_clip: float = 5.0
    #: Peso da classe positiva na entropia cruzada. ``None`` calcula pelo desbalanceamento.
    pos_weight: float | None = None


@dataclass
class TrainOutcome:
    """Resultado de um treino: modelo ajustado e histórico."""

    model: nn.Module
    best_epoch: int
    best_val_loss: float
    best_val_score: float = float("nan")
    history: list[dict[str, float]] = field(default_factory=list)
    target_mean: float = 0.0
    target_std: float = 1.0
    seconds: float = 0.0


def _resolve_device(requested: str) -> torch.device:
    """Devolve o dispositivo pedido, recuando para CPU com aviso se a GPU faltar."""
    if requested.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA indisponível — treinando em CPU (será muito mais lento).")
        return torch.device("cpu")
    return torch.device(requested)


def train_model(
    model: nn.Module,
    train_loader: Any,  # noqa: ANN401
    val_loader: Any,  # noqa: ANN401
    config: TrainConfig,
    *,
    forward: Callable[[nn.Module, Any], torch.Tensor],
    extract_target: Callable[[Any], torch.Tensor],
    target_stats: tuple[float, float] = (0.0, 1.0),
) -> TrainOutcome:
    """Treina um modelo com parada antecipada sobre a partição de validação.

    Parameters
    ----------
    model : torch.nn.Module
        Modelo a treinar.
    train_loader, val_loader : iterable
        Carregadores de lote. O formato do lote é livre: ``forward`` e
        ``extract_target`` sabem interpretá-lo.
    config : TrainConfig
        Hiperparâmetros do laço.
    forward : callable
        Recebe ``(modelo, lote)`` e devolve a saída bruta (logito ou valor).
    extract_target : callable
        Recebe o lote e devolve o vetor-alvo.
    target_stats : tuple[float, float], optional
        Média e desvio do alvo, aprendidos no treino, usados em regressão.

    Returns
    -------
    TrainOutcome
        Modelo com os melhores pesos restaurados e o histórico de treino.

    Raises
    ------
    ValueError
        Se ``config.task`` for inválido.
    """
    if config.task not in {"classification", "regression"}:
        raise ValueError("task deve ser 'classification' ou 'regression'.")

    device = _resolve_device(config.device)
    torch.manual_seed(config.seed)
    model = model.to(device)

    mean, std = target_stats
    if config.task == "classification":
        weight = torch.tensor([config.pos_weight], device=device) if config.pos_weight else None
        criterion: nn.Module = nn.BCEWithLogitsLoss(pos_weight=weight)
    else:
        criterion = nn.SmoothL1Loss()  # menos sensível a pIC50 extremos que o erro quadrático

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(config.patience // 3, 3)
    )

    best_state: dict[str, torch.Tensor] | None = None
    best_score = float("-inf")  # métrica da tarefa na validação; maior é melhor
    best_val = float("inf")  # perda correspondente, guardada só para o histórico
    best_epoch = 0
    history: list[dict[str, float]] = []
    started = time.perf_counter()

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        train_loss = 0.0
        n_train = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            output = forward(model, batch)
            target = extract_target(batch).to(device).float()
            if config.task == "regression":
                target = (target - mean) / std
            loss = criterion(output, target)
            loss.backward()
            if config.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            train_loss += float(loss.item()) * target.size(0)
            n_train += target.size(0)

        model.eval()
        val_loss = 0.0
        n_val = 0
        val_outputs: list[np.ndarray] = []
        val_targets: list[np.ndarray] = []
        with torch.no_grad():
            for batch in val_loader:
                output = forward(model, batch)
                target = extract_target(batch).to(device).float()
                if config.task == "regression":
                    target = (target - mean) / std
                val_loss += float(criterion(output, target).item()) * target.size(0)
                n_val += target.size(0)
                val_outputs.append(output.detach().cpu().numpy().ravel())
                val_targets.append(target.detach().cpu().numpy().ravel())

        train_loss /= max(n_train, 1)
        val_loss /= max(n_val, 1)

        # A época é escolhida pela **métrica da tarefa** na validação, não pela perda.
        # Com `pos_weight` em um conjunto desbalanceado, a entropia cruzada ponderada
        # atinge o mínimo bem antes da AUC — selecionar pela perda parava o treino na
        # primeira época e entregava um modelo subtreinado com aparência de convergido.
        score = _validation_score(
            np.concatenate(val_targets) if val_targets else np.array([]),
            np.concatenate(val_outputs) if val_outputs else np.array([]),
            config.task,
        )
        scheduler.step(-score)
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_score": score}
        )

        if score > best_score + 1e-5:
            best_score = score
            best_val = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= config.patience:
            logger.debug("Parada antecipada na época %d (melhor: %d).", epoch, best_epoch)
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return TrainOutcome(
        model=model,
        best_epoch=best_epoch,
        best_val_loss=best_val,
        best_val_score=best_score,
        history=history,
        target_mean=mean,
        target_std=std,
        seconds=time.perf_counter() - started,
    )


def evaluate_model(
    model: nn.Module,
    loader: Any,  # noqa: ANN401
    *,
    task: str,
    device: str,
    forward: Callable[[nn.Module, Any], torch.Tensor],
    extract_target: Callable[[Any], torch.Tensor],
    target_stats: tuple[float, float] = (0.0, 1.0),
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Avalia um modelo treinado e devolve métricas e previsões.

    Parameters
    ----------
    model : torch.nn.Module
        Modelo já treinado.
    loader : iterable
        Carregador do conjunto a avaliar.
    task : str
        ``classification`` ou ``regression``.
    device : str
        Dispositivo de execução.
    forward, extract_target : callable
        Mesmas funções usadas no treino.
    target_stats : tuple[float, float], optional
        Média e desvio usados para desfazer a padronização em regressão.

    Returns
    -------
    tuple[dict[str, float], numpy.ndarray, numpy.ndarray]
        Métricas, previsões e valores verdadeiros.
    """
    resolved = _resolve_device(device)
    mean, std = target_stats
    model = model.to(resolved).eval()

    outputs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            outputs.append(forward(model, batch).detach().cpu().numpy().ravel())
            targets.append(extract_target(batch).detach().cpu().numpy().ravel())

    y_score = np.concatenate(outputs) if outputs else np.array([])
    y_true = np.concatenate(targets) if targets else np.array([])

    if task == "classification":
        proba = 1.0 / (1.0 + np.exp(-y_score))
        y_pred = (proba >= 0.5).astype(int)
        return classification_metrics(y_true.astype(int), y_pred, proba), proba, y_true
    y_pred = y_score * std + mean
    return regression_metrics(y_true, y_pred), y_pred, y_true
