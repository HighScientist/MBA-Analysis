"""Definição dos alvos de predição avaliados no delineamento.

O trabalho compara representações e algoritmos em três alvos, e não em dois. Os dois
primeiros vêm do ChEMBL — a classe de atividade e a potência em pIC50. O terceiro vem da
campanha de ancoragem: a energia livre de ligação estimada pelo AutoDock-GPU, um alvo por
conformação de receptor.

O ΔG entra como **variável-resposta**, e não como atributo dos modelos de bioatividade.
A distinção não é cosmética: usá-lo como entrada responderia "o escore de ancoragem
melhora a predição de potência?", enquanto usá-lo como alvo responde "a estrutura do
ligante prediz o escore de ancoragem?" — que é a pergunta comparável às outras duas,
porque mantém o mesmo espaço de atributos em todos os alvos.

Os alvos de ancoragem só aparecem depois que a tabela consolidada existe, e apenas se
cobrirem pelo menos metade do conjunto curado. Um alvo com cobertura parcial mudaria o
``n`` entre alvos sem aviso, e comparações de desempenho entre alvos deixariam de ser
interpretáveis.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from egfr_qsar.docking.gate import require_redocking_passed
from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["BIOACTIVITY_TARGETS", "MIN_DOCKING_COVERAGE", "build_targets"]

#: Alvos que existem sempre, independentemente do estado da campanha de ancoragem.
BIOACTIVITY_TARGETS: tuple[str, ...] = ("classification", "regression")

#: Fração mínima do conjunto curado que um alvo de ancoragem precisa cobrir para entrar.
MIN_DOCKING_COVERAGE: float = 0.5


def build_targets(
    cfg: Any,  # noqa: ANN401
    curated: pd.DataFrame,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Monta os alvos disponíveis e o tipo de problema de cada um.

    Parameters
    ----------
    cfg : Config
        Configuração do projeto; usa-se ``cfg.docking["results_table"]`` para localizar a
        tabela larga de energias.
    curated : pandas.DataFrame
        Conjunto curado, na ordem canônica. Precisa das colunas ``active``, ``pIC50`` e
        ``inchikey``.

    Returns
    -------
    tuple[dict[str, numpy.ndarray], dict[str, str]]
        O primeiro mapa leva o nome do alvo ao vetor-resposta, alinhado linha a linha com
        ``curated``; alvos de ancoragem trazem ``NaN`` nos compostos não ancorados. O
        segundo leva o nome do alvo a ``"classification"`` ou ``"regression"``.

    Notes
    -----
    Os nomes dos alvos de ancoragem seguem o padrão ``docking_<PDB>`` — ``docking_1M17``,
    por exemplo. Eles compõem nomes de arquivo e chaves de tabela, então mudá-los invalida
    resultados já gravados.
    """
    targets: dict[str, np.ndarray] = {
        "classification": curated["active"].to_numpy(),
        "regression": curated["pIC50"].to_numpy(dtype=float),
    }
    kinds: dict[str, str] = dict.fromkeys(BIOACTIVITY_TARGETS, "classification")
    kinds["regression"] = "regression"

    wide_path = Path(cfg.docking["results_table"]).with_name("docking_scores_wide.parquet")
    if not wide_path.is_file():
        logger.info(
            "Tabela de ancoragem ausente (%s); só os alvos de bioatividade entram.", wide_path
        )
        return targets, kinds

    # Nenhum ΔG entra como alvo antes de a reancoragem passar.
    require_redocking_passed(
        Path(cfg.reporting["tables_dir"]) / "docking_validation.json"
    )
    wide = pd.read_parquet(wide_path)
    merged = curated[["inchikey"]].merge(wide, on="inchikey", how="left")
    for column in wide.columns:
        if not column.startswith("dG_"):
            continue
        values = merged[column].to_numpy(dtype=float)
        coverage = float(np.isfinite(values).mean())
        name = f"docking_{column[len('dG_') :]}"
        if coverage < MIN_DOCKING_COVERAGE:
            logger.warning(
                "Alvo '%s' com %.1f%% de cobertura, abaixo do mínimo de %.0f%%; fica de fora.",
                name,
                100 * coverage,
                100 * MIN_DOCKING_COVERAGE,
            )
            continue
        targets[name] = values
        kinds[name] = "regression"
        logger.info("Alvo de ancoragem disponível: %s (%.1f%% de cobertura).", name, 100 * coverage)
    return targets, kinds
