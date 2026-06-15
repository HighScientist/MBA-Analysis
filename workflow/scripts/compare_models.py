"""Script Snakemake: consolida os resultados de CV e compara modelos.

Agrega todos os JSON de nested CV em uma tabela única e aplica o teste de
Wilcoxon pareado com correção de Bonferroni sobre os escores por fold, dentro de
cada tarefa, usando a métrica primária (AUC-ROC para classificação, R² para
regressão).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from egfr_qsar.modeling import wilcoxon_bonferroni  # noqa: E402

snakemake = snakemake  # type: ignore  # noqa: F821

stat_cfg = snakemake.config["statistics"]
primary = {"classification": "roc_auc", "regression": "r2"}

summary_rows: list[dict[str, object]] = []
fold_scores: dict[str, dict[str, np.ndarray]] = {"classification": {}, "regression": {}}

for path in snakemake.input:
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    task = payload["task"]
    key = f"{payload['representation']}__{payload['model']}"
    metric = primary[task]

    row = {
        "task": task,
        "representation": payload["representation"],
        "model": payload["model"],
        "n_samples": payload["n_samples"],
        "n_features": payload["n_features"],
    }
    row.update({f"mean_{k}": v for k, v in payload["mean"].items()})
    row.update({f"std_{k}": v for k, v in payload["std"].items()})
    summary_rows.append(row)

    fold_scores[task][key] = np.array([fm[metric] for fm in payload["fold_metrics"]])

summary = pd.DataFrame(summary_rows).sort_values(["task", "representation", "model"])
summary.to_csv(str(snakemake.output[0]), index=False)

# Comparações estatísticas pareadas (uma tabela por tarefa, salva ao lado).
out_dir = Path(str(snakemake.output[0])).parent
for task, scores in fold_scores.items():
    if len(scores) >= 2:
        comp = wilcoxon_bonferroni(scores, alpha=stat_cfg["alpha"])
        comp.insert(0, "task", task)
        comp.to_csv(out_dir / f"wilcoxon_{task}.csv", index=False)
