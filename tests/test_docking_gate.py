"""O portão de reancoragem lê o conteúdo do relatório, e não só a sua existência."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from egfr_qsar.docking.gate import RedockingGateError, require_redocking_passed


def test_gate_passes_when_all_receptors_passed(tmp_path: Path) -> None:
    """Relatório aprovado libera a ancoragem."""
    report = tmp_path / "docking_validation.json"
    report.write_text(json.dumps({"all_passed": True}), encoding="utf-8")
    require_redocking_passed(report)


def test_gate_blocks_a_failed_validation(tmp_path: Path) -> None:
    """Relatório reprovado bloqueia a ancoragem."""
    report = tmp_path / "docking_validation.json"
    report.write_text(json.dumps({"all_passed": False}), encoding="utf-8")
    with pytest.raises(RedockingGateError, match="reprovou"):
        require_redocking_passed(report)


def test_gate_blocks_a_missing_report(tmp_path: Path) -> None:
    """Sem relatório, nada é ancorado."""
    with pytest.raises(RedockingGateError, match="ausente"):
        require_redocking_passed(tmp_path / "nao_existe.json")


def test_gate_blocks_an_unreadable_report(tmp_path: Path) -> None:
    """Relatório corrompido bloqueia em vez de passar em silêncio."""
    report = tmp_path / "docking_validation.json"
    report.write_text("{truncado", encoding="utf-8")
    with pytest.raises(RedockingGateError, match="ilegível"):
        require_redocking_passed(report)
