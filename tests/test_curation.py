"""Testes do funil de curadoria.

Os testes cobrem, sobretudo, as decisões que **removem** compostos — porque é aí que um
erro silencioso custa caro: um filtro mal implementado descarta metade do conjunto sem
levantar exceção nenhuma, e o pipeline segue produzindo números.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")
pytest.importorskip("chembl_structure_pipeline")

from egfr_qsar.curation import curate_bioactivities, murcko_scaffold


def _raw(records: list[dict[str, object]]) -> pd.DataFrame:
    """Monta uma tabela bruta no formato do ChEMBL a partir de registros parciais."""
    base = {
        "standard_type": "IC50",
        "standard_units": "nM",
        "standard_relation": "=",
        "assay_type": "B",
    }
    return pd.DataFrame([{**base, **record} for record in records])


def test_curate_deduplicates_by_inchikey_and_takes_median() -> None:
    """Réplicas concordantes do mesmo composto viram uma linha com a mediana."""
    raw = _raw(
        [
            {
                "molecule_chembl_id": "CHEMBL2",
                "canonical_smiles": "CC(=O)Oc1ccccc1C(=O)O",
                "standard_value": 1000.0,
            },
            {
                "molecule_chembl_id": "CHEMBL2",
                "canonical_smiles": "CC(=O)Oc1ccccc1C(=O)O",
                "standard_value": 2000.0,
            },
            {
                "molecule_chembl_id": "CHEMBL1",
                "canonical_smiles": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
                "standard_value": 10.0,
            },
        ]
    )
    curated, report = curate_bioactivities(raw)

    assert len(curated) == 2
    aspirin = curated[curated["n_records"] == 2].iloc[0]
    # mediana de pIC50(1000 nM)=6,0 e pIC50(2000 nM)=5,699 -> 5,849
    assert np.isclose(aspirin["pIC50"], np.median([6.0, 9 - np.log10(2000)]))
    assert any(step.name == "Deduplicação por InChIKey" for step in report.steps)


def test_curate_drops_discordant_replicates() -> None:
    """Réplicas que divergem mais que o limiar derrubam o composto inteiro."""
    raw = _raw(
        [
            {
                "molecule_chembl_id": "CHEMBL2",
                "canonical_smiles": "CC(=O)Oc1ccccc1C(=O)O",
                "standard_value": 1.0,
            },
            {
                "molecule_chembl_id": "CHEMBL2",
                "canonical_smiles": "CC(=O)Oc1ccccc1C(=O)O",
                "standard_value": 100000.0,
            },  # cinco ordens de grandeza de diferença
            {
                "molecule_chembl_id": "CHEMBL1",
                "canonical_smiles": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
                "standard_value": 10.0,
            },
        ]
    )
    curated, report = curate_bioactivities(raw, max_replicate_log_range=1.0)

    assert len(curated) == 1
    assert curated.iloc[0]["molecule_chembl_id"] == "CHEMBL1"
    step = next(s for s in report.steps if s.name == "Concordância entre réplicas")
    assert step.n_removed == 1


def test_curate_removes_implausible_activity_range() -> None:
    """Valores fora da faixa de IC50 fisicamente plausível são descartados."""
    raw = _raw(
        [
            # 5e-9 nM equivale a pIC50 = 17,3: erro de unidade na fonte, não potência
            {
                "molecule_chembl_id": "CHEMBL9",
                "canonical_smiles": "c1ccccc1",
                "standard_value": 5.012e-9,
            },
            {
                "molecule_chembl_id": "CHEMBL1",
                "canonical_smiles": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
                "standard_value": 10.0,
            },
        ]
    )
    curated, report = curate_bioactivities(raw, pic50_min=3.0, pic50_max=12.0)

    assert len(curated) == 1
    step = next(s for s in report.steps if s.name == "Faixa de atividade plausível")
    assert step.n_removed == 1


def test_curate_removes_inorganic_species() -> None:
    """Espécies sem carbono não são compostos orgânicos e saem do conjunto."""
    raw = _raw(
        [
            {
                "molecule_chembl_id": "CHEMBL8",
                "canonical_smiles": "[Na+].[Cl-]",
                "standard_value": 100.0,
            },
            {
                "molecule_chembl_id": "CHEMBL1",
                "canonical_smiles": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
                "standard_value": 10.0,
            },
        ]
    )
    curated, _ = curate_bioactivities(raw)
    assert len(curated) == 1
    assert "Na" not in curated.iloc[0]["smiles"]


def test_curate_labels_actives_by_threshold() -> None:
    """O rótulo binário respeita exatamente o limiar declarado."""
    raw = _raw(
        [
            {
                "molecule_chembl_id": "A",
                "canonical_smiles": "c1ccc2ccccc2c1",
                "standard_value": 10.0,
            },
            {
                "molecule_chembl_id": "B",
                "canonical_smiles": "c1ccccc1C(=O)O",
                "standard_value": 100000.0,
            },
        ]
    )
    curated, _ = curate_bioactivities(raw, active_threshold=6.0)
    labels = dict(zip(curated["molecule_chembl_id"], curated["active"], strict=True))
    assert labels["A"] == 1  # pIC50 = 8,0
    assert labels["B"] == 0  # pIC50 = 4,0


def test_funnel_report_is_monotonic() -> None:
    """O funil nunca pode crescer: cada etapa sai com no máximo o que entrou."""
    raw = _raw(
        [
            {"molecule_chembl_id": f"CHEMBL{i}", "canonical_smiles": s, "standard_value": v}
            for i, (s, v) in enumerate(
                [
                    ("CC(=O)Oc1ccccc1C(=O)O", 1000.0),
                    ("CN1C=NC2=C1C(=O)N(C(=O)N2C)C", 500.0),
                    ("c1ccccc1", 20000.0),
                    ("COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1", 10.0),
                ]
            )
        ]
    )
    _, report = curate_bioactivities(raw)
    for step in report.steps:
        assert step.n_out <= step.n_in, f"Etapa '{step.name}' produziu mais do que recebeu."
        assert step.n_removed >= 0


@pytest.mark.parametrize(
    ("smiles", "expected_empty"),
    [
        ("c1ccccc1CCN", False),  # tem anel: esqueleto não vazio
        ("CCCCCC", True),  # acíclico: esqueleto de Murcko vazio
    ],
)
def test_murcko_scaffold(smiles: str, expected_empty: bool) -> None:
    """O esqueleto de Murcko é vazio exatamente para moléculas acíclicas."""
    scaffold = murcko_scaffold(smiles)
    assert scaffold is not None
    assert (scaffold == "") is expected_empty


def test_murcko_scaffold_invalid_returns_none() -> None:
    """SMILES inválido devolve ``None`` em vez de levantar exceção."""
    assert murcko_scaffold("isto não é um SMILES") is None
