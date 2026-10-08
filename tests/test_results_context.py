"""Garantias mecânicas do acesso aos resultados que entram nos documentos.

Cada teste aqui corresponde a um defeito que chegou ao documento entregue e que só foi
detectado na leitura do ``.docx``: um ``nan`` impresso no resumo, uma referência trivial
anunciada como melhor modelo sem ressalva, uma figura embutida a partir de uma versão
anterior da tabela de resultados, e português no manuscrito em inglês. Nenhum deles é
visível em revisão de código; todos são triviais de detectar por construção.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from egfr_qsar.reporting import assess
from egfr_qsar.reporting.results_context import PENDING_PREFIXES, ResultsContext


class _Section(dict):  # type: ignore[type-arg]
    """Bloco de configuração que aceita tanto ``obj["k"]`` quanto ``obj.to_dict()``."""

    def to_dict(self) -> dict[str, Any]:
        """Devolve o próprio conteúdo."""
        return dict(self)


@pytest.fixture
def workspace(tmp_path: Path) -> tuple[Any, Path, Path]:
    """Configuração mínima e diretórios vazios de tabelas e figuras."""
    tables, figures = tmp_path / "tables", tmp_path / "figures"
    tables.mkdir()
    figures.mkdir()
    config = SimpleNamespace(
        curation=_Section(
            interim_output=str(tmp_path / "ausente.csv"),
            funnel_report=str(tmp_path / "ausente.json"),
        ),
        screening=_Section(output_dir=str(tmp_path / "screening")),
        reporting=_Section(bibliography=_Section(csl_json=str(tmp_path / "refs.json"))),
    )
    return config, tables, figures


def _summary_row(**overrides: Any) -> dict[str, Any]:
    """Uma linha do resumo de validação cruzada, com valores plausíveis."""
    row = {
        "task": "classification",
        "scheme": "scaffold",
        "representation": "torsion",
        "model": "knn1",
        "family": "classica",
        "dimensionality": "fingerprint",
        "metric": "roc_auc",
        "mean": 0.784,
        "std": 0.025,
        "ci_lower": 0.763,
        "ci_upper": 0.802,
    }
    row.update(overrides)
    return row


def test_trivial_baseline_winner_is_labelled_as_such(workspace: tuple[Any, Path, Path]) -> None:
    """Anunciar ``knn1`` como melhor sem dizer que é referência trivial inverte a leitura."""
    config, tables, figures = workspace
    pd.DataFrame([_summary_row()]).to_csv(tables / "cv_resultados_resumo.csv", index=False)
    context = ResultsContext(config, tables, figures)

    sentence = context.describe_best("classification", "scaffold", "roc_auc", "AUC-ROC")

    assert "referência trivial" in sentence
    assert "0,784" in sentence


def test_non_baseline_winner_gets_no_qualifier(workspace: tuple[Any, Path, Path]) -> None:
    """A ressalva é sobre o modelo, não um adorno fixo da frase."""
    config, tables, figures = workspace
    pd.DataFrame([_summary_row(model="xgboost", mean=0.925)]).to_csv(
        tables / "cv_resultados_resumo.csv", index=False
    )
    context = ResultsContext(config, tables, figures)

    sentence = context.describe_best("classification", "scaffold", "roc_auc", "AUC-ROC")

    assert "referência trivial" not in sentence
    assert "xgboost" in sentence


def test_degenerate_contrast_becomes_a_pending_marker(workspace: tuple[Any, Path, Path]) -> None:
    """Um Wilcoxon indefinido não pode virar ``p = nan`` no resumo do trabalho."""
    config, tables, figures = workspace
    (tables / "analise_estatistica.json").write_text(
        json.dumps(
            {
                "contrastes": {
                    "C3_particao__classification": {
                        "n_combinacoes": 15,
                        "queda_mediana": 0.0,
                        "wilcoxon_p": None,
                        "status": "indefinido",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    context = ResultsContext(config, tables, figures)

    sentence = context.split_penalty("classification", "AUC-ROC")

    assert sentence.startswith(PENDING_PREFIXES["pt"])
    assert "nan" not in sentence.lower()


def test_contrast_without_baselines_is_preferred(workspace: tuple[Any, Path, Path]) -> None:
    """Havendo os dois contrastes, o texto usa o que exclui as referências triviais."""
    config, tables, figures = workspace
    (tables / "analise_estatistica.json").write_text(
        json.dumps(
            {
                "contrastes": {
                    "C3_particao__classification": {
                        "n_combinacoes": 30,
                        "queda_mediana": 0.0216,
                        "wilcoxon_p": 6.55e-4,
                        "status": "ok",
                    },
                    "C3_particao_sem_triviais__classification": {
                        "n_combinacoes": 15,
                        "queda_mediana": 0.0477,
                        "wilcoxon_p": 6.1e-5,
                        "status": "ok",
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    context = ResultsContext(config, tables, figures)

    sentence = context.split_penalty("classification", "AUC-ROC")

    assert "0,048" in sentence
    assert "15 combinações pareadas" in sentence


def test_stale_figure_is_detected_by_checksum(workspace: tuple[Any, Path, Path]) -> None:
    """A proveniência só vale se alguém a consultar antes de embutir a figura."""
    config, tables, figures = workspace
    source = tables / "cv_resultados_resumo.csv"
    source.write_text("task,scheme\nclassification,random\n", encoding="utf-8")
    (figures / "desempenho.provenance.json").write_text(
        json.dumps(
            {"figure": "desempenho", "sources": [{"path": str(source), "sha256": "0" * 64}]}
        ),
        encoding="utf-8",
    )
    context = ResultsContext(config, tables, figures)

    stale = context.stale_figures()

    assert len(stale) == 1
    assert "desempenho" in stale[0]
    assert assess(context).blocking is True


def test_current_figure_is_not_flagged(workspace: tuple[Any, Path, Path]) -> None:
    """Uma figura gerada da versão atual da fonte passa."""
    import hashlib

    config, tables, figures = workspace
    source = tables / "cv_resultados_resumo.csv"
    source.write_text("task,scheme\nclassification,random\n", encoding="utf-8")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    (figures / "desempenho.provenance.json").write_text(
        json.dumps({"figure": "desempenho", "sources": [{"path": str(source), "sha256": digest}]}),
        encoding="utf-8",
    )
    context = ResultsContext(config, tables, figures)

    assert context.stale_figures() == []
    assert assess(context).blocking is False


def test_baseline_only_arm_is_reported_as_a_gap(workspace: tuple[Any, Path, Path]) -> None:
    """Um braço com apenas ``dummy`` e ``knn1`` não sustenta afirmação e precisa aparecer."""
    config, tables, figures = workspace
    pd.DataFrame(
        [
            _summary_row(model="dummy"),
            _summary_row(model="knn1"),
            _summary_row(scheme="random", model="xgboost"),
        ]
    ).to_csv(tables / "cv_resultados_resumo.csv", index=False)
    context = ResultsContext(config, tables, figures)

    assert context.coverage_gaps() == ["classification/scaffold"]
    assert context.executed_models() == ["dummy", "knn1", "xgboost"]


def test_english_context_uses_english_conventions(workspace: tuple[Any, Path, Path]) -> None:
    """Ponto decimal, ressalva em inglês e marcador de pendência em inglês."""
    config, tables, figures = workspace
    pd.DataFrame([_summary_row()]).to_csv(tables / "cv_resultados_resumo.csv", index=False)
    context = ResultsContext(config, tables, figures, language="en")

    sentence = context.describe_best("classification", "scaffold", "roc_auc", "ROC-AUC")

    assert "0.784" in sentence
    assert "trivial baseline" in sentence
    assert context.number(9074, 0) == "9,074"
    assert context.missing("anything").startswith(PENDING_PREFIXES["en"])


def test_interpretability_makes_no_structural_claim_without_substructures(
    workspace: tuple[Any, Path, Path],
) -> None:
    """Índices agregados não nomeiam subestrutura, e a frase não pode fingir que nomeiam."""
    config, tables, figures = workspace
    pd.DataFrame([_summary_row(representation="deep_fp_mlp", model="fp_mlp", mean=0.925)]).to_csv(
        tables / "cv_resultados_resumo.csv", index=False
    )
    (tables / "interpretabilidade.json").write_text(
        json.dumps(
            {
                "classification__scaffold": {
                    "representacao": "mordred2d",
                    "modelo": "xgboost",
                    "roc_auc_cv": 0.9103,
                    "atributos_principais": [{"atributo": "n6aHRing"}, {"atributo": "SpDiam_A"}],
                }
            }
        ),
        encoding="utf-8",
    )
    context = ResultsContext(config, tables, figures)

    sentence = context.interpretability_sentence("classification", "scaffold")

    assert "mordred2d" in sentence
    assert "não é a combinação de melhor desempenho" in sentence
    assert "não nomeiam subestrutura" in sentence


def test_figure_caption_count_comes_from_provenance(workspace: tuple[Any, Path, Path]) -> None:
    """A legenda descreve o que está na figura, e o registro já sabe o número."""
    config, tables, figures = workspace
    (figures / "desempenho.provenance.json").write_text(
        json.dumps({"figure": "desempenho", "n_plotted": 15, "sources": []}), encoding="utf-8"
    )
    context = ResultsContext(config, tables, figures)

    assert context.figure_n_plotted("desempenho") == 15
    assert context.figure_n_plotted("inexistente") is None


def test_scientific_notation_follows_the_language(workspace: tuple[Any, Path, Path]) -> None:
    """`1.86e-09` é saída de máquina; o documento pede mantissa, sinal e potência."""
    config, tables, figures = workspace
    pt = ResultsContext(config, tables, figures)
    en = ResultsContext(config, tables, figures, language="en")

    assert pt.scientific(1.8626e-9) == "1,86 × 10⁻⁹"
    assert en.scientific(1.8626e-9) == "1.86 × 10⁻⁹"
    assert pt.scientific(2.5e3) == "2,50 × 10³"


def test_brenk_count_falls_back_to_the_controls_table(
    workspace: tuple[Any, Path, Path],
) -> None:
    """A contagem não depende da biblioteca nem dos modelos, e o texto não deve esperá-los."""
    config, tables, figures = workspace
    screening = Path(config.screening["output_dir"])
    screening.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "controle": ["erlotinibe", "gefitinibe", "lapatinibe"],
            "alerta_brenk": [True, True, True],
        }
    ).to_csv(screening / "controles_positivos.csv", index=False)
    context = ResultsContext(config, tables, figures)

    sentence = context.brenk_sentence()

    assert "todos os três" in sentence
    assert "erlotinibe" in sentence


def test_interpretability_prefers_substructures_over_bit_numbers(
    workspace: tuple[Any, Path, Path],
) -> None:
    """Citar `torsion_432` obriga o leitor a abrir o CSV para saber do que se fala."""
    config, tables, figures = workspace
    pd.DataFrame([_summary_row(representation="torsion", model="lightgbm", mean=0.907)]).to_csv(
        tables / "cv_resultados_resumo.csv", index=False
    )
    (tables / "interpretabilidade.json").write_text(
        json.dumps(
            {
                "classification__scaffold": {
                    "representacao": "torsion",
                    "modelo": "lightgbm",
                    "roc_auc_cv": 0.907,
                    "atributos_principais": [
                        {"atributo": "torsion_432", "subestrutura": "cNcn"},
                        {"atributo": "torsion_276", "subestrutura": "cc1ccncn1"},
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    context = ResultsContext(config, tables, figures)

    sentence = context.interpretability_sentence("classification", "scaffold")

    assert "cNcn" in sentence
    assert "cc1ccncn1" in sentence
    assert "torsion_432" not in sentence
    assert "traduzidos em subestrutura" in sentence


def test_pending_marker_is_recognised_in_the_document_language(
    workspace: tuple[Any, Path, Path],
) -> None:
    """``is_pending`` compara com o marcador do idioma do documento.

    Comparar sempre com a constante em português devolveria ``False`` para uma pendência
    real do manuscrito em inglês, e o parágrafo entraria no documento com o marcador
    dentro.
    """
    config, tables, figures = workspace
    for language in ("pt", "en"):
        context = ResultsContext(config, tables, figures, language=language)
        marker = context.missing("algo que não existe")
        assert marker.startswith(PENDING_PREFIXES[language])
        assert context.is_pending(marker)
        assert not context.is_pending("uma frase comum")


def test_candidate_docking_predicate_does_not_register_a_pending(
    workspace: tuple[Any, Path, Path],
) -> None:
    """Consultar a disponibilidade não pode criar pendência.

    ``missing`` registra a pendência ao ser chamado. Usar a própria frase como teste
    — "se não for pendência, escreva o parágrafo" — criava uma pendência que o documento
    depois não marcava em lugar nenhum, e o relatório de prontidão anunciava um marcador
    inexistente.
    """
    config, tables, figures = workspace
    context = ResultsContext(config, tables, figures)
    assert context.has_candidate_docking() is False
    assert context.pending == []


def test_candidate_docking_predicate_sees_the_artifact(
    workspace: tuple[Any, Path, Path],
) -> None:
    """Com o artefato em disco, o predicado passa a ser verdadeiro."""
    config, tables, figures = workspace
    destino = Path(config.screening["output_dir"])
    destino.mkdir(parents=True, exist_ok=True)
    (destino / "ancoragem_candidatos_resumo.json").write_text(
        json.dumps({"n_candidatos": 2, "por_receptor": {}, "concordancia_modelo_ancoragem": {}}),
        encoding="utf-8",
    )
    context = ResultsContext(config, tables, figures)
    assert context.has_candidate_docking() is True
