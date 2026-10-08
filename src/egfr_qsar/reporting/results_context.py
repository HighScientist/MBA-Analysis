"""Acesso único e auditável aos resultados que entram nos documentos.

Nenhum número dos documentos finais é digitado à mão. Todos passam por aqui, e este
módulo os lê dos artefatos reais gravados pelo pipeline — o funil de curadoria, os JSON
de validação cruzada, as tabelas de docking, o relatório de triagem.

Quando um número ainda não existe, o acesso **não** devolve um valor plausível: devolve
um marcador ``[PENDENTE: ...]`` que é registrado e listado ao final da geração. Um
documento com marcadores visíveis é um documento honesto sobre o que falta; um documento
com um número inventado no lugar é indistinguível de um documento pronto, e é assim que
um resultado provisório vaza para a versão entregue.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from egfr_qsar.modeling.models import BASELINES
from egfr_qsar.reporting.docx_norms import format_date_pt, format_number, spell_number
from egfr_qsar.utils.environment import load_environment
from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = [
    "FILTER_LABELS_EN",
    "FILTER_LABELS_PT",
    "FUNNEL_CRITERIA_EN",
    "FUNNEL_LABELS_EN",
    "PENDING_PREFIX",
    "PENDING_PREFIXES",
    "RECEPTOR_LABELS_EN",
    "VARIANT_LABELS_EN",
    "VARIANT_LABELS_PT",
    "ResultsContext",
]

PENDING_PREFIX = "[PENDENTE"

#: Prefixo do marcador de pendência por idioma do documento.
PENDING_PREFIXES: dict[str, str] = {"pt": "[PENDENTE", "en": "[PENDING"}

#: Rótulos de variante de EGFR em inglês. As chaves são os valores gravados pela etapa 1b.
VARIANT_LABELS_EN: dict[str, str] = {
    "nao especificada": "unspecified",
    "selvagem": "wild type",
    "outra mutacao": "other mutation",
    "ins20": "exon 20 insertion",
    "del19": "exon 19 deletion",
    "del19/T790M": "exon 19 deletion + T790M",
}

#: Rótulos de variante em português. Os valores do CSV são identificadores sem acento —
#: gravá-los direto no texto produz "nao especificada" no corpo do trabalho.
VARIANT_LABELS_PT: dict[str, str] = {
    "nao especificada": "não especificada",
    "outra mutacao": "outra mutação",
    "ins20": "inserção no éxon 20",
    "del19": "deleção no éxon 19",
    "del19/T790M": "deleção no éxon 19 + T790M",
}

#: Rótulos das etapas do funil de triagem em inglês, indexados pela chave estável.
FUNNEL_LABELS_EN: dict[str, str] = {
    "biblioteca": "External library",
    "padronizacao": "Structural standardisation",
    "remocao_conhecidos": "Removal of compounds already assayed against EGFR",
    "aprovados_todos": "Passing every filter",
    "dominio": "Inside the applicability domain",
    "novidade": "Novel chemotype",
    "dominio_e_novidade": "In domain AND novel chemotype",
    "priorizaveis": "Prioritisable (in domain)",
    "selecionados_docking": "Selected for docking",
}

#: Critérios do funil em inglês, pela mesma chave.
FUNNEL_CRITERIA_EN: dict[str, str] = {
    "padronizacao": "same routine as the training set",
    "remocao_conhecidos": "InChIKey present in the curated ChEMBL set",
    "aprovados_todos": "conjunction",
    "biblioteca": "third-party file, not redistributed",
    "dominio_e_novidade": "intersection of the two preceding criteria",
    "priorizaveis": "ranked by predicted probability of activity",
}

#: Nomes dos filtros em inglês.
FILTER_LABELS_EN: dict[str, str] = {
    "estrutura_valida": "valid structure",
    "lipinski": "Lipinski",
    "veber": "Veber",
    "qed": "QED",
    "sascore": "SAscore",
    "peso_molecular": "molecular weight",
    "sem_pains": "no PAINS alert",
    "sem_brenk": "no Brenk alert",
}

#: Nomes dos filtros em português. Os identificadores do CSV são chaves de código
#: (``estrutura_valida``, ``sem_pains``) e não devem chegar ao corpo de um documento.
FILTER_LABELS_PT: dict[str, str] = {
    "estrutura_valida": "estrutura válida",
    "lipinski": "Lipinski",
    "veber": "Veber",
    "qed": "QED",
    "sascore": "SAscore",
    "peso_molecular": "peso molecular",
    "sem_pains": "sem alerta PAINS",
    "sem_brenk": "sem alerta de Brenk",
}

#: Rótulos de estado conformacional dos receptores em inglês.
RECEPTOR_LABELS_EN: dict[str, str] = {
    "EGFR WT, conformação ativa": "EGFR WT, active conformation",
    "EGFR WT, conformação inativa": "EGFR WT, inactive conformation",
    "EGFR T790M/L858R": "EGFR T790M/L858R",
}


@dataclass
class ResultsContext:
    """Reúne os artefatos do pipeline e expõe os números usados nos documentos.

    O mesmo contexto alimenta o TCC em português e o artigo em inglês. As frases prontas e
    a formatação numérica seguem ``language``: um manuscrito submetido a periódico
    internacional não pode carregar ``0,337`` nem ``sim`` nas suas tabelas, e essas duas
    coisas vazam exatamente por aqui quando o contexto é monolíngue.
    """

    config: Any
    tables_dir: Path
    figures_dir: Path
    pending: list[str] = field(default_factory=list)
    language: str = "pt"

    # -- carregamento preguiçoso ---------------------------------------------------

    def __post_init__(self) -> None:
        """Carrega os artefatos disponíveis, tolerando ausências."""
        self.curated = self._read_table(Path(self.config.curation["interim_output"]))
        self.funnel = self._read_json(Path(self.config.curation["funnel_report"]))
        self.funnel_steps = self._read_table(
            Path(self.config.curation["funnel_report"]).with_suffix(".csv")
        )
        self.summary = self._read_table(self.tables_dir / "cv_resultados_resumo.csv")
        self.long = self._read_table(self.tables_dir / "cv_resultados_longo.csv")
        self.statistics = self._read_json(self.tables_dir / "analise_estatistica.json")
        self.representations = self._read_json(self.tables_dir / "representations_manifest.json")
        self.receptors = self._read_table(self.tables_dir / "receptors.csv")
        self.docking_validation = self._read_json(self.tables_dir / "docking_validation.json")
        self.variants = self._read_table(self.tables_dir / "egfr_variant_composition.csv")
        self.size_bias = self._read_table(self.tables_dir / "controle_vies_tamanho.csv")
        self.screening_report = self._read_json(
            Path(self.config.screening["output_dir"]) / "relatorio_triagem.json"
        )
        self.screening_funnel = self._read_table(
            Path(self.config.screening["output_dir"]) / "funil_triagem.csv"
        )
        self.interpretability = self._read_json(self.tables_dir / "interpretabilidade.json")
        self.bibliography = self._read_json(Path(self.config.reporting["bibliography"]["csl_json"]))

    def _read_table(self, path: Path) -> pd.DataFrame | None:
        """Lê uma tabela, devolvendo ``None`` se ela ainda não existir."""
        if not path.is_file():
            logger.debug("Artefato ausente: %s", path)
            return None
        return pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)

    def _read_json(self, path: Path) -> Any:  # noqa: ANN401
        """Lê um JSON, devolvendo ``None`` se ele ainda não existir."""
        if not path.is_file():
            logger.debug("Artefato ausente: %s", path)
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    # -- acesso aos números ---------------------------------------------------------

    @property
    def is_english(self) -> bool:
        """``True`` quando o contexto alimenta o manuscrito em inglês."""
        return self.language == "en"

    def number(self, value: float, decimals: int = 2) -> str:
        """Formata um número na convenção do idioma do documento.

        Parameters
        ----------
        value : float
            Valor a formatar.
        decimals : int, optional
            Casas decimais.

        Returns
        -------
        str
            ``1.234,56`` em português; ``1,234.56`` em inglês.
        """
        if value != value:  # NaN
            return "—"
        if self.is_english:
            return f"{value:,.{decimals}f}"
        return format_number(value, decimals)

    def scientific(self, value: float, decimals: int = 2) -> str:
        """Formata um número em notação científica legível no idioma do documento.

        ``1.86e-09`` é saída de máquina: mistura ponto decimal com um documento que usa
        vírgula e deixa o expoente em forma de código. A forma tipográfica — mantissa,
        sinal de multiplicação e potência com expoente sobrescrito — é a que se lê num
        texto científico.

        Parameters
        ----------
        value : float
            Valor a formatar.
        decimals : int, optional
            Casas decimais da mantissa.

        Returns
        -------
        str
            Por exemplo ``1,86 × 10⁻⁹`` em português e ``1.86 × 10⁻⁹`` em inglês.
        """
        if value != value or value == 0:
            return self.number(value, decimals)
        mantissa, _, exponent = f"{value:.{decimals}e}".partition("e")
        digits = str(abs(int(exponent)))
        superscripts = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
        sign = "⁻" if int(exponent) < 0 else ""
        formatted = mantissa if self.is_english else mantissa.replace(".", ",")
        return f"{formatted} × 10{sign}{digits.translate(superscripts)}"

    def missing(self, what: str) -> str:
        """Registra e devolve um marcador de resultado pendente."""
        marker = f"{PENDING_PREFIXES.get(self.language, PENDING_PREFIX)}: {what}]"
        if marker not in self.pending:
            self.pending.append(marker)
        return marker

    def is_pending(self, text: str) -> bool:
        """Diz se um texto é marcador de pendência, no idioma **deste** documento.

        Comparar contra a constante em português falharia no manuscrito em inglês, onde o
        marcador é ``[PENDING``: o teste devolveria ``False`` para uma pendência real e o
        parágrafo entraria no documento com o marcador dentro.
        """
        prefixo = PENDING_PREFIXES.get(self.language, PENDING_PREFIX)
        return text.startswith(prefixo)

    def n_curated(self) -> int | str:
        """Número de compostos no conjunto curado."""
        return len(self.curated) if self.curated is not None else self.missing("conjunto curado")

    def curation_number(self, key: str) -> Any:  # noqa: ANN401
        """Um campo do bloco ``result`` do relatório do funil."""
        if not self.funnel or "result" not in self.funnel:
            return self.missing(f"funil de curadoria ({key})")
        result = self.funnel["result"]
        # `dict.get(key, self.missing(...))` avaliaria o default mesmo com a chave
        # presente, registrando uma pendência que não existe.
        if key not in result:
            return self.missing(f"funil de curadoria ({key})")
        return result[key]

    def n_raw_records(self) -> int | str:
        """Registros brutos de origem, lidos do funil em vez de digitados no texto."""
        if not self.funnel or "source" not in self.funnel:
            return self.missing(
                "raw record count" if self.is_english else "contagem de registros brutos"
            )
        value = self.funnel["source"].get("raw_records")
        if value is None:
            return self.missing(
                "raw record count" if self.is_english else "contagem de registros brutos"
            )
        return int(value)

    def annotation_number(self, key: str) -> int | str:
        """Um campo das estatísticas de anotação de variante."""
        record = self._read_json(self.tables_dir / "egfr_variant_statistics.json")
        if not record or key not in record:
            return self.missing(
                f"variant annotation statistic ({key})"
                if self.is_english
                else f"estatística de anotação de variante ({key})"
            )
        return int(record[key])

    def grid_box_sentence(self) -> str:
        """Frase com o tamanho da caixa de grade efetivamente usado na ancoragem.

        O texto explicava por que a caixa inicial era pequena demais e nunca dizia com que
        tamanho o protocolo ficou — que é o único número de que precisa quem for
        reproduzir a ancoragem.
        """
        if self.receptors is None or self.receptors.empty or "box_size_a" not in self.receptors:
            return self.missing("grid box size" if self.is_english else "tamanho da caixa de grade")
        sizes = sorted({float(v) for v in self.receptors["box_size_a"]})
        if len(sizes) == 1:
            size = self.number(sizes[0], 0)
            return (
                f"a cubic box of {size} Å per edge in all three receptors"
                if self.is_english
                else f"uma caixa cúbica de {size} Å de aresta nos três receptores"
            )
        listed = ", ".join(self.number(s, 0) for s in sizes)
        return (
            f"boxes of {listed} Å per edge"
            if self.is_english
            else f"caixas de grade de {listed} Å de aresta"
        )

    def n_representations(self) -> int | str:
        """Quantidade de representações moleculares calculadas."""
        return len(self.representations) if self.representations else self.missing("representações")

    def representation_features(self, name: str) -> int | str:
        """Número de atributos de uma representação."""
        if not self.representations or name not in self.representations:
            return self.missing(f"dimensão de {name}")
        entry = self.representations[name]
        if "n_features" not in entry:
            return self.missing(f"dimensão de {name}")
        return int(entry["n_features"])

    def best(self, task: str, scheme: str, metric: str) -> dict[str, Any] | None:
        """Melhor combinação avaliada em um recorte, ou ``None`` se não houver."""
        if self.summary is None:
            return None
        subset = self.summary[
            (self.summary["task"] == task)
            & (self.summary["scheme"] == scheme)
            & (self.summary["metric"] == metric)
        ]
        if subset.empty:
            return None
        row = subset.sort_values("mean", ascending=False).iloc[0]
        return {
            "representacao": str(row["representation"]),
            "modelo": str(row["model"]),
            "familia": str(row["family"]),
            "dimensionalidade": str(row["dimensionality"]),
            "media": float(row["mean"]),
            "desvio": float(row["std"]) if np.isfinite(row["std"]) else float("nan"),
            "ic_inferior": float(row["ci_lower"]),
            "ic_superior": float(row["ci_upper"]),
        }

    def describe_best(self, task: str, scheme: str, metric: str, metric_label: str) -> str:
        """Frase pronta descrevendo a melhor combinação de um recorte.

        Quando o vencedor é uma das referências triviais declaradas nos métodos, a frase
        diz isso. Anunciar ``knn1`` como melhor modelo sem essa ressalva leva o leitor a
        concluir que uma representação venceu, quando o que houve foi o vizinho mais
        próximo vencer — resultado legítimo, mas de leitura oposta.
        """
        best = self.best(task, scheme, metric)
        if best is None:
            return self.missing(f"melhor combinação em {task}/{scheme}")
        trivial = best["modelo"] in BASELINES
        if self.is_english:
            qualificador = ", a trivial baseline," if trivial else ""
            return (
                f"{best['representacao']} with {best['modelo']}{qualificador} "
                f"({metric_label} = {self.number(best['media'], 3)} ± "
                f"{self.number(best['desvio'], 3)}; 95% CI "
                f"[{self.number(best['ic_inferior'], 3)}, {self.number(best['ic_superior'], 3)}])"
            )
        qualificador = ", uma referência trivial," if trivial else ""
        return (
            f"{best['representacao']} com {best['modelo']}{qualificador} "
            f"({metric_label} = {self.number(best['media'], 3)} ± "
            f"{self.number(best['desvio'], 3)}; IC 95% "
            f"[{self.number(best['ic_inferior'], 3)}; {self.number(best['ic_superior'], 3)}])"
        )

    def executed_models(self) -> list[str]:
        """Algoritmos que efetivamente produziram resultado, na ordem alfabética.

        A seção de métodos descreve o que foi executado, e não o que o código sabe
        executar. Ler a lista da configuração descreveria a segunda coisa.
        """
        if self.summary is None or self.summary.empty or "model" not in self.summary:
            return []
        return sorted(self.summary["model"].astype(str).unique())

    def coverage_gaps(self) -> list[str]:
        """Recortes do delineamento em que só há referências triviais.

        Um braço reduzido a ``dummy`` e ``knn1`` não sustenta afirmação sobre
        representações nem sobre algoritmos, e precisa ser declarado como tal.
        """
        required = {"task", "scheme", "model"}
        if self.summary is None or self.summary.empty or not required <= set(self.summary.columns):
            return []
        gaps: list[str] = []
        for (task, scheme), group in self.summary.groupby(["task", "scheme"]):
            models = set(group["model"].astype(str))
            if models and models <= BASELINES:
                gaps.append(f"{task}/{scheme}")
        return sorted(gaps)

    def stale_figures(self) -> list[str]:
        """Figuras cuja proveniência não corresponde mais à fonte em disco.

        O registro de proveniência só vale se alguém o consultar. Esta checagem recalcula
        o resumo criptográfico de cada fonte declarada e devolve as figuras que foram
        geradas a partir de uma versão anterior — que são exatamente as que não podem ser
        embutidas no documento.
        """
        stale: list[str] = []
        for record in sorted(self.figures_dir.glob("*.provenance.json")):
            try:
                provenance = json.loads(record.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                stale.append(f"{record.stem} (proveniência ilegível)")
                continue
            for source in provenance.get("sources", []):
                path = Path(source.get("path", ""))
                declared = source.get("sha256")
                if not declared or not path.is_file():
                    continue
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest != declared:
                    stale.append(f"{record.name.removesuffix('.provenance.json')} ({path.name})")
                    break
        return stale

    def n_combinations(self) -> int | str:
        """Combinações representação × algoritmo já avaliadas."""
        if self.long is None or self.long.empty:
            return self.missing("combinações avaliadas")
        return int(self.long.groupby(["task", "scheme", "representation", "model"]).ngroups)

    def baseline(self, task: str, scheme: str, metric: str) -> float | str:
        """Desempenho da referência trivial (``dummy``) em um recorte."""
        if self.summary is None:
            return self.missing(f"referência trivial em {task}/{scheme}")
        subset = self.summary[
            (self.summary["task"] == task)
            & (self.summary["scheme"] == scheme)
            & (self.summary["metric"] == metric)
            & (self.summary["model"] == "dummy")
        ]
        if subset.empty:
            return self.missing(f"referência trivial em {task}/{scheme}")
        return float(subset["mean"].max())

    def search_budget_sentence(self) -> str:
        """Frase com o orçamento de busca e o limiar de atividade, lidos do ``config``."""
        nested = self.config.modeling["nested_cv"]
        threshold = self.config.curation["pic50_active_threshold"]
        return (
            "A validação aninhada usou "
            f"{spell_number(int(nested['outer_folds']), feminine=True)} partições externas e "
            f"{spell_number(int(nested['inner_folds']), feminine=True)} internas, com "
            f"{spell_number(int(nested['n_iter']))} candidatos iniciais no halving (fator três) "
            "e semente fixa. O rótulo de atividade foi definido por "
            f"pIC50 maior ou igual a {self.number(threshold, 1)}, equivalente a IC50 menor "
            "ou igual a 1 µM."
        )

    def split_penalty(self, task: str, metric: str) -> str:
        """Queda mediana de desempenho da partição aleatória para a por esqueleto.

        Prefere o contraste calculado **sem** as referências triviais. Um preditor
        maioritário tem desempenho idêntico nos dois esquemas por construção, então cada
        par ``× dummy`` contribui com uma diferença exatamente nula: o agregado que os
        inclui mede o controle, não o efeito. Se o único contraste disponível for
        degenerado — todas as diferenças nulas, valor-p indefinido —, o acesso devolve uma
        pendência, e não um ``nan`` formatado como se fosse resultado.

        Parameters
        ----------
        task : str
            Alvo de predição.
        metric : str
            Rótulo da métrica, usado na frase.

        Returns
        -------
        str
            Frase pronta ou marcador de pendência.
        """
        if not self.statistics:
            return self.missing(f"efeito da partição em {task}")
        contrasts = self.statistics.get("contrastes", {})
        contrast = contrasts.get(f"C3_particao_sem_triviais__{task}")
        excludes_baselines = contrast is not None
        if contrast is None:
            contrast = contrasts.get(f"C3_particao__{task}")
        if not contrast:
            return self.missing(f"efeito da partição em {task}")

        p_value = contrast.get("wilcoxon_p")
        if p_value is None or not np.isfinite(float(p_value)):
            if self.is_english:
                return self.missing(
                    f"partition-scheme effect on {task}; the available contrast contains "
                    "only trivial baselines and the test is undefined"
                )
            return self.missing(
                f"efeito da partição em {task}; o contraste disponível só tem referências "
                "triviais e o teste é indefinido"
            )

        n_pairs = contrast["n_combinacoes"]
        drop = self.number(contrast["queda_mediana"], 3)
        p_text = self.scientific(float(p_value))
        if self.is_english:
            escopo = (
                f"{n_pairs} paired combinations"
                if excludes_baselines
                else f"{n_pairs} paired combinations, trivial baselines included"
            )
            return f"{drop} {metric} units (median over {escopo}; Wilcoxon p = {p_text})"
        escopo = (
            f"{n_pairs} combinações pareadas"
            if excludes_baselines
            else f"{n_pairs} combinações pareadas, referências triviais incluídas"
        )
        return f"{drop} unidades de {metric} (mediana sobre {escopo}; Wilcoxon p = {p_text})"

    def docking_rmsd_table(self) -> pd.DataFrame | None:
        """Tabela de validação do protocolo de ancoragem, pronta para o documento.

        A energia reportada é a da melhor corrida. Numa tabela cuja função é validar o
        protocolo, esse número sozinho diz pouco: em 1XKK ele fica a mais de dois desvios
        da média do próprio ensemble de cinquenta corridas. A dispersão já está no
        artefato e passa a acompanhar o valor.
        """
        if not self.docking_validation:
            return None
        frame = pd.DataFrame(self.docking_validation["receptors"])
        if frame.empty:
            return None

        dispersion = frame.apply(
            lambda r: (
                f"{self.number(float(r['docking_energy_mean']), 2)} ± "
                f"{self.number(float(r['docking_energy_std']), 2)}"
            ),
            axis=1,
        )
        if self.is_english:
            return pd.DataFrame(
                {
                    "Structure (PDB)": frame["pdb_id"],
                    "Conformational state": frame["label"].map(
                        lambda v: RECEPTOR_LABELS_EN.get(v, v)
                    ),
                    "Crystallographic ligand": frame["ligand_resname"],
                    "Best ΔG (kcal mol-1)": frame["docking_energy"].map(
                        lambda v: self.number(float(v), 2)
                    ),
                    "Mean ΔG over runs": dispersion,
                    "Redocking RMSD (Å)": frame["rmsd_best_pose"].map(
                        lambda v: self.number(float(v), 2)
                    ),
                    "Passed": frame["redock_passed"].map({True: "yes", False: "no"}),
                }
            )
        return pd.DataFrame(
            {
                "Estrutura (PDB)": frame["pdb_id"],
                "Estado conformacional": frame["label"],
                "Ligante cristalográfico": frame["ligand_resname"],
                "Melhor ΔG (kcal mol⁻¹)": frame["docking_energy"].map(
                    lambda v: self.number(float(v), 2)
                ),
                "ΔG médio nas corridas": dispersion,
                "RMSD da reancoragem (Å)": frame["rmsd_best_pose"].map(
                    lambda v: self.number(float(v), 2)
                ),
                "Aprovado": frame["redock_passed"].map({True: "sim", False: "não"}),
            }
        )

    def secondary_metrics_sentence(self, task: str, scheme: str) -> str:
        """Frase com as métricas secundárias da melhor combinação de um recorte.

        Os métodos declaram o coeficiente de correlação de Matthews e a precisão média
        como escolhas deliberadas, justificadas pelo desbalanceamento do conjunto. Elas
        são calculadas e ficam no CSV; declarar a escolha e não reportar o número deixa a
        justificativa sem consequência.

        Parameters
        ----------
        task, scheme : str
            Recorte a reportar.

        Returns
        -------
        str
            Frase pronta ou marcador de pendência.
        """
        primary = "roc_auc" if task == "classification" else "r2"
        best = self.best(task, scheme, primary)
        if best is None or self.summary is None:
            return self.missing(
                f"secondary metrics for {task}/{scheme}"
                if self.is_english
                else f"métricas secundárias em {task}/{scheme}"
            )
        wanted = (
            ("mcc", "MCC"),
            ("average_precision", "AP" if self.is_english else "precisão média"),
            (
                "balanced_accuracy",
                "balanced accuracy" if self.is_english else "acurácia balanceada",
            ),
        )
        if task != "classification":
            wanted = (
                ("rmse", "RMSE"),
                ("mae", "MAE"),
                ("spearman", "Spearman ρ" if self.is_english else "ρ de Spearman"),
            )
        rows = self.summary[
            (self.summary["task"] == task)
            & (self.summary["scheme"] == scheme)
            & (self.summary["representation"] == best["representacao"])
            & (self.summary["model"] == best["modelo"])
        ]
        parts = []
        for key, label in wanted:
            match = rows[rows["metric"] == key]
            if match.empty:
                continue
            parts.append(f"{label} = {self.number(float(match.iloc[0]['mean']), 3)}")
        if not parts:
            return self.missing(
                f"secondary metrics for {task}/{scheme}"
                if self.is_english
                else f"métricas secundárias em {task}/{scheme}"
            )
        joined = ", ".join(parts)
        # A combinação é nomeada em vez de referida como "a mesma": entre esta frase e a
        # última menção ao modelo há um parágrafo inteiro sobre o pós-hoc, e o pronome
        # ficava sem antecedente.
        combinacao = f"{best['representacao']} × {best['modelo']}"
        if self.is_english:
            return f"In {combinacao}, under {self.scheme_name(scheme)} partitioning, {joined}"
        return f"Em {combinacao}, sob partição {self.scheme_name(scheme)}, {joined}"

    def software_table(self) -> pd.DataFrame | None:
        """Versões declaradas das bibliotecas que participam do cálculo.

        Sem esta tabela, a afirmação de reprodutibilidade dos dois documentos pede ao
        leitor que confie nos registros de proveniência sem nunca lhe dizer o que eles
        contêm. Só entram os pacotes efetivamente instalados; um pacote ausente é omitido
        em vez de aparecer com versão vazia.
        """
        record = load_environment(self.tables_dir / "ambiente.json")
        if not record or not record.get("packages"):
            return None
        rows = [(name, ver) for name, ver in sorted(record["packages"].items()) if ver]
        if not rows:
            return None
        columns = ("Library", "Version") if self.is_english else ("Biblioteca", "Versão")
        frame = pd.DataFrame(rows, columns=list(columns))
        interpreter = record.get("python")
        if interpreter:
            frame.loc[len(frame)] = ["Python", interpreter]
        return frame

    def chembl_release_sentence(self) -> str:
        """Frase sobre a release do ChEMBL, honesta quanto ao que se sabe dela.

        A release corrente é consultável; a release de onde os dados brutos vieram, se o
        arquivo é anterior ao registro, não é recuperável a posteriori. A frase diz qual
        das duas está sendo reportada.
        """
        record = load_environment(self.tables_dir / "ambiente.json")
        release = (record or {}).get("chembl_release_consultada") or {}
        version_label = release.get("versao")
        if not version_label:
            return self.missing("ChEMBL release" if self.is_english else "release do ChEMBL")
        consulted = str(release.get("consultada_em", ""))[:10]
        if self.is_english:
            return (
                f"the ChEMBL release current at {consulted} was {version_label} "
                f"(published {release.get('publicada_em', '?')}). The raw extract predates "
                "that query, so it derives from that release or an earlier one"
            )
        return (
            f"a versão do ChEMBL corrente em {format_date_pt(consulted)} era a "
            f"{version_label} (publicada em "
            f"{format_date_pt(str(release.get('publicada_em', '?')))}); a extração bruta "
            "foi anterior a essa consulta e proveio dessa versão ou de uma anterior"
        )

    def posthoc_sentence(self, task: str, scheme: str, by: str = "combination") -> str:
        """Frase com o veredito do pós-hoc, incluindo o que ele **não** separa.

        Reportar o melhor desempenho sem dizer que o pós-hoc declarado não o distingue do
        preditor maioritário é reportar meia inferência. A frase diz as duas coisas, e
        quando o teste não tem poder para separar par algum, diz isso também.

        Parameters
        ----------
        task, scheme : str
            Recorte analisado.
        by : str, optional
            Nível da comparação: ``combination``, ``model`` ou ``representation``.

        Returns
        -------
        str
            Frase pronta ou marcador de pendência.
        """
        blocks = (self.statistics or {}).get("blocos", [])
        block = next(
            (
                b
                for b in blocks
                if b.get("task") == task and b.get("scheme") == scheme and b.get("by") == by
            ),
            None,
        )
        if not block:
            return self.missing(
                f"post-hoc test for {task}/{scheme}"
                if self.is_english
                else f"pós-hoc em {task}/{scheme}"
            )

        if block.get("status") != "ok":
            reason = block.get("motivo", block.get("status", ""))
            return (
                f"The Friedman block for {task}/{scheme} is not interpretable ({reason})."
                if self.is_english
                else f"O bloco de Friedman em {task}/{scheme} não é interpretável ({reason})."
            )

        n_models = block.get("n_models")
        n_folds = block.get("n_folds")
        distance = block.get("critical_difference")
        trivial_ties = block.get("referencias_triviais_indistinguiveis") or []
        n_tied = block.get("n_indistinguishable")

        if self.is_english:
            head = (
                f"Friedman over {n_models} combinations in {n_folds} folds was "
                f"{'significant' if block.get('significant') else 'not significant'}"
            )
            if not block.get("posthoc_has_power", True):
                return (
                    f"{head}, but the Nemenyi critical difference "
                    f"({self.number(float(distance), 2)}) exceeds the observed rank span. "
                    "The post hoc therefore separates no pair in this block, and directed "
                    "inference rests on the a priori contrasts."
                )
            if trivial_ties:
                return (
                    f"{head}. The post hoc leaves {n_tied} combinations indistinguishable "
                    f"from the best, among them the trivial baselines {', '.join(trivial_ties)}, "
                    "so the leading result is not established as superior to them."
                )
            return f"{head}, and the post hoc distinguishes the best from every trivial baseline."

        itens = {"model": "algoritmos", "representation": "representações"}.get(by, "combinações")
        n_blocos = spell_number(int(n_folds), feminine=True) if n_folds is not None else "?"
        head = (
            f"O teste de Friedman sobre {n_models} {itens} em {n_blocos} partições foi "
            f"{'significativo' if block.get('significant') else 'não significativo'}"
        )
        if not block.get("posthoc_has_power", True):
            return (
                f"{head}, mas a diferença crítica de Nemenyi "
                f"({self.number(float(distance), 2)}) excedeu a amplitude de ranques observada, "
                "e por isso o pós-hoc não separou nenhum par neste bloco e a inferência "
                "dirigida se apoiou nos contrastes declarados a priori."
            )
        if trivial_ties:
            return (
                f"{head}. O pós-hoc deixou {n_tied} {itens} indistinguíveis da melhor, "
                f"entre elas as referências triviais {', '.join(trivial_ties)}, e o "
                "melhor resultado não ficou estabelecido como superior a elas."
            )
        return f"{head}, e o pós-hoc distinguiu a melhor de todas as referências triviais."

    def posthoc_pair_sentence(self, task: str, by: str = "combination") -> str:
        """Veredito do pós-hoc nos dois esquemas, em uma frase só.

        O documento repetia a frase inteira uma vez por esquema, emendada por "o mesmo
        bloco sob partição aleatória:" — o leitor recebia duas vezes a mesma explicação do
        que é a diferença crítica. Aqui a explicação aparece uma vez e os dois números
        entram lado a lado.
        """
        blocos = {}
        for scheme in ("scaffold", "random"):
            bloco = next(
                (
                    b
                    for b in (self.statistics or {}).get("blocos", [])
                    if b.get("task") == task and b.get("scheme") == scheme and b.get("by") == by
                ),
                None,
            )
            if bloco and bloco.get("status") == "ok":
                blocos[scheme] = bloco
        if len(blocos) < 2:
            # Sem os dois blocos, cai para a frase de um esquema só, que já existe.
            unico = next(iter(blocos), "scaffold")
            return self.posthoc_sentence(task, unico, by)

        esq, ale = blocos["scaffold"], blocos["random"]
        triviais = esq.get("referencias_triviais_indistinguiveis") or []
        n_triviais = len(triviais)
        exemplos = ", ".join(triviais[:4])
        if self.is_english:
            return (
                f"The Friedman test was significant under both schemes. Its Nemenyi post hoc, "
                f"however, left {esq.get('n_indistinguishable')} of "
                f"{esq.get('n_models')} combinations indistinguishable from the best under "
                f"scaffold partitioning and {ale.get('n_indistinguishable')} of "
                f"{ale.get('n_models')} under random partitioning. In both, that band still "
                f"contained trivial baselines: {n_triviais} under the scaffold scheme, "
                f"including {exemplos}. The leading combination was therefore not established "
                "as superior to a one-nearest-neighbour model on the same representation."
            )
        return (
            "O teste de Friedman foi significativo nos dois esquemas. O pós-hoc de Nemenyi, "
            f"porém, deixou {esq.get('n_indistinguishable')} das {esq.get('n_models')} "
            "combinações indistinguíveis da melhor sob partição por esqueleto, e "
            f"{ale.get('n_indistinguishable')} das {ale.get('n_models')} sob partição "
            f"aleatória. Nos dois casos essa faixa ainda continha referências triviais: "
            f"{spell_number(n_triviais, feminine=True)} delas no esquema por esqueleto, entre "
            f"as quais {exemplos}. A combinação líder não ficou "
            "estabelecida como superior ao vizinho mais próximo sobre a mesma representação."
        )

    def docking_targets(self) -> list[str]:
        """Alvos de energia de ancoragem presentes nos resultados, em ordem."""
        if self.summary is None or "task" not in self.summary:
            return []
        alvos = {t for t in self.summary["task"].astype(str) if t.startswith("docking_")}
        return sorted(alvos)

    def sweep_completeness_sentence(self) -> str:
        """Frase sobre o estado da varredura, contada nos arquivos e não suposta.

        Enquanto a varredura corria, os métodos traziam a ressalva de que as combinações
        restantes seriam preenchidas depois. A varredura fechou, e a ressalva sobreviveu —
        um documento que avisa sobre incompletude inexistente é tão impreciso quanto um que
        esconde incompletude real. A contagem vem dos artefatos, de modo que a frase muda
        sozinha se alguma combinação passar a faltar.
        """
        diretorio = self.tables_dir / "cv"
        if not diretorio.is_dir():
            return self.missing(
                "sweep completeness" if self.is_english else "completude da varredura"
            )
        falhas = list(diretorio.glob("*.failed.json"))
        concluidas = [f for f in diretorio.glob("*.json") if not f.name.endswith(".failed.json")]
        n_ok, n_falhas = len(concluidas), len(falhas)
        if n_falhas:
            if self.is_english:
                return (
                    f"{n_ok} combinations completed and {n_falhas} failed; the failures are "
                    "listed with their cause and are not counted in any comparison"
                )
            return (
                f"{self.number(n_ok, 0)} combinações concluíram e {self.number(n_falhas, 0)} "
                "falharam, e as falhas ficaram registradas com a sua causa e fora de "
                "qualquer comparação"
            )
        if self.is_english:
            return (
                f"the sweep completed: all {n_ok} queued combinations produced a result, with "
                "no failures"
            )
        return (
            f"todas as {self.number(n_ok, 0)} combinações enfileiradas "
            "produziram resultado, sem falha"
        )

    def docking_targets_sentence(self, scheme: str = "scaffold") -> str:
        """Melhor R² de cada alvo de energia de ancoragem, um receptor por vez.

        A versão anterior reportava um receptor e dizia que os demais tinham "desempenho
        equivalente" — equivalência é afirmação estatística e não havia teste. Reportar os
        três números deixa o leitor ver a faixa em vez de confiar na palavra.
        """
        alvos = self.docking_targets()
        if not alvos:
            return self.missing(
                "docking energy targets" if self.is_english else "alvos de energia de ancoragem"
            )
        partes = []
        for alvo in alvos:
            melhor = self.best(alvo, scheme, "r2")
            if melhor is None:
                continue
            pdb = alvo.removeprefix("docking_")
            partes.append(
                f"{pdb}: {melhor['representacao']} × {melhor['modelo']}, "
                f"R² = {self.number(melhor['media'], 3)}"
            )
        if not partes:
            return self.missing(
                "docking energy targets" if self.is_english else "alvos de energia de ancoragem"
            )
        if self.is_english:
            return "the best combination per receptor was " + "; ".join(partes)
        return "a melhor combinação por receptor foi " + "; ".join(partes)

    def receptor_agreement_sentence(self) -> str:
        """Frase com a concordância entre os alvos de energia de ancoragem.

        O trabalho avalia três alvos de ΔG, um por conformação de receptor, e reporta os
        três R² lado a lado. Separados eles são; **independentes** é outra coisa. Sem esta
        medida o leitor conta três resultados onde talvez haja um — e a decisão de tratar
        cada conformação como alvo próprio fica sem justificativa empírica.
        """
        frame = self._read_table(self.tables_dir / "concordancia_receptores.csv")
        if frame is None or frame.empty:
            return self.missing(
                "agreement between docking targets"
                if self.is_english
                else "concordância entre os alvos de ancoragem"
            )
        minimo = float(frame["spearman"].min())
        maximo = float(frame["spearman"].max())
        n = int(frame["n_ligantes"].max())
        if self.is_english:
            return (
                f"Spearman ρ between pairs of receptors ranged from "
                f"{self.number(minimo, 3)} to {self.number(maximo, 3)} over "
                f"{self.number(n, 0)} shared ligands"
            )
        return (
            "os três alvos de ancoragem ordenaram os ligantes de forma concordante: "
            f"o ρ de Spearman entre pares de receptores foi de {self.number(minimo, 3)} a "
            f"{self.number(maximo, 3)} sobre {self.number(n, 0)} ligantes em comum"
        )

    def scaffold_concentration_sentence(self) -> str:
        """Frase que quantifica a concentração do conjunto em séries de análogos.

        A premissa central do trabalho — o conjunto é dominado por séries de análogos —
        estava afirmada e ilustrada, mas não quantificada. Este é o número que sustenta a
        decisão de particionar por esqueleto, em vez de deixá-la apoiada numa figura.
        """
        frame = self._read_table(self.tables_dir / "concentracao_esqueletos.csv")
        if frame is None or frame.empty:
            return self.missing(
                "analogue-series concentration"
                if self.is_english
                else "concentração em séries de análogos"
            )
        linha = frame[frame["fracao_de_compostos"] == 0.50]
        if linha.empty:
            linha = frame.iloc[[len(frame) // 2]]
        necessarios = int(linha["esqueletos_necessarios"].iloc[0])
        fracao_esq = float(linha["fracao_de_esqueletos"].iloc[0])
        totais = int(frame["esqueletos_totais"].iloc[0])
        unitarios = int(frame["esqueletos_unitarios"].iloc[0])
        maior = int(frame["maior_serie"].iloc[0])
        if self.is_english:
            return (
                f"half of the compounds fall into {self.number(necessarios, 0)} scaffolds "
                f"({self.number(100 * fracao_esq, 1)}% of the "
                f"{self.number(totais, 0)} present), "
                f"{self.number(100 * unitarios / totais, 1)}% of scaffolds carry a single "
                f"compound, and the largest series holds {self.number(maior, 0)} compounds"
            )
        return (
            f"metade dos compostos coube em {self.number(necessarios, 0)} esqueletos "
            f"({self.number(100 * fracao_esq, 1)}% dos {self.number(totais, 0)} presentes), "
            f"enquanto {self.number(100 * unitarios / totais, 1)}% dos esqueletos tiveram "
            f"um único composto e a maior série reuniu {self.number(maior, 0)}"
        )

    def scrambling_table(self) -> pd.DataFrame | None:
        """Tabela do controle por embaralhamento de rótulos, pronta para o documento."""
        frame = self._read_table(self.tables_dir / "controle_yscrambling.csv")
        if frame is None or frame.empty:
            return None
        alvo = frame["task"].map(self._nome_alvo)
        esquema = frame["scheme"].map(self.scheme_name)
        nulo = frame.apply(
            lambda r: (
                f"{self.number(float(r['escore_permutado_medio']), 3)} ± "
                f"{self.number(float(r['escore_permutado_desvio']), 3)}"
            ),
            axis=1,
        )
        observado = frame["escore_observado"].map(lambda v: self.number(float(v), 3))
        p = frame["p_valor"].map(lambda v: self.scientific(float(v), 2))
        if self.is_english:
            return pd.DataFrame(
                {
                    "Target": alvo,
                    "Partition": esquema,
                    "Observed": observado,
                    "Permuted null": nulo,
                    "p": p,
                }
            )
        return pd.DataFrame(
            {
                "Alvo": alvo,
                "Partição": esquema,
                "Observado": observado,
                "Nulo sob permutação": nulo,
                "p": p,
            }
        )

    def scheme_name(self, bruto: str) -> str:
        """Nome legível de um esquema de partição, no idioma do documento."""
        mapa = (
            {"random": "random", "scaffold": "scaffold"}
            if self.is_english
            else {"random": "aleatória", "scaffold": "por esqueleto"}
        )
        return mapa.get(str(bruto), str(bruto))

    def _nome_alvo(self, bruto: str) -> str:
        """Nome legível de um alvo de predição."""
        mapa_pt = {
            "classification": "atividade",
            "regression": "pIC50",
        }
        mapa_en = {"classification": "activity", "regression": "pIC50"}
        mapa = mapa_en if self.is_english else mapa_pt
        texto = str(bruto)
        if texto.startswith("docking_"):
            return "ΔG " + texto.removeprefix("docking_")
        return mapa.get(texto, texto)

    def scrambling_sentence(self) -> str:
        """Frase que resume o controle por embaralhamento sobre todos os braços.

        Com o pós-hoc de Nemenyi inerte e os contrastes a priori sem poder para rejeitar,
        este é o controle com poder que restou no delineamento — e a frase diz isso.
        """
        frame = self._read_table(self.tables_dir / "controle_yscrambling.csv")
        if frame is None or frame.empty:
            return self.missing(
                "label-permutation control" if self.is_english else "controle por embaralhamento"
            )
        n = len(frame)
        permutacoes = int(frame["n_permutacoes"].max())
        p_max = float(frame["p_valor"].max())
        margem = float((frame["escore_observado"] - frame["escore_permutado_maximo"]).min())
        if self.is_english:
            return (
                f"Across all {n} arms, the observed score exceeded every one of the "
                f"{permutacoes} permutations (p = {self.scientific(p_max, 2)} in every arm, "
                f"the floor attainable with that many permutations), and the narrowest "
                f"margin over the permuted maximum was {self.number(margem, 3)}"
            )
        return (
            f"nos {spell_number(n)} braços o escore observado superou todas as "
            f"{self.number(permutacoes, 0)} permutações "
            f"(p = {self.scientific(p_max, 2)} em todos, o piso alcançável com esse "
            f"número de permutações), e a menor margem sobre o máximo permutado foi "
            f"{self.number(margem, 3)}"
        )

    def incremental_sentence(self) -> str:
        """Frase com o ganho incremental da energia de ancoragem, nos dois esquemas.

        A versão anterior reportava apenas o esquema por esqueleto e afirmava que o
        controle embaralhado "degrada o modelo de forma clara" sem teste. Os dois esquemas
        foram executados e o teste existe; reportar só um lado de um experimento que rodou
        inteiro é escolha, não síntese.
        """
        detalhado = self._read_table(self.tables_dir / "incremento_docking_detalhado.csv")
        teste = self._read_table(self.tables_dir / "incremento_docking_teste.csv")
        if detalhado is None or detalhado.empty or teste is None or teste.empty:
            return self.missing(
                "incremental value of docking energy"
                if self.is_english
                else "ganho incremental da energia de ancoragem"
            )
        linhas = {str(r["esquema"]): r for _, r in teste.iterrows()}
        partes: list[str] = []
        for esquema in ("scaffold", "random"):
            r = linhas.get(esquema)
            if r is None:
                continue
            mediana = self.number(float(r["ganho_mediano"]), 4)
            mediana_emb = self.number(float(r["ganho_mediano_embaralhado"]), 4)
            n = int(r["n_pares"])
            positivos = int(r["combinacoes_com_ganho"])
            valor_p = self.number(float(r["p_ganho_vs_embaralhado"]), 4)
            nome = self.scheme_name(esquema)
            if self.is_english:
                partes.append(
                    f"Under {nome} partitioning, the median gain in R² was {mediana} over "
                    f"{n} representation-by-algorithm combinations, with {positivos} "
                    f"improving, against {mediana_emb} for the same columns shuffled across "
                    f"compounds (Wilcoxon p = {valor_p})"
                )
            else:
                partes.append(
                    f"sob partição {nome} o ganho mediano foi de {mediana} em R² sobre "
                    f"{spell_number(n, feminine=True)} combinações de representação e "
                    f"algoritmo, com {spell_number(positivos, feminine=True)} delas "
                    f"melhorando, contra {mediana_emb} das mesmas colunas embaralhadas "
                    f"entre compostos (Wilcoxon p = {valor_p})"
                )
        if not partes:
            return self.missing(
                "incremental value of docking energy"
                if self.is_english
                else "ganho incremental da energia de ancoragem"
            )
        if self.is_english:
            return ". ".join(partes)
        return ". ".join(p[:1].upper() + p[1:] if i else p for i, p in enumerate(partes))

    def contrast_power_sentence(self, task: str = "classification") -> str:
        """Frase que declara o teto de significância dos contrastes declarados a priori.

        Com cinco folds o menor valor-p bilateral do teste pareado é 0,0625, e 0,125 após
        correção para dois contrastes. Omitir isso faria um "não significativo" passar por
        ausência de efeito, quando a causa é o teste não poder rejeitar.
        """
        frame = self._read_table(self.tables_dir / f"contrastes_apriori__{task}.csv")
        if frame is None or frame.empty or "p_minimo_alcancavel" not in frame:
            return self.missing(
                f"power of the a priori contrasts for {task}"
                if self.is_english
                else f"poder dos contrastes a priori em {task}"
            )
        piso = float(frame["p_minimo_alcancavel"].iloc[0])
        pares = int(frame["n_pares"].iloc[0])
        maior = float(frame["median_difference"].abs().max())
        if self.is_english:
            return (
                f"with {pares} folds the smallest attainable corrected p-value is "
                f"{self.number(piso, 4)}, above the 0.05 threshold, so the a priori "
                f"contrasts cannot reject regardless of effect size. The largest observed "
                f"difference among them, for {task}, was {self.number(maior, 3)}"
            )
        return (
            f"com {spell_number(pares, feminine=True)} partições externas o menor valor-p "
            f"corrigido alcançável foi {self.number(piso, 4)}, acima do limiar de 0,05, e "
            f"por isso os contrastes declarados a priori não puderam rejeitar, qualquer que "
            f"fosse o tamanho do efeito (a maior diferença observada entre eles, "
            f"{'na classificação' if task == 'classification' else 'em ' + task}, foi de "
            f"{self.number(maior, 3)})"
        )

    def posthoc_power_sentence(self) -> str:
        """Frase sobre quantos blocos têm pós-hoc com poder de separar pares."""
        blocos = [
            b
            for b in (self.statistics or {}).get("blocos", [])
            if b.get("by") == "combination" and b.get("status") == "ok"
        ]
        if not blocos:
            return self.missing("post-hoc power" if self.is_english else "poder do pós-hoc")
        # A distinção que importa não é se o pós-hoc separa *alguma coisa* — com quase
        # duzentas combinações ele separa os extremos —, e sim se ele separa a melhor das
        # referências triviais. É essa a comparação que sustentaria a manchete.
        com_trivial_empatada = [
            b for b in blocos if (b.get("referencias_triviais_indistinguiveis") or [])
        ]
        indistinguiveis = [int(b.get("n_indistinguishable") or 0) for b in blocos]
        modelos = [int(b.get("n_models") or 0) for b in blocos]
        faixa = f"{min(indistinguiveis)}–{max(indistinguiveis)}"
        universo = f"{min(modelos)}–{max(modelos)}"
        if self.is_english:
            return (
                f"the Nemenyi post hoc left {faixa} of the {universo} compared "
                f"combinations indistinguishable from the best, and in "
                f"{len(com_trivial_empatada)} of the {len(blocos)} blocks that band still "
                "contained trivial baselines, so the test separated the extremes but not the "
                "leading positions"
            )
        em_n = (
            f"em todos os {spell_number(len(blocos))}"
            if len(com_trivial_empatada) == len(blocos)
            else f"em {spell_number(len(com_trivial_empatada))} dos {spell_number(len(blocos))}"
        )
        return (
            f"o pós-hoc de Nemenyi deixou de {faixa} das {universo} combinações comparadas "
            f"indistinguíveis da melhor, e {em_n} blocos essa faixa ainda continha "
            "referências triviais. O teste separou os extremos, mas não as primeiras colocações"
        )

    #: Etapas do funil que decidem o resultado. O recorte existe para a apresentação, em
    #: que a tabela inteira — dezesseis linhas — não é lida no tempo de um slide.
    FUNNEL_KEY_STEPS = (
        "biblioteca",
        "remocao_conhecidos",
        "aprovados_todos",
        "dominio",
        "novidade",
        "dominio_e_novidade",
        "selecionados_docking",
    )

    def screening_funnel_table(self, *, compact: bool = False) -> pd.DataFrame | None:
        """Funil de triagem com rótulos no idioma do documento.

        O CSV carrega uma chave estável por etapa; o rótulo humano é escolhido aqui. Sem
        isso, a Tabela do funil chega ao manuscrito em inglês inteiramente em português —
        rótulos, critérios e o ``não`` de ``cumulativo não``.
        """
        if self.screening_funnel is None or self.screening_funnel.empty:
            return None
        frame = self.screening_funnel.copy()
        if compact and "chave" in frame.columns:
            frame = frame[frame["chave"].isin(self.FUNNEL_KEY_STEPS)].reset_index(drop=True)
        # A contagem entra formatada. Sem isso a tabela traz "84913" enquanto a prosa do
        # mesmo documento escreve "84.913" — o leitor vê dois estilos para o mesmo número.
        contagens = frame["n"].map(lambda v: self.number(int(v), 0))
        if not self.is_english:
            return pd.DataFrame(
                {
                    "Etapa": [self._funnel_step_pt(str(v)) for v in frame["etapa"]],
                    "Compostos": contagens,
                    "Critério": [self._funnel_criterion_pt(str(v)) for v in frame["criterio"]],
                }
            )
        if "chave" not in frame.columns:
            logger.warning(
                "Funil de triagem sem coluna 'chave'; rode a etapa 12 de novo para traduzi-lo."
            )
            return pd.DataFrame(
                {"Step": frame["etapa"], "Compounds": contagens, "Criterion": frame["criterio"]}
            )
        # Os dois critérios abaixo trazem o limiar calculado dentro da própria frase, de
        # modo que não cabem num mapa fixo: a tradução é montada a partir do relatório de
        # triagem. Sem isso, "similaridade média aos 5 vizinhos" atravessava intacto para o
        # manuscrito em inglês, dentro de uma célula de tabela — onde o verificador de
        # idioma, que varre parágrafos, não olhava.
        relatorio = self.screening_report or {}
        parametrizados = {
            "dominio": (
                f"mean similarity to the {relatorio.get('vizinhos_dominio', 5)} nearest "
                f"training compounds ≥ {relatorio.get('limiar_dominio', '?')}"
            ),
            "novidade": (
                f"maximum Tanimoto to the training set < {relatorio.get('limiar_novidade', '?')}"
            ),
        }
        steps, criteria = [], []
        for _, row in frame.iterrows():
            key = str(row["chave"])
            if key.startswith("filtro:"):
                name = key.split(":", 1)[1]
                steps.append(f"Filter: {FILTER_LABELS_EN.get(name, name)}")
                criteria.append("not cumulative")
                continue
            steps.append(FUNNEL_LABELS_EN.get(key, str(row["etapa"])))
            criteria.append(
                parametrizados.get(key, FUNNEL_CRITERIA_EN.get(key, str(row["criterio"])))
            )
        return pd.DataFrame({"Step": steps, "Compounds": contagens, "Criterion": criteria})

    @staticmethod
    def _funnel_step_pt(etapa: str) -> str:
        """Rótulo de etapa do funil em português, sem identificadores de código."""
        prefixo = "Filtro: "
        if etapa.startswith(prefixo):
            nome = etapa.removeprefix(prefixo)
            return prefixo + FILTER_LABELS_PT.get(nome, nome)
        return etapa

    @staticmethod
    def _funnel_criterion_pt(criterio: str) -> str:
        """Critério do funil em português: vírgula decimal e sem termos em inglês.

        O CSV da etapa 12 grava ``cumulativo não`` para os filtros avaliados um a um,
        ``top 500`` para o corte final e limiares com ponto decimal. Os três chegavam à
        tabela do documento em português como estavam.
        """
        texto = criterio.replace("cumulativo não", "avaliado isoladamente")
        texto = re.sub(r"\btop\s+(\d+)\b", r"\1 melhores", texto)
        return re.sub(r"(?<=\d)\.(?=\d)", ",", texto)

    def posthoc_n_items(self, task: str, scheme: str, by: str = "combination") -> int | None:
        """Quantidade de itens comparados num bloco do pós-hoc.

        Existe para que a prosa cite o número de combinações e de algoritmos lidos do
        artefato, e não digitados no texto.
        """
        for bloco in (self.statistics or {}).get("blocos", []):
            if (
                bloco.get("task") == task
                and bloco.get("scheme") == scheme
                and bloco.get("by") == by
                and bloco.get("status") == "ok"
            ):
                return int(bloco["n_models"])
        return None

    def screening_models_sentence(self) -> str:
        """Frase que declara quais modelos foram implantados na triagem, e sob que esquema.

        Um manuscrito que argumenta contra a partição aleatória e depois prioriza compostos
        com um modelo escolhido sob partição aleatória contradiz a si mesmo na única etapa
        em que os modelos decidiram alguma coisa. A frase torna a escolha visível.
        """
        models = (self.screening_report or {}).get("modelos")
        if not models:
            return self.missing(
                "models deployed in screening" if self.is_english else "modelos da triagem"
            )
        parts = []
        for task, entry in models.items():
            if self.is_english:
                metric = "ROC-AUC" if task == "classification" else "R²"
            else:
                metric = "AUC-ROC" if task == "classification" else "R²"
            value = entry.get("roc_auc_cv", entry.get("r2_cv"))
            scheme = str(entry.get("esquema", "?"))
            if not self.is_english:
                task = self._nome_alvo(task)
                scheme = f"partição {self.scheme_name(scheme)}"
            label = (
                f"{entry['representacao']} with {entry['modelo']}"
                if self.is_english
                else f"{entry['representacao']} com {entry['modelo']}"
            )
            score = self.number(float(value), 3) if isinstance(value, (int, float)) else "—"
            if self.is_english:
                parts.append(f"{label} for {task} ({metric} = {score}, {scheme} partitioning)")
            else:
                parts.append(f"para {task}, {label} ({metric} = {score}; {scheme})")
        joined = "; ".join(parts)
        if self.is_english:
            listed = ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]
            return f"The deployed models were {listed}"
        return f"Os modelos implantados foram, {joined}"

    def deep_architectures(self) -> list[str]:
        """Arquiteturas profundas que produziram resultado, da melhor para a pior."""
        if self.summary is None or self.summary.empty or "family" not in self.summary:
            return []
        deep = self.summary[self.summary["family"] == "deep_learning"]
        if deep.empty:
            return []
        ordem = deep.groupby("model")["mean"].mean().sort_values(ascending=False)
        return [str(m) for m in ordem.index]

    def deep_vs_classic_table(self) -> pd.DataFrame | None:
        """Melhor arquitetura profunda contra a melhor combinação clássica, por recorte.

        O eixo profundo foi anunciado no resumo e nos métodos e não tinha nenhuma linha de
        resultado: 28 execuções ficavam fora do documento. A tabela é o recorte mínimo que
        torna o eixo reportável — para cada alvo e esquema, quem venceu de cada lado e por
        quanto.
        """
        if self.summary is None or self.summary.empty or "family" not in self.summary:
            return None
        linhas: list[dict[str, Any]] = []
        for task, metric in (("classification", "roc_auc"), ("regression", "r2")):
            rotulo_metrica = "AUC-ROC" if task == "classification" else "R²"
            for scheme in ("random", "scaffold"):
                recorte = self.summary[
                    (self.summary["task"] == task)
                    & (self.summary["scheme"] == scheme)
                    & (self.summary["metric"] == metric)
                ]
                profundo = recorte[recorte["family"] == "deep_learning"]
                classico = recorte[recorte["family"] != "deep_learning"]
                if profundo.empty or classico.empty:
                    continue
                p = profundo.sort_values("mean", ascending=False).iloc[0]
                c = classico.sort_values("mean", ascending=False).iloc[0]
                linhas.append(
                    {
                        "alvo": self._nome_alvo(task),
                        "particao": self.scheme_name(scheme),
                        "metrica": rotulo_metrica,
                        "profundo": f"{p['model']}",
                        "valor_profundo": self.number(float(p["mean"]), 3),
                        "classico": f"{c['representation']} × {c['model']}",
                        "valor_classico": self.number(float(c["mean"]), 3),
                        "diferenca": self.number(float(c["mean"]) - float(p["mean"]), 3),
                    }
                )
        if not linhas:
            return None
        frame = pd.DataFrame(linhas)
        if self.is_english:
            return frame.rename(
                columns={
                    "alvo": "Target",
                    "particao": "Partition",
                    "metrica": "Metric",
                    "profundo": "Best deep",
                    "valor_profundo": "Deep",
                    "classico": "Best classical",
                    "valor_classico": "Classical",
                    "diferenca": "Difference",
                }
            )
        return frame.rename(
            columns={
                "alvo": "Alvo",
                "particao": "Partição",
                "metrica": "Métrica",
                "profundo": "Melhor profunda",
                "valor_profundo": "Profunda",
                "classico": "Melhor clássica",
                "valor_classico": "Clássica",
                "diferenca": "Diferença",
            }
        )

    def deep_vs_classic_sentence(self) -> str:
        """Frase com o resultado do eixo profundo contra o clássico.

        Conta em quantos recortes o melhor clássico superou a melhor arquitetura profunda,
        e nomeia a arquitetura que lidera o eixo profundo. Nenhum dos dois números é
        digitado: ambos saem da tabela de resumo.
        """
        tabela = self.deep_vs_classic_table()
        if tabela is None or tabela.empty:
            return self.missing(
                "deep versus classical comparison"
                if self.is_english
                else "comparação entre profundo e clássico"
            )
        coluna = "Difference" if self.is_english else "Diferença"
        diferencas = [float(str(v).replace(",", ".")) for v in tabela[coluna]]
        favoraveis = sum(1 for d in diferencas if d > 0)
        total = len(diferencas)
        melhor_profunda = (self.deep_architectures() or ["—"])[0]
        n_arq = len(self.deep_architectures())
        maior = self.number(max(diferencas), 3)
        menor = self.number(min(diferencas), 3)
        if self.is_english:
            return (
                f"Across the {total} target-by-scheme cells in which both axes ran, the best "
                f"classical combination beat the best of the {n_arq} deep architectures in "
                f"{favoraveis}, by margins between {menor} and {maior}. {melhor_profunda} "
                f"led the deep axis in every cell"
            )
        return (
            f"nos {spell_number(total)} recortes de alvo e esquema em que os dois eixos foram "
            "executados, a melhor combinação clássica superou a melhor das "
            f"{spell_number(n_arq, feminine=True)} arquiteturas profundas em "
            f"{spell_number(favoraveis)}, por margens entre {menor} e {maior}, e "
            f"{melhor_profunda} liderou o eixo profundo em todos eles"
        )

    def brenk_sentence(self) -> str:
        """Frase com a contagem exata de fármacos aprovados alertados pelo catálogo de Brenk.

        A afirmação anterior — "eliminaria todos os fármacos aprovados do alvo" — nomeava
        três compostos e concluía sobre seis, sem artefato que a sustentasse. Aqui o número
        vem da tabela de controles positivos, e a palavra usada segue o número.
        """
        report = self.screening_report or {}
        flagged = report.get("brenk_controles_alertados")
        total = report.get("brenk_controles_total")
        names_list = report.get("brenk_controles_nomes", [])
        if flagged is None or not total:
            # A contagem não depende da biblioteca nem dos modelos: ela sai do próprio
            # arquivo de controles positivos, que a etapa 12 grava antes de qualquer outra
            # coisa e que `--controls-only` produz isoladamente.
            controls = self._read_table(
                Path(self.config.screening["output_dir"]) / "controles_positivos.csv"
            )
            if controls is not None and "alerta_brenk" in controls:
                mask = controls["alerta_brenk"].astype(bool)
                flagged, total = int(mask.sum()), int(len(controls))
                names_list = sorted(controls.loc[mask, "controle"].astype(str))
        if flagged is None or not total:
            return self.missing(
                "Brenk alert over the approved inhibitors"
                if self.is_english
                else "alerta de Brenk sobre os inibidores aprovados"
            )
        names = (
            ", ".join(self._inn_en(n) for n in names_list)
            if self.is_english
            else ", ".join(names_list)
        )
        quantifier_en = "all" if flagged == total else f"{flagged} of the"
        quantifier_pt = "todos os" if flagged == total else f"{spell_number(int(flagged))} dos"
        if self.is_english:
            sentence = (
                f"the Brenk structural alert catalogue flags {quantifier_en} "
                f"{total} approved inhibitors of this target"
            )
            return f"{sentence} ({names})" if names else sentence
        sentence = (
            f"o catálogo de alertas estruturais de Brenk sinalizou {quantifier_pt} "
            f"{spell_number(int(total))} inibidores aprovados do alvo"
        )
        return f"{sentence} ({names})" if names else sentence

    @staticmethod
    def _inn_en(name: str) -> str:
        """Nome do inibidor na grafia inglesa (``erlotinibe`` vira ``erlotinib``)."""
        return name[:-1] if name.endswith("inibe") else name

    def controls_pass_sentence(self) -> str:
        """Quantos inibidores aprovados atenderam a todos os filtros calibrados."""
        controls = self._read_table(
            Path(self.config.screening["output_dir"]) / "controles_positivos.csv"
        )
        if controls is None or "aprovado" not in controls:
            return self.missing("filtros sobre os inibidores aprovados")
        total = int(len(controls))
        passed = int(controls["aprovado"].astype(bool).sum())
        quantifier = "todos os" if passed == total else f"{spell_number(passed)} dos"
        return (
            f"{quantifier} {spell_number(total)} inibidores aprovados do alvo atenderam aos "
            "filtros de semelhança a fármacos e de interferência em ensaios calibrados neste "
            "trabalho"
        )

    def has_candidate_docking(self) -> bool:
        """Diz se a ancoragem dos candidatos já produziu resultado.

        Existe como predicado separado por um motivo prático: ``missing`` **registra** a
        pendência ao ser chamado, de modo que usar a própria frase como teste — "se não for
        pendência, escreva o parágrafo" — cria uma pendência que o documento depois não
        marca em lugar nenhum. O relatório de prontidão passava a anunciar um marcador
        inexistente.
        """
        return (
            Path(self.config.screening["output_dir"]) / "ancoragem_candidatos_resumo.json"
        ).is_file()

    def candidate_docking_sentence(self) -> str:
        """Frase com a ancoragem dos candidatos priorizados e a concordância das ordenações.

        Fecha a última linha do funil, que antes anunciava uma etapa não executada. O
        número que interessa não é a energia média: é se a priorização por modelo e a
        estimativa física ordenam os mesmos compostos. Elas são independentes — o modelo vê
        o ligante, a ancoragem vê o receptor —, de modo que a concordância entre as duas é
        um resultado.
        """
        resumo = self._read_json(
            Path(self.config.screening["output_dir"]) / "ancoragem_candidatos_resumo.json"
        )
        if not resumo:
            return self.missing(
                "docking of prioritised candidates"
                if self.is_english
                else "ancoragem dos candidatos priorizados"
            )
        n = int(resumo.get("n_candidatos", 0))
        por_receptor = resumo.get("por_receptor", {}) or {}
        faixas = []
        faixas_en = []
        for coluna, dados in por_receptor.items():
            pdb = str(coluna).removeprefix("dG_")
            mediana = self.number(float(dados["mediana"]), 2)
            minimo = self.number(float(dados["minimo"]), 2)
            faixas.append(f"{pdb}: {mediana} (mínimo {minimo})")
            faixas_en.append(f"{pdb}: {mediana} (minimum {minimo})")
        concordancia = resumo.get("concordancia_modelo_ancoragem", {}) or {}
        rhos = [
            float(medida["rho"])
            for receptor in concordancia.values()
            for chave, medida in receptor.items()
            if chave == "prob_ativo"
        ]
        if self.is_english:
            frase = (
                f"the {n} prioritised candidates were docked against the same three "
                f"receptors under the validated protocol. Median ΔG per receptor, in "
                f"kcal mol⁻¹, was {'; '.join(faixas_en)}"
            )
            if rhos:
                frase += (
                    f". Model ranking and docking energy agreed only weakly: Spearman ρ "
                    f"between predicted probability of activity and ΔG ranged from "
                    f"{self.number(min(rhos), 3)} to {self.number(max(rhos), 3)}"
                )
            return frase
        frase = (
            f"os {n} candidatos priorizados foram ancorados contra os mesmos três "
            f"receptores sob o protocolo validado. A mediana de ΔG por receptor, em "
            f"kcal mol⁻¹, foi {'; '.join(faixas)}"
        )
        if rhos:
            frase += (
                f". A ordenação por modelo e a estimativa física concordaram pouco: o ρ de "
                f"Spearman entre a probabilidade prevista de atividade e o ΔG ficou entre "
                f"{self.number(min(rhos), 3)} e {self.number(max(rhos), 3)}"
            )
        return frase

    def brenk_alerts_sentence(self) -> str:
        """Frase que nomeia **quais** alertas de Brenk disparam sobre os fármacos aprovados.

        O manuscrito atribuía a todos os seis um alerta de cadeia alifática, casando com as
        cadeias solubilizantes. O artefato mostra outra coisa: os inibidores reversíveis
        disparam por cadeia alifática, e os covalentes, por aceptor de Michael — que é o
        seu farmacóforo, não um passivo. A frase é montada a partir da tabela, de modo que
        a atribuição de mecanismo deixa de ser afirmação do autor.
        """
        controles = self._read_table(
            Path(self.config.screening["output_dir"]) / "controles_positivos.csv"
        )
        if controles is None or "alertas_brenk" not in controles:
            return self.missing(
                "Brenk alert breakdown" if self.is_english else "discriminação dos alertas de Brenk"
            )
        grupos: dict[str, list[str]] = {}
        for _, linha in controles.iterrows():
            for alerta in str(linha.get("alertas_brenk", "")).split("; "):
                if alerta and alerta.lower() != "nan":
                    grupos.setdefault(alerta, []).append(str(linha["controle"]))
        if not grupos:
            return self.missing(
                "Brenk alert breakdown" if self.is_english else "discriminação dos alertas de Brenk"
            )
        ordenados = sorted(grupos.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        partes = [
            f"{alerta} ({len(compostos)}: {', '.join(sorted(compostos))})"
            for alerta, compostos in ordenados
        ]
        if self.is_english:
            partes = [
                f"{alerta.replace('_', ' ')} ({len(compostos)}: "
                f"{', '.join(self._inn_en(c) for c in sorted(compostos))})"
                for alerta, compostos in ordenados
            ]
            return "the alerts that fire are " + "; ".join(partes)
        partes_pt = [
            f"{alerta} ({spell_number(len(compostos))} "
            f"{'composto' if len(compostos) == 1 else 'compostos'}: "
            f"{', '.join(sorted(compostos))})"
            for alerta, compostos in ordenados
        ]
        return "os alertas que dispararam foram " + "; ".join(partes_pt)

    def interpretability_table(self) -> pd.DataFrame | None:
        """Um braço de interpretabilidade por linha, com o explicador efetivamente usado.

        O documento reportava um dos cinco braços calculados e atribuía a todos o
        "estimador exato para modelos baseados em árvore" descrito nos métodos. Não é o que
        aconteceu: um dos braços reprovou na checagem de aditividade e foi explicado por um
        explicador por permutação. Declarar o explicador por braço é a diferença entre
        descrever o cálculo e descrever a intenção.
        """
        dados = self.interpretability or {}
        if not dados:
            return None
        linhas: list[dict[str, Any]] = []
        for chave, entrada in dados.items():
            task, _, scheme = str(chave).partition("__")
            metrica = "roc_auc" if task == "classification" else "r2"
            valor = entrada.get(f"{metrica}_cv")
            linhas.append(
                {
                    "alvo": self._nome_alvo(task),
                    "particao": self.scheme_name(scheme),
                    "modelo": f"{entrada.get('representacao')} × {entrada.get('modelo')}",
                    "metrica": ("AUC-ROC" if task == "classification" else "R²")
                    + " = "
                    + (self.number(float(valor), 3) if isinstance(valor, (int, float)) else "—"),
                    "explicador": str(entrada.get("explicador", "—")),
                }
            )
        if not linhas:
            return None
        frame = pd.DataFrame(linhas)
        if self.is_english:
            return frame.rename(
                columns={
                    "alvo": "Target",
                    "particao": "Partition",
                    "modelo": "Explained model",
                    "metrica": "Performance",
                    "explicador": "Explainer",
                }
            )
        return frame.rename(
            columns={
                "alvo": "Alvo",
                "particao": "Partição",
                "modelo": "Modelo explicado",
                "metrica": "Desempenho",
                "explicador": "Explicador",
            }
        )

    def explainer_sentence(self) -> str:
        """Frase que declara quais explicadores foram usados e por que houve troca."""
        dados = self.interpretability or {}
        if not dados:
            return self.missing("explainers used" if self.is_english else "explicadores utilizados")
        usados: dict[str, int] = {}
        for entrada in dados.values():
            nome = str(entrada.get("explicador", "—"))
            usados[nome] = usados.get(nome, 0) + 1
        total = sum(usados.values())
        recuos = {k: v for k, v in usados.items() if "Permutation" in k}
        principal = max(usados, key=lambda k: usados[k])
        if not recuos:
            if self.is_english:
                return (
                    f"All {total} arms were decomposed by {principal}, with the additivity "
                    "check active"
                )
            return (
                f"os {spell_number(total)} braços foram decompostos por "
                f"{self._explainer_pt(principal)}, com a checagem de aditividade ativa"
            )
        n_recuo = sum(recuos.values())
        if self.is_english:
            return (
                f"Of the {total} arms, {total - n_recuo} were decomposed by {principal}. In "
                f"{n_recuo}, the additivity check rejected the tree decomposition, and the "
                "analysis fell back to a model-agnostic permutation explainer"
            )
        return (
            f"{spell_number(total - n_recuo)} dos {spell_number(total)} braços foram "
            f"decompostos por {self._explainer_pt(principal)}, e em {spell_number(n_recuo)} a "
            "checagem de aditividade reprovou a decomposição por árvore e a análise recuou "
            "para um explicador por permutação, agnóstico ao modelo, declarado "
            "braço a braço"
        )

    @staticmethod
    def _explainer_pt(nome: str) -> str:
        """Nome do explicador no texto em português, com o modo entre aspas."""
        return nome.replace("(interventional)", "(modo “interventional”)")

    def interpretability_sentence(self, task: str, scheme: str) -> str:
        """Frase que descreve o modelo efetivamente explicado por valores de Shapley.

        O modelo explicado nem sempre é o de melhor desempenho: o explicador exato de
        árvores não se aplica a uma rede neural, e trocar por um explicador aproximado
        mudaria a natureza do número. A escolha é defensável, mas precisa ser dita —
        atribuir a explicação ao modelo de manchete quando ela é do segundo colocado é uma
        afirmação falsa sobre o que foi calculado.

        A frase também **não** faz leitura estrutural quando o artefato não a contém.
        Índices agregados de Mordred não nomeiam subestrutura; traduzi-los em núcleos
        químicos é interpretação do autor, e não resultado.

        Parameters
        ----------
        task, scheme : str
            Recorte explicado.

        Returns
        -------
        str
            Frase pronta ou marcador de pendência.
        """
        entry = (self.interpretability or {}).get(f"{task}__{scheme}")
        if not entry:
            return self.missing(
                f"SHAP analysis for {task}/{scheme}"
                if self.is_english
                else f"análise SHAP em {task}/{scheme}"
            )

        representation = str(entry["representacao"])
        model = str(entry["modelo"])
        metric = "roc_auc" if task == "classification" else "r2"
        best = self.best(task, scheme, metric)
        explained_score = float(entry.get(f"{metric}_cv", float("nan")))

        features = entry.get("atributos_principais", [])
        has_substructure = any(str(f.get("subestrutura", "")).strip() for f in features)
        # Havendo tradução, o que vai ao texto é a subestrutura: um bit citado pelo número
        # obriga o leitor a abrir o CSV para saber do que se está falando.
        top = [
            str(f.get("subestrutura") or f.get("atributo", ""))
            for f in features[:5]
            if f.get("subestrutura") or f.get("atributo")
        ]

        if self.is_english:
            parts = [
                f"Shapley attribution was computed for {representation} with {model} "
                f"({metric.replace('roc_auc', 'ROC-AUC').replace('r2', 'R²')} = "
                f"{self.number(explained_score, 3)})"
            ]
            if best and (best["representacao"], best["modelo"]) != (representation, model):
                parts.append(
                    f", which is not the top-ranked combination (that is "
                    f"{best['representacao']} with {best['modelo']}, "
                    f"{self.number(best['media'], 3)}) because the exact tree explainer "
                    "does not apply to it"
                )
            parts.append(f". The highest-attribution features were {', '.join(top)}")
            parts.append(
                ". These are substructure-resolved fingerprint bits and are reported as such"
                if has_substructure
                else (
                    ". These are aggregated topological indices, which do not name a "
                    "substructure, so no structural motif is claimed from them"
                )
            )
            return "".join(parts) + "."

        parts = [
            f"A atribuição por valores de Shapley foi calculada sobre {representation} com "
            f"{model} ({metric.replace('roc_auc', 'AUC-ROC').replace('r2', 'R²')} = "
            f"{self.number(explained_score, 3)})"
        ]
        if best and (best["representacao"], best["modelo"]) != (representation, model):
            parts.append(
                f", que não é a combinação de melhor desempenho (essa é "
                f"{best['representacao']} com {best['modelo']}, "
                f"{self.number(best['media'], 3)}), porque o explicador exato de árvores "
                "não se aplica a ela"
            )
        parts.append(f". Os atributos de maior atribuição foram {', '.join(top)}")
        parts.append(
            ". Eram bits de fingerprint traduzidos em subestrutura, e foram reportados " "como tais"
            if has_substructure
            else (
                ". Eram atributos que não nomeiam subestrutura (índices topológicos "
                "agregados ou bits de fingerprint sem tradução), e nenhum motivo estrutural "
                "foi afirmado a partir deles"
            )
        )
        return "".join(parts) + "."

    def size_bias_sentence(self) -> str:
        """Frase com a correlação entre tamanho molecular e potência."""
        if self.size_bias is None or self.size_bias.empty:
            return self.missing(
                "size-bias control" if self.is_english else "controle de viés de tamanho"
            )
        rows = self.size_bias[self.size_bias["alvo"] == "pIC50"]
        if rows.empty:
            return self.missing(
                "size-bias control" if self.is_english else "controle de viés de tamanho"
            )
        if self.is_english:
            parts = [
                f"{'molecular weight' if r['propriedade'] == 'mw' else 'lipophilicity (LogP)'} "
                f"at ρ = {self.number(r['spearman'], 3)}"
                for _, r in rows.iterrows()
            ]
            return " and ".join(parts) + f" (n = {self.number(rows.iloc[0]['n'], 0)})"
        lipofilicidade = "lipofilicidade (logaritmo do coeficiente de partição [LogP])"
        parts = [
            f"{'peso molecular' if r['propriedade'] == 'mw' else lipofilicidade} "
            f"com ρ = {self.number(r['spearman'], 3)}"
            for _, r in rows.iterrows()
        ]
        return " e ".join(parts) + f" (n = {self.number(rows.iloc[0]['n'], 0)})"

    def variant_label(self, raw: str) -> str:
        """Traduz um identificador de variante no rótulo do idioma do documento."""
        name = str(raw).replace("_", " ")
        table = VARIANT_LABELS_EN if self.is_english else VARIANT_LABELS_PT
        return table.get(name, name)

    def variant_sentence(self, top_n: int = 3, *, appendix: bool = True) -> str:
        """Frase com a composição de variantes de EGFR do conjunto.

        Reporta as ``top_n`` categorias mais frequentes e **fecha a conta**: a fração
        restante vai declarada, com a remissão à tabela completa. A heterogeneidade de
        variante é a primeira limitação do trabalho, e um recorte que soma 95% sem dizer o
        que sobrou deixa a limitação menor do que ela é.
        """
        if self.variants is None or self.variants.empty:
            return self.missing(
                "EGFR variant composition" if self.is_english else "composição de variantes de EGFR"
            )
        top = self.variants.head(top_n)
        parts = [
            f"{self.variant_label(row['variante'])} ({self.number(row['percentual'], 1)}%)"
            for _, row in top.iterrows()
        ]
        listed = ", ".join(parts)
        remainder = float(self.variants["percentual"].sum() - top["percentual"].sum())
        n_others = int(len(self.variants) - len(top))
        if n_others <= 0:
            return listed
        if self.is_english:
            return (
                f"{listed}. The remaining {self.number(remainder, 1)}% is spread over "
                f"{n_others} further categories, listed in full in the supplementary table"
            )
        return (
            f"{listed}; os {self.number(remainder, 1)}% restantes distribuíram-se por "
            f"{spell_number(n_others, feminine=True)} outras categorias"
            + (", listadas na íntegra no Apêndice B" if appendix else "")
        )

    def variant_table(self) -> pd.DataFrame | None:
        """Composição completa de variantes, pronta para o documento."""
        if self.variants is None or self.variants.empty:
            return None
        labels = self.variants["variante"].map(self.variant_label)
        counts = self.variants["compostos"].map(lambda v: self.number(int(v), 0))
        shares = self.variants["percentual"].map(lambda v: self.number(float(v), 2))
        if self.is_english:
            return pd.DataFrame({"EGFR variant": labels, "Compounds": counts, "Share (%)": shares})
        return pd.DataFrame({"Variante de EGFR": labels, "Compostos": counts, "Fração (%)": shares})

    def n_references(self) -> int | str:
        """Quantidade de referências verificadas na bibliografia."""
        return len(self.bibliography) if self.bibliography else self.missing("bibliografia")

    def figure(self, name: str) -> Path | None:
        """Caminho de uma figura, se ela já tiver sido gerada."""
        path = self.figures_dir / f"{name}.png"
        if not path.is_file():
            self.missing(f"figura {name}")
            return None
        return path

    def figure_note(self, name: str, key: str) -> float | str | None:
        """Lê uma anotação do registro de proveniência de uma figura.

        A legenda de uma figura frequentemente precisa de um número que só quem a gerou
        conhece — a variância explicada de uma projeção, a mediana de uma distribuição. O
        gerador já grava esses números ao lado da figura; lê-los daqui evita que a legenda
        afirme uma coisa e o gráfico mostre outra.

        Parameters
        ----------
        name : str
            Nome da figura, sem extensão.
        key : str
            Chave dentro de ``notes``.

        Returns
        -------
        float | str | None
            O valor registrado, ou ``None`` se não houver.
        """
        registro = self.figures_dir / f"{name}.provenance.json"
        if not registro.is_file():
            return None
        dados = self._read_json(registro) or {}
        valor = (dados.get("notes") or {}).get(key)
        return valor if isinstance(valor, (int, float, str)) else None

    def figure_n_plotted(self, name: str) -> int | None:
        """Quantos elementos a figura efetivamente plotou, segundo a sua proveniência.

        A legenda tem de descrever o que está na figura. Escrever "vinte melhores
        combinações" numa legenda fixa produz uma promessa que o gráfico desmente sempre
        que houver menos de vinte — e o registro de proveniência já sabe o número certo.

        Parameters
        ----------
        name : str
            Nome da figura, sem extensão.

        Returns
        -------
        int | None
            O ``n`` plotado, ou ``None`` se não houver registro.
        """
        record = self.figures_dir / f"{name}.provenance.json"
        if not record.is_file():
            return None
        try:
            provenance = json.loads(record.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        value = provenance.get("n_plotted")
        return int(value) if isinstance(value, (int, float)) else None

    def figure_any(self, *names: str) -> Path | None:
        """Primeira figura disponível entre várias alternativas.

        Registra pendência apenas se **nenhuma** existir. Encadear chamadas a
        :meth:`figure` com ``or`` registraria a primeira ausência mesmo quando a
        alternativa está presente, produzindo uma pendência que não existe.
        """
        for name in names:
            path = self.figures_dir / f"{name}.png"
            if path.is_file():
                return path
        self.missing(f"figura ({' ou '.join(names)})")
        return None

    def report_pending(self) -> list[str]:
        """Lista dos marcadores de resultado pendente acumulados."""
        return list(self.pending)
