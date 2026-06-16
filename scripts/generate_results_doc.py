"""Gera o documento de Resultados Parciais a partir dos artefatos do pipeline.

Lê os artefatos gerados (dados curados, descritores, JSON de nested CV, tabela de
comparação, testes de Wilcoxon e rankings SHAP) e monta um .docx seguindo a
estrutura do template oficial USP/Esalq (Título, Resumo, Introdução, Metodologia,
Resultados Preliminares, Considerações Finais, Referências).

Uso:
    python scripts/generate_results_doc.py [--config config/config.yaml]
        [--output reports/resultados_parciais_YYYY-MM-DD.docx]
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd
import yaml
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Formatação pt-BR
# ---------------------------------------------------------------------------

def _fmt(x: object, nd: int = 3) -> str:
    """Formata número com vírgula decimal (pt-BR); passa-through para não-números."""
    if isinstance(x, float):
        if pd.isna(x):
            return "—"
        return f"{x:.{nd}f}".replace(".", ",")
    if isinstance(x, int):
        return f"{x:,}".replace(",", ".")
    return str(x)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _read_csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def load_pipeline_artifacts() -> dict:
    """Lê todos os artefatos do pipeline e retorna um dict de métricas."""
    arts: dict = {}
    tables = ROOT / "reports" / "tables"

    raw_path = ROOT / "data" / "raw" / "egfr_chembl_raw.csv"
    if raw_path.exists():
        df_raw = pd.read_csv(raw_path)
        arts["n_raw"] = len(df_raw)
        if "molecule_chembl_id" in df_raw.columns:
            arts["n_raw_compounds"] = int(df_raw["molecule_chembl_id"].nunique())
        if "standard_value" in df_raw.columns:
            sv = df_raw["standard_value"].dropna()
            arts["ic50_median"] = float(sv.median())
            arts["ic50_min"] = float(sv.min())
            arts["ic50_max"] = float(sv.max())

    curated_path = ROOT / "data" / "interim" / "egfr_curated.csv"
    if curated_path.exists():
        df = pd.read_csv(curated_path)
        arts["n_curated"] = len(df)
        if "active" in df.columns:
            arts["n_active"] = int(df["active"].sum())
            arts["n_inactive"] = int((df["active"] == 0).sum())
            arts["ratio_active"] = round(df["active"].mean() * 100, 1)
        pcol = "pIC50" if "pIC50" in df.columns else ("pic50" if "pic50" in df.columns else None)
        if pcol:
            arts["pic50_mean"] = float(df[pcol].mean())
            arts["pic50_std"] = float(df[pcol].std())
            arts["pic50_min"] = float(df[pcol].min())
            arts["pic50_max"] = float(df[pcol].max())
            # Qualidade: pIC50 fisicamente implausível (IC50 < 1 pM => pIC50 > 12)
            arts["n_pic50_extreme"] = int((df[pcol] > 12).sum() + (df[pcol] < 2).sum())

    # Resumo físico-químico (ADMET processado)
    admet_path = ROOT / "data" / "processed" / "admet.parquet"
    if admet_path.exists():
        ad = pd.read_parquet(admet_path)
        phys = {}
        for col, label in [("ADMET_MW", "MW"), ("ADMET_LogP", "LogP"),
                           ("ADMET_TPSA", "TPSA"), ("ADMET_QED", "QED")]:
            if col in ad.columns:
                phys[label] = (float(ad[col].mean()), float(ad[col].std()))
        passes = {}
        for col in ["ADMET_Lipinski_pass", "ADMET_Veber_pass",
                    "ADMET_Ghose_pass", "ADMET_Egan_pass"]:
            if col in ad.columns:
                passes[col.replace("ADMET_", "").replace("_pass", "")] = round(
                    100 * ad[col].mean(), 1)
        arts["phys"] = phys
        arts["druglikeness"] = passes

    desc_shapes: dict = {}
    for rep in ["ecfp4", "maccs", "rdkit", "mordred", "admet"]:
        p = ROOT / "data" / "processed" / f"{rep}.parquet"
        if p.exists():
            desc_shapes[rep] = pd.read_parquet(p).shape
    arts["descriptor_shapes"] = desc_shapes

    cv_results: list = []
    for cv_file in sorted(tables.glob("*_cv.json")):
        with open(cv_file, encoding="utf-8") as f:
            d = json.load(f)
        cv_results.append({
            "task": d.get("task", ""),
            "rep": d.get("representation", ""),
            "model": d.get("model", ""),
            "n_samples": d.get("n_samples", "—"),
            "n_features": d.get("n_features", "—"),
            "mean": d.get("mean", {}),
            "std": d.get("std", {}),
        })
    arts["cv_results"] = cv_results

    arts["model_comparison"] = _read_csv(tables / "model_comparison.csv")
    arts["wilcoxon_classification"] = _read_csv(tables / "wilcoxon_classification.csv")
    arts["wilcoxon_regression"] = _read_csv(tables / "wilcoxon_regression.csv")
    arts["shap_classification"] = _read_csv(tables / "shap_top_classification.csv")
    arts["shap_regression"] = _read_csv(tables / "shap_top_regression.csv")
    return arts


# ---------------------------------------------------------------------------
# Document builders
# ---------------------------------------------------------------------------

def _add_heading(doc: Document, text: str, level: int = 1) -> None:
    try:
        p = doc.add_heading(text, level=level)
    except KeyError:
        p = doc.add_paragraph()
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(max(11, 16 - level * 2))
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT


def _add_para(doc: Document, text: str, justify: bool = True, size: int | None = None) -> None:
    p = doc.add_paragraph()
    run = p.add_run(text)
    if size:
        run.font.size = Pt(size)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if justify else WD_ALIGN_PARAGRAPH.LEFT


def _add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = ""
        run = cell.paragraphs[0].add_run(h)
        run.bold = True
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            table.rows[i].cells[j].text = str(val)


def _add_caption(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.italic = True
    run.font.size = Pt(10)


def _clear_body(doc: Document) -> None:
    body = doc.element.body
    for child in list(body):
        tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
        if tag in ("p", "tbl", "sdt"):
            body.remove(child)


def _clf_table_rows(cv_results: list) -> list[list[str]]:
    rows = []
    for r in sorted(cv_results, key=lambda x: -(x["mean"].get("roc_auc") or 0)):
        if r["task"] != "classification":
            continue
        m = r["mean"]
        rows.append([
            r["rep"].upper(), r["model"],
            _fmt(m.get("roc_auc"), 3), _fmt(m.get("f1_weighted"), 3),
            _fmt(m.get("mcc"), 3), _fmt(m.get("balanced_accuracy"), 3),
        ])
    return rows


def _reg_table_rows(cv_results: list) -> list[list[str]]:
    rows = []
    for r in sorted(cv_results, key=lambda x: -(x["mean"].get("r2") or -999)):
        if r["task"] != "regression":
            continue
        m = r["mean"]
        rows.append([
            r["rep"].upper(), r["model"],
            _fmt(m.get("r2"), 3), _fmt(m.get("rmse"), 3), _fmt(m.get("mae"), 3),
        ])
    return rows


def _best(cv_results: list, task: str, key: str, maximize: bool = True):
    cands = [r for r in cv_results if r["task"] == task and r["mean"].get(key) is not None]
    if not cands:
        return None
    return max(cands, key=lambda r: r["mean"][key]) if maximize else min(
        cands, key=lambda r: r["mean"][key])


def build_document(cfg: dict, arts: dict, output_path: str) -> None:
    template = str(ROOT / "utils" / "Template Resultados Preliminares_PT (251, 252).docx")
    shutil.copy(template, output_path)
    doc = Document(output_path)
    _clear_body(doc)

    author = cfg["project"]["author"]
    advisor = cfg["project"]["advisor"]
    institution = cfg["project"]["institution"]

    n_raw = arts.get("n_raw", "—")
    n_raw_cpd = arts.get("n_raw_compounds", "—")
    n_cur = arts.get("n_curated", "—")
    n_act = arts.get("n_active", "—")
    n_ina = arts.get("n_inactive", "—")
    ratio = arts.get("ratio_active", "—")
    ratio_str = f"{_fmt(ratio,1)}%" if isinstance(ratio, (int, float)) else str(ratio)
    cv = arts.get("cv_results", [])

    best_clf = _best(cv, "classification", "roc_auc")
    best_reg = _best(cv, "regression", "r2")

    # ------------------------------------------------------------------ TÍTULO
    p_title = doc.add_paragraph()
    run = p_title.add_run(
        "Modelos Supervisionados Aplicados à Descoberta de Moléculas Bioativas "
        "contra EGFR: Comparação de Representações Moleculares em Modelagem QSAR"
    )
    run.bold = True
    run.font.size = Pt(14)
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    p_auth = doc.add_paragraph()
    p_auth.add_run(f"{author}¹*; {advisor}²")
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for aff in [f"¹* Mestrando. {institution}. E-mail: aryelbezerra@usp.br",
                f"² Orientador. {institution}. E-mail: edilson@usp.br"]:
        pa = doc.add_paragraph()
        pa.add_run(aff).font.size = Pt(10)
        pa.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("")

    # ------------------------------------------------------------------ RESUMO
    _add_heading(doc, "Resumo", level=1)
    best_clf_txt = ""
    if best_clf:
        best_clf_txt = (
            f" Em classificação, a melhor combinação parcial foi "
            f"{best_clf['rep'].upper()} × {best_clf['model']} "
            f"(AUC-ROC = {_fmt(best_clf['mean'].get('roc_auc'),3)})."
        )
    best_reg_txt = ""
    if best_reg:
        best_reg_txt = (
            f" Em regressão, destacou-se {best_reg['rep'].upper()} × "
            f"{best_reg['model']} (R² = {_fmt(best_reg['mean'].get('r2'),3)})."
        )
    _add_para(
        doc,
        "O câncer de pulmão de células não-pequenas (NSCLC) é uma das principais causas "
        "de mortalidade oncológica, e o receptor do fator de crescimento epidérmico (EGFR) "
        "é alvo terapêutico central no seu tratamento. Apresenta-se um pipeline reprodutível "
        "de Ligand-Based Drug Design (LBDD) para construção e comparação de modelos QSAR de "
        "inibidores de EGFR obtidos do ChEMBL (alvo CHEMBL203). O pipeline compreende "
        "aquisição de dados, curadoria molecular (RDKit), cinco representações moleculares "
        "(ECFP4, MACCS, RDKit, Mordred e proxies ADMET) e algoritmos de aprendizado de "
        "máquina sob validação cruzada aninhada (nested CV) 5×5, com comparação estatística "
        "por testes de Wilcoxon/Bonferroni e interpretabilidade por SHAP. Os resultados "
        f"parciais compreendem {_fmt(n_cur)} compostos únicos curados, com {ratio_str} de "
        f"ativos (pIC50 ≥ 6,0).{best_clf_txt}{best_reg_txt} Os modelos baseados em SVM/SVR "
        "encontram-se em processamento e serão incorporados à versão final.",
    )
    pk = doc.add_paragraph()
    pk.add_run("Palavras-chave: ").bold = True
    pk.add_run("EGFR; QSAR; Ligand-Based Drug Design; fingerprints moleculares; "
               "aprendizado de máquina supervisionado.")
    pk.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    doc.add_paragraph("")

    # --------------------------------------------------------------- INTRODUÇÃO
    _add_heading(doc, "Introdução", level=1)
    _add_para(
        doc,
        "O câncer de pulmão de células não-pequenas (NSCLC) responde por cerca de 85% dos "
        "casos de câncer de pulmão e figura entre as neoplasias de maior mortalidade global "
        "(Sung et al., 2021). O receptor do fator de crescimento epidérmico (EGFR), uma "
        "tirosina-quinase transmembranar, apresenta mutações ativadoras em parcela "
        "significativa dos pacientes, e sua inibição farmacológica por pequenas moléculas "
        "(erlotinibe, gefitinibe, afatinibe, osimertinibe) é padrão terapêutico, embora a "
        "resistência adquirida permaneça um desafio clínico (Mok et al., 2009; "
        "Sequist et al., 2011).",
    )
    _add_para(
        doc,
        "Modelos QSAR (Quantitative Structure–Activity Relationship) relacionam "
        "características estruturais de moléculas à sua atividade biológica (Cherkasov et al., "
        "2014). No contexto do Ligand-Based Drug Design (LBDD), permitem triagem virtual de "
        "grandes bibliotecas com baixo custo computacional. A diversidade de representações "
        "moleculares e de algoritmos de ML demanda avaliação sistemática e estatisticamente "
        "rigorosa. Este trabalho desenvolve e compara modelos QSAR de classificação e "
        "regressão para inibidores de EGFR (CHEMBL203), avaliando o impacto de cinco "
        "representações moleculares cruzadas com múltiplos algoritmos, sob nested CV e com "
        "interpretabilidade por SHAP.",
    )
    doc.add_paragraph("")

    # ------------------------------------------------------------- METODOLOGIA
    _add_heading(doc, "Metodologia", level=1)
    _add_heading(doc, "Fonte de dados", level=2)
    _add_para(
        doc,
        "As bioatividades foram obtidas da base ChEMBL (v34) via REST API oficial, filtrando "
        "atividades de IC50 (nM) para o alvo CHEMBL203 (EGFR, Homo sapiens), ensaio "
        "bioquímico (assay_type = B) e relação de igualdade (standard_relation = '=').",
    )
    _add_heading(doc, "Curadoria molecular", level=2)
    _add_para(
        doc,
        "Aplicou-se: (i) remoção de registros sem IC50 ou SMILES; (ii) padronização com RDKit "
        "(remoção de sais, neutralização de cargas, canonicalização); (iii) filtro de massa "
        "molecular (100–900 Da) e remoção de inorgânicos; (iv) desduplicação por InChIKey com "
        "agregação pela mediana; (v) conversão IC50 → pIC50 (−log₁₀[IC50 em M]); "
        "(vi) rotulação binária com limiar pIC50 = 6,0 (ativo ⇔ IC50 ≤ 1 µM).",
    )
    _add_heading(doc, "Representações moleculares", level=2)
    shapes = arts.get("descriptor_shapes", {})
    labels = {"ecfp4": "ECFP4 (Morgan, raio 2)", "maccs": "MACCS Keys",
              "rdkit": "RDKit (físico-químicos 2D)", "mordred": "Mordred (2D)",
              "admet": "ADMET (proxies RDKit)"}
    descr = {"ecfp4": "Fingerprint circular binário",
             "maccs": "Fingerprint por chaves estruturais (binário)",
             "rdkit": "Descritores físico-químicos contínuos",
             "mordred": "Descritores moleculares contínuos (ignore_3d)",
             "admet": "Proxies de Lipinski, Veber, QED, TPSA, LogP"}
    desc_rows = [[labels[k], _fmt(shapes[k][1]) if k in shapes else "—", descr[k]]
                 for k in labels]
    _add_table(doc, ["Representação", "Nº de descritores", "Descrição"], desc_rows)
    doc.add_paragraph("")
    _add_heading(doc, "Algoritmos e validação", level=2)
    _add_para(
        doc,
        "Classificação (ativo/inativo): Random Forest, XGBoost, k-NN e Naive Bayes. "
        "Regressão (pIC50): Random Forest, XGBoost, Ridge e Lasso. Os modelos SVM/SVR "
        "(kernel RBF), previstos na metodologia, estão em processamento devido ao custo "
        "computacional em n ≈ 10 mil compostos e serão reportados na versão final. "
        "Validação: nested cross-validation 5×5 (5 folds externos × 5 internos) com "
        "GridSearchCV no laço interno. Semente global: 42.",
    )
    _add_heading(doc, "Métricas e análise estatística", level=2)
    _add_para(
        doc,
        "Classificação: AUC-ROC, F1 ponderado, MCC e acurácia balanceada. Regressão: R², "
        "RMSE e MAE. Comparação: teste de Wilcoxon pareado com correção de Bonferroni "
        "(α = 0,05) sobre os escores por fold externo. Interpretabilidade: valores SHAP com "
        "TreeExplainer sobre o melhor modelo baseado em árvore de cada tarefa "
        "(top 20 descritores).",
    )
    doc.add_paragraph("")

    # ------------------------------------------------- RESULTADOS PRELIMINARES
    _add_heading(doc, "Resultados Preliminares", level=1)

    _add_heading(doc, "Aquisição e curadoria de dados", level=2)
    _add_para(
        doc,
        f"A consulta ao ChEMBL retornou {_fmt(n_raw)} registros de IC50 "
        f"({_fmt(n_raw_cpd)} compostos distintos) para o EGFR humano. Após curadoria e "
        f"desduplicação por InChIKey, a base final contém {_fmt(n_cur)} compostos únicos, "
        f"dos quais {_fmt(n_act)} ativos ({ratio_str}) e {_fmt(n_ina)} inativos — "
        f"distribuição desbalanceada em favor da classe ativa, característica de alvos "
        f"intensamente explorados como o EGFR.",
    )
    _add_caption(doc, "Tabela 1. Síntese da aquisição e curadoria de dados.")
    stats_rows = [
        ["Registros brutos (IC50)", _fmt(n_raw), "ChEMBL REST API"],
        ["Compostos únicos curados", _fmt(n_cur), "filtro MW + dedup InChIKey"],
        ["Ativos (pIC50 ≥ 6,0)", _fmt(n_act), ratio_str],
        ["Inativos (pIC50 < 6,0)", _fmt(n_ina), "—"],
        ["pIC50 (média ± dp)",
         f"{_fmt(arts.get('pic50_mean'),2)} ± {_fmt(arts.get('pic50_std'),2)}", "—"],
        ["pIC50 (mín – máx)",
         f"{_fmt(arts.get('pic50_min'),2)} – {_fmt(arts.get('pic50_max'),2)}", "—"],
    ]
    _add_table(doc, ["Etapa / Métrica", "Valor", "Observação"], stats_rows)

    if arts.get("n_pic50_extreme"):
        _add_para(
            doc,
            f"Ressalva de qualidade: {_fmt(arts['n_pic50_extreme'])} compostos apresentam "
            f"pIC50 em faixa fisicamente implausível (pIC50 > 12 ou < 2), refletindo valores "
            f"extremos de IC50 reportados na fonte. Recomenda-se, na versão final, a aplicação "
            f"de limites de sanidade sobre o IC50 e/ou o uso de pchembl_value como filtro "
            f"adicional de confiabilidade.",
        )
    doc.add_paragraph("")

    # Físico-química
    phys = arts.get("phys", {})
    if phys:
        _add_heading(doc, "Caracterização físico-química do espaço químico", level=2)
        dl = arts.get("druglikeness", {})
        dl_txt = "; ".join(f"{k}: {_fmt(v,1)}%" for k, v in dl.items()) if dl else "—"
        _add_para(
            doc,
            "O conjunto curado situa-se majoritariamente no espaço de moléculas "
            "fármaco-similares. Aderência às regras de druglikeness (proporção que satisfaz): "
            f"{dl_txt}.",
        )
        phys_rows = [[k, f"{_fmt(v[0],1)} ± {_fmt(v[1],1)}"] for k, v in phys.items()]
        _add_caption(doc, "Tabela 2. Propriedades físico-químicas (média ± dp).")
        _add_table(doc, ["Propriedade", "Valor"], phys_rows)
        doc.add_paragraph("")

    # Descritores
    _add_heading(doc, "Descritores moleculares calculados", level=2)
    if shapes:
        rows = [[labels[k], _fmt(shapes[k][0]), _fmt(shapes[k][1])]
                for k in labels if k in shapes]
        _add_caption(doc, "Tabela 3. Dimensões das matrizes de descritores (pós-limpeza).")
        _add_table(doc, ["Representação", "Compostos", "Descritores"], rows)
    doc.add_paragraph("")

    # Modelagem
    _add_heading(doc, "Desempenho preditivo (nested CV 5×5)", level=2)
    clf_rows = _clf_table_rows(cv)
    reg_rows = _reg_table_rows(cv)
    if clf_rows:
        if best_clf:
            _add_para(
                doc,
                f"Na tarefa de classificação, a melhor combinação foi "
                f"{best_clf['rep'].upper()} × {best_clf['model']}, com AUC-ROC = "
                f"{_fmt(best_clf['mean'].get('roc_auc'),3)} e MCC = "
                f"{_fmt(best_clf['mean'].get('mcc'),3)}. De modo geral, as representações "
                f"estruturais (fingerprints) e os modelos de conjunto (Random Forest, "
                f"XGBoost) apresentaram desempenho competitivo.",
            )
        _add_caption(doc, "Tabela 4. Classificação — métricas médias de nested CV (ordenado por AUC-ROC).")
        _add_table(doc, ["Representação", "Algoritmo", "AUC-ROC", "F1", "MCC", "Bal. Acc."], clf_rows)
        doc.add_paragraph("")
    if reg_rows:
        if best_reg:
            _add_para(
                doc,
                f"Na regressão de pIC50, a melhor combinação foi "
                f"{best_reg['rep'].upper()} × {best_reg['model']}, com R² = "
                f"{_fmt(best_reg['mean'].get('r2'),3)} e RMSE = "
                f"{_fmt(best_reg['mean'].get('rmse'),3)} unidades de pIC50.",
            )
        _add_caption(doc, "Tabela 5. Regressão — métricas médias de nested CV (ordenado por R²).")
        _add_table(doc, ["Representação", "Algoritmo", "R²", "RMSE", "MAE"], reg_rows)
        doc.add_paragraph("")
    if not clf_rows and not reg_rows:
        _add_para(doc, "Modelagem em andamento; resultados serão incorporados.")

    # Wilcoxon
    wc, wr = arts.get("wilcoxon_classification"), arts.get("wilcoxon_regression")
    sig_bits = []
    if wc is not None and "significant" in wc:
        sig_bits.append(f"{int(wc['significant'].sum())} de {len(wc)} pares (classificação)")
    if wr is not None and "significant" in wr:
        sig_bits.append(f"{int(wr['significant'].sum())} de {len(wr)} pares (regressão)")
    if sig_bits:
        _add_heading(doc, "Comparação estatística", level=2)
        _add_para(
            doc,
            "O teste de Wilcoxon pareado com correção de Bonferroni (α = 0,05) sobre os "
            f"escores por fold externo identificou diferenças significativas em "
            f"{'; '.join(sig_bits)}. As tabelas completas estão em "
            "reports/tables/wilcoxon_*.csv.",
        )
        doc.add_paragraph("")

    # SHAP
    sc, sr = arts.get("shap_classification"), arts.get("shap_regression")
    if sc is not None or sr is not None:
        _add_heading(doc, "Interpretabilidade (SHAP)", level=2)
        if sc is not None and not sc.empty:
            top = "; ".join(sc["feature"].head(8).astype(str))
            _add_para(doc, f"Classificação — descritores mais relevantes (|SHAP| médio): {top}.")
        if sr is not None and not sr.empty:
            top = "; ".join(sr["feature"].head(8).astype(str))
            _add_para(doc, f"Regressão — descritores mais relevantes (|SHAP| médio): {top}.")
        doc.add_paragraph("")

    # ------------------------------------------------- CONSIDERAÇÕES FINAIS
    _add_heading(doc, "Considerações Finais Parciais", level=1)
    _add_para(
        doc,
        f"O pipeline de LBDD para QSAR de inibidores de EGFR está implementado de ponta a "
        f"ponta e reproduzível: aquisição e curadoria ({_fmt(n_cur)} compostos), cinco "
        f"representações moleculares, nested CV 5×5, comparação estatística e "
        f"interpretabilidade SHAP. Os resultados parciais já permitem comparar "
        f"representações e algoritmos tratáveis no dataset completo. Os próximos passos "
        f"compreendem: (i) incorporação dos modelos SVM/SVR (em processamento); "
        f"(ii) aplicação de filtros de sanidade sobre o IC50 e avaliação do impacto da "
        f"validação por scaffold split na estimativa do domínio de aplicabilidade; "
        f"(iii) discussão integrativa dos achados de interpretabilidade.",
    )
    doc.add_paragraph("")

    # ---------------------------------------------------------------- REFERÊNCIAS
    _add_heading(doc, "Referências", level=1)
    refs = [
        "CHERKASOV, A. et al. QSAR modeling: Where have you been? Where are you going to? "
        "Journal of Medicinal Chemistry, v. 57, n. 12, p. 4977–5010, 2014.",
        "LUNDBERG, S. M.; LEE, S.-I. A unified approach to interpreting model predictions. "
        "Advances in Neural Information Processing Systems, v. 30, 2017.",
        "MOK, T. S. K. et al. Gefitinib or carboplatin–paclitaxel in pulmonary "
        "adenocarcinoma. New England Journal of Medicine, v. 361, n. 10, p. 947–957, 2009.",
        "SEQUIST, L. V. et al. Genotypic and histological evolution of lung cancers "
        "acquiring resistance to EGFR inhibitors. Science Translational Medicine, "
        "v. 3, n. 75, 2011.",
        "SUNG, H. et al. Global cancer statistics 2020: GLOBOCAN estimates of incidence and "
        "mortality worldwide for 36 cancers in 185 countries. CA: A Cancer Journal for "
        "Clinicians, v. 71, n. 3, p. 209–249, 2021.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.add_run(ref).font.size = Pt(10)

    doc.save(output_path)
    print(f"Documento salvo em: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera documento de Resultados Parciais")
    parser.add_argument("--config", default=str(ROOT / "config" / "config.yaml"))
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    from datetime import date
    out = args.output or str(ROOT / "reports" / f"resultados_parciais_{date.today()}.docx")
    cfg = load_config(args.config)
    arts = load_pipeline_artifacts()
    (ROOT / "reports").mkdir(parents=True, exist_ok=True)
    build_document(cfg, arts, out)


if __name__ == "__main__":
    main()
