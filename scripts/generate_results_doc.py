"""Gera o documento de Resultados Parciais a partir dos artefatos do pipeline.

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


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_config(path: str = "config/config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_pipeline_artifacts() -> dict:
    """Lê todos os artefatos gerados pelo pipeline e retorna um dict de métricas."""
    arts: dict = {}

    raw_path = Path("data/raw/egfr_chembl_raw.csv")
    if raw_path.exists():
        df_raw = pd.read_csv(raw_path)
        arts["n_raw"] = len(df_raw)
        arts["raw_cols"] = list(df_raw.columns)
        if "standard_value" in df_raw.columns:
            arts["ic50_median"] = round(df_raw["standard_value"].dropna().median(), 1)

    curated_path = Path("data/interim/egfr_curated.csv")
    if curated_path.exists():
        df = pd.read_csv(curated_path)
        arts["n_curated"] = len(df)
        arts["n_active"] = int(df["active"].sum()) if "active" in df.columns else "—"
        arts["n_inactive"] = int((df["active"] == 0).sum()) if "active" in df.columns else "—"
        arts["ratio_active"] = (
            round(df["active"].mean() * 100, 1) if "active" in df.columns else "—"
        )
        if "pic50" in df.columns:
            arts["pic50_mean"] = round(df["pic50"].mean(), 3)
            arts["pic50_std"] = round(df["pic50"].std(), 3)
            arts["pic50_min"] = round(df["pic50"].min(), 3)
            arts["pic50_max"] = round(df["pic50"].max(), 3)

    desc_shapes: dict = {}
    for rep in ["ecfp4", "maccs", "rdkit", "mordred", "admet"]:
        p = Path(f"data/processed/{rep}.parquet")
        if p.exists():
            df_d = pd.read_parquet(p)
            desc_shapes[rep] = df_d.shape
    arts["descriptor_shapes"] = desc_shapes

    cv_results: list = []
    for cv_file in sorted(Path("reports/tables").glob("*_cv.json")):
        with open(cv_file, encoding="utf-8") as f:
            d = json.load(f)
        cv_results.append({
            "task": d.get("task", ""),
            "rep": d.get("representation", ""),
            "model": d.get("model", ""),
            "n_samples": d.get("n_samples", "—"),
            "n_features": d.get("n_features", "—"),
            "metrics": d.get("mean_metrics", {}),
        })
    arts["cv_results"] = cv_results

    comp_path = Path("reports/tables/model_comparison.csv")
    if comp_path.exists():
        arts["model_comparison"] = pd.read_csv(comp_path)

    return arts


# ---------------------------------------------------------------------------
# Document builders
# ---------------------------------------------------------------------------

def _add_heading(doc: Document, text: str, level: int = 1) -> None:
    try:
        p = doc.add_heading(text, level=level)
    except KeyError:
        p = doc.add_paragraph(text, style="Normal")
        run = p.runs[0]
        run.bold = True
        run.font.size = Pt(16 - level * 2)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT


def _add_para(doc: Document, text: str, justify: bool = True) -> None:
    try:
        p = doc.add_paragraph(text, style="Normal")
    except KeyError:
        p = doc.add_paragraph(text)
    if justify:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def _add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = h
        run = cell.paragraphs[0].runs[0]
        run.bold = True
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            table.rows[i].cells[j].text = str(val)


def _clear_body(doc: Document) -> None:
    """Remove todos os parágrafos e tabelas do corpo do documento."""
    body = doc.element.body
    for child in list(body):
        tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
        if tag in ("p", "tbl", "sdt"):
            body.remove(child)


def build_document(cfg: dict, arts: dict, output_path: str) -> None:
    template = "utils/Template Resultados Preliminares_PT (251, 252).docx"
    shutil.copy(template, output_path)
    doc = Document(output_path)
    _clear_body(doc)

    author = cfg["project"]["author"]
    advisor = cfg["project"]["advisor"]
    institution = cfg["project"]["institution"]

    n_raw = arts.get("n_raw", "em processamento")
    n_cur = arts.get("n_curated", "em processamento")
    n_act = arts.get("n_active", "em processamento")
    n_ina = arts.get("n_inactive", "em processamento")
    ratio = arts.get("ratio_active", "em processamento")
    pic50_mean = arts.get("pic50_mean", "—")
    pic50_std = arts.get("pic50_std", "—")
    pic50_min = arts.get("pic50_min", "—")
    pic50_max = arts.get("pic50_max", "—")

    # ------------------------------------------------------------------ TÍTULO
    p_title = doc.add_paragraph()
    run = p_title.add_run(
        "Pipeline de Ligand-Based Drug Design para Modelagem QSAR "
        "de Inibidores de EGFR em Câncer de Pulmão de Células Não-Pequenas"
    )
    run.bold = True
    run.font.size = Pt(14)
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    p_auth = doc.add_paragraph(f"{author}¹*; {advisor}²")
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER

    p_aff1 = doc.add_paragraph(
        f"¹ Mestrando em MBA. {institution}. E-mail: aryelbezerra@usp.br"
    )
    p_aff1.alignment = WD_ALIGN_PARAGRAPH.CENTER

    p_aff2 = doc.add_paragraph(
        f"² Orientador. {institution}. E-mail: edilson@usp.br"
    )
    p_aff2.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph("")

    # ------------------------------------------------------------------ RESUMO
    _add_heading(doc, "Resumo", level=1)

    ratio_str = f"{ratio}%" if isinstance(ratio, (int, float)) else str(ratio)
    _add_para(
        doc,
        f"O câncer de pulmão de células não-pequenas (NSCLC) representa uma das principais "
        f"causas de mortalidade oncológica mundial. O receptor do fator de crescimento "
        f"epidérmico (EGFR) é o alvo terapêutico central deste trabalho. Apresenta-se um "
        f"pipeline reprodutível de Ligand-Based Drug Design (LBDD) para construção e "
        f"comparação de modelos QSAR aplicados a inibidores de EGFR obtidos do ChEMBL "
        f"(alvo CHEMBL203). O pipeline compreende: aquisição de dados, curadoria molecular "
        f"(RDKit), cinco representações moleculares (ECFP4, MACCS, RDKit, Mordred, ADMET), "
        f"seis algoritmos de classificação e cinco de regressão sob validação cruzada "
        f"aninhada 5×5, testes de Wilcoxon/Bonferroni e interpretabilidade SHAP. "
        f"Os resultados parciais indicam {n_cur} compostos únicos curados, com "
        f"{ratio_str} de ativos (pIC50 ≥ 6,0).",
    )

    p_kw = doc.add_paragraph(
        "Palavras-chave: EGFR; QSAR; Ligand-Based Drug Design; fingerprints moleculares; "
        "aprendizado de máquina; ChEMBL."
    )
    p_kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    doc.add_paragraph("")

    # --------------------------------------------------------------- INTRODUÇÃO
    _add_heading(doc, "Introdução", level=1)
    _add_para(
        doc,
        "O câncer de pulmão de células não-pequenas (NSCLC) é responsável por "
        "aproximadamente 85% dos casos de câncer de pulmão e figura entre as neoplasias "
        "com maior mortalidade global (Sung et al., 2021). O receptor do fator de crescimento "
        "epidérmico (EGFR), uma tirosina-quinase transmembranar, apresenta mutações "
        "ativadoras em 10–15% dos casos em populações ocidentais e até 50% em populações "
        "asiáticas (Mok et al., 2009). A inibição farmacológica do EGFR por pequenas "
        "moléculas (erlotinibe, gefitinibe, afatinibe, osimertinibe) tornou-se padrão "
        "terapêutico no NSCLC, embora a resistência secundária — especialmente pela mutação "
        "T790M no éxon 20 — represente um desafio clínico relevante (Sequist et al., 2011).",
    )
    _add_para(
        doc,
        "A abordagem QSAR (Quantitative Structure–Activity Relationship) estabelece modelos "
        "preditivos que relacionam características estruturais de moléculas com sua atividade "
        "biológica (Cherkasov et al., 2014). No contexto do Ligand-Based Drug Design (LBDD), "
        "quando estruturas cristalográficas do alvo são limitantes, modelos QSAR permitem "
        "triagem virtual de grandes bibliotecas com menor custo computacional. A diversidade "
        "de representações moleculares e de algoritmos de ML demanda avaliação sistemática "
        "e estatisticamente rigorosa para identificar combinações ótimas para o EGFR.",
    )
    _add_para(
        doc,
        "Este trabalho tem por objetivo desenvolver e comparar modelos QSAR para classificação "
        "e regressão da atividade de inibidores de EGFR (CHEMBL203), avaliando o impacto de "
        "cinco representações moleculares cruzadas com múltiplos algoritmos de ML sob "
        "validação cruzada aninhada, com interpretabilidade por SHAP.",
    )

    doc.add_paragraph("")

    # ------------------------------------------------------------- METODOLOGIA
    _add_heading(doc, "Metodologia", level=1)

    _add_heading(doc, "Fonte de dados", level=2)
    _add_para(
        doc,
        "Os dados de bioatividade foram obtidos da base ChEMBL (versão 34) por meio da "
        "API oficial (chembl_webresource_client). A consulta filtrou atividades do tipo "
        "IC50 em unidades nM para o alvo CHEMBL203 (EGFR, Homo sapiens), com relação "
        "de igualdade (standard_relation = '=').",
    )

    _add_heading(doc, "Curadoria molecular", level=2)
    _add_para(
        doc,
        "Aplicou-se: (i) remoção de registros sem valor IC50 definido; (ii) filtro de "
        "massa molecular (100–900 Da); (iii) padronização de SMILES com RDKit "
        "(remoção de sais, neutralização de cargas, canonicalização); (iv) desduplicação "
        "por InChIKey com retenção da mediana de pIC50; (v) conversão IC50 → pIC50 "
        "(−log₁₀[IC50 em M]); (vi) rotulação binária com limiar pIC50 = 6,0.",
    )

    _add_heading(doc, "Representações moleculares", level=2)
    desc_rows = [
        ["ECFP4", "2048 bits", "Fingerprint circular (raio 2), binário"],
        ["MACCS", "167 bits", "Fingerprint por chaves estruturais, binário"],
        ["RDKit", "~200 (pós-limpeza)", "Descritores físico-químicos 2D contínuos"],
        ["Mordred", "~1800 (pós-limpeza)", "Descritores 2D/3D contínuos (ignore_3d=True)"],
        ["ADMET", "~20", "Proxies de absorção, Lipinski, Veber, QED (RDKit)"],
    ]
    if arts.get("descriptor_shapes"):
        s = arts["descriptor_shapes"]
        desc_rows = [
            ["ECFP4", str(s["ecfp4"][1]) if "ecfp4" in s else "2048",
             "Fingerprint circular (raio 2), binário"],
            ["MACCS", str(s["maccs"][1]) if "maccs" in s else "167",
             "Fingerprint por chaves estruturais, binário"],
            ["RDKit", str(s["rdkit"][1]) if "rdkit" in s else "~200 (pós-limpeza)",
             "Descritores físico-químicos 2D contínuos"],
            ["Mordred", str(s["mordred"][1]) if "mordred" in s else "~1800 (pós-limpeza)",
             "Descritores 2D/3D contínuos"],
            ["ADMET", str(s["admet"][1]) if "admet" in s else "~20",
             "Proxies de absorção, Lipinski, Veber, QED"],
        ]
    _add_table(doc, ["Representação", "Dimensão (colunas)", "Descrição"], desc_rows)

    doc.add_paragraph("")
    _add_heading(doc, "Algoritmos de aprendizado de máquina", level=2)
    _add_para(
        doc,
        "Classificação (ativo/inativo): Random Forest, XGBoost, SVM (kernel RBF), "
        "k-NN e Naive Bayes. Regressão (pIC50): Random Forest, XGBoost, SVR, Ridge "
        "e Lasso. Validação: nested cross-validation estratificada 5×5 (5 folds externos "
        "× 5 internos), com GridSearchCV no fold interno. Divisão treino/teste: 80/20 "
        "estratificada por classe. Semente global: 42.",
    )

    _add_heading(doc, "Métricas e análise estatística", level=2)
    _add_para(
        doc,
        "Classificação: AUC-ROC, F1 macro, MCC, Acurácia. Regressão: RMSE, MAE, R². "
        "Comparação: teste de Wilcoxon pareado com correção de Bonferroni (α = 0,05) "
        "sobre as distribuições dos folds externos. Interpretabilidade: valores SHAP "
        "com TreeExplainer (RF/XGBoost) e KernelExplainer (SVM/k-NN), top 20 descritores.",
    )

    doc.add_paragraph("")

    # ------------------------------------------------- RESULTADOS PRELIMINARES
    _add_heading(doc, "Resultados Preliminares", level=1)

    _add_heading(doc, "Aquisição e Curadoria de Dados", level=2)
    _add_para(
        doc,
        f"A consulta ao ChEMBL retornou {n_raw} registros de bioatividade (IC50, nM) "
        f"para o EGFR humano (CHEMBL203). Após curadoria — filtro de MW, padronização "
        f"com RDKit e desduplicação por InChIKey — a base contém {n_cur} compostos únicos.",
    )

    stats_rows: list[list[str]] = [
        ["Registros brutos (ChEMBL API)", str(n_raw), "—"],
        ["Compostos curados únicos", str(n_cur), "filtro MW + dedup InChIKey"],
        ["Ativos (pIC50 ≥ 6,0)", str(n_act), str(ratio_str)],
        ["Inativos (pIC50 < 6,0)", str(n_ina), "—"],
        ["pIC50 médio ± dp", f"{pic50_mean} ± {pic50_std}", "—"],
        ["pIC50 mínimo – máximo", f"{pic50_min} – {pic50_max}", "—"],
    ]
    _add_table(doc, ["Etapa / Métrica", "Valor", "Observação"], stats_rows)

    doc.add_paragraph("")
    _add_heading(doc, "Descritores Moleculares Calculados", level=2)
    if arts.get("descriptor_shapes"):
        shapes = arts["descriptor_shapes"]
        labels = {
            "ecfp4": "ECFP4 (fingerprint circular)",
            "maccs": "MACCS (chaves estruturais)",
            "rdkit": "RDKit (físico-químicos)",
            "mordred": "Mordred (2D/3D)",
            "admet": "ADMET (proxies RDKit)",
        }
        desc_result_rows = [
            [label, str(shapes[key][0]), str(shapes[key][1])]
            for key, label in labels.items()
            if key in shapes
        ]
        if desc_result_rows:
            _add_table(
                doc,
                ["Representação", "Compostos", "Descritores (pós-limpeza)"],
                desc_result_rows,
            )
    else:
        _add_para(doc, "Cálculo de descritores em andamento.")

    doc.add_paragraph("")
    _add_heading(doc, "Resultados Preliminares de Modelagem", level=2)

    cv_results = arts.get("cv_results", [])
    if cv_results:
        _add_para(
            doc,
            "Tabela 3. Métricas médias de nested CV (5×5) para o subconjunto inicial "
            "de combinações representação × algoritmo:",
        )
        clf_rows: list[list[str]] = []
        reg_rows: list[list[str]] = []
        for res in cv_results:
            m = res.get("metrics", {})
            rep_name = res.get("rep", "—").upper()
            algo = res.get("model", "—")
            if res.get("task") == "classification":
                auc = m.get("mean_roc_auc", m.get("roc_auc", m.get("mean_auc_roc", "—")))
                f1 = m.get("mean_f1_macro", m.get("f1_macro", "—"))
                mcc = m.get("mean_mcc", m.get("mcc", "—"))
                clf_rows.append([
                    rep_name, algo,
                    f"{auc:.4f}" if isinstance(auc, float) else str(auc),
                    f"{f1:.4f}" if isinstance(f1, float) else str(f1),
                    f"{mcc:.4f}" if isinstance(mcc, float) else str(mcc),
                ])
            else:
                rmse = m.get("mean_rmse", m.get("rmse", "—"))
                r2 = m.get("mean_r2", m.get("r2", "—"))
                mae = m.get("mean_mae", m.get("mae", "—"))
                reg_rows.append([
                    rep_name, algo,
                    f"{rmse:.4f}" if isinstance(rmse, float) else str(rmse),
                    f"{r2:.4f}" if isinstance(r2, float) else str(r2),
                    f"{mae:.4f}" if isinstance(mae, float) else str(mae),
                ])
        if clf_rows:
            _add_para(doc, "Classificação:")
            _add_table(
                doc,
                ["Representação", "Algoritmo", "AUC-ROC", "F1-macro", "MCC"],
                clf_rows,
            )
            doc.add_paragraph("")
        if reg_rows:
            _add_para(doc, "Regressão:")
            _add_table(
                doc,
                ["Representação", "Algoritmo", "RMSE", "R²", "MAE"],
                reg_rows,
            )
    else:
        _add_para(
            doc,
            "Modelagem em andamento. O pipeline de nested CV (5×5) está sendo executado "
            "para todas as 50 combinações representação × algoritmo (5 representações × "
            "5 classificadores + 5 representações × 5 regressores). Resultados completos "
            "serão reportados na versão final do TCC.",
        )

    doc.add_paragraph("")

    # ------------------------------------------------------- CONSIDERAÇÕES FINAIS
    _add_heading(doc, "Considerações Finais Parciais", level=1)
    _add_para(
        doc,
        f"O pipeline de LBDD para QSAR de inibidores de EGFR encontra-se implementado "
        f"em sua totalidade: aquisição e curadoria de dados ChEMBL ({n_cur} compostos), "
        f"cálculo de cinco representações moleculares, framework de nested CV com testes "
        f"estatísticos de Wilcoxon/Bonferroni e módulo de interpretabilidade SHAP. "
        f"A execução computacional da modelagem está em andamento. Os próximos passos "
        f"compreendem: conclusão do nested CV para as 50 combinações, análise comparativa "
        f"estatística, interpretabilidade SHAP e redação da discussão integrativa dos resultados.",
    )

    doc.add_paragraph("")

    # ---------------------------------------------------------------- REFERÊNCIAS
    _add_heading(doc, "Referências", level=1)
    refs = [
        "CHERKASOV, A. et al. QSAR modeling: Where have you been? Where are you going to? "
        "Journal of Medicinal Chemistry, v. 57, n. 12, p. 4977–5010, 2014.",
        "LAVECCHIA, A.; DI GIOVANNI, C. Virtual screening strategies in drug discovery: "
        "a critical review. Current Medicinal Chemistry, v. 20, n. 23, p. 2839–2860, 2013.",
        "MOK, T. S. K. et al. Gefitinib or carboplatin–paclitaxel in pulmonary "
        "adenocarcinoma. New England Journal of Medicine, v. 361, n. 10, p. 947–957, 2009.",
        "SEQUIST, L. V. et al. Genotypic and histological evolution of lung cancers "
        "acquiring resistance to EGFR inhibitors. Science Translational Medicine, "
        "v. 3, n. 75, 2011.",
        "SUNG, H. et al. Global cancer statistics 2020: GLOBOCAN estimates of incidence "
        "and mortality worldwide for 36 cancers in 185 countries. CA: A Cancer Journal "
        "for Clinicians, v. 71, n. 3, p. 209–249, 2021.",
    ]
    for ref in refs:
        p = doc.add_paragraph(style="Normal")
        run = p.add_run(ref)
        run.font.size = Pt(10)

    doc.save(output_path)
    print(f"Documento salvo em: {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Gera documento de Resultados Parciais")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--output", default="reports/resultados_parciais_2026-06-15.docx")
    args = parser.parse_args()

    cfg = load_config(args.config)
    arts = load_pipeline_artifacts()
    Path("reports").mkdir(parents=True, exist_ok=True)
    build_document(cfg, arts, args.output)


if __name__ == "__main__":
    main()
