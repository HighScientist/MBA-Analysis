"""Gera o manuscrito em inglês, estruturado em IMRaD.

O artigo cobre o mesmo trabalho do TCC, mas com estrutura argumentativa e público
diferentes: cada seção responde a uma pergunta e só a ela. Duas regras estruturais são
aplicadas de forma deliberada, porque são o que um revisor competente ataca primeiro:

- **Nenhuma interpretação em Results.** Se uma frase dos resultados contém "because",
  "suggests" ou "demonstrates that", ela pertence à Discussion.
- **Nenhum resultado novo em Discussion**, e nenhum número ou citação nova na Conclusion.

As declarações obrigatórias — disponibilidade de dado e de código, contribuição por
autor na taxonomia CRediT, conflito de interesse, financiamento e uso de inteligência
artificial generativa — entram por construção, não por lembrança.

Uso
---
    python scripts/reporting/build_article.py [--strict]
"""

from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path

from egfr_qsar.reporting import (
    EN,
    CitationResolver,
    ResultsContext,
    assess,
    check_cross_references,
    format_author_list,
    sentence_case,
)
from egfr_qsar.reporting.imrad_docx import ArticleDocument
from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

TITLE = (
    "Scaffold-aware benchmarking of molecular representations and supervised learning "
    "algorithms for EGFR bioactivity and docking energy prediction"
)
KEYWORDS = [
    "cheminformatics",
    "nested cross-validation",
    "applicability domain",
    "virtual screening",
    "chemical space",
    "model comparison",
]


def _english_number(value: object, decimals: int = 0) -> str:
    """Formata um número no padrão anglófono: vírgula de milhar, ponto decimal."""
    if not isinstance(value, (int, float)):
        return str(value)
    return f"{value:,.{decimals}f}"


def _coverage_note(context: ResultsContext) -> str:
    """Declara os recortes reduzidos a referências triviais, se houver algum.

    Um resumo que anuncia a comparação de dezenas de algoritmos enquanto um braço do
    delineamento contém apenas as duas referências triviais descreve um experimento que
    não foi executado. A ressalva some sozinha quando a varredura preenche o recorte.
    """
    gaps = context.coverage_gaps()
    if not gaps:
        return ""
    return " In " + ", ".join(gaps) + " only the trivial baselines have run so far."


def write_front_matter(document: ArticleDocument, context: ResultsContext) -> None:
    """Escreve título, autoria, resumo e palavras-chave."""
    document.title_block(
        authors="Aryel J. A. Bezerra¹*, Edilson J. Rodrigues²",
        affiliations=[
            "¹University of São Paulo (USP/Esalq), Piracicaba, SP, Brazil",
            "²Escola Superior de Agricultura “Luiz de Queiroz”, Universidade de São "
            "Paulo, Piracicaba, SP, Brazil",
        ],
        corresponding=os.environ.get("EGFR_AUTHOR_EMAIL")
        or context.config.reporting.get("author_email", ""),
    )

    class_text = context.describe_best("classification", "scaffold", "roc_auc", "ROC-AUC")
    reg_text = context.describe_best("regression", "scaffold", "r2", "R²")

    document.abstract(
        "Quantitative structure–activity models for kinase targets are usually reported "
        "with one molecular representation, one algorithm and a random train–test split, "
        "so the contribution of each choice cannot be isolated. We benchmarked "
        f"{_english_number(context.n_representations())} molecular representations, grouped "
        "by dimensionality, against classical supervised algorithms and deep "
        "architectures. Three targets were derived from the same curated EGFR set: binary "
        "activity, potency, and the binding free energy estimated by molecular docking. An "
        "auditable curation funnel reduced "
        f"{_english_number(context.n_raw_records())} bioactivity records to "
        f"{_english_number(context.n_curated())} unique compounds spanning "
        f"{_english_number(context.curation_number('unique_scaffolds'))} scaffolds. "
        "Evaluation used nested cross-validation under two partition schemes, random and "
        "scaffold-based, with mandatory trivial baselines and Friedman testing. Redocking "
        "reproduced the crystallographic pose within 2 Å in the three conformational "
        "states of the kinase domain. Under the "
        f"scaffold-based scheme the best classifier was {class_text} and the best "
        f"regressor was {reg_text}. Replacing the random partition with the scaffold-based "
        f"one cost {context.split_penalty('classification', 'ROC-AUC')}. This quantifies "
        "how much of the apparent performance of a public-repository model reflects "
        "interpolation within analogue series rather than generalisation."
        f"{_coverage_note(context)} We also report how many approved inhibitors of this "
        "target are flagged by a widely used structural alert catalogue, and show that "
        "novelty and applicability-domain membership are antagonistic in prospective "
        "screening.",
        KEYWORDS,
    )
    document.page_break()


def write_introduction(document: ArticleDocument) -> None:
    """Introdução em três movimentos: amplo, estreitando, lacuna e contribuição."""
    document.section("Introduction")
    document.body(
        "The epidermal growth factor receptor (EGFR) is among the best characterised "
        "oncology targets. The discovery that activating kinase-domain mutations predict "
        "response to tyrosine kinase inhibitors [[lynch2004;paez2004]] reorganised the "
        "treatment of non-small cell lung cancer. Three generations of inhibitors have "
        "followed, each addressing a resistance mechanism raised by the previous one "
        "[[roskoski2019;janne2015;leonetti2019]]. This medicinal chemistry has left tens "
        "of thousands of published potency measurements in public repositories "
        "[[zdrazil2024]], which now serve as training data for predictive models."
    )
    document.body(
        "Building such models requires two choices whose contributions are rarely "
        "isolated. The first is the molecular representation, which ranges from simple "
        "composition counts through graph topology [[rogers2010ecfp;moriwaki2018mordred]] "
        "to conformer-dependent descriptors [[axen2017e3fp]]. The second is the learning "
        "algorithm, from regularised linear models through gradient-boosted trees "
        "[[chen2016xgboost]] to neural networks that learn the representation itself "
        "[[yang2019dmpnn]]. Published comparisons usually vary both at once. Their "
        "conclusions diverge in ways traceable to protocol rather than to data: analyses "
        "of the same benchmark have reached opposite conclusions on whether deep models "
        "outperform classical ones [[mayr2018large;robinson2020validating;jiang2021could]]."
    )
    document.body(
        "The crossed grid of representations and algorithms is not new. A twelve-by-twelve "
        "comparison over oncology targets has been published [[acosta2026]], and a recent "
        "EGFR-specific benchmark sets the figure to beat under scaffold-based "
        "partitioning [[alshehade2026]]. The present study differs in three respects. It "
        "validates by nested cross-validation, without which the reported metric is that "
        "of the best hyperparameter measured on the data that selected it "
        "[[varma2006nested;cawley2010overfitting]]. It reports both partition schemes side "
        "by side as a result and not as a protocol choice. It also adds a block of "
        "calculated pharmacokinetic properties to the representation axis, which none of "
        "the retrieved studies does. The contribution is methodological and modest."
    )
    document.body(
        "A second problem concerns validation. Bioactivity sets drawn from public "
        "repositories are dominated by analogue series, because they originate from "
        "programmes that explore one chemotype through dozens of variations. A random "
        "split distributes those analogues across training and test partitions. It "
        "therefore measures interpolation within series and not generalisation to unseen "
        "chemotypes [[martin2012splits;sheridan2013time]]. The concern is practical: "
        "simple nearest-neighbour methods reach performance close to state-of-the-art "
        "models on bioactivity prediction [[janela2022simple]], so no comparison is "
        "interpretable without a trivial baseline on the same axis."
    )
    document.body(
        "Molecular docking adds a third layer. It produces a physics-based estimate of "
        "binding free energy that, unlike ligand descriptors, depends explicitly on "
        "receptor structure [[morris2009autodock4]]. The correlation between docking "
        "score and experimental affinity is modest "
        "[[wang2016dockingpower;warren2006critical]]. Whether the estimate carries "
        "information beyond what ligand descriptors already encode is therefore an "
        "empirical question."
    )
    document.body(
        "Here we benchmark representation and algorithm choices for EGFR under nested "
        "cross-validation and two partition schemes. We quantify how much of the apparent "
        "performance is attributable to analogue-series structure, test whether docking "
        "energy is predictable from ligand structure alone, and apply the resulting "
        "models to a prospective screen with a declared applicability domain. Three "
        "findings are specific enough to act on. They are the size of the scaffold-split "
        "penalty for this target, the failure of a standard structural alert filter on the "
        "approved drugs of the target itself, and the antagonism between chemical novelty "
        "and applicability-domain membership."
    )
    document.page_break()


def _executed_sentence(context: ResultsContext) -> str:
    """Sentence listing the estimators that actually produced results."""
    models = context.executed_models()
    if not models:
        return context.missing("algorithms actually run")
    return "The estimators that produced results in this run were " + ", ".join(models) + "."


def write_methods(document: ArticleDocument, context: ResultsContext) -> None:
    """Métodos: o critério é reprodutibilidade, não descrição."""
    document.section("Methods")

    document.subsection("Data curation")
    document.body(
        "Bioactivity data were retrieved from ChEMBL [[zdrazil2024]] for target CHEMBL203 "
        "(EGFR, Homo sapiens), restricted to biochemical binding assays reporting IC50 in "
        "nanomolar with an exact equality relation. Curation followed an auditable funnel "
        "in which every step records the number of records entering, the number leaving "
        "and the criterion applied [[fourches2010trust;fourches2016trust2]]. Structures "
        "were standardised with the ChEMBL Structure Pipeline [[bento2020pipeline]] "
        "(functional group normalisation, parent molecule extraction, neutralisation), "
        "retaining stereochemistry, and identified by InChIKey [[heller2013inchi]]."
    )
    document.body(
        "Records outside pIC50 ∈ [3, 12] were discarded as unit or annotation errors "
        "rather than genuine potency [[tiikkainen2013errors]]. Compounds were "
        "deduplicated by InChIKey and aggregated by median. Compounds whose replicate "
        "measurements spanned more than one log unit were removed as irreconcilable, a "
        "threshold grounded in the documented inter-laboratory variability of potency "
        "measurements [[kalliokoski2013ic50;kramer2012ki]]. CHEMBL203 aggregates assays "
        "against wild-type EGFR and its mutants, whose affinity for the same ligand "
        "differs by orders of magnitude [[yun2007;yun2008]]. The free-text description of "
        f"all {_english_number(context.annotation_number('n_ensaios_anotados'))} source "
        "assays was therefore retrieved and classified by variant."
    )

    document.subsection("Molecular representations")
    document.body(
        f"We computed {_english_number(context.n_representations())} representations and "
        "grouped them by the dimensionality of the structural information they encode. The "
        "one-dimensional group contains only constitutional descriptors and acts as an "
        "explicit floor. The two-dimensional group comprises RDKit physicochemical "
        "descriptors [[landrum_rdkit]], Mordred topological descriptors "
        "[[moriwaki2018mordred]] and rule-based druglikeness proxies. The "
        "three-dimensional group requires conformers and comprises shape descriptors, "
        "USRCAT [[schreyer2012usrcat]], conformer-dependent Mordred descriptors and the "
        "E3FP three-dimensional fingerprint [[axen2017e3fp]]. The fingerprint group "
        "comprises eight binary substructure vectors, including ECFP4 [[rogers2010ecfp]], "
        "MACCS keys [[durant2002maccs]], Avalon [[gedeck2006avalon]], atom pairs "
        "[[carhart1985atompairs]] and topological torsions [[nilakantan1987torsions]]."
    )
    document.body(
        "Conformers were generated with ETKDGv3 [[riniker2015etkdg;wang2020etkdgv3]] and "
        "minimised with MMFF94s [[halgren1996mmff94;halgren1999mmff94s]] as implemented in "
        "RDKit [[tosco2014rdkitmmff]]. The lowest-energy conformer was retained. "
        "Continuous descriptor cleaning (missingness, median imputation, zero variance and "
        "correlation-based redundancy removal) ran inside the cross-validation pipeline, "
        "so that cleaning statistics were learned on training folds only. Binary "
        "fingerprints received neither cleaning nor scaling."
    )

    document.subsection("Model evaluation")
    document.body(
        "Performance was estimated by nested cross-validation with five outer folds, which "
        "separates hyperparameter selection from error estimation. Without that separation "
        "the reported metric is that of the best hyperparameter measured on the data used "
        "to select it. The resulting bias is of the same order as the differences "
        "between algorithms [[varma2006nested;cawley2010overfitting]]. The inner search "
        "used successive halving [[jamieson2016halving;li2018hyperband;karnin2013halving]] "
        "with random sampling of the hyperparameter space [[bergstra2012random]]. The "
        "candidate budget was identical across the classical algorithms."
    )
    document.body(
        "Two trivial baselines entered the comparison on equal footing: a majority-class "
        "or mean predictor and a one-nearest-neighbour model. The second was included "
        "because nearest-neighbour methods approach state-of-the-art performance on "
        "bioactivity prediction [[janela2022simple;sheridan2004similarity]]. The classical "
        "algorithms were random forests, extremely randomised trees, three gradient "
        "boosting implementations [[chen2016xgboost;ke2017lightgbm;prokhorenkova2018catboost]], "
        "support vector machines, nearest neighbours, naive Bayes, regularised linear "
        "models, partial least squares and a shallow multilayer perceptron. Apart from "
        "gradient boosting, all were implemented in scikit-learn [[pedregosa2011sklearn]]. "
        "The deep architectures covered the same dimensionality axis. They were a "
        "fingerprint perceptron, a sequence convolutional network, a pretrained SMILES "
        "transformer [[chithrananda2020chemberta]], message-passing graph networks "
        "[[yang2019dmpnn;xu2019gin;xiong2020attentivefp]] and a continuous-filter network "
        "over coordinates [[schutt2018schnet]], implemented in PyTorch [[paszke2019pytorch]] "
        "and PyTorch Geometric [[fey2019pyg]]. The deep architectures used fixed reference "
        "hyperparameters and a single seed, without hyperparameter search, and early "
        "stopping used a random "
        "internal validation split under both partition schemes."
    )
    document.body(_executed_sentence(context))
    document.body(
        "Two partition schemes were run and are reported side by side. Under the "
        "scaffold-based scheme, every compound sharing a Bemis–Murcko scaffold "
        "[[bemis1996frameworks]] was assigned to the same partition in both the outer and "
        "the inner loop. Grouping only the outer loop would let analogues leak between "
        "training and inner validation and reinstate the bias the scheme exists to remove "
        "[[krstajic2014pitfalls]]. Classification metrics were ROC-AUC, average "
        "precision, Matthews correlation coefficient [[matthews1975mcc]], weighted F1 and "
        "balanced accuracy. Average precision and the Matthews coefficient were included "
        "because the set is imbalanced, a regime in which accuracy and ROC-AUC overstate "
        "performance [[chicco2020mcc;chicco2023mccauc;saito2015prcurve]]. Regression "
        "metrics were R², RMSE, MAE and Spearman correlation. Models were compared with "
        "the Friedman test over per-fold scores [[friedman1937ranks]] followed by a "
        "Nemenyi post hoc test [[demsar2006;garcia2008extension]]."
    )

    document.subsection("Molecular docking")
    document.body(
        "Three states of the EGFR kinase domain were prepared: the active wild-type "
        "conformation [[stamos2002]], the inactive wild-type conformation [[wood2004]] "
        "and the resistant double mutant [[sogabe2013]]. For each structure, the chain "
        "containing the crystallographic ligand was retained, and waters and crystallisation "
        "additives were removed. The grid was centred on the ligand centroid, "
        f"with {context.grid_box_sentence()}. Ligands were "
        "protonated at pH 7.4 [[ropp2019dimorphite]], embedded in three dimensions and "
        "converted to PDBQT [[holcomb2022macrocycle]]. Docking used the AutoDock 4.2 "
        "scoring function [[morris2009autodock4]] in its GPU-accelerated implementation "
        "[[santosmartins2021gpu]]. No energy was accepted as a modelling target before "
        "redocking reproduced the crystallographic pose within 2.0 Å and the retained "
        "poses passed PoseBusters plausibility checks [[buttenschoen2024posebusters]]."
    )

    document.subsection("Applicability domain and prospective screening")
    document.body(
        "The applicability domain was defined as the mean Tanimoto similarity to the five "
        "nearest training compounds [[sahigara2012ad]]. The threshold was set at the "
        "fifth percentile of the within-training distribution, so that the fraction of "
        "training compounds treated as atypical is known and declared "
        "[[oecd2014guidance;tropsha2010best]]. Prospective screening was applied to an "
        "external diversity library after removing compounds already assayed against EGFR. "
        "Druglikeness thresholds were calibrated on the properties of the six approved "
        "EGFR inhibitors instead of being imported as generic rules, and the funnel "
        "verifies at every run that those six pass the criteria."
    )

    document.subsection("Reproducibility")
    document.body(
        "All parameters are set in a single configuration file, and the global seed is "
        "42. Each figure writes an adjacent provenance record with the source file "
        "checksum, the number of observations plotted after filtering and the library "
        "versions, listed in Supplementary Table S1. Document generation recomputes that "
        "checksum and refuses to certify a manuscript whose embedded figures came from an "
        "earlier version of their source. Bibliographic references passed digital "
        "identifier resolution against external registries. Works that issue no "
        "identifier, such as conference proceedings and JMLR articles, were checked "
        "against the official record and flagged in the verification report. This check "
        "establishes that a cited work exists and is the one intended. It does not "
        "establish that the work supports the claim it is attached to. "
        f"On data provenance, {context.chembl_release_sentence()}."
    )
    document.body(
        "Feature attributions used Shapley values [[lundberg2017shap;lundberg2020treeshap]] "
        "computed with the exact tree estimator in interventional mode against an "
        "explicit reference distribution. The sum of attributions was checked against the "
        "prediction in every arm. An arm that failed the check fell back to a "
        "model-agnostic permutation explainer, and the explainer actually used is "
        "reported with the result. The models explained by Shapley values and those used "
        "in screening were fitted with default hyperparameters, not with those selected "
        "in nested cross-validation. Analyses used NumPy [[harris2020numpy]], pandas "
        "[[mckinney2010pandas]] and SciPy [[virtanen2020scipy]], and figures used "
        "Matplotlib [[hunter2007matplotlib]]."
    )
    document.page_break()


def write_results(document: ArticleDocument, context: ResultsContext) -> None:
    """Resultados: observação, nunca interpretação."""
    document.section("Results")

    document.subsection("Curated dataset")
    document.body(
        "The curation funnel reduced "
        f"{_english_number(context.n_raw_records())} bioactivity records to "
        f"{_english_number(context.n_curated())} unique compounds, of which "
        f"{_english_number(context.curation_number('actives'))} were active at the pIC50 ≥ 6 "
        f"threshold. The compounds are distributed across "
        f"{_english_number(context.curation_number('unique_scaffolds'))} distinct "
        f"Bemis–Murcko scaffolds (Figure 1). Deduplication by InChIKey and the replicate "
        f"agreement requirement accounted for the two largest reductions. The set is "
        f"dominated by analogue series: {context.scaffold_concentration_sentence()}. "
        f"Assay-level variant annotation gave the following composition: "
        f"{context.variant_sentence()}. Figure {document.figure_count + 2} shows the "
        "analogue-series structure."
    )
    figure = context.figure("fig01_funil_curadoria")
    if figure:
        document.figure(
            figure,
            "Curation funnel for EGFR bioactivity data, showing the quantity remaining "
            "after each criterion. Bars in the second colour mark the change of counting "
            "unit from bioactivity records to unique compounds.",
            width_cm=13.0,
        )
    figure = context.figure("fig04_series_analogas")
    if figure:
        document.figure(
            figure,
            "Analogue-series structure of the curated set. (a) distribution of compounds "
            "per Bemis–Murcko scaffold, logarithmic on both axes; (b) distribution of the "
            "Tanimoto similarity of each compound to its five nearest neighbours, computed "
            "on ECFP4.",
            width_cm=15.5,
        )

    document.subsection("Docking protocol validation")
    table = context.docking_rmsd_table()
    if table is not None:
        english = table.rename(
            columns={
                "Estrutura (PDB)": "PDB",
                "Estado conformacional": "Conformational state",
                "Ligante cristalográfico": "Crystal ligand",
                "ΔG (kcal mol-1)": "ΔG (kcal mol-1)",
                "RMSD do redocking (Å)": "Redocking RMSD (Å)",
                "Aprovado": "Passed",
            }
        )
        document.body(
            "All three conformational states reproduced the crystallographic pose within the "
            "2.0 Å criterion, and all retained poses passed the physical plausibility checks "
            "(Table 1). Two protocol adjustments were needed to reach that outcome. The "
            "initial 22.5 Å grid box was smaller than the maximum centroid radius of the "
            "largest crystal ligand (11.2 Å), and the number of independent runs had to be "
            "raised from twenty to fifty for that same case."
        )
        document.table(
            english,
            "Docking protocol validation by redocking of the crystallographic ligand.",
            note="RMSD is computed for the lowest-energy pose against the crystallographic "
            "pose with symmetry correction; the acceptance criterion is RMSD below 2.0 Å.",
        )

    document.subsection("Representation and algorithm effects")
    best_random = context.best("classification", "random", "roc_auc")
    best_scaffold = context.best("classification", "scaffold", "roc_auc")
    document.body(
        f"In total, {_english_number(context.n_combinations())} combinations of "
        "representation, algorithm, task and partition scheme were evaluated. Under the "
        "random scheme the highest "
        f"classification ROC-AUC was {best_random['media']:.3f} ± {best_random['desvio']:.3f} "
        f"({best_random['representacao']} with {best_random['modelo']}). Under the "
        f"scaffold-based scheme it was {best_scaffold['media']:.3f} ± "
        f"{best_scaffold['desvio']:.3f} ({best_scaffold['representacao']} with "
        f"{best_scaffold['modelo']})."
        if best_random and best_scaffold
        else context.missing("classification results for both schemes")
    )
    document.body(context.posthoc_pair_sentence("classification"))
    document.body(f"{context.secondary_metrics_sentence('classification', 'scaffold')}.")

    document.subsection("Deep architectures against classical algorithms")
    document.body(
        "The deep axis was evaluated on both bioactivity tasks, on the same folds and under "
        "the same two partition schemes as the classical combinations. "
        f"{context.deep_vs_classic_sentence()} (Table {document.table_count + 1}). The "
        "leading deep architecture was the perceptron over a substructure fingerprint, "
        "not a graph network or a pretrained transformer. Of the deep architectures, it "
        "learns the least representation and depends most on the representation it is "
        "given. The continuous-filter network over coordinates and the pretrained SMILES "
        "transformer ranked last. The deep axis did not cover the docking energy targets. "
        f"Table {document.table_count + 1} gives the comparison per target and scheme, and "
        f"Figure {document.figure_count + 1} shows it as a chart."
    )
    deep_table = context.deep_vs_classic_table()
    if deep_table is not None:
        document.table(
            deep_table,
            "Best deep architecture against the best classical combination, by target and "
            "partition scheme.",
            note="A positive difference favours the classical combination.",
        )
    deep_figure = context.figure("classico_vs_profundo__classification")
    if deep_figure:
        document.figure(
            deep_figure,
            "Deep architectures against classical combinations on activity classification, "
            "under both partition schemes.",
            width_cm=11.0,
        )

    document.subsection("Partition scheme effect")
    document.body(
        f"Replacing the random partition with the scaffold-based partition lowered "
        f"classification performance by {context.split_penalty('classification', 'ROC-AUC')}. "
        f"Figure {document.figure_count + 1} plots each combination under both schemes."
    )
    figure = context.figure("esquema_particao__classification")
    if figure:
        document.figure(
            figure,
            "Classification performance under random versus scaffold-based partitioning. "
            "Each point is one representation–algorithm combination; the dashed line marks "
            "equality between schemes.",
            width_cm=11.0,
        )

    document.subsection("Molecular size as a confounder")
    document.body(
        f"Molecular size and lipophilicity correlated with experimental potency "
        f"(Spearman): {context.size_bias_sentence()}."
    )

    document.subsection("Docking energy as a prediction target")
    alvos = context.docking_targets()
    if alvos:
        document.body(
            "The binding free energy estimated by docking entered as a third target type, "
            f"one per receptor conformation, which added {len(alvos)} regression targets "
            "under the same design as the bioactivity tasks. Under scaffold-based "
            f"partitioning the best combination for the active-conformation receptor was "
            f"{context.describe_best(alvos[0], 'scaffold', 'r2', 'R²')}. Performance on "
            "the remaining conformations was similar."
        )
        document.body(
            "Docking energy was predicted with a higher R² than pIC50. The docking score "
            "is a deterministic function of ligand structure and receptor grid and carries "
            "no experimental noise. Measured potency carries between-assay uncertainty, "
            "which the literature places near 0.7 log units "
            "[[kalliokoski2013ic50;landrum2024noise]]. The gap between the two targets "
            "therefore estimates the ceiling that label noise imposes on "
            "structure–activity models built on repository data."
        )
        # Three separate targets are not three independent targets, and the difference
        # matters: without this measure the reader counts three results where there is
        # substantially one.
        document.body(
            "The three R² values are close, and the receptors rank ligands alike: "
            f"{context.receptor_agreement_sentence()}. The targets are therefore separate "
            "but not independent. Receptor conformation changes the absolute energy more "
            "than it changes the ordering of ligands, so the three R² should not be read "
            "as independent results. Screening uses the ordering, and for that purpose one "
            f"receptor carries almost the information of three (Figure "
            f"{document.figure_count + 1})."
        )
        agreement_figure = context.figure("concordancia_receptores")
        if agreement_figure:
            document.figure(
                agreement_figure,
                "Agreement between the three conformational states of the receptor on the "
                "ranking of ligands by docking energy.",
                width_cm=10.0,
            )
        document.body(
            "The ranking of representation families inverted between target types. "
            "Substructure fingerprints performed best on the bioactivity targets, and "
            "continuous two-dimensional descriptors performed best on the docking targets "
            f"(Figure {document.figure_count + 1}). A docking score depends on volume, "
            "surface area and flexibility, which are continuous quantities, and activity "
            "depends on recognition of discrete structural motifs."
        )
        figure = context.figure("predizibilidade_alvos")
        if figure:
            # The count comes from the figure's provenance: the caption used to promise
            # five targets while the plot shows four. Classification is measured in
            # ROC-AUC and has no place on an R² axis.
            n_alvos = context.figure_n_plotted("predizibilidade_alvos")
            document.figure(
                figure,
                f"Comparative predictability of the {n_alvos} regression targets under "
                "both partition "
                "schemes. Bar height is the R² of the best combination in each cell.",
                width_cm=13.0,
            )

    document.subsection("Does docking energy add information?")
    document.body(
        "Predictability does not establish usefulness. To measure the incremental value of "
        "ΔG, its role was changed from response to feature, and potency prediction was "
        "repeated with and without the energy columns. Both runs used the same compound "
        "subset, the same search budget and the same folds. Both partition schemes were "
        f"run. {context.incremental_sentence()}."
    )
    document.body(
        "The real energies outperformed the shuffled ones under both schemes, at the "
        "significance reported above, so the estimator distinguishes real from permuted "
        "energies. The median gain from the real energies did not exceed zero. The "
        "information the energy carries is already contained in the ligand descriptors, "
        "which agrees with the predictability reported above: a score that can be "
        "reconstructed from structure adds nothing to a model that already uses "
        f"structure. Figure {document.figure_count + 1} contrasts the real gain with the "
        "shuffled control."
    )
    figure = context.figure("incremento_ancoragem")
    if figure:
        document.figure(
            figure,
            "Gain in R² from adding docking energy against the gain obtained with the same "
            "columns shuffled across compounds. Points on the diagonal indicate gain that "
            "does not depend on the compound-to-energy correspondence.",
            width_cm=11.0,
        )

    document.subsection("Controls and test power")
    document.body(
        "Two limits on statistical power apply to the inferential results above. "
        f"First, {context.posthoc_power_sentence()}. Second, "
        f"{context.contrast_power_sentence('classification')}."
    )
    document.body(
        "Neither limit follows from a correctable methodological choice. The first comes "
        "from the number of combinations compared, and the second is an arithmetic "
        "consequence of the number of outer folds. Increasing the number of folds would "
        "change the entire design. Directed inference therefore rests on the "
        "label-permutation control and on the between-scheme contrast, both of which have "
        "sufficient power."
    )
    table = context.scrambling_table()
    if table is not None:
        document.body(
            "In the permutation control, the best model of each arm was refitted on "
            "globally permuted labels, with grouping retained only to build the "
            "partitions. Global permutation destroys the association between structure and "
            "label, including the part carried by the scaffold. The results are in "
            f"Table {document.table_count + 1} and Figure {document.figure_count + 1}. "
            f"{context.scrambling_sentence()}."
        )
        document.table(
            table,
            "Label-permutation control: observed score against the null distribution.",
            note="The reported p-value is the floor attainable with the number of "
            "permutations run; no permutation matched or exceeded the observed score.",
        )
    figure = context.figure("controle_embaralhamento")
    if figure:
        document.figure(
            figure,
            "Observed score against the label-permutation null, by target and partition "
            "scheme. The bar spans three standard deviations around the permuted mean.",
            width_cm=13.0,
        )

    document.subsection("Feature attribution")
    shap_table = context.interpretability_table()
    if shap_table is not None:
        document.body(
            "Shapley attributions were computed for every target, each on its own "
            f"best-performing model (Figure {document.figure_count + 1}). "
            f"{context.explainer_sentence()}. Table {document.table_count + 1} lists the "
            "explainer used in each arm."
        )
        document.table(
            shap_table,
            "Feature attribution arms: model explained and explainer used per target.",
            note=(
                "The additivity check verifies that attributions sum to the prediction; an "
                "arm that fails it falls back to an exact, model-agnostic explainer."
            ),
        )
        shap_figure = context.figure_any(
            "shap__classification__scaffold", "shap__classification__random"
        )
        if shap_figure:
            document.figure(
                shap_figure,
                "Mean absolute attribution per feature in the explained classification "
                "model, computed on the held-out partition.",
                width_cm=11.0,
            )
        document.body(
            "Three limits apply to these rankings. First, Shapley values explain the model "
            "and not the underlying chemistry, so a model that learned a shortcut yields an "
            "attribution that describes the shortcut. Second, correlated descriptors split "
            "credit among themselves, so rankings should be read by descriptor family and "
            "not by individual position. Third, an aggregate topological index is "
            "compatible with many ring systems, so any specific chemical core inferred from "
            "one would be a hypothesis and not a result of the analysis."
        )

    document.subsection("Prospective screening")
    funnel = context.screening_funnel_table()
    if funnel is not None:
        document.body(f"{context.screening_models_sentence()}.")
        document.body(
            f"Among the positive controls, {context.brenk_sentence()}. The catalogue is "
            "therefore reported here and not applied as a filter."
        )
        document.body(
            "Applying the models to the external library produced the funnel in Table "
            f"{document.table_count + 1}. The numbers of compounds inside the applicability "
            "domain and classified as novel chemotypes are not additive, and their "
            "intersection is reported separately."
        )
        document.table(
            funnel,
            "Prospective virtual screening funnel over the external library.",
            note="Filter steps are not cumulative: each row reports how many compounds "
            "satisfy that criterion in isolation.",
        )


def write_discussion(document: ArticleDocument, context: ResultsContext) -> None:
    """Discussão em cinco movimentos: resposta, contexto, mecanismo, limitações, implicação."""
    if context.has_candidate_docking():
        docked = context.candidate_docking_sentence()
        document.body(
            f"In the final funnel step, {docked}. The model uses the ligand structure alone "
            "and docking also uses the receptor, so the two rankings need not coincide."
        )

    document.section("Discussion")

    document.body(
        "The partition scheme and the molecular representation change measured performance "
        "by comparable amounts, yet only the representation is routinely reported. The two "
        "choices answer different questions. The representation determines what the model "
        "can see, and the partition scheme determines what the reported number means."
    )
    document.body(
        "Our scaffold-based results are of the same order as the range reported for EGFR "
        "under comparable partitioning [[alshehade2026]], slightly above its upper end, "
        "and agree in direction with representation-by-algorithm grids over oncology "
        "targets [[acosta2026]]. The same data evaluated under random partitioning "
        "support considerably more optimistic claims. The curated set is dominated by "
        "analogue series, so under random partitioning almost every test compound has "
        "close analogues in training. This is the regime in which nearest-neighbour "
        "methods are hard to beat [[janela2022simple]]."
    )
    document.body(
        "Two observations from the screening stage apply beyond this target. First, the "
        "Brenk structural alert catalogue [[brenk2008lessons]] flags every approved "
        f"inhibitor of this target, and {context.brenk_alerts_sentence()}. The two "
        "generations are flagged for different reasons. The reversible inhibitors trigger "
        "an aliphatic chain alert that matches their solubilising side chains. The "
        "covalent inhibitors trigger a Michael acceptor alert that matches the acrylamide "
        "warhead through which they act. A filter that removes a compound for carrying its "
        "own pharmacophore does not measure liability, and calibrating filters against "
        "the known actives of the target is a simple check. Second, chemical novelty and "
        "applicability-domain membership are structurally antagonistic. A compound "
        "qualifies as a novel chemotype by being distant from the training set, and that "
        "distance places it outside the domain. Screening campaigns that report both "
        "counts without their intersection overstate the size of the actionable "
        "candidate list."
    )
    document.body(
        "The conclusions have several limitations. The target identifier aggregates "
        "assays against wild-type and mutant receptors whose affinity for the same ligand "
        "differs by orders of magnitude [[yun2008]], and no ligand descriptor can explain "
        "that variance. Label noise in pooled potency measurements sets a floor on "
        "regression error that is independent of model capacity "
        "[[kalliokoski2013ic50;landrum2024noise]]. Three-dimensional descriptors derive "
        "from a single lowest-energy gas-phase conformer, which is not necessarily the "
        "bioactive conformation. Docking evaluated one protonation state per compound "
        "against a rigid receptor."
    )
    document.body(
        "Further limitations concern the design. The scaffold-based partition grouped "
        "compounds by Murcko scaffold with stereochemistry, and the curation kept "
        "stereoisomers as distinct compounds. Enantiomers and diastereomers can therefore "
        "fall on opposite sides of the split, which makes the scaffold-based values "
        "slightly optimistic. Scaffold-based partitioning also remains optimistic "
        "relative to prospective performance [[guo2024scaffold;vantilborg2022exposing]], "
        "so our scaffold-based numbers are an upper bound. The deep architectures were "
        "not tuned, so their comparison with the tuned classical combinations measures "
        "that arrangement and not the ceiling of deep models. With five outer folds the "
        "Nemenyi post hoc has limited power to separate dozens of models, and directed "
        "inference rests on the pre-declared contrasts. Among the three receptors, 1XKK "
        "passed the RMSD criterion with the smallest margin (Table 1). Docking energy "
        "scales differ between receptors, so comparing predictive performance across "
        "receptors can reflect the scale and not the biology. Molecular size correlated "
        "more strongly with ΔG than with pIC50, and part of the high predictability of "
        "the docking score follows from that effect."
    )
    document.body(
        "We recommend that structure–activity models trained on public-repository data "
        "report performance under both partition schemes, together with a trivial "
        "baseline and a declared applicability domain. The gap between the two schemes is "
        "a property of the dataset as much as of the model. Reporting only the favourable "
        "scheme leaves the reader without the information needed to judge performance on "
        "new chemotypes."
    )
    document.page_break()


def write_conclusion(document: ArticleDocument) -> None:
    """Conclusão: um parágrafo, zero número novo, zero citação nova."""
    document.section("Conclusion")
    document.body(
        "Benchmarking molecular representations without controlling the partition scheme "
        "conflates two effects of similar magnitude. Evaluating the same combinations "
        "under random and scaffold-based partitioning separates them. Adding trivial "
        "baselines and a declared applicability domain distinguishes genuine modelling "
        "gains from gains that any method would obtain on analogue-rich data. At the "
        "screening stage, the same checks showed that a structural alert filter would "
        "have discarded the approved drugs of the target and that chemical novelty and "
        "applicability-domain membership work against each other. The resulting pipeline "
        "is reproducible, auditable and transferable to other targets."
    )


def write_statements(document: ArticleDocument, context: ResultsContext) -> None:
    """Declarações obrigatórias: entram por construção, não por lembrança."""
    software = context.software_table()
    if software is not None:
        document.section("Supplementary Table S1: software versions", numbered=False)
        document.table(
            software,
            "Versions of the libraries that participate in the computation.",
            number_label="S1",
        )
    variants = context.variant_table()
    if variants is not None:
        document.section("Supplementary Table S2: EGFR variant composition", numbered=False)
        document.table(
            variants,
            "Full variant composition of the source assays.",
            number_label="S2",
        )
    document.section("Data availability", numbered=False)
    document.body(
        "Bioactivity data derive from ChEMBL and are redistributed under the terms of that "
        "resource. The curated dataset, the descriptor matrices, the per-fold "
        "cross-validation scores and the docking results are deposited with the analysis "
        "code and carry per-figure provenance records."
    )
    document.section("Code availability", numbered=False)
    document.body(
        "All analysis code is available under the MIT licence, with a single configuration "
        "file controlling every parameter and a fixed global seed. The external screening "
        "library is a third-party resource and is not redistributed here."
    )
    document.section("CRediT author contributions", numbered=False)
    document.body(
        "A.J.A.B.: conceptualisation, methodology, software, formal analysis, "
        "investigation, data curation, visualisation, writing (original draft). "
        "E.J.R.: supervision, methodology, writing (review and editing)."
    )
    document.section("Competing interests", numbered=False)
    document.body(
        "A.J.A.B. is a partner in the company that maintains the external compound "
        "collection used for prospective screening. The remaining author declares no "
        "competing interests."
    )
    document.section("Funding", numbered=False)
    document.body("This research received no specific grant from any funding agency.")
    document.section("Generative AI use", numbered=False)
    document.body(
        "Generative artificial intelligence assisted with code implementation, literature "
        "retrieval and manuscript drafting. All bibliographic references were verified "
        "against external registries by digital identifier resolution before inclusion, and "
        "all reported quantities were produced by the analysis pipeline. The authors take "
        "full responsibility for the content."
    )


def write_references(document: ArticleDocument, resolver: CitationResolver) -> int:
    """Lista de referências: apenas as citadas, em ordem alfabética."""
    document.section("References", numbered=False)
    metadata_path = Path("docs/bibliography/crossref-metadata.json")
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    )
    entries = resolver.cited_entries()
    for index, item in enumerate(entries, start=1):
        authors = format_author_list(item.get("author", []), style="article")
        parts = item.get("issued", {}).get("date-parts", [[]])
        year = str(parts[0][0]) if parts and parts[0] else "n.d."
        meta = metadata.get(item.get("DOI", ""), {})
        title = " ".join(str(meta.get("title") or item.get("title", "")).split()).rstrip(".")
        title = sentence_case(title.replace(" — ", ": ").replace(" – ", ": "))
        text = f"[{index}] {authors} ({year}) {title}."
        container = meta.get("container") or item.get("container-title")
        if container:
            text += f" {html.unescape(str(container))}"
            if meta.get("volume"):
                text += f" {meta['volume']}"
                text += f"({meta['issue']})" if meta.get("issue") else ""
            if meta.get("page"):
                text += f":{meta['page']}"
            text += "."
        if item.get("DOI"):
            text += f" https://doi.org/{item['DOI']}"
        document._paragraph(text, spacing=1.0, size=10)
    return len(entries)


def main() -> int:
    """Gera o manuscrito IMRaD."""
    parser = argparse.ArgumentParser(description="Geração do artigo em IMRaD.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Falha se alguma figura embutida estiver obsoleta em relação à fonte.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    article_cfg = cfg.reporting["article"].to_dict()
    bibliography = cfg.reporting["bibliography"].to_dict()
    output = Path(args.output or article_cfg["output"])

    resolver = CitationResolver.from_files(
        bibliography["csl_json"],
        Path(bibliography["csl_json"]).with_name("key-aliases.json"),
        language="en",
    )
    context = ResultsContext(
        cfg,
        Path(cfg.reporting["tables_dir"]),
        Path(cfg.reporting["figures_dir"]),
        language="en",
    )
    document = ArticleDocument(TITLE, resolver=resolver)

    write_front_matter(document, context)
    write_introduction(document)
    write_methods(document, context)
    write_results(document, context)
    write_discussion(document, context)
    write_conclusion(document)
    write_statements(document, context)
    n_references = write_references(document, resolver)

    integrity = resolver.check(strict=True)
    path = document.save(output)
    pending = context.report_pending()

    report_path = Path(cfg.reporting["tables_dir"]) / "integridade_citacoes_artigo.json"
    report_path.write_text(json.dumps(integrity, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== Artigo gerado: {path} ===")
    print(f"  alvo: {', '.join(article_cfg['target_journals'])}")
    print(f"  figuras: {document.figure_count} | tabelas: {document.table_count}")
    print(f"  referências citadas: {integrity['citadas']} ({n_references} na lista)")
    referencias = check_cross_references(path, EN)
    if referencias:
        print(f"\n  referências cruzadas quebradas: {len(referencias)}")
        for problema in referencias:
            print(f"    {problema}")
    report = assess(context)
    print("\n--- prontidão ---")
    print(report.render())
    if referencias and args.strict:
        raise SystemExit(
            f"Artigo gerado, mas com {len(referencias)} referência(s) cruzada(s) "
            "inconsistente(s)."
        )
    if report.blocking and args.strict:
        raise SystemExit(
            "Manuscrito gerado, mas com figuras obsoletas. Rode as etapas 9 e 10 e gere de novo."
        )
    return len(pending)


if __name__ == "__main__":
    raise SystemExit(0 if main() >= 0 else 1)
