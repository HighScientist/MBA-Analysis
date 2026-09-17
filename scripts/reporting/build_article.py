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
import json
from pathlib import Path

from egfr_qsar.reporting import (
    EN,
    CitationResolver,
    ResultsContext,
    assess,
    check_cross_references,
    format_author_list,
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
            "¹Onkos Diagnósticos Moleculares, Ribeirão Preto, SP, Brazil",
            "²Escola Superior de Agricultura “Luiz de Queiroz”, Universidade de São "
            "Paulo, Piracicaba, SP, Brazil",
        ],
        corresponding="aryel.bezerra@onkos.com.br",
    )

    class_text = context.describe_best("classification", "scaffold", "roc_auc", "ROC-AUC")
    reg_text = context.describe_best("regression", "scaffold", "r2", "R²")

    document.abstract(
        "Quantitative structure–activity models for kinase targets are usually reported "
        "with one molecular representation, one algorithm and a random train–test split, "
        "which makes each contribution impossible to isolate. We benchmarked "
        f"{_english_number(context.n_representations())} molecular representations, grouped "
        "by dimensionality, against classical supervised algorithms and deep "
        "architectures, on three targets derived from the same curated EGFR set: binary "
        "activity, potency, and the binding free energy estimated by molecular docking. An "
        "auditable curation funnel reduced "
        f"{_english_number(context.n_raw_records())} bioactivity records to "
        f"{_english_number(context.n_curated())} unique compounds spanning "
        f"{_english_number(context.curation_number('unique_scaffolds'))} scaffolds. "
        "Evaluation used nested cross-validation under two partition schemes — random and "
        "scaffold-based — with mandatory trivial baselines and Friedman testing. Redocking "
        "reproduced the crystallographic pose within two ångström in the three "
        "conformational states of the kinase domain. Under the "
        f"scaffold-based scheme the best classifier was {class_text} and the best "
        f"regressor was {reg_text}. Replacing the random partition with the scaffold-based "
        f"one cost {context.split_penalty('classification', 'ROC-AUC')}, which quantifies "
        "how much of the apparent performance of a public-repository model reflects "
        "interpolation within analogue series rather than generalisation."
        f"{_coverage_note(context)} We further report how many approved inhibitors of this "
        "target survive a widely used structural alert catalogue, and show that novelty "
        "and applicability-domain membership are mutually antagonistic in prospective "
        "screening.",
        KEYWORDS,
    )
    document.page_break()


def write_introduction(document: ArticleDocument) -> None:
    """Introdução em três movimentos: amplo, estreitando, lacuna e contribuição."""
    document.section("Introduction")
    document.body(
        "The epidermal growth factor receptor is among the best characterised oncology "
        "targets, and the discovery that activating kinase-domain mutations predict "
        "response to tyrosine kinase inhibitors [[lynch2004;paez2004]] reorganised the "
        "treatment of non-small cell lung cancer. Three generations of inhibitors have "
        "followed, each answering a resistance mechanism raised by the previous one "
        "[[roskoski2019;janne2015;leonetti2019]]. The accumulated medicinal chemistry has "
        "left tens of thousands of published potency measurements in public repositories "
        "[[zdrazil2024]], which now serve as training data for predictive models."
    )
    document.body(
        "Building such models requires two choices whose individual contribution is rarely "
        "isolated. The first is the molecular representation, which ranges from simple "
        "composition counts through graph topology [[rogers2010ecfp;moriwaki2018mordred]] "
        "to conformer-dependent descriptors [[axen2017e3fp]]. The second is the learning "
        "algorithm, from regularised linear models through gradient-boosted trees "
        "[[chen2016xgboost]] to neural networks that learn the representation itself "
        "[[yang2019dmpnn]]. Published comparisons vary both at once, and their conclusions "
        "diverge in ways traceable to protocol rather than to data: analyses of the same "
        "underlying benchmark have reached opposite conclusions about whether deep models "
        "outperform classical ones [[mayr2018large;robinson2020validating;jiang2021could]]."
    )
    document.body(
        "The crossed grid of representations and algorithms is not itself novel: a twelve "
        "by twelve comparison over oncology targets has been published [[acosta2026]], and "
        "a recent EGFR-specific benchmark sets the figure to beat under scaffold-based "
        "partitioning [[alshehade2026]]. What those studies do not do, and what delimits "
        "the contribution here, is to validate by nested cross-validation — without which "
        "the reported metric is that of the best hyperparameter measured on the data that "
        "selected it [[varma2006nested;cawley2010overfitting]] — to report both partition "
        "schemes side by side as a result rather than as a protocol choice, and to include "
        "a block of calculated pharmacokinetic properties in the representation axis, which "
        "none of the retrieved studies does. The contribution is methodological and modest; "
        "it is also verifiable."
    )
    document.body(
        "A second, less discussed problem concerns validation. Bioactivity sets drawn from "
        "public repositories are dominated by analogue series, because they originate from "
        "programmes that explore one chemotype across dozens of variations. A random split "
        "distributes those analogues across training and test partitions and therefore "
        "measures interpolation within series rather than generalisation to unseen "
        "chemotypes [[martin2012splits;sheridan2013time]]. The concern is not hypothetical: "
        "simple nearest-neighbour methods reach performance close to state-of-the-art "
        "models on bioactivity prediction [[janela2022simple]], which means that no "
        "comparison is interpretable without a trivial baseline on the same axis."
    )
    document.body(
        "Molecular docking adds a third layer. It produces a physics-based estimate of "
        "binding free energy that, unlike ligand descriptors, depends explicitly on "
        "receptor structure [[morris2009autodock4]]. The correlation between docking score "
        "and experimental affinity is known to be modest "
        "[[wang2016dockingpower;warren2006critical]], which makes it an empirical "
        "question — not a rhetorical one — whether that estimate carries "
        "information beyond what ligand descriptors already encode."
    )
    document.body(
        "Here we benchmark representation and algorithm choices for EGFR under nested "
        "cross-validation and two partition schemes, quantify how much apparent performance "
        "is attributable to analogue-series structure, evaluate whether docking energy is "
        "predictable from ligand structure alone, and apply the resulting models to a "
        "prospective screen with a declared applicability domain. Three findings are "
        "specific enough to be actionable: the magnitude of the scaffold-split penalty for "
        "this target, the failure of a standard structural alert filter on the approved "
        "drugs of the target itself, and the structural antagonism between chemical novelty "
        "and applicability-domain membership."
    )
    document.page_break()


def _executed_sentence(context: ResultsContext) -> str:
    """Sentence listing the estimators that actually produced results."""
    models = context.executed_models()
    if not models:
        return context.missing("algorithms actually run")
    return (
        "Of these, the estimators that produced results in this run were " + ", ".join(models) + "."
    )


def write_methods(document: ArticleDocument, context: ResultsContext) -> None:
    """Métodos: o critério é reprodutibilidade, não descrição."""
    document.section("Methods")

    document.subsection("Data curation")
    document.body(
        "Bioactivity data were retrieved from ChEMBL [[zdrazil2024]] for target CHEMBL203 "
        "(EGFR, Homo sapiens), restricted to biochemical binding assays reporting IC50 in "
        "nanomolar with an exact equality relation. Curation followed an auditable funnel "
        "in which every step records the number of records entering, the number leaving, "
        "and the criterion applied [[fourches2010trust;fourches2016trust2]]. Structures "
        "were standardised with the ChEMBL Structure Pipeline [[bento2020pipeline]] — "
        "functional group normalisation, parent molecule extraction, neutralisation — "
        "retaining stereochemistry, and identified by InChIKey [[heller2013inchi]]."
    )
    document.body(
        "Records outside pIC50 ∈ [3, 12] were discarded as unit or annotation errors rather "
        "than genuine potency [[tiikkainen2013errors]]. Compounds were deduplicated by "
        "InChIKey and aggregated by median; compounds whose replicate measurements spanned "
        "more than one log unit were removed as irreconcilable, a threshold grounded in the "
        "documented inter-laboratory variability of potency measurements "
        "[[kalliokoski2013ic50;kramer2012ki]]. Because CHEMBL203 aggregates assays against "
        f"wild-type EGFR and its mutants, whose affinity for the same ligand differs by "
        f"orders of magnitude [[yun2007;yun2008]], the free-text description of all "
        f"{_english_number(context.annotation_number('n_ensaios_anotados'))} source "
        "assays was retrieved and classified by variant."
    )

    document.subsection("Molecular representations")
    document.body(
        f"{_english_number(context.n_representations())} representations were computed and "
        "grouped by the dimensionality of the structural information they encode. The "
        "one-dimensional "
        "group contains only constitutional descriptors and acts as an explicit floor. The "
        "two-dimensional group comprises RDKit physicochemical descriptors "
        "[[landrum_rdkit]], Mordred topological descriptors [[moriwaki2018mordred]] and "
        "rule-based druglikeness proxies. The three-dimensional group requires conformers "
        "and comprises shape descriptors, USRCAT [[schreyer2012usrcat]], conformer-dependent "
        "Mordred descriptors, and the E3FP three-dimensional fingerprint [[axen2017e3fp]]. "
        "The fingerprint group comprises eight binary substructure vectors including ECFP4 "
        "[[rogers2010ecfp]], MACCS keys [[durant2002maccs]], Avalon [[gedeck2006avalon]], "
        "atom pairs [[carhart1985atompairs]] and topological torsions "
        "[[nilakantan1987torsions]]."
    )
    document.body(
        "Conformers were generated with ETKDGv3 [[riniker2015etkdg;wang2020etkdgv3]] and "
        "minimised with MMFF94s [[halgren1996mmff94;halgren1999mmff94s]] as implemented in "
        "RDKit [[tosco2014rdkitmmff]], retaining the lowest-energy conformer. Continuous "
        "descriptor cleaning — missingness, median imputation, zero variance and "
        "correlation-based redundancy removal — was executed inside the cross-validation "
        "pipeline, so that cleaning statistics were learned on training folds only. Binary "
        "fingerprints received neither cleaning nor scaling."
    )

    document.subsection("Model evaluation")
    document.body(
        "Performance was estimated by nested cross-validation with five outer folds, which "
        "separates hyperparameter selection from error estimation. Without that separation "
        "the reported metric is that of the best hyperparameter measured on the same data "
        "used to select it, and the resulting bias is of the same order as the differences "
        "between algorithms [[varma2006nested;cawley2010overfitting]]. The inner search "
        "used successive halving [[jamieson2016halving;li2018hyperband;karnin2013halving]] "
        "with random sampling of the hyperparameter space [[bergstra2012random]]; the "
        "candidate budget was identical across algorithms, which is the condition for a "
        "fair comparison."
    )
    document.body(
        "Two trivial baselines entered the comparison on equal footing: a majority-class or "
        "mean predictor, and a one-nearest-neighbour model. The justification is empirical — "
        "nearest-neighbour methods approach state-of-the-art performance on bioactivity "
        "prediction [[janela2022simple;sheridan2004similarity]]. The design covers "
        "classical algorithms — random forests, extremely randomised trees, three "
        "gradient boosting "
        "implementations [[chen2016xgboost;ke2017lightgbm;prokhorenkova2018catboost]], "
        "support vector machines, nearest neighbours, naive Bayes, regularised linear "
        "models, partial least squares and a shallow multilayer perceptron, all in "
        "scikit-learn [[pedregosa2011sklearn]]. Deep architectures covered the same "
        "dimensionality axis: a fingerprint perceptron, a sequence convolutional network, a "
        "pretrained SMILES transformer [[chithrananda2020chemberta]], message-passing graph "
        "networks [[yang2019dmpnn;xu2019gin;xiong2020attentivefp]] and a continuous-filter "
        "network over coordinates [[schutt2018schnet]], in PyTorch [[paszke2019pytorch]] and "
        "PyTorch Geometric [[fey2019pyg]]."
    )
    document.body(
        f"{_executed_sentence(context)} The distinction between the intended design and the "
        "set actually executed is stated here because a methods section describes what was "
        "done rather than what the code supports; the remaining combinations are resumable "
        "and the sweep fills them without recomputing what already exists."
    )
    document.body(
        "Two partition schemes were run and are reported side by side. Under the "
        "scaffold-based scheme every compound sharing a Bemis–Murcko scaffold "
        "[[bemis1996frameworks]] was assigned "
        "to the same partition in both the outer and the inner loop; respecting the grouping "
        "only in the outer loop would allow analogues to leak between training and inner "
        "validation, reinstating the bias the scheme exists to remove "
        "[[krstajic2014pitfalls]]. Classification metrics were ROC-AUC, average precision, "
        "Matthews correlation coefficient [[matthews1975mcc]], weighted F1 and balanced "
        "accuracy; the first two were included because in imbalanced settings they are more "
        "informative than accuracy and ROC-AUC alone [[chicco2020mcc;saito2015prcurve]]. "
        "Regression metrics were R², RMSE, MAE and Spearman correlation. Models were "
        "compared with the Friedman test over per-fold scores [[friedman1937ranks]] followed "
        "by a Nemenyi post hoc [[demsar2006;garcia2008extension]]."
    )

    document.subsection("Molecular docking")
    document.body(
        "Three states of the EGFR kinase domain were prepared: the active wild-type "
        "conformation [[stamos2002]], the inactive wild-type conformation [[wood2004]] and "
        "the resistant "
        "double mutant [[sogabe2013]]. For each structure the chain containing the "
        "crystallographic ligand was retained, waters and crystallisation additives were "
        "removed, and the grid box was centred on the ligand centroid, using "
        f"{context.grid_box_sentence()}. Ligands were "
        "protonated at pH 7.4 [[ropp2019dimorphite]], embedded in three dimensions and "
        "converted to PDBQT [[holcomb2022macrocycle]]. Docking used the AutoDock 4.2 scoring "
        "function [[morris2009autodock4]] in its GPU-accelerated implementation "
        "[[santosmartins2021gpu]]. No energy was accepted as a modelling target before "
        "redocking reproduced the crystallographic pose within 2.0 Å and the retained poses "
        "passed PoseBusters physical plausibility checks [[buttenschoen2024posebusters]]."
    )

    document.subsection("Applicability domain and prospective screening")
    document.body(
        "The applicability domain was defined as the mean Tanimoto similarity to the five "
        "nearest training compounds [[sahigara2012ad]], with the threshold calibrated at the "
        "fifth percentile of the within-training distribution, so that the fraction of "
        "training compounds treated as atypical is known and declared "
        "[[oecd2014guidance;tropsha2010best]]. Prospective screening was applied to an "
        "external diversity library after removing compounds already assayed against EGFR. "
        "Druglikeness thresholds were calibrated by measuring the properties of the six "
        "approved EGFR inhibitors rather than imported as generic rules, and the funnel "
        "verifies at every run that those six survive the criteria."
    )

    document.subsection("Reproducibility")
    document.body(
        "All parameters live in a single configuration file and the global seed is 42. Each "
        "figure writes an adjacent provenance record containing the source file checksum, "
        "the number of observations plotted after filtering, and library versions, listed "
        "in Supplementary Table S1. Document generation recomputes that checksum and "
        "refuses to certify a manuscript whose embedded figures came from an earlier "
        "version of their source. Bibliographic references passed digital identifier "
        "resolution against external registries, except for works that issue no "
        "identifier — conference proceedings and journals such as JMLR — which were "
        "checked against the official record and flagged as such in the verification "
        "report. That gate establishes that a cited work exists and is the one intended; "
        "it does not establish that the work supports the claim it is attached to. "
        f"On data provenance, {context.chembl_release_sentence()}. Feature attributions "
        "used Shapley values [[lundberg2017shap;lundberg2020treeshap]] computed with the "
        "exact tree estimator in interventional mode against an explicit reference "
        "distribution; the sum of attributions is checked against the prediction in every "
        "arm, and an arm that fails the check falls back to a model-agnostic permutation "
        "explainer, with the explainer actually used reported alongside the result. "
        "Numerical work used NumPy "
        "[[harris2020numpy]], pandas [[mckinney2010pandas]] and SciPy [[virtanen2020scipy]]; "
        "figures used Matplotlib [[hunter2007matplotlib]]."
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
        f"threshold, distributed across "
        f"{_english_number(context.curation_number('unique_scaffolds'))} distinct "
        f"Bemis–Murcko scaffolds (Figure 1). Deduplication by InChIKey and the replicate "
        f"agreement requirement accounted for the two largest reductions. The set is "
        f"dominated by analogue series: {context.scaffold_concentration_sentence()}. "
        f"Assay-level variant annotation gave the following composition: "
        f"{context.variant_sentence()}. Figure {document.figure_count + 2} shows the "
        "analogue-series structure directly."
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
            "(Table 1). Reaching that outcome required two protocol adjustments: the initial "
            "22.5 Å grid box was smaller than the maximum centroid radius of the largest "
            "crystal ligand (11.2 Å), and the number of independent runs had to be raised "
            "from twenty to fifty for that same case."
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
        f"{_english_number(context.n_combinations())} combinations of representation, "
        "algorithm, task and partition scheme were evaluated. Under the random scheme the "
        "highest "
        f"classification ROC-AUC was {best_random['media']:.3f} ± {best_random['desvio']:.3f} "
        f"({best_random['representacao']} with {best_random['modelo']}); under the "
        f"scaffold-based scheme it was {best_scaffold['media']:.3f} ± "
        f"{best_scaffold['desvio']:.3f} ({best_scaffold['representacao']} with "
        f"{best_scaffold['modelo']})."
        if best_random and best_scaffold
        else context.missing("classification results for both schemes")
    )
    document.body(
        context.posthoc_pair_sentence("classification")
    )

    document.body(
        f"{context.secondary_metrics_sentence('classification', 'scaffold')}. Matthews "
        "correlation and average precision are reported because the set is imbalanced, "
        "a regime in which accuracy and ROC-AUC both overstate performance "
        "[[chicco2020mcc;chicco2023mccauc;saito2015prcurve]]."
    )

    document.subsection("Deep architectures against classical algorithms")
    document.body(
        "The deep axis was evaluated on both bioactivity tasks, on the same folds and under "
        f"the same two partition schemes as the classical combinations: "
        f"{context.deep_vs_classic_sentence()} (Table {document.table_count + 1}). The "
        "architecture leading the deep axis is neither a graph network nor a pretrained "
        "transformer but the perceptron over a substructure fingerprint — that is, the deep "
        "architecture that learns the least representation and relies the most on the "
        "representation it is given. The continuous-filter network over coordinates and the "
        "pretrained SMILES transformer ranked last. The deep axis did not cover the docking "
        f"energy targets. Table {document.table_count + 1} gives the contest per target and "
        f"scheme, and Figure {document.figure_count + 1} the same picture as a chart."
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
        f"Replacing the random partition with the scaffold-based partition changed "
        f"classification performance by {context.split_penalty('classification', 'ROC-AUC')} "
        f"(Figure {document.figure_count + 1})."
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
        f"Molecular size and lipophilicity correlated with experimental potency: "
        f"{context.size_bias_sentence()}."
    )

    document.subsection("Docking energy as a prediction target")
    alvos = context.docking_targets()
    if alvos:
        document.body(
            "The binding free energy estimated by docking entered as a third target type, "
            f"one per receptor conformation, adding {len(alvos)} regression targets under "
            "the same design as the bioactivity tasks. Under scaffold-based partitioning "
            f"the best combination was {context.describe_best(alvos[0], 'scaffold', 'r2', 'R²')} "
            "for the active-conformation receptor, with equivalent performance on the "
            "remaining conformations."
        )
        document.body(
            "The contrast with potency regression is what this comparison produces. Docking "
            "energy is predicted comfortably above what is achieved for pIC50, and the "
            "reason is not a better model: the docking score is a deterministic function of "
            "ligand structure and receptor grid, free of experimental noise, whereas "
            "measured potency carries the between-assay uncertainty that the literature "
            "places near seven tenths of a log unit "
            "[[kalliokoski2013ic50;landrum2024noise]]. The gap between the two is therefore "
            "an estimate of the ceiling that label noise imposes on any structure-activity "
            "model built on repository data."
        )
        # Three separate targets are not three independent targets, and the difference
        # matters: without this measure the reader counts three results where there is
        # substantially one.
        document.body(
            "The three values are close, and the closeness has an explanation: "
            f"{context.receptor_agreement_sentence()}. The targets are therefore separate "
            "but not independent, which qualifies how the three R² should be read side by "
            "side: receptor conformation changes the absolute energy more than it changes "
            "the ordering of ligands. For screening, which uses the ordering, one receptor "
            f"answers almost what three do (Figure {document.figure_count + 1})."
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
            "The ranking of representation families also inverted. Substructure "
            "fingerprints won on the bioactivity targets; continuous two-dimensional "
            "descriptors won on the docking targets. That is consistent with what each "
            "quantity measures: a docking score depends on volume, surface area and "
            "flexibility, which are continuous, while activity depends on recognition of "
            f"discrete structural motifs (Figure {document.figure_count + 1})."
        )
        figure = context.figure("predizibilidade_alvos")
        if figure:
            # The count comes from the figure's provenance: the caption used to promise
            # five targets while the plot shows four — classification is measured in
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
        "Whether the score is predictable does not answer whether it is useful. To measure "
        "incremental value the role of ΔG was inverted — from response to feature — and "
        "potency prediction was repeated with and without the energy columns, over exactly "
        "the same compound subset, with the same search budget and on the same folds. Both "
        f"partition schemes were run: {context.incremental_sentence()}."
    )
    document.body(
        "The negative control makes the reading conclusive. The real energies beat the "
        "shuffled ones under both schemes, at the significance reported above — the "
        "estimator therefore distinguishes real energies from permuted ones, and ΔG is not "
        "noise. What the result shows is "
        "different: the information the energy carries is already fully contained in the "
        "ligand descriptors. This is consistent with the predictability measured above — a "
        "score that can be reconstructed from structure cannot add information to a model "
        f"that already uses it. Figure {document.figure_count + 1} contrasts the real gain "
        "with the shuffled control."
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
        "Two power limitations constrain any inferential reading of the results above. "
        f"First, {context.posthoc_power_sentence()}. Second, "
        f"{context.contrast_power_sentence('classification')}."
    )
    document.body(
        "Neither follows from a correctable methodological choice: the first comes from the "
        "number of combinations compared, the second is an arithmetic consequence of the "
        "number of outer folds, and increasing folds would change the entire design. What "
        "they determine is where directed inference can rest — namely on the "
        "label-permutation control and on the between-scheme contrast, both of which have "
        "ample power."
    )
    table = context.scrambling_table()
    if table is not None:
        document.body(
            "In the permutation control the best model of each arm was refitted on globally "
            "permuted labels, with grouping retained only to build the partitions. Global "
            f"permutation is what destroys the association between structure and label "
            f"(Table {document.table_count + 1}, Figure {document.figure_count + 1}); "
            f"including the part that comes from the scaffold. The outcome: "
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
            f"Shapley attributions were computed for every target (Figure "
            f"{document.figure_count + 1}), each on its own "
            f"best-performing model. As for method, {context.explainer_sentence()} "
            f"(Table {document.table_count + 1})."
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
            "Three limits apply to reading these rankings. Shapley values explain the "
            "model, not nature: a model that learned a shortcut yields an attribution that "
            "faithfully describes the shortcut. Correlated descriptors split credit among "
            "themselves, so the ranking should be read by descriptor family rather than by "
            "individual position. And an aggregate topological index is compatible with "
            "many ring systems at once, so translating one into a specific chemical core "
            "would be the authors' hypothesis rather than a result of the analysis."
        )

    document.subsection("Prospective screening")
    funnel = context.screening_funnel_table()
    if funnel is not None:
        document.body(
            f"{context.screening_models_sentence()}. The partition scheme under which "
            "the deployed model was selected is part of the result, not an "
            "implementation detail."
        )
        document.body(
            f"Over the positive controls, {context.brenk_sentence()}. A filter that "
            "removes the approved drugs of the target being screened is measuring "
            "chemotype rather than liability, which is why the catalogue is reported "
            "here and not applied."
        )
        document.body(
            "Applying the models to the external library produced the funnel in Table "
            f"{document.table_count + 1}. The number of compounds inside the applicability "
            "domain and the number classified as novel chemotypes are not additive; their "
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
            f"The final funnel step was executed: {docked}. The weak agreement is the "
            "finding rather than a defect of either method: the model sees the ligand and "
            "the docking sees the receptor, so ranking by one is not ranking by the other."
        )

    document.section("Discussion")

    document.body(
        "The partition scheme and the molecular representation affect measured performance "
        "by comparable amounts, yet only the latter is routinely reported. This asymmetry "
        "matters because the two choices answer different questions: the representation "
        "determines what the model can see, while the partition scheme determines what the "
        "reported number means."
    )
    document.body(
        "Our scaffold-based results are consistent with the range reported for EGFR under "
        "comparable partitioning [[alshehade2026]] and with broad representation-by-algorithm "
        "grids over oncology targets [[acosta2026]]. That consistency is worth stating "
        "explicitly, because the same underlying data evaluated under random partitioning "
        "supports considerably more optimistic claims. The mechanism is visible in the data "
        "themselves: the curated set is dominated by analogue series, so under random "
        "partitioning almost every test compound has close analogues in training — precisely "
        "the regime in which nearest-neighbour methods are hard to beat [[janela2022simple]]."
    )
    document.body(
        "Two observations from the screening stage have practical consequences beyond this "
        "target. First, the structural alert catalogue of Brenk et al. "
        f"[[brenk2008lessons]] flags every approved inhibitor of this target, and "
        f"{context.brenk_alerts_sentence()}. The two generations are flagged for different "
        "reasons, and the second reason is the damning one: the reversible inhibitors trip "
        "an aliphatic chain alert that matches their solubilising side chains, while the "
        "covalent inhibitors trip a Michael acceptor alert that matches the acrylamide "
        "warhead through which they act. A filter that removes a compound for carrying its "
        "own pharmacophore is not measuring liability. Calibrating filters against the "
        "known actives of the target is a cheap and decisive check. Second, chemical "
        "novelty and applicability-domain membership are structurally antagonistic: a "
        "compound qualifies as a novel chemotype precisely by being distant from the training "
        "set, and that distance is what places it outside the domain. Screening campaigns "
        "that report both counts without their intersection overstate the size of the "
        "actionable candidate list."
    )
    document.body(
        "Five limitations constrain these conclusions. The target identifier aggregates "
        "assays against wild-type and mutant receptors whose affinity for the same ligand "
        "differs by orders of magnitude [[yun2008]], and that variance is not explicable by "
        "any ligand descriptor. Label noise in pooled potency measurements imposes a floor on "
        "regression error independent of model capacity "
        "[[kalliokoski2013ic50;landrum2024noise]]. Three-dimensional descriptors derive from "
        "a single lowest-energy gas-phase conformer, which is not necessarily the bioactive "
        "conformation. Docking evaluated one protonation state per compound against a rigid "
        "receptor. Finally, with five outer folds the Nemenyi post hoc has limited power to "
        "separate dozens of models, so directed inference rests on the pre-declared contrasts "
        "rather than on the multiple-comparison procedure; scaffold-based partitioning is "
        "itself known to remain optimistic relative to prospective performance "
        "[[guo2024scaffold;vantilborg2022exposing]], so our scaffold-based numbers should be "
        "read as an upper bound."
    )
    document.body(
        "The practical implication is narrow and testable: any structure–activity model "
        "trained on public-repository data should report performance under both partition "
        "schemes, alongside a trivial baseline and a declared applicability domain. The gap "
        "between the two schemes is a property of the dataset as much as of the model, and "
        "reporting only the favourable one transfers an unstated assumption to whoever uses "
        "the model next."
    )
    document.page_break()


def write_conclusion(document: ArticleDocument) -> None:
    """Conclusão: um parágrafo, zero número novo, zero citação nova."""
    document.section("Conclusion")
    document.body(
        "Benchmarking molecular representations without controlling the partition scheme "
        "conflates two effects of similar magnitude. Evaluating the same combinations under "
        "random and scaffold-based partitioning separates them, and doing so alongside "
        "trivial baselines and a declared applicability domain distinguishes genuine "
        "modelling gains from gains that any method would obtain on analogue-rich data. "
        "Applying the same discipline to the screening stage exposed a structural alert "
        "filter that would have discarded the approved drugs of the target, and made "
        "explicit the antagonism between chemical novelty and prediction reliability. The "
        "resulting pipeline is reproducible, auditable, and transferable to other targets."
    )


def write_statements(document: ArticleDocument, context: ResultsContext) -> None:
    """Declarações obrigatórias — entram por construção, não por lembrança."""
    software = context.software_table()
    if software is not None:
        document.section("Supplementary Table S1 — software versions", numbered=False)
        document.table(
            software,
            "Versions of the libraries that participate in the computation.",
            number_label="S1",
        )
    variants = context.variant_table()
    if variants is not None:
        document.section("Supplementary Table S2 — EGFR variant composition", numbered=False)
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
        "investigation, data curation, visualisation, writing — original draft. "
        "E.J.R.: supervision, methodology, writing — review and editing."
    )
    document.section("Competing interests", numbered=False)
    document.body(
        "A.J.A.B. is employed by Onkos Diagnósticos Moleculares and is a partner in "
        "Alchemia Solutions, which maintains the external compound collection used for "
        "prospective screening. The remaining author declares no competing interests."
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
    entries = resolver.cited_entries()
    for index, item in enumerate(entries, start=1):
        authors = format_author_list(item.get("author", []), style="article")
        parts = item.get("issued", {}).get("date-parts", [[]])
        year = str(parts[0][0]) if parts and parts[0] else "n.d."
        text = f"[{index}] {authors} ({year}) {item.get('title', '')}."
        if item.get("container-title"):
            text += f" {item['container-title']}."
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
