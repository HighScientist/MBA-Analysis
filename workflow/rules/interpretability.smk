# Regra: análise SHAP sobre os melhores modelos. Gera figuras e ranking de
# descritores. Produz um flag-file para integrar ao alvo 'all'.
rule shap_analysis:
    input:
        comparison="reports/tables/model_comparison.csv",
    output:
        flag="reports/figures/shap_done.flag",
    log:
        "logs/shap_analysis.log"
    conda:
        "../envs/ml.yaml"
    script:
        "../scripts/shap_analysis.py"
