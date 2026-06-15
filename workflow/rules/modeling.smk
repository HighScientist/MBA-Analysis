# Regras de modelagem: treino + nested CV por (tarefa × representação × algoritmo)
# e consolidação da comparação estatística entre modelos.

rule train_model:
    input:
        descriptors="data/processed/{rep}.parquet",
        target=config["curation"]["interim_output"],
    output:
        model="models/{task}/{rep}__{model}.joblib",
        cv="reports/tables/{task}__{rep}__{model}_cv.json",
    log:
        "logs/train_{task}_{rep}_{model}.log"
    conda:
        "../envs/ml.yaml"
    wildcard_constraints:
        task="classification|regression",
        rep="|".join(config["descriptors"]["representations"]),
    script:
        "../scripts/train_model.py"


rule compare_models:
    input:
        CLF_TARGETS + REG_TARGETS
    output:
        "reports/tables/model_comparison.csv"
    log:
        "logs/compare_models.log"
    conda:
        "../envs/ml.yaml"
    script:
        "../scripts/compare_models.py"
