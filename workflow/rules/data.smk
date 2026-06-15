# Regra: aquisição de bioatividades de EGFR a partir do ChEMBL.
rule fetch_chembl:
    output:
        config["data_acquisition"]["raw_output"]
    log:
        "logs/fetch_chembl.log"
    conda:
        "../envs/chem.yaml"
    script:
        "../scripts/fetch_data.py"
