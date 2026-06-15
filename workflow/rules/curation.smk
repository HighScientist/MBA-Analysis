# Regra: curadoria e padronização molecular (RDKit) + pIC50 + rótulo binário.
rule curate:
    input:
        config["data_acquisition"]["raw_output"]
    output:
        config["curation"]["interim_output"]
    log:
        "logs/curate.log"
    conda:
        "../envs/chem.yaml"
    script:
        "../scripts/curate.py"
