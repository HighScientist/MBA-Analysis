# Regra: cálculo de uma representação molecular por arquivo (wildcard {rep}).
# Representações contínuas passam pela limpeza; fingerprints binários não.
rule compute_descriptors:
    input:
        config["curation"]["interim_output"]
    output:
        "data/processed/{rep}.parquet"
    log:
        "logs/descriptors_{rep}.log"
    conda:
        "../envs/chem.yaml"
    wildcard_constraints:
        rep="|".join(config["descriptors"]["representations"])
    script:
        "../scripts/compute_descriptors.py"
