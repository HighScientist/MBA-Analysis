"""Etapa 10b — figuras dos controles e dos contrastes que sustentam a inferência.

Três figuras que não pertencem à etapa 10 porque descrevem controles, e não desempenho:

**Distribuição nula do embaralhamento.** Com o pós-hoc de Nemenyi inerte — a diferença
crítica excede a amplitude de ranques em todos os blocos — e os contrastes a priori sem
poder para rejeitar com cinco folds, o teste de permutação é o controle que resta. A
figura mostra o observado contra o nulo, por braço.

**Ganho incremental da energia de ancoragem.** Responde à segunda metade da quarta
pergunta, e só é legível ao lado do seu controle negativo: um ganho que sobrevive ao
embaralhamento das colunas não é informação, é grau de liberdade.

**Predizibilidade comparada dos alvos.** Põe lado a lado a energia de ancoragem, que é
determinística, e a potência experimental, que carrega ruído de ensaio. A diferença entre
as duas é uma estimativa do teto que o ruído de rótulo impõe a qualquer modelo de QSAR.

Uso
---
    python scripts/pipeline/10b_figures_controls.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from egfr_qsar.modeling.compare import minimum_achievable_p
from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.io import ensure_dir, read_table, write_table
from egfr_qsar.utils.logging import configure_console, get_logger
from egfr_qsar.viz.figures import (
    incremental_gain,
    receptor_agreement,
    scrambling_null,
    target_predictability,
)
from egfr_qsar.viz.style import save_figure

logger = get_logger(__name__)


def incremental_frame(results_dir: Path) -> pd.DataFrame:
    """Consolida os resultados do experimento de ganho incremental.

    Parameters
    ----------
    results_dir : Path
        Diretório com um JSON por combinação e condição.

    Returns
    -------
    pandas.DataFrame
        Uma linha por combinação, com o ganho real e o do controle embaralhado.
    """
    registros: dict[tuple[str, str, str], dict[str, list[float]]] = {}
    for arquivo in results_dir.glob("*.json"):
        payload = json.loads(arquivo.read_text(encoding="utf-8"))
        chave = (payload["representation"], payload["model"], payload["scheme"])
        registros.setdefault(chave, {})[payload["condition"]] = [
            f["r2"] for f in payload["fold_metrics"]
        ]

    linhas = []
    for (rep, mod, esq), cond in sorted(registros.items()):
        if not {"sem_docking", "com_docking"} <= set(cond):
            continue
        base = float(np.mean(cond["sem_docking"]))
        com = float(np.mean(cond["com_docking"]))
        emb = float(np.mean(cond.get("docking_embaralhado", [np.nan])))
        linhas.append(
            {
                "representacao": rep,
                "modelo": mod,
                "esquema": esq,
                "r2_base": base,
                "r2_com": com,
                "r2_emb": emb,
                "ganho": com - base,
                "ganho_emb": emb - base,
            }
        )
    return pd.DataFrame(linhas)


def receptor_agreement_pairs(wide: pd.DataFrame) -> pd.DataFrame:
    """Correlação de postos entre os alvos de energia, par a par.

    Postos e não Pearson: o que interessa é se os receptores **ordenam** os ligantes da
    mesma forma, porque é a ordenação que uma triagem usa. Uma correlação linear alta com
    ordenações discordantes responderia a outra pergunta.

    Parameters
    ----------
    wide : pandas.DataFrame
        Tabela consolidada, com uma coluna ``dG_<PDB>`` por receptor.

    Returns
    -------
    pandas.DataFrame
        Uma linha por par de receptores.
    """
    colunas = [c for c in wide.columns if c.startswith("dG_")]
    dados = wide[colunas].dropna()
    correlacao = dados.corr(method="spearman")
    linhas: list[dict[str, object]] = []
    for i, primeiro in enumerate(colunas):
        for segundo in colunas[i + 1 :]:
            linhas.append(
                {
                    "receptor_a": primeiro.removeprefix("dG_"),
                    "receptor_b": segundo.removeprefix("dG_"),
                    "spearman": float(correlacao.loc[primeiro, segundo]),
                    "n_ligantes": int(len(dados)),
                }
            )
    return pd.DataFrame(linhas)


def scaffold_concentration(curated: pd.DataFrame, column: str = "murcko_scaffold") -> pd.DataFrame:
    """Quantos esqueletos são necessários para cobrir cada fração do conjunto.

    A premissa de que o conjunto é dominado por séries de análogos estava afirmada e
    ilustrada, mas não quantificada. Este é o número que justifica a partição por
    esqueleto: se metade dos compostos cabe em poucas centenas de esqueletos, a partição
    aleatória distribui análogos entre treino e teste.

    Parameters
    ----------
    curated : pandas.DataFrame
        Conjunto curado.
    column : str, optional
        Coluna do esqueleto.

    Returns
    -------
    pandas.DataFrame
        Uma linha por fração de cobertura, mais as estatísticas de cauda.
    """
    contagem = curated[column].value_counts()
    acumulado = contagem.cumsum() / contagem.sum()
    total_esqueletos = int(len(contagem))
    linhas: list[dict[str, object]] = []
    for fracao in (0.25, 0.50, 0.80):
        necessarios = int((acumulado < fracao).sum()) + 1
        linhas.append(
            {
                "fracao_de_compostos": fracao,
                "esqueletos_necessarios": necessarios,
                "fracao_de_esqueletos": round(necessarios / total_esqueletos, 4),
            }
        )
    frame = pd.DataFrame(linhas)
    frame.attrs["total_esqueletos"] = total_esqueletos
    frame["esqueletos_totais"] = total_esqueletos
    frame["esqueletos_unitarios"] = int((contagem == 1).sum())
    frame["maior_serie"] = int(contagem.iloc[0])
    return frame


def incremental_test(frame: pd.DataFrame) -> pd.DataFrame:
    """Testa, por esquema, o ganho real contra o ganho do controle embaralhado.

    O texto afirmava que as colunas embaralhadas "degradam o modelo de forma clara" sem
    reportar teste algum — uma afirmação inferencial sustentada por duas medianas. O par
    é naturalmente pareado, combinação a combinação, de modo que o teste de postos
    sinalizados se aplica diretamente.

    O piso de significância acompanha cada linha: com poucos pares o teste não tem como
    rejeitar, e essa limitação precisa viajar junto do valor-p em vez de ser descoberta
    por quem for reproduzir.

    Parameters
    ----------
    frame : pandas.DataFrame
        Tabela detalhada, com ``esquema``, ``ganho`` e ``ganho_emb``.

    Returns
    -------
    pandas.DataFrame
        Uma linha por esquema de partição.
    """
    from scipy.stats import wilcoxon

    linhas: list[dict[str, object]] = []
    for esquema, grupo in frame.groupby("esquema"):
        ganho = grupo["ganho"].to_numpy(dtype=float)
        embaralhado = grupo["ganho_emb"].to_numpy(dtype=float)
        n = len(ganho)
        piso = minimum_achievable_p(n)
        resultado = wilcoxon(ganho, embaralhado)
        linhas.append(
            {
                "esquema": str(esquema),
                "n_pares": n,
                "ganho_mediano": float(np.median(ganho)),
                "ganho_mediano_embaralhado": float(np.median(embaralhado)),
                "combinacoes_com_ganho": int((ganho > 0).sum()),
                "p_ganho_vs_embaralhado": float(resultado.pvalue),
                "p_minimo_alcancavel": piso,
                "teste_tem_poder": bool(piso <= 0.05),
            }
        )
    return pd.DataFrame(linhas)


def main() -> None:
    """Gera as figuras de controle."""
    configure_console()
    parser = argparse.ArgumentParser(description="Figuras dos controles do delineamento.")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tables_dir = Path(cfg.reporting["tables_dir"])
    figures_dir = ensure_dir(Path(cfg.reporting["figures_dir"]))
    geradas = 0

    caminho_scrambling = tables_dir / "controle_yscrambling.csv"
    if caminho_scrambling.is_file():
        frame = read_table(caminho_scrambling)
        save_figure(
            scrambling_null(frame),
            figures_dir / "controle_embaralhamento",
            sources=[caminho_scrambling],
            n_plotted=int(len(frame)),
            notes={
                "permutacoes": int(frame["n_permutacoes"].max()),
                "p_minimo_alcancavel": round(1.0 / (int(frame["n_permutacoes"].max()) + 1), 4),
                "leitura": "a barra é o nulo sob permutação (±3 desvios); o losango é o observado",
            },
        )
        geradas += 1
    else:
        logger.warning("Controle de embaralhamento ausente: %s", caminho_scrambling)

    diretorio_incremento = tables_dir / "incremento_docking"
    if diretorio_incremento.is_dir():
        frame = incremental_frame(diretorio_incremento)
        if not frame.empty:
            write_table(frame, tables_dir / "incremento_docking_detalhado.csv")
            write_table(
                incremental_test(frame), tables_dir / "incremento_docking_teste.csv"
            )
            save_figure(
                incremental_gain(frame),
                figures_dir / "incremento_ancoragem",
                sources=[tables_dir / "incremento_docking_detalhado.csv"],
                n_plotted=int(len(frame)),
                notes={
                    "ganho_mediano": round(float(frame["ganho"].median()), 4),
                    "ganho_mediano_embaralhado": round(float(frame["ganho_emb"].median()), 4),
                    "combinacoes_com_ganho": int((frame["ganho"] > 0).sum()),
                },
            )
            geradas += 1
    else:
        logger.warning("Resultados de ganho incremental ausentes: %s", diretorio_incremento)

    caminho_resumo = tables_dir / "cv_resultados_resumo.csv"
    if caminho_resumo.is_file():
        resumo = read_table(caminho_resumo)
        save_figure(
            target_predictability(resumo),
            figures_dir / "predizibilidade_alvos",
            sources=[caminho_resumo],
            n_plotted=int(resumo[resumo["metric"] == "r2"]["task"].nunique()),
            notes={"metrica": "r2", "agregacao": "melhor combinação por alvo e esquema"},
        )
        geradas += 1


    caminho_largo = tables_dir / "docking_scores_wide.parquet"
    if caminho_largo.is_file():
        largo = pd.read_parquet(caminho_largo)
        pares = receptor_agreement_pairs(largo)
        write_table(pares, tables_dir / "concordancia_receptores.csv")
        save_figure(
            receptor_agreement(pares),
            figures_dir / "concordancia_receptores",
            sources=[caminho_largo],
            n_plotted=int(len(pares)),
            notes={
                "metrica": "spearman",
                "rho_minimo": round(float(pares["spearman"].min()), 4),
                "rho_maximo": round(float(pares["spearman"].max()), 4),
                "leitura": "alta concordância indica alvos de ΔG redundantes entre si",
            },
        )
        geradas += 1
    else:
        logger.warning("Tabela de ancoragem ausente: %s", caminho_largo)

    caminho_curado = Path(cfg.curation["interim_output"])
    if caminho_curado.is_file():
        curado = read_table(caminho_curado)
        concentracao = scaffold_concentration(curado)
        write_table(concentracao, tables_dir / "concentracao_esqueletos.csv")
    else:
        logger.warning("Conjunto curado ausente: %s", caminho_curado)

    print(f"\n=== {geradas} figura(s) de controle gerada(s) em {figures_dir} ===")


if __name__ == "__main__":
    main()
