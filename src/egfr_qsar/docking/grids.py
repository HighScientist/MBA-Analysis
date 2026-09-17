"""Geração dos mapas de grade do AutoGrid para o AutoDock-GPU.

O AutoDock-GPU não calcula energia de interação átomo a átomo em tempo de execução:
ele interpola mapas de grade pré-calculados, um por tipo de átomo do ligante. Isso é o
que torna a triagem de milhares de ligantes viável, e traz duas consequências práticas:

1. **Os tipos de átomo precisam ser declarados antes.** Um ligante que traga um tipo
   sem mapa é rejeitado pelo AutoDock-GPU. Por isso a lista de tipos é derivada do
   inventário real do conjunto de ligantes, não copiada de um exemplo.
2. **Tipos sem parâmetro no AutoDock 4.2 não podem ser dockados.** Boro, selênio e
   silício estão nessa situação. Compostos que os contenham são excluídos do docking
   com contagem registrada — não silenciosamente ignorados, que é o que aconteceria se
   confiássemos apenas na taxa de sucesso do lote.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = [
    "AUTODOCK4_LIGAND_TYPES",
    "UNSUPPORTED_ELEMENTS",
    "restrict_gpf_ligand_types",
    "run_autogrid",
    "to_wsl_path",
]

#: Tipos de átomo de ligante suportados pelo campo de força AutoDock 4.2 e cobertos
#: pelo inventário de elementos do conjunto de inibidores de EGFR.
AUTODOCK4_LIGAND_TYPES: tuple[str, ...] = (
    "HD",  # hidrogênio polar (doador de ligação de hidrogênio)
    "C",  # carbono alifático
    "A",  # carbono aromático
    "N",  # nitrogênio não aceitador
    "NA",  # nitrogênio aceitador de ligação de hidrogênio
    "OA",  # oxigênio aceitador
    "SA",  # enxofre aceitador
    "S",  # enxofre não aceitador
    "F",
    "P",
    "Cl",
    "Br",
    "I",
)

#: Elementos sem parametrização utilizável no AutoDock 4.2.
UNSUPPORTED_ELEMENTS: frozenset[str] = frozenset({"B", "Se", "Si", "As", "Te"})


def to_wsl_path(path: str | Path) -> str:
    r"""Converte um caminho do Windows para a forma vista pelo WSL.

    Parameters
    ----------
    path : str | Path
        Caminho absoluto do Windows (``C:\\Users\\...``).

    Returns
    -------
    str
        Caminho equivalente sob ``/mnt/<letra>/``.
    """
    resolved = Path(path).resolve()
    drive = resolved.drive.rstrip(":").lower()
    rest = str(resolved)[len(resolved.drive) :].replace("\\", "/")
    return f"/mnt/{drive}{rest}"


def restrict_gpf_ligand_types(
    gpf_path: str | Path, types: tuple[str, ...] = AUTODOCK4_LIGAND_TYPES
) -> list[str]:
    """Reescreve um GPF para declarar exatamente ``types`` como tipos de ligante.

    O Meeko gera o GPF com uma lista generosa de tipos, incluindo alguns que o AutoGrid
    não reconhece — e o AutoGrid aborta quando o número de linhas ``map`` não bate com o
    número de tipos que ele conseguiu interpretar, depois de já ter escrito parte dos
    mapas. Alinhar as duas listas antes de rodar evita esse meio-termo.

    Parameters
    ----------
    gpf_path : str | Path
        Arquivo de parâmetros gerado pelo Meeko. É reescrito no lugar.
    types : tuple[str, ...], optional
        Tipos de átomo a declarar.

    Returns
    -------
    list[str]
        Tipos efetivamente escritos.

    Raises
    ------
    ValueError
        Se o GPF não tiver a linha ``ligand_types``.
    """
    path = Path(gpf_path)
    lines = path.read_text(encoding="utf-8").splitlines()
    stem = path.stem

    if not any(line.startswith("ligand_types") for line in lines):
        raise ValueError(f"GPF sem linha 'ligand_types': {path}")

    out: list[str] = []
    maps_written = False
    for line in lines:
        if line.startswith("ligand_types"):
            out.append("ligand_types " + " ".join(types))
            continue
        if re.match(r"^map\s", line):
            if not maps_written:
                out.extend(f"map {stem}.{t}.map" for t in types)
                maps_written = True
            continue
        out.append(line)

    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    logger.info("GPF %s ajustado para %d tipos de ligante.", path.name, len(types))
    return list(types)


def run_autogrid(
    gpf_path: str | Path,
    *,
    wsl_distro: str = "Ubuntu-24.04",
    autogrid_bin: str = "~/alchemia-dock/bin/autogrid4",
    timeout: int = 3600,
) -> Path:
    """Executa o AutoGrid sobre um GPF, dentro do WSL, e devolve o arquivo ``.fld``.

    Parameters
    ----------
    gpf_path : str | Path
        Arquivo de parâmetros do AutoGrid.
    wsl_distro : str, optional
        Distribuição WSL onde os binários foram compilados.
    autogrid_bin : str, optional
        Caminho do executável dentro do WSL.
    timeout : int, optional
        Tempo máximo, em segundos.

    Returns
    -------
    Path
        Caminho (no Windows) do arquivo ``.maps.fld`` gerado.

    Raises
    ------
    RuntimeError
        Se o AutoGrid falhar ou não produzir o ``.fld``.
    """
    gpf = Path(gpf_path).resolve()
    workdir = to_wsl_path(gpf.parent)
    stem = gpf.stem
    command = f"cd '{workdir}' && {autogrid_bin} -p {gpf.name} -l {stem}.glg"
    result = subprocess.run(
        ["wsl", "-d", wsl_distro, "-e", "bash", "-lc", command],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    fld = gpf.with_name(f"{stem}.maps.fld")
    glg = gpf.with_name(f"{stem}.glg")
    log_tail = glg.read_text(encoding="utf-8", errors="ignore")[-1500:] if glg.is_file() else ""

    if result.returncode != 0 or "ERROR" in log_tail:
        raise RuntimeError(
            f"AutoGrid falhou para {stem} (código {result.returncode}).\n"
            f"stdout: {result.stdout[-800:]}\nlog: {log_tail[-800:]}"
        )
    if not fld.is_file():
        raise RuntimeError(f"AutoGrid não produziu {fld}.")

    n_maps = len(list(gpf.parent.glob(f"{stem}.*.map")))
    logger.info("AutoGrid concluído para %s: %d mapas + %s.", stem, n_maps, fld.name)
    return fld
