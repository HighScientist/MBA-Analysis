"""Execução do AutoDock-GPU em lote e leitura dos resultados.

O AutoDock-GPU roda no WSL (binário compilado para ``sm_120``) e é chamado em **modo
lote**: um arquivo de lista declara o campo de grade uma vez e enumera os ligantes,
de modo que os mapas são carregados na GPU uma só vez para centenas de ligantes. Chamar
o executável por ligante desperdiça a maior parte do tempo em carregar mapa.

Sobre qual número reportar como ΔG: o AutoDock-GPU imprime no console uma linha
``best inter + intra`` que **não é** a energia livre de ligação — é a soma usada pelo
critério de parada automática. O valor da função de escore do AutoDock 4.2, que é o que
a literatura chama de ΔG estimado, é o ``free_NRG_binding`` do XML (equivalente a
``Estimated Free Energy of Binding`` no DLG). Confundir os dois desloca a escala inteira
em vários kcal/mol.
"""

from __future__ import annotations

import re
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from egfr_qsar.docking.grids import to_wsl_path
from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = [
    "DockingResult",
    "collect_results",
    "parse_dlg_poses",
    "parse_xml",
    "pdbqt_to_pdb_block",
    "pose_rmsd",
    "run_autodock_gpu",
    "write_filelist",
]


@dataclass(frozen=True)
class DockingResult:
    """Resultado de docking de um ligante contra um receptor."""

    ligand_id: str
    receptor_id: str
    best_energy: float
    mean_energy: float
    std_energy: float
    n_runs: int
    best_run: int


def write_filelist(
    fld_path: str | Path,
    ligands: list[tuple[str, str | Path]],
    output: str | Path,
) -> Path:
    """Escreve o arquivo de lista consumido por ``--filelist``.

    Parameters
    ----------
    fld_path : str | Path
        Arquivo ``.maps.fld`` do receptor.
    ligands : list[tuple[str, str | Path]]
        Pares ``(identificador, caminho_do_pdbqt)``.
    output : str | Path
        Caminho do arquivo de lista a escrever.

    Returns
    -------
    Path
        Caminho escrito.
    """
    lines = [to_wsl_path(fld_path)]
    for ligand_id, pdbqt in ligands:
        lines.append(to_wsl_path(pdbqt))
        lines.append(ligand_id)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_autodock_gpu(
    filelist: str | Path,
    *,
    output_dir: str | Path,
    nrun: int = 20,
    heuristics: bool = True,
    wsl_distro: str = "Ubuntu-24.04",
    binary: str = "~/alchemia-dock/bin/autodock_gpu_128wi",
    timeout: int = 21600,
) -> subprocess.CompletedProcess[str]:
    """Executa o AutoDock-GPU sobre um arquivo de lista.

    Parameters
    ----------
    filelist : str | Path
        Arquivo produzido por :func:`write_filelist`.
    output_dir : str | Path
        Diretório onde os ``.dlg``/``.xml`` são gravados.
    nrun : int, optional
        Corridas independentes de algoritmo genético lamarckiano por ligante.
    heuristics : bool, optional
        Deixa o próprio AutoDock-GPU escolher o número de avaliações a partir do
        número de torções do ligante — o comportamento recomendado pelos autores.
    wsl_distro : str, optional
        Distribuição WSL.
    binary : str, optional
        Caminho do executável dentro do WSL.
    timeout : int, optional
        Tempo máximo do lote, em segundos.

    Returns
    -------
    subprocess.CompletedProcess
        Processo concluído, para inspeção de saída.

    Raises
    ------
    RuntimeError
        Se o AutoDock-GPU terminar com código diferente de zero.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    command = (
        "export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH && "
        f"cd '{to_wsl_path(out_dir)}' && "
        f"{binary} --filelist '{to_wsl_path(filelist)}' --nrun {nrun} "
        f"--heuristics {1 if heuristics else 0} --xmloutput 1"
    )
    result = subprocess.run(
        ["wsl", "-d", wsl_distro, "-e", "bash", "-lc", command],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"AutoDock-GPU falhou (código {result.returncode}).\n"
            f"stdout: {result.stdout[-1500:]}\nstderr: {result.stderr[-1500:]}"
        )
    return result


def parse_xml(xml_path: str | Path, receptor_id: str) -> DockingResult | None:
    """Extrai as energias de ligação do XML de um ligante.

    Parameters
    ----------
    xml_path : str | Path
        Arquivo ``.xml`` escrito pelo AutoDock-GPU.
    receptor_id : str
        Identificador do receptor, para compor o resultado.

    Returns
    -------
    DockingResult | None
        Resultado agregado, ou ``None`` se o XML não tiver corridas utilizáveis.
    """
    path = Path(xml_path)
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        logger.warning("XML de docking ilegível (%s): %s", path.name, exc)
        return None

    energies: list[float] = []
    run_ids: list[int] = []
    for run in root.iterfind(".//run"):
        node = run.find("free_NRG_binding")
        if node is None or node.text is None:
            continue
        try:
            energies.append(float(node.text.strip()))
            run_ids.append(int(run.get("id", "0")))
        except ValueError:
            continue

    if not energies:
        return None

    array = np.asarray(energies, dtype=float)
    best_position = int(np.argmin(array))
    return DockingResult(
        ligand_id=path.stem,
        receptor_id=receptor_id,
        best_energy=float(array[best_position]),
        mean_energy=float(array.mean()),
        std_energy=float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        n_runs=len(array),
        best_run=run_ids[best_position],
    )


def parse_dlg_poses(dlg_path: str | Path) -> list[tuple[float, str]]:
    """Extrai as poses ancoradas de um DLG como blocos PDBQT.

    Parameters
    ----------
    dlg_path : str | Path
        Arquivo ``.dlg``.

    Returns
    -------
    list[tuple[float, str]]
        Pares ``(energia_livre_de_ligacao, bloco_pdbqt)``, na ordem do arquivo.
    """
    text = Path(dlg_path).read_text(encoding="utf-8", errors="ignore")
    poses: list[tuple[float, str]] = []
    energy_pattern = re.compile(r"Estimated Free Energy of Binding\s*=\s*([-+0-9.]+)")

    for block in text.split("DOCKED: MODEL")[1:]:
        match = energy_pattern.search(block)
        if match is None:
            continue
        lines = []
        for raw in block.splitlines():
            if not raw.startswith("DOCKED: "):
                continue
            line = raw[len("DOCKED: ") :]
            if line.startswith(
                (
                    "ATOM",
                    "HETATM",
                    "ROOT",
                    "ENDROOT",
                    "BRANCH",
                    "ENDBRANCH",
                    "TORSDOF",
                    "TER",
                    "ENDMDL",
                )
            ):
                lines.append(line)
        if lines:
            poses.append((float(match.group(1)), "\n".join(lines)))
    return poses


#: Tradução dos tipos de átomo do AutoDock para símbolos de elemento reais.
#: O PDBQT guarda o tipo do campo de força nas colunas 78-79, e não o elemento: um
#: carbono aromático é ``A``, um oxigênio aceitador é ``OA``, um hidrogênio polar é
#: ``HD``. Passar isso direto para um leitor de PDB faz o RDKit abortar procurando um
#: elemento "A" na tabela periódica.
_AUTODOCK_TYPE_TO_ELEMENT: dict[str, str] = {
    "A": "C",
    "C": "C",
    "N": "N",
    "NA": "N",
    "NS": "N",
    "OA": "O",
    "O": "O",
    "OS": "O",
    "SA": "S",
    "S": "S",
    "HD": "H",
    "H": "H",
    "F": "F",
    "P": "P",
    "Cl": "Cl",
    "CL": "Cl",
    "Br": "Br",
    "BR": "Br",
    "I": "I",
    "Mg": "Mg",
    "Ca": "Ca",
    "Mn": "Mn",
    "Fe": "Fe",
    "Zn": "Zn",
}


def pdbqt_to_pdb_block(pdbqt: str, *, keep_hydrogens: bool = False) -> str:
    """Converte um bloco PDBQT em PDB com o campo de elemento correto.

    Parameters
    ----------
    pdbqt : str
        Texto do PDBQT (linhas ``ATOM``/``HETATM`` e palavras-chave de torção).
    keep_hydrogens : bool, optional
        Se ``False`` (padrão), os hidrogênios polares do PDBQT são descartados aqui.
        Descartá-los na leitura, e não depois, é necessário porque o bloco precisa ser
        lido sem sanitização — sem sanitizar, ``removeHs`` do RDKit não remove nada, e
        a contagem de átomos deixa de bater com a referência cristalográfica, que é
        apenas de átomos pesados.

    Returns
    -------
    str
        Bloco PDB contendo apenas coordenadas, com as colunas 77-78 preenchidas com o
        símbolo do elemento e as cargas parciais removidas.
    """
    lines: list[str] = []
    serial = 0
    for line in pdbqt.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        autodock_type = line[77:79].strip() if len(line) > 77 else ""
        element = _AUTODOCK_TYPE_TO_ELEMENT.get(
            autodock_type, _AUTODOCK_TYPE_TO_ELEMENT.get(autodock_type.capitalize(), "C")
        )
        if element == "H" and not keep_hydrogens:
            continue
        serial += 1
        # Ocupação e fator de temperatura são reescritos: o PDBQT usa essas colunas
        # para outra coisa, e um leitor de PDB as interpreta literalmente.
        lines.append(f"{line[:6]}{serial:5d}{line[11:54]}  1.00  0.00          {element:>2}")
    return "\n".join(lines) + "\nEND\n"


def pose_rmsd(pose_pdbqt: str, reference_sdf: str | Path) -> float:
    """Calcula o RMSD entre uma pose ancorada e a pose cristalográfica de referência.

    O RMSD é calculado com correção de simetria (``GetBestRMS``): sem isso, um anel
    fenila girado em 180° — quimicamente idêntico — produziria um RMSD artificialmente
    alto e uma pose correta seria classificada como errada.

    Parameters
    ----------
    pose_pdbqt : str
        Bloco PDBQT da pose ancorada.
    reference_sdf : str | Path
        SDF do ligante cristalográfico.

    Returns
    -------
    float
        RMSD em ångström, ou NaN se as estruturas não forem comparáveis.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolAlign

    reference = next(
        iter(Chem.SDMolSupplier(str(reference_sdf), removeHs=True, sanitize=True)), None
    )
    if reference is None:
        return float("nan")

    # O PDBQT não carrega ordem de ligação; lê-se como PDB e recupera-se a partir do
    # referencial cristalográfico, que é a mesma molécula.
    pdb_block = pdbqt_to_pdb_block(pose_pdbqt)
    pose = Chem.MolFromPDBBlock(pdb_block, removeHs=True, sanitize=False)
    if pose is None:
        return float("nan")
    try:
        pose = AllChem.AssignBondOrdersFromTemplate(reference, pose)
        return float(rdMolAlign.GetBestRMS(pose, reference))
    except Exception as exc:  # noqa: BLE001 — casamento de subestrutura pode falhar
        logger.debug("RMSD não calculável: %s", exc)
        return float("nan")


def collect_results(
    output_dir: str | Path, receptor_id: str, ligand_ids: list[str] | None = None
) -> pd.DataFrame:
    """Reúne os XML de um diretório de saída em uma tabela de resultados.

    Parameters
    ----------
    output_dir : str | Path
        Diretório com os ``.xml`` gerados.
    receptor_id : str
        Identificador do receptor.
    ligand_ids : list[str] | None, optional
        Se dado, restringe a leitura a estes identificadores e reporta os ausentes.

    Returns
    -------
    pandas.DataFrame
        Uma linha por ligante com ΔG melhor, médio e desvio entre corridas.
    """
    directory = Path(output_dir)
    paths = (
        [directory / f"{lid}.xml" for lid in ligand_ids]
        if ligand_ids is not None
        else sorted(directory.glob("*.xml"))
    )
    rows: list[dict[str, object]] = []
    missing = 0
    for path in paths:
        if not path.is_file():
            missing += 1
            continue
        result = parse_xml(path, receptor_id)
        if result is None:
            missing += 1
            continue
        rows.append(
            {
                "inchikey": result.ligand_id,
                "receptor_id": result.receptor_id,
                "docking_energy": result.best_energy,
                "docking_energy_mean": result.mean_energy,
                "docking_energy_std": result.std_energy,
                "n_runs": result.n_runs,
                "best_run": result.best_run,
            }
        )
    if missing:
        logger.warning("%s: %d ligantes sem resultado de docking utilizável.", receptor_id, missing)
    return pd.DataFrame(rows)
