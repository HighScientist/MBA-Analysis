"""Preparação de receptores de EGFR para docking com AutoDock-GPU.

O preparo do receptor é a etapa em que erros silenciosos são mais caros: um sítio
deslocado, uma cadeia errada ou uma água estrutural removida sem critério mudam o
resultado de dezenas de milhares de dockings sem produzir nenhuma mensagem de erro.
Por isso cada decisão aqui é explícita e registrada em um manifesto JSON por receptor.

Protocolo, por estrutura:

1. **Seleção de cadeia.** Fica a cadeia que contém o ligante cristalográfico. Em
   estruturas com mais de uma cópia da unidade assimétrica, dockar contra as duas
   duplicaria o custo sem acrescentar informação.
2. **Remoção de solvente e íons não estruturais.** Águas, glicerol, sulfato, fosfato e
   demais aditivos de cristalização saem. Não há água estrutural conservada e
   documentada no sítio ATP do EGFR que justifique retenção.
3. **Ligante cristalográfico.** Extraído com ordens de ligação recuperadas do modelo
   ideal do RCSB — o PDB não carrega ordem de ligação, e inferi-la por geometria erra
   em anéis e grupos conjugados. Serve de referência para o redocking e define o centro
   da caixa de grade.
4. **Protonação e tipagem.** Delegadas ao ``mk_prepare_receptor`` do Meeko, que aplica
   modelos de resíduo e escreve o PDBQT e o arquivo de parâmetros do AutoGrid.
"""

from __future__ import annotations

import json
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = ["ReceptorPreparation", "prepare_receptor", "SOLVENT_RESNAMES"]

#: Heteroátomos de cristalização removidos por padrão.
SOLVENT_RESNAMES: frozenset[str] = frozenset(
    {
        "HOH",
        "WAT",
        "DOD",  # água
        "GOL",
        "EDO",
        "PEG",
        "PG4",
        "MPD",
        "DMS",  # crioprotetores e solventes
        "SO4",
        "PO4",
        "ACT",
        "FMT",
        "CL",
        "NA",  # íons e aditivos de tampão
        "K",
        "MG",
        "CA",
        "ZN",
        "IOD",
        "BR",
        "TRS",
        "EPE",
        "MES",
        "IMD",
        "NH4",
        "ACY",
    }
)


@dataclass(frozen=True)
class ReceptorPreparation:
    """Resultado do preparo de um receptor.

    Parameters
    ----------
    pdb_id : str
        Código PDB da estrutura.
    chain : str
        Cadeia retida.
    receptor_pdbqt : Path
        PDBQT do receptor rígido.
    gpf : Path
        Arquivo de parâmetros do AutoGrid.
    ligand_sdf : Path
        Ligante cristalográfico com ordens de ligação corretas e coordenadas do cristal.
    box_center : tuple[float, float, float]
        Centro da caixa de grade, em ångström.
    box_size : tuple[float, float, float]
        Aresta da caixa, em ångström.
    n_protein_atoms : int
        Átomos de proteína retidos.
    n_removed_het : int
        Heteroátomos removidos.
    """

    pdb_id: str
    chain: str
    receptor_pdbqt: Path
    gpf: Path
    ligand_sdf: Path
    box_center: tuple[float, float, float]
    box_size: tuple[float, float, float]
    n_protein_atoms: int
    n_removed_het: int


def _fetch_ligand_template(resname: str, cache_dir: Path) -> Any | None:  # noqa: ANN401
    """Baixa o modelo ideal de um ligante do RCSB, para recuperar ordens de ligação."""
    from rdkit import Chem

    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{resname}_ideal.sdf"
    if not path.is_file():
        url = f"https://files.rcsb.org/ligands/download/{resname}_ideal.sdf"
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                path.write_bytes(response.read())
        except Exception as exc:  # noqa: BLE001 — rede é falível e a falha é recuperável
            logger.warning("Não foi possível baixar o modelo ideal de %s: %s", resname, exc)
            return None
    supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)
    return next(iter(supplier), None)


def _split_pdb(pdb_path: Path, ligand_resname: str) -> tuple[list[str], list[str], str, int]:
    """Separa as linhas do PDB em proteína e ligante, escolhendo a cadeia do ligante.

    Returns
    -------
    tuple
        ``(linhas_proteina, linhas_ligante, cadeia, heteroatomos_removidos)``.

    Raises
    ------
    ValueError
        Se o ligante não for encontrado na estrutura.
    """
    lines = pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines()

    ligand_chains = [
        line[21]
        for line in lines
        if line.startswith("HETATM") and line[17:20].strip() == ligand_resname
    ]
    if not ligand_chains:
        raise ValueError(f"Ligante '{ligand_resname}' não encontrado em {pdb_path.name}.")
    chain = max(set(ligand_chains), key=ligand_chains.count)

    protein: list[str] = []
    ligand: list[str] = []
    removed = 0
    for line in lines:
        if not line.startswith(("ATOM", "HETATM")):
            continue
        resname = line[17:20].strip()
        line_chain = line[21]
        # Confôrmeros alternativos: fica o A (ou o sem rótulo), como é convenção.
        # O rótulo é apagado da coluna 17 depois de escolhido — mantê-lo faz o Meeko
        # recusar a estrutura por ambiguidade que nós já resolvemos aqui.
        altloc = line[16]
        if altloc not in (" ", "A"):
            continue
        line = line[:16] + " " + line[17:]
        if line.startswith("HETATM") and resname == ligand_resname:
            if line_chain == chain:
                ligand.append(line)
            continue
        if line.startswith("HETATM"):
            removed += 1
            continue
        if line_chain == chain:
            protein.append(line)

    return protein, ligand, chain, removed


def prepare_receptor(
    pdb_path: str | Path,
    *,
    pdb_id: str,
    ligand_resname: str,
    output_dir: str | Path,
    box_size: tuple[float, float, float] = (22.5, 22.5, 22.5),
    mk_prepare_receptor: str = "mk_prepare_receptor",
) -> ReceptorPreparation:
    """Prepara um receptor para AutoDock-GPU a partir de um arquivo PDB.

    Parameters
    ----------
    pdb_path : str | Path
        PDB baixado do RCSB.
    pdb_id : str
        Código da estrutura, usado para nomear os artefatos.
    ligand_resname : str
        Código de três letras do ligante cristalográfico.
    output_dir : str | Path
        Diretório de saída.
    box_size : tuple, optional
        Aresta da caixa de grade em ångström, nas três direções.
    mk_prepare_receptor : str, optional
        Caminho do executável do Meeko.

    Returns
    -------
    ReceptorPreparation
        Caminhos e metadados dos artefatos gerados.

    Raises
    ------
    RuntimeError
        Se o Meeko falhar ao preparar o receptor.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    pdb_path = Path(pdb_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    protein_lines, ligand_lines, chain, n_removed = _split_pdb(pdb_path, ligand_resname)
    logger.info(
        "%s: cadeia %s com %d átomos de proteína; %d heteroátomos de cristalização removidos.",
        pdb_id,
        chain,
        len(protein_lines),
        n_removed,
    )

    protein_pdb = out_dir / f"{pdb_id}_protein.pdb"
    protein_pdb.write_text("\n".join(protein_lines) + "\nEND\n", encoding="utf-8")

    # --- ligante cristalográfico, com ordens de ligação recuperadas ---
    ligand_block = "\n".join(ligand_lines) + "\nEND\n"
    ligand_mol = Chem.MolFromPDBBlock(ligand_block, removeHs=False, sanitize=False)
    if ligand_mol is None:
        raise RuntimeError(f"Não foi possível ler o ligante {ligand_resname} de {pdb_id}.")

    template = _fetch_ligand_template(ligand_resname, out_dir / "_ligand_templates")
    if template is not None:
        try:
            ligand_mol = AllChem.AssignBondOrdersFromTemplate(
                Chem.RemoveHs(template), Chem.RemoveHs(ligand_mol, sanitize=False)
            )
        except Exception as exc:  # noqa: BLE001 — ocupação parcial no cristal quebra o casamento
            logger.warning(
                "%s: ordens de ligação do ligante não recuperadas do modelo ideal (%s). "
                "A geometria do cristal foi mantida.",
                pdb_id,
                exc,
            )
    Chem.SanitizeMol(ligand_mol, catchErrors=True)
    ligand_sdf = out_dir / f"{pdb_id}_crystal_ligand.sdf"
    with Chem.SDWriter(str(ligand_sdf)) as writer:
        ligand_mol.SetProp("_Name", f"{pdb_id}_{ligand_resname}")
        writer.write(ligand_mol)

    coords = np.asarray(ligand_mol.GetConformer().GetPositions()).mean(axis=0)
    center: tuple[float, float, float] = (float(coords[0]), float(coords[1]), float(coords[2]))
    logger.info("%s: centro da caixa em (%.2f, %.2f, %.2f) Å.", pdb_id, *center)

    # --- PDBQT e GPF via Meeko ---
    basename = out_dir / pdb_id
    command = [
        mk_prepare_receptor,
        "--read_pdb",
        str(protein_pdb),
        "-o",
        str(basename),
        "-p",
        "-g",
        "--box_center",
        f"{center[0]:.3f}",
        f"{center[1]:.3f}",
        f"{center[2]:.3f}",
        "--box_size",
        f"{box_size[0]:.2f}",
        f"{box_size[1]:.2f}",
        f"{box_size[2]:.2f}",
        "--allow_bad_res",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"mk_prepare_receptor falhou para {pdb_id} (código {result.returncode}).\n"
            f"stdout: {result.stdout[-2000:]}\nstderr: {result.stderr[-2000:]}"
        )

    receptor_pdbqt = basename.with_suffix(".pdbqt")
    gpf = basename.with_suffix(".gpf")
    for artifact in (receptor_pdbqt, gpf):
        if not artifact.is_file():
            raise RuntimeError(f"Artefato esperado não foi gerado: {artifact}")

    prep = ReceptorPreparation(
        pdb_id=pdb_id,
        chain=chain,
        receptor_pdbqt=receptor_pdbqt,
        gpf=gpf,
        ligand_sdf=ligand_sdf,
        box_center=center,
        box_size=box_size,
        n_protein_atoms=len(protein_lines),
        n_removed_het=n_removed,
    )
    manifest = out_dir / f"{pdb_id}_preparation.json"
    manifest.write_text(
        json.dumps(
            {
                "pdb_id": pdb_id,
                "chain": chain,
                "ligand_resname": ligand_resname,
                "box_center": list(center),
                "box_size": list(box_size),
                "n_protein_atoms": len(protein_lines),
                "n_removed_heteroatoms": n_removed,
                "receptor_pdbqt": str(receptor_pdbqt),
                "gpf": str(gpf),
                "crystal_ligand_sdf": str(ligand_sdf),
                "bond_orders_from_template": template is not None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return prep
