"""Auditoria dos notebooks: toda célula que produz figura precisa exibi-la.

Uma célula que constrói uma figura e não a exibe **não falha**. Ela executa, não levanta
exceção, e deixa o notebook com uma célula silenciosa onde deveria haver um gráfico —
defeito que nenhum portão de execução pega, porque não há erro a pegar.

Esta checagem lê os notebooks gravados e cruza três coisas por célula:

* **produz figura?** — cria eixos do matplotlib, chama uma vista de ``viz.explore`` ou uma
  figura de ``viz.figures``;
* **exibe?** — termina em ``plt.show()``, em ``explore.show_interactive`` ou num
  ``display``;
* **tem saída gravada?** — quando o notebook foi executado com as saídas, uma célula que
  produz figura tem de ter saída de imagem.

O terceiro item é o que confirma, sobre o arquivo, que o autor vai ver o gráfico ao abrir
o notebook — e não apenas que a chamada está escrita.

Uso
---
    python scripts/reporting/check_notebooks.py [--require-outputs]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import nbformat as nbf

from egfr_qsar.utils.logging import configure_console, get_logger

logger = get_logger(__name__)

#: Chamadas que produzem uma figura do matplotlib.
_MATPLOTLIB = re.compile(
    r"plt\.subplots\(|"
    r"explore\.(?:potency_landscape|property_panel|property_correlation|scaffold_pareto|"
    r"representation_profile|fingerprint_bit_frequency|neighbourhood_agreement|"
    r"performance_heatmap|fold_variability|rank_stability|receptor_agreement|"
    r"energy_vs_potency)\(|"
    r"(?:curation_funnel|activity_distribution|chemical_space|performance_dotplot|"
    r"split_scheme_effect|critical_difference_diagram|docking_vs_activity|"
    r"docking_distributions|classic_vs_deep|receptor_agreement|scrambling_null|"
    r"incremental_gain|target_predictability)\("
)

#: Chamadas que produzem uma figura do Plotly.
_PLOTLY = re.compile(
    r"explore\.(?:chemical_space_interactive|scheme_scatter_interactive|"
    r"screening_landscape)\(|px\.[a-z_]+\("
)

#: Formas de exibir.
_MOSTRA_MPL = re.compile(r"plt\.show\(\)")
_MOSTRA_PLOTLY = re.compile(r"explore\.show_interactive\(|\.show\(\)")


def audit_notebook(path: Path, *, require_outputs: bool) -> list[str]:
    """Audita um notebook e devolve uma descrição por problema encontrado."""
    notebook = nbf.read(str(path), as_version=4)
    problemas: list[str] = []
    for numero, celula in enumerate(notebook.cells, start=1):
        if celula.cell_type != "code":
            continue
        fonte = celula.source
        # Comentário não conta como chamada: o cabeçalho menciona `show_interactive` em
        # prosa, e contá-lo daria a célula como resolvida sem que nada seja exibido.
        codigo = "\n".join(
            linha.split("#", 1)[0] for linha in fonte.splitlines()
        )

        faz_mpl = bool(_MATPLOTLIB.search(codigo))
        faz_plotly = bool(_PLOTLY.search(codigo))
        if not (faz_mpl or faz_plotly):
            continue

        if faz_mpl and not _MOSTRA_MPL.search(codigo):
            problemas.append(
                f"célula {numero}: constrói figura do matplotlib e não chama plt.show()"
            )
        if faz_plotly and not _MOSTRA_PLOTLY.search(codigo):
            problemas.append(
                f"célula {numero}: constrói figura do Plotly e não a exibe"
            )

        if require_outputs:
            tipos: set[str] = set()
            for saida in celula.get("outputs", []):
                if saida.output_type in ("display_data", "execute_result"):
                    tipos.update(saida.get("data", {}))
                elif saida.output_type == "error":
                    problemas.append(
                        f"célula {numero}: saída de erro gravada "
                        f"({saida.get('ename', '?')})"
                    )
            tem_imagem = any(t.startswith("image/") for t in tipos)
            tem_plotly = any(t.startswith("application/vnd.plotly") for t in tipos)
            if faz_mpl and not tem_imagem:
                problemas.append(
                    f"célula {numero}: produz figura e não tem saída de imagem gravada"
                )
            if faz_plotly:
                # As duas saídas, e por motivos diferentes. O tipo MIME nativo do Plotly é
                # renderizado offline pelo JupyterLab e pelo VS Code; o PNG é o que aparece
                # em visualizador que não conhece esse tipo. Faltando o primeiro, o gráfico
                # deixa de ser interativo; faltando o segundo, some em metade dos leitores.
                if not tem_plotly:
                    problemas.append(
                        f"célula {numero}: figura do Plotly sem o tipo MIME nativo gravado "
                        "— o renderizador provavelmente está em notebook_connected, que "
                        "grava HTML dependente de CDN"
                    )
                if not tem_imagem:
                    problemas.append(
                        f"célula {numero}: figura do Plotly sem PNG de recuo gravado"
                    )
    return problemas


def main() -> int:
    """Audita todos os notebooks e devolve a quantidade de problemas."""
    configure_console()
    parser = argparse.ArgumentParser(description="Auditoria de exibição nos notebooks.")
    parser.add_argument("--directory", default="notebooks")
    parser.add_argument(
        "--require-outputs",
        action="store_true",
        help="exige saída de imagem gravada em cada célula que produz figura",
    )
    args = parser.parse_args()

    caminhos = sorted(Path(args.directory).glob("*.ipynb"))
    if not caminhos:
        logger.error("Nenhum notebook em %s.", args.directory)
        return 1

    total = 0
    for caminho in caminhos:
        problemas = audit_notebook(caminho, require_outputs=args.require_outputs)
        total += len(problemas)
        if problemas:
            print(f"\n=== {caminho.name}: {len(problemas)} problema(s) ===")
            for problema in problemas:
                print(f"  {problema}")

    if total:
        print(f"\n=== {total} problema(s) em {len(caminhos)} notebooks ===")
        return total
    print(f"=== {len(caminhos)} notebooks: toda figura é exibida ===")
    return 0


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
