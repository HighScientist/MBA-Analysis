"""Estilo tipográfico e de cor das figuras, e o registro de proveniência.

A regra que governa este módulo vem antes de qualquer escolha estética:

> **Toda figura grava, ao lado de si, um ``<figura>.provenance.json``** com o caminho e
> o SHA-256 da fonte, o número de linhas lidas, o ``n`` efetivamente plotado depois de
> qualquer filtro, a data de geração e as versões das bibliotecas.

Sem isso, uma figura é uma afirmação sem evidência. Com isso, seis meses depois qualquer
pessoa — inclusive a banca — responde "de onde saiu esse número?" sem reabrir o notebook.

As demais convenções seguem o que periódicos da área exigem: largura fixa de coluna,
fonte de 7 a 9 pt **no arquivo final**, paleta segura para daltonismo e legível em tons
de cinza, texto vetorial de verdade (``pdf.fonttype = 42``) para que a editoração
consiga corrigir o que precisar.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from egfr_qsar.utils.environment import collect_versions
from egfr_qsar.utils.logging import get_logger

logger = get_logger(__name__)

__all__ = [
    "OKABE_ITO",
    "DIMENSION_COLORS",
    "MM_TO_INCH",
    "COLUMN_WIDTH_MM",
    "apply_style",
    "new_figure",
    "save_figure",
    "file_sha256",
]

#: Milímetros para polegadas — as larguras de periódico são especificadas em mm.
MM_TO_INCH: float = 1.0 / 25.4

#: Larguras de coluna aceitas pela maioria dos periódicos da área.
COLUMN_WIDTH_MM: dict[str, float] = {"single": 85.0, "onehalf": 114.0, "double": 174.0}

#: Paleta de Okabe–Ito: distinguível nas três formas de daltonismo mais comuns e
#: separável em tons de cinza. Nunca usar `jet` ou `rainbow`, que criam fronteiras
#: que não existem no dado.
OKABE_ITO: tuple[str, ...] = (
    "#0072B2",  # azul
    "#D55E00",  # vermelho-alaranjado
    "#009E73",  # verde-azulado
    "#CC79A7",  # rosa
    "#E69F00",  # laranja
    "#56B4E9",  # azul-claro
    "#F0E442",  # amarelo
    "#000000",  # preto
)

#: Cor fixa por dimensionalidade da representação, usada em todas as figuras para que
#: o leitor não precise reaprender o código de cor a cada painel.
DIMENSION_COLORS: dict[str, str] = {
    "1D": "#E69F00",
    "2D": "#0072B2",
    "3D": "#009E73",
    "FP": "#CC79A7",
    "deep": "#D55E00",
}


def apply_style() -> None:
    """Aplica os parâmetros globais de figura de publicação.

    Chamar mais de uma vez é inofensivo. Os tamanhos de fonte são os do **arquivo
    final**: desenhar em 10 polegadas e reduzir para 85 mm depois entrega rótulo
    ilegível, que é o erro mais comum em figura de artigo.
    """
    mpl.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "legend.frameon": False,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "lines.linewidth": 1.2,
            "lines.markersize": 3.5,
            # Fonte real embutida no PDF/EPS, não contorno: mantém o texto editável e
            # pesquisável, e é exigência de várias editoras.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.prop_cycle": mpl.cycler(color=list(OKABE_ITO)),
        }
    )


def new_figure(
    width: str | float = "single",
    height_mm: float | None = None,
    **kwargs: Any,
) -> tuple[Figure, Any]:
    """Cria uma figura já no tamanho final de publicação.

    Parameters
    ----------
    width : str | float, optional
        ``single`` (85 mm), ``onehalf`` (114 mm), ``double`` (174 mm) ou uma largura
        em milímetros.
    height_mm : float | None, optional
        Altura em milímetros. Se ``None``, usa a proporção áurea sobre a largura.
        O limite prático de um periódico é 230 mm.
    **kwargs
        Repassado a :func:`matplotlib.pyplot.subplots` (``nrows``, ``ncols``...).

    Returns
    -------
    tuple[matplotlib.figure.Figure, Any]
        Figura e eixos.
    """
    apply_style()
    width_mm = COLUMN_WIDTH_MM.get(str(width), float(width) if not isinstance(width, str) else 85.0)
    height = height_mm if height_mm is not None else width_mm / 1.618
    figure, axes = plt.subplots(figsize=(width_mm * MM_TO_INCH, height * MM_TO_INCH), **kwargs)
    return figure, axes


def file_sha256(path: str | Path) -> str:
    """Calcula o SHA-256 de um arquivo, em blocos.

    Parameters
    ----------
    path : str | Path
        Arquivo a resumir.

    Returns
    -------
    str
        Resumo hexadecimal, ou ``"arquivo-ausente"`` se o caminho não existir.
    """
    file = Path(path)
    if not file.is_file():
        return "arquivo-ausente"
    digest = hashlib.sha256()
    with file.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_figure(
    figure: Figure,
    path: str | Path,
    *,
    sources: list[str | Path] | None = None,
    n_plotted: int | None = None,
    notes: dict[str, Any] | None = None,
    formats: tuple[str, ...] = ("pdf", "png"),
) -> list[Path]:
    """Grava a figura nos formatos pedidos e o seu registro de proveniência.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figura pronta.
    path : str | Path
        Caminho sem extensão (ou com, que será ignorada).
    sources : list[str | Path] | None, optional
        Arquivos de dados que originaram a figura. Cada um entra no registro com
        SHA-256, tamanho e data de modificação.
    n_plotted : int | None, optional
        Número de observações efetivamente desenhadas, **depois** de qualquer filtro
        ou amostragem. É o número que um revisor pergunta primeiro.
    notes : dict | None, optional
        Informação adicional (limiares, semente de amostragem, parâmetros de UMAP).
    formats : tuple[str, ...], optional
        Formatos de saída. O PDF vai para o LaTeX; o PNG, para o DOCX e o vault.

    Returns
    -------
    list[Path]
        Arquivos gravados.
    """
    base = Path(path).with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for extension in formats:
        target = base.with_suffix(f".{extension}")
        figure.savefig(target)
        written.append(target)

    provenance: dict[str, Any] = {
        "figure": base.name,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_plotted": n_plotted,
        "sources": [],
        # As versões que importam para o resultado não são as do desenhista da figura, e
        # sim as de quem calculou o número plotado. `collect_versions` traz as duas.
        "software": collect_versions(),
        "notes": notes or {},
    }
    for source in sources or []:
        file = Path(source)
        provenance["sources"].append(
            {
                "path": str(file.resolve()),
                "sha256": file_sha256(file),
                "size_bytes": file.stat().st_size if file.is_file() else None,
                "modified_at": (
                    datetime.fromtimestamp(file.stat().st_mtime, tz=UTC).isoformat(
                        timespec="seconds"
                    )
                    if file.is_file()
                    else None
                ),
            }
        )

    provenance_path = base.with_suffix(".provenance.json")
    provenance_path.write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    written.append(provenance_path)
    logger.info("Figura gravada: %s (%s) + proveniência.", base.name, ", ".join(formats))
    plt.close(figure)
    return written
