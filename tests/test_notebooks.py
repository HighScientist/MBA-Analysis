"""Testes da auditoria de exibição dos notebooks.

A auditoria existe porque uma célula que constrói figura e não a exibe **não falha**: ela
executa, não levanta exceção, e deixa o notebook com uma célula silenciosa onde deveria
haver um gráfico. O portão de execução não pega, porque não há erro a pegar.

Testa-se aqui a lógica de detecção sobre notebooks sintéticos, e não os notebooks reais:
estes dependem dos artefatos do pipeline e demoram minutos para executar.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import nbformat as nbf
import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "reporting" / "check_notebooks.py"


def _load() -> ModuleType:
    """Carrega o auditor como módulo."""
    spec = importlib.util.spec_from_file_location("check_notebooks", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def auditor() -> ModuleType:
    """Módulo do auditor, carregado uma vez."""
    return _load()


def _notebook(path: Path, source: str, outputs: list[dict] | None = None) -> Path:
    """Grava um notebook de uma célula, com as saídas dadas."""
    notebook = nbf.v4.new_notebook()
    cell = nbf.v4.new_code_cell(source)
    if outputs is not None:
        cell.outputs = outputs
    notebook.cells = [cell]
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
    }
    # O `nbformat` grava `NotebookNode`, não dicionário simples: passar dicionário faz a
    # gravação falhar com AttributeError na serialização, longe de onde ele foi montado.
    cell.outputs = [nbf.from_dict(saida) for saida in cell.outputs]
    nbf.write(notebook, str(path))
    return path


def _imagem() -> dict:
    """Saída de imagem, como o kernel grava."""
    return {
        "output_type": "display_data",
        "data": {"image/png": "iVBORw0KGgo=", "text/plain": "<Figure>"},
        "metadata": {},
    }


def _plotly() -> dict:
    """Saída interativa do Plotly, no tipo MIME nativo."""
    return {
        "output_type": "display_data",
        "data": {"application/vnd.plotly.v1+json": {"data": [], "layout": {}}},
        "metadata": {},
    }


def test_matplotlib_without_show_is_flagged(auditor: ModuleType, tmp_path: Path) -> None:
    """Figura construída e não exibida é acusada."""
    caminho = _notebook(
        tmp_path / "a.ipynb", "figura, eixo = plt.subplots()\neixo.plot([1, 2])"
    )
    problemas = auditor.audit_notebook(caminho, require_outputs=False)
    assert len(problemas) == 1
    assert "plt.show()" in problemas[0]


def test_matplotlib_with_show_passes(auditor: ModuleType, tmp_path: Path) -> None:
    """Com ``plt.show()`` a célula está resolvida."""
    caminho = _notebook(
        tmp_path / "b.ipynb", "figura, eixo = plt.subplots()\neixo.plot([1, 2])\nplt.show()"
    )
    assert auditor.audit_notebook(caminho, require_outputs=False) == []


def test_mention_in_a_comment_does_not_count(auditor: ModuleType, tmp_path: Path) -> None:
    """Uma chamada citada em comentário não resolve a célula.

    O cabeçalho dos notebooks menciona ``show_interactive`` em prosa explicativa. Contar a
    menção daria a célula como resolvida sem que nada fosse exibido.
    """
    caminho = _notebook(
        tmp_path / "c.ipynb",
        "# usamos plt.show() nas células de figura\nfigura, eixo = plt.subplots()",
    )
    problemas = auditor.audit_notebook(caminho, require_outputs=False)
    assert len(problemas) == 1


def test_plotly_needs_both_outputs(auditor: ModuleType, tmp_path: Path) -> None:
    """Figura do Plotly exige o tipo MIME nativo **e** o PNG de recuo.

    O nativo é renderizado offline pelo JupyterLab e pelo VS Code; o PNG é o que aparece
    em visualizador que não conhece esse tipo. Faltando um, metade dos leitores não vê.
    """
    fonte = "explore.show_interactive(explore.screening_landscape(triagem))"

    so_plotly = _notebook(tmp_path / "d.ipynb", fonte, [_plotly()])
    problemas = auditor.audit_notebook(so_plotly, require_outputs=True)
    assert any("PNG de recuo" in p for p in problemas)

    so_png = _notebook(tmp_path / "e.ipynb", fonte, [_imagem()])
    problemas = auditor.audit_notebook(so_png, require_outputs=True)
    assert any("tipo MIME nativo" in p for p in problemas)

    ambos = _notebook(tmp_path / "f.ipynb", fonte, [_plotly(), _imagem()])
    assert auditor.audit_notebook(ambos, require_outputs=True) == []


def test_recorded_error_output_is_flagged(auditor: ModuleType, tmp_path: Path) -> None:
    """Saída de erro gravada é acusada, em vez de passar por saída válida."""
    caminho = _notebook(
        tmp_path / "g.ipynb",
        "figura, eixo = plt.subplots()\nplt.show()",
        [{"output_type": "error", "ename": "KeyError", "evalue": "x", "traceback": []}],
    )
    problemas = auditor.audit_notebook(caminho, require_outputs=True)
    assert any("KeyError" in p for p in problemas)


def test_cell_without_figures_is_ignored(auditor: ModuleType, tmp_path: Path) -> None:
    """Célula que não produz figura não é cobrada por exibi-la."""
    caminho = _notebook(tmp_path / "h.ipynb", "import pandas as pd\ndisplay(pd.DataFrame())")
    assert auditor.audit_notebook(caminho, require_outputs=True) == []
