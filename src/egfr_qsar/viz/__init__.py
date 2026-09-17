"""Funções de visualização do trabalho.

Todas as figuras publicadas vêm de :mod:`egfr_qsar.viz.figures`, que aplica a convenção
adotada — largura de coluna, paleta Okabe–Ito, fonte de 7 a 9 pt, saída em PNG e PDF com
arquivo de proveniência ao lado. O módulo ``plots`` que existia aqui antes desenhava com
outra convenção (título dentro do eixo, paleta arbitrária) e não era usado por nenhum
documento, notebook ou regra do workflow; foi removido para não conviver com o atual.
"""

from egfr_qsar.viz import figures
from egfr_qsar.viz.figures import scheme_label, task_label

__all__ = ["figures", "scheme_label", "task_label"]
