"""Portão de prontidão dos documentos finais.

Os dois documentos afirmam, no texto, que cada figura registra o resumo criptográfico da
sua fonte e que nenhum número foi digitado à mão. As duas afirmações só são verdadeiras se
alguém as verificar antes de gravar o arquivo — o registro de proveniência que ninguém
consulta detecta a divergência e não impede nada.

Este módulo faz a consulta. Ele reúne três condições que invalidam um documento entregue:

**Figura obsoleta.** A figura embutida foi gerada a partir de uma versão anterior da
tabela de resultados. O arquivo abre, a legenda descreve algo plausível, e o conteúdo é de
outra rodada. É o defeito mais difícil de perceber lendo o documento e o mais fácil de
detectar comparando resumos criptográficos.

**Braço reduzido a referências triviais.** Um recorte do delineamento em que só ``dummy``
e ``knn1`` produziram resultado não sustenta afirmação alguma sobre representações ou
algoritmos. Ele precisa aparecer declarado, não implícito.

**Resultado pendente.** Já tratado pelos marcadores ``[PENDENTE: ...]``; entra aqui para
que o veredito seja único.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - only for type checking
    from egfr_qsar.reporting.results_context import ResultsContext

__all__ = ["Readiness", "assess"]


@dataclass(frozen=True)
class Readiness:
    """Veredito de prontidão de um documento."""

    stale_figures: list[str]
    coverage_gaps: list[str]
    pending: list[str]

    @property
    def blocking(self) -> bool:
        """``True`` se algo impede a entrega do documento como definitivo.

        Um braço incompleto não bloqueia: ele é um fato sobre a execução, e o texto pode
        declará-lo. Uma figura obsoleta bloqueia, porque o documento passa a afirmar sobre
        os dados algo que os dados não dizem.
        """
        return bool(self.stale_figures)

    def render(self) -> str:
        """Texto do relatório, pronto para o terminal."""
        lines: list[str] = []
        if self.stale_figures:
            lines.append(
                f"  {len(self.stale_figures)} figura(s) OBSOLETA(s) — geradas de uma versão "
                "anterior da fonte; regere com as etapas 9 e 10 antes de entregar:"
            )
            lines += [f"    {name}" for name in self.stale_figures]
        if self.coverage_gaps:
            lines.append(
                f"  {len(self.coverage_gaps)} recorte(s) só com referências triviais "
                "(o texto precisa declarar isso):"
            )
            lines += [f"    {name}" for name in self.coverage_gaps]
        if self.pending:
            lines.append(f"  {len(self.pending)} resultado(s) pendente(s), marcados no documento:")
            lines += [f"    {marker}" for marker in self.pending]
        if not lines:
            lines.append("  Documento íntegro: figuras atuais, sem lacunas e sem pendências.")
        return "\n".join(lines)


def assess(context: ResultsContext) -> Readiness:
    """Avalia a prontidão de um documento a partir do seu contexto de resultados.

    Parameters
    ----------
    context : ResultsContext
        Contexto já usado para escrever o documento — os marcadores pendentes só existem
        depois da escrita, então a avaliação vem no fim.

    Returns
    -------
    Readiness
        Veredito consolidado.
    """
    return Readiness(
        stale_figures=context.stale_figures(),
        coverage_gaps=context.coverage_gaps(),
        pending=context.report_pending(),
    )
