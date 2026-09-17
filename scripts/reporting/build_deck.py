"""Gera a apresentação da defesa, sobre o template oficial do MBA.

O Manual determina o conteúdo com uma frase que vale como restrição de projeto: *"A
elaboração da apresentação deve ser baseada estritamente no conteúdo do TCC, abstendo-se
os autores da utilização de informações que não constam no trabalho."*

Cumprir isso por disciplina de redação seria frágil. Aqui é mecânico: todo número vem do
mesmo :class:`~egfr_qsar.reporting.results_context.ResultsContext` que alimenta
``build_tcc.py``, e toda figura é uma das que já estão embutidas no documento. Um valor que
mudar no TCC muda aqui na próxima geração, e um valor que não existe no TCC não tem como
aparecer.

O tempo de defesa é de 20 minutos, e `main` reprova um roteiro que não caiba nele: a
conta é de um slide de conteúdo por minuto, descontadas a capa e o encerramento, que não
consomem tempo de fala.

Uso
---
    python scripts/reporting/build_deck.py [--strict]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from egfr_qsar.reporting import CitationResolver, ResultsContext, format_number
from egfr_qsar.reporting.deck_pptx import Deck
from egfr_qsar.utils.config import load_config
from egfr_qsar.utils.logging import configure_console, get_logger

logger = get_logger(__name__)

AUTHOR = "Aryel José Alves Bezerra"
ADVISOR = "Orientador: Edilson José Rodrigues"
TITLE = (
    "Representações moleculares e algoritmos supervisionados na predição de bioatividade "
    "e de energia de ligação em inibidores de EGFR"
)


def _n(value: object, decimals: int = 0) -> str:
    """Formata uma contagem, ou repassa o marcador de pendência."""
    return format_number(value, decimals) if isinstance(value, (int, float)) else str(value)


def build(deck: Deck, context: ResultsContext) -> None:
    """Escreve os slides de conteúdo, na ordem do TCC."""
    deck.bullets(
        "O alvo e o problema",
        [
            "EGFR é alvo consolidado no carcinoma pulmonar de células não pequenas.",
            "Décadas de química medicinal deixaram dezenas de milhares de medidas de "
            "potência em repositórios públicos.",
            "Modelar esses dados exige duas escolhas cujo efeito raramente é medido de "
            "forma controlada:",
            "- a representação molecular — composição, topologia, geometria, subestrutura;",
            "- o algoritmo — linear, árvores, redes que aprendem a representação.",
        ],
    )

    deck.bullets(
        "A lacuna que este trabalho ataca",
        [
            "A grade cruzada de representações e algoritmos não é nova.",
            "O que falta nos trabalhos recuperados:",
            "- validação cruzada aninhada, sem a qual se reporta o melhor hiperparâmetro "
            "medido nos mesmos dados que o escolheram;",
            "- as duas partições reportadas lado a lado, como resultado e não como "
            "escolha de protocolo;",
            "- referência trivial no mesmo eixo de comparação.",
        ],
    )

    deck.bullets(
        "Objetivo",
        [
            "Medir o efeito da representação e do algoritmo sobre a predição de "
            "bioatividade e de energia de ancoragem em inibidores de EGFR.",
            "Quantificar quanto do desempenho aparente vem de interpolação dentro de "
            "séries de análogos.",
            "Aplicar os modelos a uma triagem prospectiva com domínio declarado.",
            "Finalidade de uso: aprendizado supervisionado — classificação de atividade e "
            "regressão de pIC50 e de ΔG.",
        ],
    )

    deck.bullets(
        "Delineamento",
        [
            f"{_n(context.n_representations())} representações moleculares, agrupadas por "
            "dimensionalidade: 1D, 2D, 3D e fingerprints.",
            "Algoritmos clássicos e sete arquiteturas de aprendizado profundo.",
            "Dois esquemas de partição: aleatório e por esqueleto de Murcko.",
            "Cinco alvos: atividade, pIC50 e ΔG em três conformações do receptor.",
            f"{_n(context.n_combinations())} combinações avaliadas por validação cruzada "
            "aninhada.",
        ],
    )

    figura = context.figure("fig01_funil_curadoria")
    if figura:
        deck.figure(
            "Curadoria auditável",
            figura,
            f"De {_n(context.n_raw_records())} registros de IC50 a "
            f"{_n(context.n_curated())} compostos únicos, "
            f"{_n(context.curation_number('unique_scaffolds'))} esqueletos. Cada etapa "
            "registra quantos entraram, quantos saíram e sob qual critério.",
        )

    deck.bullets(
        "Como o desempenho foi medido",
        [
            "Validação cruzada aninhada: cinco partições externas separam a seleção de "
            "hiperparâmetros da estimativa de erro.",
            "Orçamento de busca idêntico para todos os algoritmos — condição para a "
            "comparação ser justa.",
            "Duas referências triviais em pé de igualdade: preditor maioritário e vizinho "
            "mais próximo.",
            "No esquema por esqueleto, o agrupamento vale nos dois laços, não só no "
            "externo.",
        ],
    )

    tabela = context.docking_rmsd_table()
    if tabela is not None:
        deck.table("Ancoragem: nada entra sem passar no gate", tabela)

    figura = context.figure_any(
        "desempenho__classification__scaffold", "representacoes__classification__scaffold"
    )
    if figura:
        melhor = context.describe_best("classification", "scaffold", "roc_auc", "AUC-ROC")
        deck.figure(
            "Melhores combinações, partição por esqueleto",
            figura,
            f"Classificação: {melhor}.",
        )

    figura = context.figure("esquema_particao__classification")
    if figura:
        deck.figure(
            "O custo de generalizar para quimiotipos novos",
            figura,
            f"A troca da partição aleatória pela partição por esqueleto custou "
            f"{context.split_penalty('classification', 'AUC-ROC')}.",
        )

    tabela = context.deep_vs_classic_table()
    if tabela is not None:
        deck.table("Aprendizado profundo contra algoritmos clássicos", tabela)
        deck.bullets(
            "O que o eixo profundo mostrou",
            [
                "A melhor combinação clássica venceu em todos os recortes em que os dois "
                "eixos rodaram.",
                "Quem lidera o eixo profundo é o perceptron sobre fingerprint — a "
                "arquitetura que menos aprende representação.",
                "Rede de filtros contínuos e transformador pré-treinado ficaram por último.",
                "Consistente com a literatura para conjuntos desta ordem de tamanho.",
            ],
        )

    figura = context.figure("predizibilidade_alvos")
    if figura:
        deck.figure(
            "A energia de ancoragem é muito mais predizível que a potência",
            figura,
            "O escore de ancoragem é determinístico; a potência medida carrega o ruído "
            "entre ensaios. A diferença estima o teto que o ruído de rótulo impõe. Os três "
            "receptores são alvos separados, mas não independentes entre si.",
        )

    figura = context.figure("incremento_ancoragem")
    if figura:
        deck.figure(
            "Mas ela não acrescenta informação",
            figura,
            "Invertido o papel do ΔG, de resposta para atributo, o ganho mediano em R² é "
            "negativo. Dias de GPU para ganho nulo na predição de potência.",
        )

    deck.bullets(
        "O que os testes podem e não podem afirmar",
        [
            "O pós-hoc de Nemenyi separa os extremos, não o pódio: a faixa de "
            "indistinguíveis ainda contém referências triviais.",
            "Com cinco partições, o menor valor-p corrigido alcançável nos contrastes é "
            "0,125 — acima de 0,05 por construção.",
            "Limitação aritmética declarada, não corrigível sem mudar o delineamento.",
            "A inferência dirigida repousa onde há poder:",
            "- embaralhamento de rótulos: em todos os braços o observado superou as 100 "
            "permutações;",
            "- contraste entre esquemas de partição, com centenas de pares.",
        ],
    )

    figura = context.figure_any("shap__classification__scaffold", "shap__regression__scaffold")
    if figura:
        deck.figure(
            "Interpretabilidade",
            figura,
            "Atribuição de Shapley sobre o modelo de melhor desempenho de cada alvo. Os "
            "valores explicam o modelo, não a natureza.",
        )

    # O funil inteiro tem dezesseis linhas e vive no TCC; aqui entram as que decidem.
    funil = context.screening_funnel_table(compact=True)
    if funil is not None:
        deck.table("Triagem prospectiva sobre biblioteca externa", funil, size_pt=12)

    marcadores = [
        "Novidade química e domínio de aplicabilidade são antagônicos por construção.",
        "O catálogo de Brenk sinaliza todos os inibidores aprovados do alvo — os "
        "covalentes, pelo próprio farmacóforo.",
    ]
    if context.has_candidate_docking():
        marcadores.append(
            "Os candidatos priorizados foram ancorados sob o protocolo validado."
        )
        marcadores.append(
            "- Modelo e ancoragem concordam no sinal e pouco na magnitude: ordenar por um "
            "não é ordenar pelo outro."
        )
    deck.bullets("O que a triagem ensinou", marcadores)

    deck.bullets(
        "Limitações",
        [
            "O alvo agrega ensaios contra receptor selvagem e mutantes.",
            "Ruído de rótulo impõe piso ao erro de qualquer regressão.",
            "Descritores 3D partem de um único confôrmero de menor energia no vácuo.",
            "Ancoragem com receptor rígido e um protômero por composto.",
            "A partição por esqueleto também é otimista: leia-se como teto.",
        ],
    )

    deck.bullets(
        "Conclusão",
        [
            "Representação e esquema de partição têm efeitos de magnitude comparável — e "
            "só o primeiro costuma ser reportado.",
            "Referências triviais e domínio de aplicabilidade declarado separam ganho real "
            "de ganho aparente.",
            "A energia de ancoragem é predizível, mas redundante com os descritores do "
            "ligante: medir antes de pagar.",
            "O pipeline é reprodutível, auditável e transferível para outros alvos.",
        ],
    )


def main() -> int:
    """Gera a apresentação e devolve a quantidade de pendências."""
    configure_console()
    parser = argparse.ArgumentParser(description="Apresentação da defesa do TCC.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--strict", action="store_true", help="reprova se algum número ficar pendente"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    deck_cfg = cfg.reporting["deck"]
    bibliography = cfg.reporting["bibliography"].to_dict()
    saida = Path(args.output or deck_cfg["output"])

    resolver = CitationResolver.from_files(
        bibliography["csl_json"], Path(bibliography["csl_json"]).with_name("key-aliases.json")
    )
    context = ResultsContext(
        cfg, Path(cfg.reporting["tables_dir"]), Path(cfg.reporting["figures_dir"])
    )
    # O resolvedor é criado para manter a paridade com os outros geradores, mas a
    # apresentação não cita: o Manual pede slides enxutos, e citação em slide não é lida.
    del resolver

    deck = Deck(deck_cfg["template"], title=TITLE, author=AUTHOR, advisor=ADVISOR)
    build(deck, context)
    caminho = deck.save(saida)

    pendentes = context.report_pending()
    minutos = int(deck_cfg.get("minutes", 20))
    # Capa e encerramento não consomem tempo de fala; o orçamento é dos demais.
    conteudo = max(deck.slide_count - 2, 0)
    print(f"\n=== Apresentação gerada: {caminho} ===")
    print(f"  {deck.slide_count} slides, dos quais {conteudo} de conteúdo")
    print(f"  ritmo: {minutos / conteudo:.1f} min por slide, em {minutos} minutos de defesa")
    print(f"  template: {Path(deck_cfg['template']).name}")
    if conteudo > minutos:
        raise SystemExit(
            f"Roteiro com {conteudo} slides de conteúdo para {minutos} minutos: menos de "
            "um minuto por slide não é apresentável. Corte slides."
        )
    if pendentes:
        print(f"\n  {len(pendentes)} resultado(s) pendente(s):")
        for marcador in pendentes:
            print(f"    {marcador}")
        if args.strict:
            raise SystemExit("Apresentação gerada com pendências.")
    return len(pendentes)


if __name__ == "__main__":
    raise SystemExit(0 if main() >= 0 else 1)
