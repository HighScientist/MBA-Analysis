# Plano de Consolidação do TCC — Pipeline QSAR/CADD para EGFR

**Projeto:** Modelos Supervisionados Aplicados à Descoberta de Novas Moléculas Bioativas
contra EGFR
**Autor:** Aryel José Alves Bezerra · **Orientador:** Edilson José Rodrigues
**Curso:** MBA em Data Science & Analytics (USP/Esalq) · **Data do plano:** 2026-09-09

Este documento é o plano executivo da consolidação final do TCC. Ele estende
`docs/methodology.md` (que descreve o escopo original, já parcialmente executado) com as
três frentes novas acordadas: **deep learning**, **docking com AutoDock-GPU** e **screening
prospectivo sobre a biblioteca externa de diversidade**. É documentação permanente do projeto, não log de sessão.

---

## 1. O que muda em relação ao escopo original

O escopo original (`docs/methodology.md`) comparava 5 representações × 6 algoritmos clássicos
em 2 tarefas. A consolidação amplia isso em quatro eixos, mantendo toda a disciplina de
reprodutibilidade já estabelecida (config central, semente 42, nested CV, paridade
notebook ↔ pacote).

| Eixo | Escopo original | Escopo consolidado |
|---|---|---|
| **Representação** | 5 famílias (ECFP4, MACCS, RDKit, Mordred, ADMET) | 4 dimensionalidades: **1D** (SMILES/constitucional), **2D** (descritores + grafo molecular), **3D** (confôrmeros ETKDGv3/MMFF94s), **fingerprints** (8 famílias) |
| **Algoritmo** | 6 clássicos | ~11 clássicos + **5 famílias de deep learning** (MLP, CNN-1D/transformer sobre SMILES, D-MPNN, GIN/AttentiveFP, SchNet 3D) |
| **Alvo** | pIC50 (regressão) + ativo/inativo (classificação) | + **ΔG de docking** (regressão) em 3 conformações de EGFR |
| **Aplicação** | retrospectiva | + **screening prospectivo** de 84.913 compostos da biblioteca externa |

### Decisões metodológicas novas, com justificativa

1. **Split por scaffold de Murcko**, além do split aleatório estratificado. Validação
   aleatória em QSAR superestima o desempenho porque análogos próximos caem nos dois lados
   da partição; o split por scaffold mede a generalização para quimiotipos não vistos, que é
   a pergunta real de um modelo de triagem. Ambos são reportados — a diferença entre eles é
   um resultado do trabalho, não um detalhe técnico.
2. **Domínio de aplicabilidade** explícito (distância de Tanimoto ao conjunto de treino +
   *leverage* para descritores contínuos). Sem isso, a predição sobre a biblioteca externa é uma
   extrapolação não declarada.
3. **Faixa de atividade plausível.** O conjunto curado atual tem pIC50 entre 1,56 e 17,30 —
   IC50 de 27 mM a 5 aM. Valores fora de [4, 11] são erro de unidade ou de anotação na
   fonte, não potência real; entram no funil de curadoria com contagem, como exclusão
   justificada.
4. **Concordância entre duplicatas.** Duplicatas por InChIKey hoje são agregadas pela
   mediana sem checar dispersão. Passa a haver um critério: réplicas com amplitude > 1
   unidade de log são descartadas (medida irreconciliável entre ensaios), com contagem.
5. **Comparação estatística de múltiplos modelos.** Wilcoxon pareado + Bonferroni é
   conservador demais para ~30 modelos. Adota-se **Friedman** global seguido de
   **pós-hoc de Nemenyi** com diagrama de diferença crítica, mantendo Wilcoxon-Holm para os
   contrastes dirigidos declarados a priori.
6. **Protonação dependente de pH** (Dimorphite-DL, pH 7,4) antes de gerar PDBQT. É a lacuna
   conhecida do preparo de ligantes: sem ela, um ácido
   carboxílico é dockado protonado e o escore está errado sem aviso.

---

## 2. Fases de execução

### Fase 0 — Ambiente e harness

- `.venv` Python 3.11 (uv) com o stack completo: RDKit, mordredcommunity,
  chembl_structure_pipeline, Dimorphite-DL, Meeko, PoseBusters, XGBoost/LightGBM/CatBoost,
  PyTorch cu128 (Blackwell sm_120), PyTorch Geometric, transformers, Chemprop, SHAP, Optuna.
- WSL2/Ubuntu 24.04: micromamba (sem root) → CUDA nvcc → **AutoDock-GPU** compilado para
  `sm_120` → **AutoGrid4**.
- `config/config.yaml` estendido: blocos `representations_3d`, `deep_learning`, `docking`,
  `screening`, `applicability_domain`, `statistics`.
- Reescrita de `Makefile` e regras Snakemake para as etapas novas.

### Fase 1 — Dados e curadoria (revisão crítica)

- Re-coleta ChEMBL com **versão do release fixada** e registrada.
- Funil de curadoria auditável, com `n` a cada etapa (vira a Figura 1 do TCC).
- Padronização via `chembl_structure_pipeline` (padrão do campo) em vez de rotina própria.
- Aplicação dos critérios 3 e 4 da Seção 1.
- Scaffolds de Murcko, splits aleatório e por scaffold persistidos como artefato versionado.

### Fase 2 — Representações moleculares 1D / 2D / 3D / fingerprints

| Dimensão | Conteúdo |
|---|---|
| **1D** | Descritores constitucionais; tokens SMILES canônicos para os modelos de sequência |
| **2D** | RDKit 2D (~210), Mordred 2D (~1.600 → limpo), grafo molecular (átomo/ligação) para GNN |
| **3D** | Confôrmero ETKDGv3 + MMFF94s; Mordred 3D (WHIM, GETAWAY, RDF, MORSE, autocorrelação), PMI/NPR, USRCAT, E3FP |
| **Fingerprints** | ECFP4, ECFP6, FCFP4, MACCS, RDKit-FP, AtomPair, Torsion, Avalon |
| **ADMET** | Proxies RDKit + regras (Lipinski, Veber, QED, SAscore, PAINS/Brenk) |

Limpeza de contínuos (NaN > 30%, variância zero, |r| > 0,95) **dentro** do pipeline de CV,
nunca antes do split — caso contrário há vazamento.

### Fase 3 — Modelagem clássica

Algoritmos: Random Forest, Extra Trees, XGBoost, LightGBM, CatBoost, SVM/SVR, KNN,
Naive Bayes, Ridge, Lasso/ElasticNet, PLS, MLP raso.
Validação: **nested CV 5×3** (5 partições externas, 3 internas) com *halving* sucessivo
(18 candidatos iniciais, o mesmo para todos os algoritmos clássicos; ver `config.yaml`),
nos dois esquemas de split. Métricas: classificação — AUC-ROC, AUC-PR, MCC, F1, acurácia
balanceada; regressão — R², RMSE, MAE, Spearman.

### Fase 4 — Deep learning

| Família | Modelo | Entrada |
|---|---|---|
| Fingerprint | MLP profundo | ECFP4 2048 bits |
| 1D sequência | CNN-1D e transformer (ChemBERTa-like) | SMILES tokenizado |
| 2D grafo | D-MPNN (Chemprop), GIN, AttentiveFP | Grafo molecular |
| 3D | SchNet | Coordenadas do confôrmero |
| Multitarefa | cabeça compartilhada pIC50 + ΔG | Grafo molecular |

Mesmos splits e mesmas métricas dos modelos clássicos — comparabilidade é o ponto do
trabalho. Early stopping em conjunto de validação interno; sementes múltiplas (3) com
média ± DP, porque variância de inicialização em DL é grande o bastante para inverter
rankings.

### Fase 5 — Docking com AutoDock-GPU

**Receptores** (três estados conformacionais/genotípicos do domínio quinase do EGFR):

| Estrutura | Estado | Ligante cristalográfico |
|---|---|---|
| EGFR WT, conformação ativa | αC-in / DFG-in | erlotinib (tipo I) |
| EGFR WT, conformação inativa | αC-out / Src-like | lapatinib (tipo II) |
| EGFR T790M/L858R | duplo mutante resistente | inibidor de terceira geração |

Os códigos PDB definitivos são resolvidos contra o RCSB na execução e registrados.

**Protocolo:** preparo do receptor (remoção de águas/heteroátomos não estruturais,
protonação, PDBQT via Meeko) → caixa de grade centrada no ligante cristalográfico →
AutoGrid4 → AutoDock-GPU (`nrun` registrado) sobre os 10.372 ligantes.

**Validação obrigatória antes de usar qualquer ΔG:**
1. **Redocking** do ligante cristalográfico — RMSD < 2,0 Å.
2. **QC estático D1–D10** dos PDBQT (harness `docking-readiness-qc`).
3. **PoseBusters** sobre as poses retidas.
4. **Enriquecimento** contra decoys pareados por propriedade (EF1%, BEDROC).

Sem esses quatro, ΔG não entra como alvo de regressão.

### Fase 6 — Comparação estatística

Friedman + Nemenyi com diagrama de diferença crítica; Wilcoxon-Holm nos contrastes a
priori; intervalos de confiança por bootstrap; tamanho de efeito. Curvas de aprendizado e
de calibração. Correlação ΔG × pIC50 (Spearman) — resultado de interesse por si só, porque
a literatura registra correlação fraca entre escore de docking e potência.

### Fase 7 — Interpretabilidade

SHAP (TreeExplainer/KernelExplainer) para os clássicos; atribuição atômica para GNN.
Mapeamento dos descritores/subestruturas de maior peso sobre a farmacologia conhecida do
sítio ATP do EGFR (dobradiça Met793, *gatekeeper* T790, bolso hidrofóbico).

### Fase 8 — Screening prospectivo (biblioteca externa)

84.913 compostos do *diversity/screening set*. Predição por consenso dos melhores modelos →
filtro de domínio de aplicabilidade → filtro ADMET/PAINS/Brenk → novidade química
(Tanimoto máximo contra o conjunto EGFR do ChEMBL) → docking confirmatório do topo da lista
→ tabela de candidatos com toda a evidência por composto.

O docking confirmatório é a **etapa 13** (`13_dock_candidates.py`) e roda sob o mesmo
protocolo validado na fase 5: mesmos três receptores, mesma grade, mesmas 50 corridas
independentes, mesma protonação. Energia obtida sob outro protocolo não seria comparável
com a do conjunto curado. O resultado que a etapa produz não é a energia média dos
candidatos, e sim a **concordância entre a priorização por modelo e a estimativa física** —
as duas são independentes, de modo que a correlação entre elas é achado.

### Fase 9 — Literatura e integridade de citação

Deep research (PubMed, bioRxiv, Consensus, ChEMBL, Open Targets, busca web) sobre: QSAR de
EGFR, benchmarks representação × algoritmo, GNN vs. descritores, limites do escore de
docking, deep docking. **Gate de citação** do harness `citation-integrity`: nenhuma
referência entra sem DOI resolvido no Crossref ou PDF presente na biblioteca local de artigos;
verificador reprova o build se houver chave órfã, DOI não resolvido ou divergência
CSL-JSON ↔ BibTeX.

### Fase 10 — Documentos finais

1. **TCC (pt-BR, `.docx`)** conforme o Manual USP/Esalq: Arial 11, margens 2,5 cm,
   espaçamento 1,5 nas seções de texto e simples em resumo/tabelas/figuras/referências,
   recuo 1,25 cm, títulos em negrito sem numeração, **máximo 50 páginas** (exceção de tema
   de ML), citação "autor, ano", tabelas com três linhas horizontais e sem negrito/cor,
   figuras com legenda abaixo + fonte, resumo ≤ 250 palavras em pretérito perfeito.
2. **Artigo (inglês, IMRaD)** conforme `manuscript-imrad`: título declarativo, resumo com
   números, métodos reprodutíveis com versão de tudo, resultados sem interpretação,
   discussão em cinco movimentos com limitações reais, declarações obrigatórias (data/code
   availability, CRediT, conflito de interesse, financiamento, uso de IA). Alvo:
   *Journal of Cheminformatics* / *JCIM*.
3. **Figuras** conforme `scientific-figures`: matplotlib, 85/174 mm, fonte 7–9 pt, paleta
   Okabe–Ito, PDF + PNG, e `<figura>.provenance.json` ao lado de cada uma.
4. **Parecer adversarial** antes de declarar qualquer documento pronto. Os pareceres
   ficam em `docs/peer_review/`, um por rodada, com a resposta ao lado.

---

## 3. Riscos e mitigações

| Risco | Mitigação |
|---|---|
| Teto de 8 GB de VRAM (RTX 5070 Laptop) | Lotes pequenos, precisão mista, gradiente acumulado; SchNet e transformer são os que mais pressionam |
| Docking de 10.372 × 3 receptores é longo | Execução em background com checkpoint por lote; retomada idempotente |
| Escore de docking correlaciona mal com potência | É hipótese a testar, não pressuposto; reportada como achado com o teste estatístico |
| 50 páginas no TCC | O TCC leva o núcleo; o excedente vai para apêndices e para o artigo |
| Citação fabricada por LLM | Gate de resolução de DOI + verificador que reprova o build |
| Vazamento de informação | Limpeza e escalonamento dentro do pipeline de CV; nested CV; splits persistidos |

---

## 4. Rastreabilidade

Todo número publicado nos dois documentos vem de um artefato real em `reports/tables/` ou
`reports/figures/`, nunca de prosa anterior. Toda figura carrega proveniência. Todo modelo
tem seus escores por fold versionados em JSON. Semente global 42.
