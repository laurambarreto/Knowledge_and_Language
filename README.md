# Knowledge and Language

Projeto de investigação sobre a classificação de frases jornalísticas em português no dataset **FactNews** (6191 frases), utilizando modelos baseados em **BERTimbau** (`neuralmind/bert-base-portuguese-cased`).

O estudo organiza-se em **duas fases experimentais distintas**, ambas partindo do dataset original (`factnews.csv`):
1. **Fase 1 — Injeção de Conhecimento Externo:** enriquecimento das frases com descrições de entidades (Dicionário Fixo, DHBB e Wikidata), filtragem por *Relevance Scoring* e comparação entre arquiteturas de injeção (**BERTimbau + MLP**, **K-BERT** e **GNN**) face à *baseline*.
2. **Fase 2 — Correção de Rótulos (*Label Correction*):** abordagem separada focada na qualidade da anotação, onde se identificam rótulos ruidosos no conjunto de treino (com *N-Fold Cross-Validation* e um *ensemble* de 3 modelos BERT com votação por consenso) para gerar `factnews_train_corrigido.csv` e re-treinar/comparar os modelos (**BERT + Rede Neural / Baseline**, **MLP** e **K-BERT**).

---

## Objetivo e Classes do Dataset

O objetivo é classificar frases jornalísticas em três categorias:

| Classe | Código | Descrição |
|---|---:|---|
| **Citação** | `-1` | Frase que apresenta uma declaração ou afirmação atribuída a outra entidade |
| **Facto** | `0` | Informação factual apresentada diretamente |
| **Viés** | `1` | Informação que contém ou sugere uma opinião, julgamento ou posicionamento |

---

## Diagramas das Fases do Projeto

### Fase 1 — Extração, Filtragem e Injeção de Conhecimento

![Diagrama da Fase 1: Entity Linking, Relevance Scoring e Métodos de Injeção de Conhecimento](diagramas/diagrama1.png)

### Fase 2 — Correção de Rótulos e Re-treino dos Modelos

![Diagrama da Fase 2: N-Fold Cross-Validation, Ensemble BERT e Comparação com Dataset Corrigido](diagramas/diagrama2.png)

---

## Fase 1: Injeção de Conhecimento Externo

Nesta primeira fase, o objetivo é avaliar se a incorporação de conhecimento externo melhora a capacidade de classificação sobre o dataset original, especialmente na classe minoritária **Viés (`1`)**. O pipeline divide-se em três etapas:

### Etapa 1.1 — Extração e Ligação de Entidades (*Entity Linking*)

Deteção de menções no texto com spaCy (`pt_core_news_lg`) e ligação a bases de conhecimento. Após testar abordagens puramente baseadas na Wikidata e evoluir por várias versões híbridas, a versão final (**V6**) combina três fontes em português:
* **Dicionário Fixo (`QIDS_FIXOS`):** prioridade direta para entidades frequentes com QIDs validados;
* **DHBB:** corpus resumido do *Dicionário Histórico-Biográfico Brasileiro* para contexto político nacional;
* **Wikidata:** pesquisa heurística por categoria NER (`PER`, `LOC`, `ORG`) com cache, *retry* em *rate-limit* e desempate semântico por similaridade de cosseno (`paraphrase-multilingual-MiniLM-L12-v2`) quando DHBB e Wikidata encontram ambos candidato (`sim(DHBB) > sim(Wikidata)` vs. `sim(DHBB) <= sim(Wikidata)`), produzindo `entities_hybrid_linked_v6.csv`.

**Resultados da V6:**
* **Cobertura:** **3181 de 6191 frases (51,38%)** com entidades ligadas;
* **Total de ligações:** **5741** (**2.899** da Wikidata, **1799** do Dicionário Fixo e **1043** do DHBB);
* **Desempates semânticos:** **738** casos (59,8% vencidos pela Wikidata e 40,2% pelo DHBB).

Documentação detalhada: [src/knowledge_injection/entities_linking/README.md](src/knowledge_injection/entities_linking/README.md)

### Etapa 1.2 — Filtragem Semântica (*Relevance Scoring*)

Para evitar que ligações ambíguas ou irrelevantes introduzam ruído nos classificadores, cada par `(frase, descrição)` é avaliado através da similaridade de cosseno com o modelo multilingue `paraphrase-multilingual-MiniLM-L12-v2`:
* Filtra apenas o conhecimento que cumpre `sim(frase, knowledge) >= 0.20`, mantendo-se sempre as entradas do Dicionário Fixo, e gera `final_extracted_entities_v6.csv`.
* **Retenção na V6:** **5164 de 5741 entidades (89,9%)** mantidas (similaridade média de **0,388**), resultando numa cobertura final de **47,36% (2932 frases)** prontas para treino.

Documentação detalhada: [src/knowledge_injection/relevance_scoring/README.md](src/knowledge_injection/relevance_scoring/README.md)

### Etapa 1.3 — Arquiteturas de Injeção e Resultados

A partir de `final_extracted_entities_v6.csv`, foram comparadas três estratégias de injeção de conhecimento contra a *baseline* (`BERT + Rede Neural`):
1. **BERTimbau + MLP:** fusão tardia entre a representação da frase e as descrições das entidades associadas.
2. **K-BERT:** injeção estruturada de descrições na sequência da frase com *soft-position* e *visible matrix*.
3. **GNN (GraphSAGE):** modelação de um grafo bipartido entre nós de frases e nós de entidades únicas.

| Modelo | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | F1 (Viés) |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline (Sem Conhecimento)** | 0.88 | 0.79 | 0.75 | 0.76 | 0.87 | 0.48 |
| **BERTimbau + MLP** | **0.90** | 0.82 | **0.79** | **0.81** | **0.90** | 0.55 |
| **BERTimbau + K-BERT** | **0.90** | **0.83** | **0.79** | **0.81** | **0.90** | **0.57** |
| **GNN (GraphSAGE)** | 0.86 | 0.74 | **0.79** | 0.76 | 0.87 | 0.50 |

* **Principais conclusões:** Tanto o **BERTimbau + MLP** como o **K-BERT** superam a *baseline*, subindo a *Accuracy* para **0.90**, o *Macro F1* para **0.81** e o *F1* da classe minoritária **Viés** de **0.48** para **0.55** (MLP) e **0.57** (K-BERT). Já a **GNN** ficou abaixo da *baseline* (*Accuracy* de 0.86).

Documentação detalhada: [src/knowledge_injection/injection/README.md](src/knowledge_injection/injection/README.md)

---

## Fase 2: Correção de Rótulos (*Label Correction*)

Numa linha experimental separada, parte-se novamente do **dataset original (`factnews.csv`)** para investigar o impacto de rótulos ruidosos nos dados de treino:

1. **N-Fold Cross-Validation e identificação de rótulos ruidosos:** estimação de probabilidades fora da dobra (*cross-validation*) para sinalizar rótulos potencialmente ruidosos no conjunto de treino (com apoio do **Cleanlab**).
2. **Ensemble de 3 modelos BERT e votação por consenso:** treino/avaliação com frases limpas e rótulos ruidosos e votação por consenso (`3/3 e >= 85%`) para atualizar os rótulos que obtiveram consenso, gerando `factnews_train_corrigido.csv` (bem como registos de auditoria, votação e revisão manual em `src/label_correction/data/`).
3. **Re-treino e comparação:** treino dos modelos **BERT + Rede Neural (Baseline)**, **MLP** e **K-BERT** sobre `factnews_train_corrigido.csv` e comparação dos resultados face ao **Dataset Original**.

Documentação detalhada: [src/label_correction/README.md](src/label_correction/README.md)

---

## Estrutura do Repositório

```text
Knowledge_and_Language/
├── data/
│   └── factnews.csv                                   # Dataset original (6191 frases)
├── src/
│   ├── knowledge_injection/                           # FASE 1: Injeção de Conhecimento
│   │   ├── entities_linking/
│   │   │   ├── wikidata_approach/                     # Tentativas iniciais (Wikifier e Wikidata)
│   │   │   ├── hybrid_approach/                       # Abordagem híbrida (Fixed Dict + DHBB + Wikidata)
│   │   │   ├── extracted_entities/                    # CSVs extraídos por versão
│   │   │   └── README.md
│   │   ├── relevance_scoring/
│   │   │   ├── figs/                                  # Distribuições de similaridade
│   │   │   ├── 1relevance_scoring.py                  # Filtragem semântica (limiar >= 0.20)
│   │   │   ├── final_extracted_entities_v4.csv        # Entidades filtradas finais (V4)
│   │   │   ├── final_extracted_entities_v6.csv        # Entidades filtradas finais (V6)
│   │   │   └── README.md
│   │   └── injection/
│   │       ├── 1MLP_injection.py                      # Treino/avaliação BERTimbau + MLP
│   │       ├── 1KBERT_e_curva_de_treino.ipynb         # Treino/avaliação K-BERT
│   │       ├── 1GNN.py                                # Treino/avaliação GraphSAGE
│   │       ├── 2baseline_comparison.py                # Comparação visual dos modelos
│   │       ├── 2versions_comparison.py                # Comparação visual dos modelos
│   │       ├── factnews_kbert_inline.csv              
│   │       ├── figs/                                  # Matrizes de confusão e curvas de treino
│   │       └── README.md
│   └── label_correction/                              # FASE 2: Correção de Rótulos
│       ├── data/                                      # Auditoria, logs, revisão manual e treino corrigido
│       ├── figs/                                      # Gráficos radiais e matrizes de confusão
│       ├── 1Cleanlab_first_detection.ipynb            # Deteção inicial de rótulos ruidosos
│       ├── 2Voting_and_retrain_baseline_and_mlp.ipynb # Votação por consenso e re-treino (Baseline e MLP)
│       ├── 3Retrain_K-Bert.ipynb                      # Re-treino e avaliação do K-BERT
│       ├── 4baseline_comparation_baselines_vs_mlp.py  # Comparação Baseline vs. MLP
│       ├── 4baseline_comparation_mlp_vs_kbert.py      # Comparação MLP vs. K-BERT
│       ├── matriz_classificação.txt                  # Registo de resultados
│       └── README.md
├── .gitignore
├── CL_state_of_the_art.pdf                            # Literatura e estado da arte
├── diagrama1.png                                      # Diagrama Fase 1
├── diagrama2.png                                      # Diagrama Fase 2
├── README.md
└── requirements.txt                                   # Dependências principais