# Injeção de Conhecimento Externo (FactNews)

Esta pasta reúne os scripts, notebooks e resultados visuais referentes à fase de **injeção de conhecimento externo** (proveniente da Wikidata e DHBB) sobre o modelo **BERTimbau** (`neuralmind/bert-base-portuguese-cased`) para a classificação de frases jornalísticas em três classes: **Citação (-1)**, **Facto (0)** e **Viés (1)**.

O objetivo desta etapa é avaliar três arquiteturas distintas de integração de conhecimento face à *baseline* sem conhecimento externo:
1. **BERTimbau + MLP (Fusão Tardia):** concatenação do vetor `[CLS]` da frase com o embedding das descrições das entidades associadas.
2. **K-BERT:** injeção estruturada de descrições diretamente na árvore da frase com *soft-position* e *visible matrix*.
3. **GNN (GraphSAGE):** modelação de um grafo bipartido entre nós de frases e nós de entidades únicas.

---

## Estrutura de Ficheiros

    .
    ├── figs/
    │   ├── comparacao_radial_todos_modelos.png    # Gráfico polar com métricas globais e por classe de todas as abordagens
    │   ├── curva_aprendizagem_kbert_v6.png        # Evolução da Loss e Accuracy de treino/validação do K-BERT ao longo das épocas
    │   ├── confusion_matrix_mlp_v4.png            # Matriz de confusão do BERTimbau + MLP (versão 4 das entidades)
    │   ├── confusion_matrix_mlp_v6.png            # Matriz de confusão do BERTimbau + MLP (versão 6 das entidades)
    │   └── confusion_matrix_kbert_v6.png          # Matriz de confusão do modelo K-BERT (versão 6 das entidades)
    │
    ├── 1GNN.py                                    # Treino e avaliação da GNN (GraphSAGE 2 camadas) sobre grafo Frase <-> Entidade
    ├── 1K_BERT.ipynb                              # Notebook (Google Colab) com a implementação completa e treino do modelo K-BERT
    ├── 1MLP_injection.py                          # Treino e avaliação do modelo BERTimbau + MLP (fusão tardia com vetores de entidades)
    ├── 2baseline_comparation.py                   # Gera o gráfico radial comparativo entre Baseline, MLP, K-BERT e GNN
    │
    └── README.md                                  # Documentação desta pasta

---


## Principais Descobertas

| Modelo | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | F1 (Viés) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Sem Conhecimento)** | 0.88 | 0.79 | 0.75 | 0.76 | 0.87 | 0.48 |
| **BERTimbau + MLP** | **0.90** | 0.82 | **0.79** | **0.81** | **0.90** | 0.55 |
| **BERTimbau + K-BERT** | **0.90** | **0.83** | **0.79** | **0.81** | **0.90** | **0.57** |
| **GNN (GraphSAGE)** | 0.86 | 0.74 | **0.79** | 0.76 | 0.87 | 0.50 |

* **A injeção de conhecimento supera a Baseline:** Tanto a abordagem de fusão tardia (**BERTimbau + MLP**) como a injeção estrutural (**K-BERT**) elevaram a *Accuracy* global de **0.88 para 0.90** e o *Macro F1* de **0.76 para 0.81**.
* **Ganho expressivo na classe minoritária (Viés):** O maior benefício do contexto externo refletiu-se na deteção da classe **Viés (1)**, historicamente a mais difícil e desbalanceada, cujo *F1-score* subiu de **0.48** (Baseline) para **0.55** (MLP) e **0.57** (K-BERT).
* **A arquitetura GNN (GraphSAGE) não trouxe melhorias:** Apesar de atingir um *Macro Recall* competitivo (0.79) graças à ponderação de classes, a GNN obteve desempenho global inferior à Baseline (*Accuracy* de **0.855** e *Macro F1* de **0.762**), penalizada pela baixa precisão na classe Viés (0.44). A propagação de mensagens em grafo diluiu sinais semânticos finos da frase em comparação com o *fine-tuning* direto dos transformadores.

---

## Visualizações (`figs/`)

* **Comparação Global:** `figs/comparacao_radial_todos_modelos.png`
* **Curva de Aprendizagem (K-BERT v6):** `figs/curva_aprendizagem_kbert_v6.png`
* **Matrizes de Confusão:** `figs/confusion_matrix_mlp_v4.png`, `figs/confusion_matrix_mlp_v6.png` e `figs/confusion_matrix_kbert_v6.png`