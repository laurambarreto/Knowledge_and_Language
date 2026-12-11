
# Label Correction

## 1. Introdução
Pasta dedicada à deteção e correção dos rótulos nos dados de treino do dataset FactNews, ao treino das abordagens (Baseline, MLP, e K-Bert) com o dataset corrigido e à comparação dos resultados.

## 2. Organização do projeto

```text
label_correction/
│
├── data/                                      # Dados e resultados da correção dos rótulos
│   ├── ensemble_probs_suspeitas.npy           # Probabilidades previstas pelo ensemble para frases suspeitas
│   ├── factnews_auditoria_cleanlab.csv        # Resultados da auditoria realizada pelo Cleanlab
│   ├── factnews_train_corrigido.csv           # Dataset de treino com os rótulos corrigidos
│   ├── log_votacao_ensemble.csv               # Registo das decisões de votação do ensemble
│   └── revisao_manual_alta_confianca.csv      # Frases suspeitas selecionadas para revisão manual
│
├── figs/                                      # Gráficos e resultados visuais
│   ├── comparacao_radial_baselines_vs_MLP.png # Comparação entre Baselines e MLP
│   ├── comparacao_radial_mlp_vs_kbert.png     # Comparação entre MLP e K-BERT
│   ├── confusion_matrix_baseline_after_LC.png # Matriz de confusão do Baseline após correção
│   ├── confusion_matrix_conhecimento.png      # Matriz de confusão do modelo com conhecimento externo (MLP)
│   └── curva_aprendizagem_kbert_v6.png        # Curvas de aprendizagem do K-BERT
│
├── 1Cleanlab_first_detection.ipynb            # Deteção de possíveis erros nos rótulos com Cleanlab
├── 2Voting_and_retrain_baseline_and_mlp.ipynb # Correção por ensemble e treino dos modelos Baseline e MLP
├── 3Retrain_K-Bert.ipynb                      # Treino e avaliação do K-BERT com conhecimento externo
│
├── 4baseline_comparation_baselines_vs_mlp.py  # Cria o gráfico de comparação entre Baseline e MLP
├── 4baseline_comparation_mlp_vs_kbert.py      # Cria o gráfico de comparação entre MLP e K-BERT
│
└── matriz_classificação.txt                   # Resultados das matrizes de classificação
```

## 3. Ordem de execução

1. `2Cleanlab_first_detection.ipynb` – Identificação de possíveis erros nos rótulos.
2. `2Voting_and_retrain_baseline_and_mlp.ipynb` – Correção dos rótulos e treino dos modelos.
3. `3Retrain_K-Bert.ipynb` – Treino e avaliação do K-BERT.
4. `1baseline_comparation_baselines_vs_mlp.py` – Comparação entre Baseline e MLP.
5. `1baseline_comparation_mlp_vs_kbert.py` – Comparação entre MLP e K-BERT.

## 4. Execução
Executar os notebooks pela ordem indicada, garantindo que os ficheiros gerados em cada etapa estão disponíveis para as etapas seguintes. Os scripts de comparação devem ser executados após o treino dos respetivos modelos.
