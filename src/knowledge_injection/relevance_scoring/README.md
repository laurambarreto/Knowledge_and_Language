# Relevance Scoring (Filtragem Semântica de Entidades)

## 1. Ideia e Motivação

Na etapa anterior de *Entity Linking* (abordagem híbrida), menções ambíguas no texto — como siglas curtas ou termos genéricos — podem ser associadas a entidades irrelevantes da base de conhecimento (por exemplo, ligar `"BA"` à fabricante de aviões *Boeing* ou `"CVR"` à mineradora *Vale*). Injetar descrições incorretas num modelo de classificação de texto introduz ruído semântico e pode prejudicar o desempenho.

O módulo **Relevance Scoring** filtra as entidades extraídas através de similaridade semântica:
1. Gera *embeddings* densos para a **frase** e para a **descrição da entidade** com o modelo multilingue `paraphrase-multilingual-MiniLM-L12-v2`.
2. Calcula a **similaridade de cosseno** entre cada par `(frase, descrição)`.
3. Aplica um **limiar de corte (`THRESHOLD = 0.20`)** para descartar associações pouco relevantes para o contexto da frase.
4. Mantém sempre as entidades provenientes de `Fixed_Dict`, independentemente da similaridade calculada.

---

## 2. Organização dos Ficheiros

    relevance_scoring/
    ├── figs/                               # Gráficos das distribuições de similaridade e impacto por classe
    │   ├── relevance_distribution_v3.png   # Gráfico de distribuição da versão 3
    │   ├── relevance_distribution_v4.png   # Gráfico de distribuição da versão 4
    │   └── relevance_distribution_v6.png   # Gráfico de distribuição da versão 6
    ├── final_extracted_entities_v4.csv     # Dataset filtrado correspondente à versão 4
    ├── final_extracted_entities_v6.csv     # Dataset filtrado (v6) com 6.191 frases prontas para treino
    └── relevance_scoring.py                # Script principal que calcula similaridades, filtra, gera gráficos e guarda o CSV

---

## 3. Como Executar

### Pré-requisitos
Instalar as dependências necessárias no ambiente Python:

    pip install pandas torch sentence-transformers matplotlib seaborn

### Passos de Execução
1. Verificar no topo de `relevance_scoring.py` se `INPUT_CSV` aponta para o ficheiro de entrada pretendido (por defeito `../entities_linking/extracted_entities/hybrid_approach/entities_hybrid_linked_v6_final.csv`) e se o diretório `figs/` existe.
2. Executar o script a partir da pasta `relevance_scoring/`:

    python relevance_scoring.py

O script utiliza `cuda` automaticamente se houver GPU disponível e recorre a `cpu` caso contrário.

---

## 4. Principais Descobertas (Versão v6)

Na execução sobre o dataset completo (**6.191 frases** e **5.741 pares `(frase, entidade)`**), obtiveram-se os seguintes resultados:

* **Retenção de entidades:** Com `THRESHOLD >= 0.20` (e preservação de `Fixed_Dict`), foram mantidas **5.164 de 5.741 entidades (89.9%)**, com similaridade média de **0.388**, mediana de **0.393**, mínimo de **-0.140** e máximo de **0.899**
* **Cobertura de frases antes e depois do filtro:** O total de frases com entidades passou de **3.181 (51.38%)** para **2.932 (47.36%)**, distribuídas pelas classes da seguinte forma:
  * **Citação (-1):** 485 para **445 frases** (num total de 1.391)
  * **Facto (0):** 2.375 para **2.182 frases** (num total de 4.242)
  * **Viés (1):** 321 para **305 frases** (num total de 558)
* **Comportamento por fonte na v6:**
  * **Fixed_Dict (n = 1.799):** Média de **0.42**, mediana de **0.43**, com **92%** acima do corte de `0.20`
  * **Wikidata_Heuristic (n = 2.899):** Média de **0.40**, mediana de **0.41**, com **89%** acima do corte de `0.20`
  * **DHBB (n = 1.043):** Média de **0.29**, mediana de **0.29**, com **74%** acima do corte de `0.20`
* **Comparação visual entre versões (`v3`, `v4` e `v6`):** Nos gráficos gerados, a proporção de entidades do `DHBB` com similaridade igual ou superior a `0.20` subiu de **41%** na `v3` e na `v4` para **74%** na `v6`, enquanto o volume de entidades em `Wikidata_Heuristic` aumentou de **581** (`v3`) e **808** (`v4`) para **2.899** (`v6`)