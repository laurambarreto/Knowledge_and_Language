# Extração e Ligação de Entidades (Entity Linking) - FactNews

Este diretório contém as tentativas feitas para extrair entidades e conhecimento externo para as **6.191 frases** do dataset FactNews.

## Estrutura de Pastas

* `extracted_entities` — CSVs gerados com as entidades extraídas.
* `wikidata_approach` — Tentativas iniciais com Wikifier, spaCy e Wikidata.
* `hybrid_approach` — Abordagem híbrida que combina Dicionário Fixo, DHBB e Wikidata.

## Referência Base (spaCy)

### `spacy_coverage.py`

* Usando apenas o modelo pt_core_news_lg do spaCy (sem ligação a bases de conhecimento), foram detetadas entidades em **4171 frases (67,37%)**, num total de 9392 entidades. Este valor representa o **limite máximo de cobertura** para as restantes abordagens baseadas em spaCy.

## 1.ª Fase: Abordagem Wikidata (`wikidata_approach`)

### Wikifier (`entity_wikifer_linking.py`)

* Tentativa de extração direta através da API do Wikifier em português.
* Resultado: **Descartado**. Deixou de extrair entidades após poucas utilizações e tinha um tempo estimado elevado (~2h20min).

### spaCy + BERTimbau + Wikidata (`entity_bert_linking.py` e `auditoria_bert.py`)

* Extração com spaCy, pesquisa na Wikidata (PT/EN) e desambiguação por similaridade de cosseno com BERTimbau.
* Resultado: Cobertura de **64,93%** (4020 frases), mas demorou **3h55min**.
* Problema: A auditoria manual a 1193 entidades mostrou apenas **28,92% de precisão** (848 erros), ligando muitas vezes palavras a notícias específicas ou entidades sem relação (ex.: ligar "PT" ao Facebook).

### Heurística Otimizada + Dicionário Fixo (`entity_heuristic_optimized.py`)

* Substituição do BERTimbau por regras heurísticas baseadas no tipo de entidade do spaCy (PER, LOC, ORG) e criação de um dicionário manual para as entidades mais frequentes.
* Resultado: Tempo reduzido para **47 min**, cobertura de **47,04%** (2912 frases) e **100% de acerto no Top 15** de entidades. No entanto, ainda recorria a fallback em inglês e não usava contexto especializado de política brasileira.

## 2.ª Fase: Abordagem Híbrida (`hybrid_approach`)

Para melhorar a qualidade do contexto político em português, foi integrado o corpus do **DHBB** (Dicionário Histórico-Biográfico Brasileiro, processado em `parse_dhbb.py`), combinando três fontes: **Dicionário Fixo, DHBB e Wikidata**.

### V1 (`Entity_linking_hybrid_v1.py`)

* Baseline híbrido com 10 entidades fixas, pesquisa no DHBB e desambiguação na Wikidata com BERTimbau (limiar > 0.7). Atingiu **35,70% de cobertura** (~1h), mas o limiar demasiado alto bloqueou totalmente a Wikidata (**0 ligações**).

### V2 (`Entity_linking_hybrid_v2.py`)

* Expansão do dicionário fixo, adição de uma **blacklist** para ignorar palavras ambíguas (como "estado", "casa", "rio") e descida do limiar do BERTimbau para 0.55. Atingiu **35,76% de cobertura** (~1h), mas a Wikidata continuou quase sem efeito (**7 ligações**).

### V3 (`Entity_linking_hybrid_v3.py`)

* Remoção do BERTimbau na Wikidata, substituído por **filtro heurístico com cache**. As descrições do dicionário fixo passaram a ser obtidas da Wikidata e as do DHBB foram encurtadas para a primeira frase. Atingiu **38,88% de cobertura** (~1h) e desbloqueou a Wikidata (**581 ligações**).

### V4 (`Entity_linking_hybrid_v4.py`)

- Passou a ser **100% em português** na API da Wikidata (`uselang='pt'`), com ajustes no dicionário fixo (remoção de Moro e Thiago Pereira, Renan a ir para desempate), retoma automática por checkpoint e **desempate semântico com Sentence-BERT** (`paraphrase-multilingual-MiniLM-L12-v2`) quando DHBB e Wikidata encontram ambos candidato. Atingiu **39,22% de cobertura** (2428 frases, ~1h15min), com 1799 ligações do Dicionário Fixo, 1274 do DHBB e 808 da Wikidata.

### V5 - Versão Final (`Entity_linking_hybrid_v5.py`)

* Passou a ser **100% em português**, com correção de alguns QIDs fixos e retoma automática por checkpoint. Quando o DHBB e a Wikidata encontram ambos um candidato, é feito um **desempate semântico com Sentence-BERT** para escolher a melhor descrição. Atingiu **39,22% de cobertura** (2428 frases, ~1h15min), com 1799 ligações do Dicionário Fixo, 1274 do DHBB e 808 da Wikidata.

### V6 - Versão Final (`entity_linking_v6.py`)

- Passou a utilizar o corpus do **DHBB já resumido** (`dhbb_corpus_summarized_v6.json`) com pré-indexação em minúsculas e pesquisa otimizada, sessão HTTP persistente com tratamento de `HTTP 429` e *retry* sem guardar falhas em cache, além de integração com Google Drive e checkpoint a cada 100 frases. Atingiu **51,38% de cobertura** (**3181 frases**), num total de **5.741 ligações** (2899 da Wikidata, 1799 do Dicionário Fixo e 1043 do DHBB), com 738 desempates semânticos (59,8% vitórias da Wikidata e 40,2% do DHBB).

## Resumo Comparativo

| Abordagem | Cobertura (Frases) | Tempo Aprox. | Conclusão |
| --- | --- | --- | --- |
| spaCy (só NER) | 67,37% (4.171) | < 1 min | Limite máximo de deteção. |
| Wikifier | ~0% | ~2h20min | Inutilizável para português. |
| spaCy + BERTimbau + Wikidata | 64,93% (4020) | 3h55min | Alta cobertura, mas baixa precisão (28,92%). |
| Wikidata Heurística + Fixos | 47,04% (2912) | 47 min | Rápido e preciso no Top 15, mas com fallback em inglês. |
| Híbrido V1 | 35,70% (2210) | ~1h | Limiar do BERT bloqueou a Wikidata (0 ligações). |
| Híbrido V2 | 35,76% (2214) | ~1h | Blacklist reduziu ruído; Wikidata com apenas 7 ligações. |
| Híbrido V3 | 38,88% (2407) | ~1h | Heurística e cache desbloquearam a Wikidata (581 ligações). |
| Híbrido V4 | 39,22% (2428) | ~1h15min | 100% PT, checkpoint e desempate semântico. |
| **Híbrido V6 (Final)** | **51,38% (3181)** | — | **DHBB resumido, retry na API e maior cobertura.** |