'''
==================================================
DATASET STATISTICS (spaCy + BERTimbau + Wikidata)
==================================================
Total de frases: 6191
Frases com pelo menos 1 entidade ligada: 4020 (64.93%)

Demorou 3 horas e 55 minutos

Média e Desvio Padrão de entidades por classe:
            mean       std  count
classe                           
-1      0.805176  1.136131   1391
 0      1.551391  1.658636   4242
 1      1.498208  1.508503    558

Top 15 Entidades Mais Frequentes:
   Lula: 338
   Bolsonaro: 266
   Brasil: 184
   PT: 164
   Jair Bolsonaro: 103
   PL: 85
   Luiz Inácio Lula da Silva: 84
   Senado: 76
   Câmara: 76
   STF: 70
   TSE: 68
   Renan: 59
   São Paulo: 57
   Moro: 51
   ONU: 45

15 Exemplos de Frases com Entidades:

Sentence (Class -1): "Não houve sobreviventes", disse Okala....
    - Okala (LOC) -> Q109791897 (Okalakom)

Sentence (Class 0): O avião explodiu e se incendiou, acrescentou o porta-voz da ONU em Kinshasa, Jean-Tobias Okala....
    - ONU (ORG) -> Q25188868 (Onu)
    - Kinshasa (LOC) -> Q645492 (N'Djili International Airport)

Sentence (Class 0): Todos morreram quando o avião, prejudicado pelo mau tempo, não conseguiu chegar à pista de aterrissa...
    - Bukavu (LOC) -> Q96057016 (Bukavu General Hospital)
'''

import pandas as pd
import os
import spacy
import requests
import time
from tqdm import tqdm
import torch
from sentence_transformers import SentenceTransformer, util

# --- Setup ---
# Tenta carregar o modelo grande de português do spaCy, caso não esteja instalado, termina o programa com instruções
try:
    nlp = spacy.load("pt_core_news_lg")
except OSError:
    print("Error: Model not found. Run '!python -m spacy download pt_core_news_lg' in a new cell.")
    exit()

# Carregar o modelo BERTimbau para desambiguação de entidades
print("Loading BERTimbau for disambiguation...")
# Seleciona GPU (CUDA) se disponível e carrega o modelo BERTimbau para calcular similaridade semântica
device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer('neuralmind/bert-base-portuguese-cased', device=device)

# --- Função API Wikidata ---
# Consulta a API da Wikidata para obter até 10 entidades candidatas correspondentes ao texto da entidade
def get_wikidata_candidates(entity_text, lang="pt"):
    url = "https://www.wikidata.org/w/api.php"
    params = {
        "action": "wbsearchentities",
        "search": entity_text,
        "language": lang,
        "format": "json",
        "limit": 10
    }
    headers = {"User-Agent": "FactNews-NLP-Project/1.0 (contact: student@uc.pt)"}
    
    # Efetua o pedido HTTP com timeout e devolve a lista de resultados (ou lista vazia em caso de erro)
    try:
        response = requests.get(url, params=params, headers=headers, timeout=30)
        data = response.json()
        return data.get("search", [])
    except Exception:
        return []

# --- Função de desambiguação usando BERT ---
# Escolhe o candidato da Wikidata cuja representação (rótulo + descrição) tem maior similaridade do cosseno com a frase original
def disambiguate_entity(sentence, candidates):
    if not candidates:
        return None, None
        
    # Codificar a frase original para obter o embedding semântico
    sentence_embedding = model.encode(sentence, convert_to_tensor=True)
    
    best_qid = None
    best_label = None
    best_score = -1
    
    # Avalia cada candidato obtido da Wikidata
    for cand in candidates:
        qid = cand.get("id")
        label = cand.get("label")
        desc = cand.get("description", "")
        
        # Criar o texto combinando rótulo e descrição para melhor contexto
        cand_text = f"{label}: {desc}" if desc else label
        
        # Codificar a descrição do candidato
        cand_embedding = model.encode(cand_text, convert_to_tensor=True)
        
        # Calcular similaridade do cosseno
        score = util.pytorch_cos_sim(sentence_embedding, cand_embedding).item()
        
        # Atualiza o melhor candidato caso o score atual seja superior ao máximo registado
        if score > best_score:
            best_score = score
            best_qid = qid
            best_label = label
            
    return best_qid, best_label

# --- Função de processamento principal ---
# Lê o dataset, extrai entidades com spaCy, procura candidatos na Wikidata, desambigua com BERT e guarda os resultados em CSV
def process_dataset(input_path, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    print(f"Loading dataset from {input_path}...")
    df = pd.read_csv(input_path)
    
    results = []
    print("Extracting entities with spaCy and disambiguating with BERT...")
    
    # Itera por todas as linhas do DataFrame
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
        # Limpa aspas triplas e espaços extra da frase
        sentence = str(row['sentences']).replace('"""', '').strip()
        classe = row['classe']
        
        # Executa o reconhecimento de entidades nomeadas (NER) com o spaCy
        doc = nlp(sentence)
        entities_found = []
        
        # Para cada entidade detetada na frase
        for ent in doc.ents:
            # 1. Ir buscar candidatos na Wikidata (primeiro em português, depois em inglês se não houver resultados)
            candidates = get_wikidata_candidates(ent.text, lang="pt")
            if not candidates:
                candidates = get_wikidata_candidates(ent.text, lang="en")
            
            # 2. Desambiguar com BERT
            if candidates:
                qid, wikidata_label = disambiguate_entity(sentence, candidates)
                
                # Guarda os metadados e o QID escolhido se a desambiguação tiver sucesso
                if qid: 
                    entities_found.append({
                        'word': ent.text,
                        'spacy_label': ent.label_,
                        'qid': qid,
                        'wikidata_label': wikidata_label,
                        'start_char': ent.start_char,
                        'end_char': ent.end_char
                    })
            
            time.sleep(0.1)
                
        # Imprime exemplos de frases processadas a cada 50 frases
        if len(results) % 50 == 0:
            print(f"\n--- Sentence {len(results)} ---")
            print(f"Text: {sentence[:80]}...")
            if entities_found:
                for e in entities_found:
                    print(f"  -> {e['word']} ({e['spacy_label']}) -> {e['qid']} ({e['wikidata_label']})")
            else:
                print("  -> No entities linked.")
                
        # Adiciona o registo da frase processada à lista de resultados
        results.append({
            'id_sente': row['id_sente'],
            'classe': classe,
            'sentence': sentence,
            'entities': entities_found 
        })
        
        # Guarda resultados parciais a cada 100 frases para evitar perda de dados em caso de interrupção
        if len(results) % 100 == 0:
            pd.DataFrame(results).to_csv(output_path, index=False)
            
    # Guarda o DataFrame final completo no ficheiro CSV de destino
    df_results = pd.DataFrame(results)
    df_results.to_csv(output_path, index=False)
    print(f"\nResults saved to: {output_path}")
    return df_results

# --- Função de estatísticas ---
# Calcula e imprime estatísticas gerais, distribuição por classe, top entidades e exemplos de frases anotadas
def show_statistics(df_results):
    print("\n" + "="*50)
    print("DATASET STATISTICS (spaCy + BERTimbau + Wikidata)")
    print("="*50)
    
    # Conta quantas entidades foram ligadas em cada frase e calcula o total com pelo menos uma entidade
    df_results['num_entities'] = df_results['entities'].apply(len)
    total = len(df_results)
    with_ents = (df_results['num_entities'] > 0).sum()
    
    print(f"Total de frases: {total}")
    print(f"Frases com pelo menos 1 entidade ligada: {with_ents} ({(with_ents/total)*100:.2f}%)")
    
    # Apresenta média, desvio padrão e contagem de entidades agrupadas pela coluna 'classe'
    print("\nMédia e Desvio Padrão de entidades por classe:")
    print(df_results.groupby('classe')['num_entities'].agg(['mean', 'std', 'count']))
    
    # Agrega todas as palavras de entidades ligadas e exibe as 15 mais frequentes
    all_words = []
    for ent_list in df_results['entities']:
        for e in ent_list:
            all_words.append(e['word'])
            
    if all_words:
        counts = pd.Series(all_words).value_counts().head(15)
        print("\nTop 15 Entidades Mais Frequentes:")
        for word, count in counts.items():
            print(f"   {word}: {count}")
    else:
        print("\nNenhuma entidade encontrada no dataset.")

    # Top 15 entidades
    # Mostra as primeiras 15 frases que contêm entidades ligadas e os respetivos detalhes
    print("\n15 Exemplos de Frases com Entidades:")
    examples = df_results[df_results['num_entities'] > 0].head(15)
    if not examples.empty:
        for _, row in examples.iterrows():
            print(f"\nSentence (Class {row['classe']}): {row['sentence'][:100]}...")
            for ent in row['entities']:
                print(f"    - {ent['word']} ({ent['spacy_label']}) -> {ent['qid']} ({ent['wikidata_label']})")
    else:
        print("Nenhum exemplo disponível.")

# Ponto de entrada principal do script: define os caminhos de entrada/saída, processa o dataset e exibe estatísticas
if __name__ == "__main__":
    INPUT_CSV = "factnews.csv"
    OUTPUT_CSV = "/content/drive/MyDrive/FactNews_Project/entities_bert_disambiguated.csv"
    
    df_results = process_dataset(INPUT_CSV, OUTPUT_CSV)
    show_statistics(df_results)