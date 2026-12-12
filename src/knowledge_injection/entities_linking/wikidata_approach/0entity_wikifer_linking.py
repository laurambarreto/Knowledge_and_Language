## Revelou-se inutilizável para o português, não extraída mais nenhuma entidade após algumas tentativas de uso.
## Estima-se que demorasse 2h20min

import pandas as pd
import os
from dotenv import load_dotenv
import requests
import time
from tqdm import tqdm
import json

# --- Configuração do Wikifier ---
# Carrega as variáveis de ambiente a partir de um ficheiro .env e obtém a chave da API do Wikifier
load_dotenv()
WIKIFIER_API_KEY = os.getenv("WIKIFIER_API_KEY")
WIKIFIER_URL = "http://www.wikifier.org/annotate-article"

# Verifica se a chave da API foi carregada corretamente
if not WIKIFIER_API_KEY:
    print("ERROR: API key not found. Check your .env file.")
else:
    print("API Key loaded successfully.")

# Envia um texto para a API do Wikifier em português e devolve a lista de anotações de entidades obtidas
def get_wikifier_annotations(text):
    if not WIKIFIER_API_KEY:
        return []
    
    # Original configuration
    # Define os parâmetros do pedido HTTP, incluindo idioma ('pt'), chave de utilizador e limiares de filtragem
    payload = {
        'text': text,
        'lang': 'pt',
        'userKey': WIKIFIER_API_KEY,
        'pageRankSqThreshold': '0.0',
        'applyPageRankSqThreshold': 'true',
        'nTopDfValuesToIgnore': '200',
        'nWordsToIgnoreFromList': '200',
        'wikiDataClasses': 'true',
        'wikiDataClassIds': 'false',
        'support': 'false',
        'ranges': 'true',
        'minLinkFrequency': '1',
        'includeCosines': 'true',
        'maxMentionEntropy': '3'
    }

    # Executa o pedido POST e devolve as anotações, em caso de erro de rede ou HTTP, regista o erro e retorna lista vazia
    try:
        response = requests.post(WIKIFIER_URL, data=payload, timeout=30)
        response.raise_for_status()
        data = response.json()
        return data.get("annotations", [])
    except Exception as e:
        print(f"Error connecting to API: {e}")
        return []

# Lê o CSV de entrada, anota cada frase através do Wikifier, guarda checkpoints e devolve o DataFrame com os resultados
def process_dataset(input_path, output_path):
    # Criar o diretório de saída se não existir
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    print(f"Loading dataset from {input_path}...")
    df = pd.read_csv(input_path)
    
    results = []
    print("Starting extraction and linking...")
    
    # Percorre todas as linhas do dataset com barra de progresso
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
        # Remove aspas triplas e espaços em branco nas extremidades da frase
        sentence = str(row['sentences']).replace('"""', '').strip()
        classe = row['classe']
        
        # Ir buscar as anotações do Wikifier para a frase atual
        wikifier_annots = get_wikifier_annotations(sentence)
        
        # Extrai o título, o QID da Wikidata e os índices de posição da primeira ocorrência de cada anotação válida
        entities_found = []
        for ann in wikifier_annots:
            qid = ann.get('wikiDataItemId')
            title = ann.get('title')
            ranges = ann.get('ranges', [])
            
            if qid and ranges:
                entities_found.append({
                    'word': title,
                    'qid': qid,
                    'start_char': ranges[0][0],
                    'end_char': ranges[0][1]
                })
        
        # Imprime um resumo do progresso e das entidades detetadas a cada 2 frases processadas
        if len(results) % 2 == 0:
            print(f"\n--- Sentence {len(results)} ---")
            print(f"Text: {sentence[:80]}...")
            if len(entities_found) > 0:
                for ent in entities_found:
                    print(f"  -> Found: {ent['word']} (QID: {ent['qid']})")
            else:
                print("  -> No entities found for this sentence.")
                
        # Regista a frase processada e a respetiva lista de entidades encontradas
        results.append({
            'id_sente': row['id_sente'],
            'classe': classe,
            'sentence': sentence,
            'entities': entities_found 
        })
        
        # Grava um ficheiro CSV intermédio a cada 100 frases processadas
        if len(results) % 100 == 0:
            pd.DataFrame(results).to_csv(output_path, index=False)
            
        # Aguarda 0,1 segundos entre pedidos para respeitar limites de taxa da API
        time.sleep(0.1) 

    # Guarda o DataFrame completo final no caminho de saída e devolve-o
    df_results = pd.DataFrame(results)
    df_results.to_csv(output_path, index=False)
    print(f"\nAll results successfully saved to: {output_path}")
    return df_results

# Calcula e apresenta estatísticas gerais, por classe, entidades mais frequentes e frases de exemplo
def show_statistics(df_results):
    print("\n" + "="*50)
    print("DATASET STATISTICS")
    print("="*50)

    # Conta quantas entidades foram detetadas por frase e quantas frases têm pelo menos uma entidade
    df_results['num_entities'] = df_results['entities'].apply(len)
    total = len(df_results)
    with_ents = (df_results['num_entities'] > 0).sum()
    
    print(f"Total sentences processed: {total}")
    print(f"Sentences with at least 1 entity: {with_ents} ({(with_ents/total)*100:.2f}%)")

    # Exibe a média, o desvio padrão e a contagem de entidades agrupadas por classe
    print("\nMean and Standard Deviation of entities per class:")
    print(df_results.groupby('classe')['num_entities'].agg(['mean', 'std', 'count']))
    
    # Top 15 entidades
    # Agrega todas as entidades detetadas e apresenta as 15 mais frequentes
    all_words = []
    for ent_list in df_results['entities']:
        for e in ent_list:
            all_words.append(e['word'])
            
    if all_words:
        counts = pd.Series(all_words).value_counts().head(15)
        print("\nTop 15 Most Frequent Entities:")
        for word, count in counts.items():
            print(f"   {word}: {count}")
    else:
        print("\nNo entities were found in the entire dataset.")

    # Mostra até 15 frases com entidades detetadas e respetivos nomes e QIDs
    print("\n15 Examples of Sentences with Detected Entities:")
    examples = df_results[df_results['num_entities'] > 0].head(15)
    if not examples.empty:
        for _, row in examples.iterrows():
            print(f"\nSentence (Class {row['classe']}): {row['sentence'][:100]}...")
            print("  Detected entities:")
            for ent in row['entities']:
                print(f"    - {ent['word']} (QID: {ent['qid']})")
    else:
        print("No examples available because no entities were extracted.")

# Ponto de entrada principal: define os caminhos de entrada e saída, executa o processamento e mostra as estatísticas
if __name__ == "__main__":
    INPUT_CSV = "factnews.csv"
    OUTPUT_CSV = "/content/drive/MyDrive/FactNews_Project/entities_wikifier.csv"
    
    df_results = process_dataset(INPUT_CSV, OUTPUT_CSV)
    show_statistics(df_results)