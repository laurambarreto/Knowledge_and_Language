'''
==================================================
RELATÓRIO DE COBERTURA E DESEMPATES (V6 FINAL)
==================================================
Fixed_Dict (direto):          1799
Só DHBB tinha candidato:      746
Só Wikidata tinha candidato:  2458
Ambas tinham (Desempates):    738
  -> DHBB ganhou:             297 (40.2%)
  -> Wikidata ganhou:         441 (59.8%)

==================================================
DATASET STATISTICS (V6 FINAL - DHBB RESUMIDO)
==================================================
Frases com entidades ligadas: 3181 (51.38%)

Média por classe:
            mean       std  count
classe                           
-1      0.519051  0.859666   1391
 0      1.037482  1.343155   4242
 1      1.107527  1.304287    558

Origem das Entidades:
Wikidata_Heuristic    2899
Fixed_Dict            1799
DHBB                  1043
Name: count, dtype: int64
'''

import pandas as pd
import os
import spacy
import requests
import time
import json
import re
import torch
import ast
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, util
from google.colab import drive

# --- 1. Montar Drive e Setup ---
drive.mount('/content/drive')

BASE_DIR = "/content/drive/MyDrive/FactNews_Project"
INPUT_CSV = f"{BASE_DIR}/factnews.csv"
DHBB_JSON = f"{BASE_DIR}/dhbb_corpus_summarized_v7.json"
OUTPUT_CSV = f"{BASE_DIR}/entities_hybrid_linked_v7_final.csv"

nlp = spacy.load("pt_core_news_lg")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"A carregar SentenceTransformer em {device}...")
embedder = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2', device=device)

try:
    with open(DHBB_JSON, "r", encoding="utf-8") as f:
        DHBB_CORPUS = json.load(f)
    print(f"DHBB resumido carregado: {len(DHBB_CORPUS)} entidades.")
except FileNotFoundError:
    DHBB_CORPUS = {}
    print(f"Aviso: {DHBB_JSON} não encontrado.")

# Pré-computar títulos em minúsculas para pesquisa rápida
DHBB_ITEMS = [(title, title.lower(), desc) for title, desc in DHBB_CORPUS.items()]

# QIDS_FIXOS 100% verificado
QIDS_FIXOS = {
    "Lula": "Q37181", "Luiz Inácio Lula da Silva": "Q37181",
    "Bolsonaro": "Q10304982", "Jair Bolsonaro": "Q10304982",
    "Ciro": "Q744798", "Ciro Gomes": "Q744798",
    "Soraya": "Q59284361", "Soraya Thronicke": "Q59284361",
    "Mantega": "Q1359689", "Guido Mantega": "Q1359689",
    "Moro": "Q19607958", "Sergio Moro": "Q19607958", "Sérgio Moro": "Q19607958",
    "Dunga": "Q215890", "Ronaldinho": "Q39444", "Ronaldinho Gaúcho": "Q39444",
    "Thiago Pereira": "Q540294",
    "PT": "Q657089", "PL": "Q2731720", "PSDB": "Q1322897", "MDB": "Q1322751",
    "PDT": "Q1414708", "PSOL": "Q1754827", "PTB": "Q1576143", "União Brasil": "Q108837483",
    "PCC": "Q1851018", "Globo": "Q106562841", "TV Globo": "Q106562841",
    "CET": "Q18477591", "MP": "Q11775750", "Ministério Público": "Q11775750",
    "ONU": "Q1065", "Nações Unidas": "Q1065",
    "Brasil": "Q155", "São Paulo": "Q174", "Rio de Janeiro": "Q8678", "Brasília": "Q2844",
    "Europa": "Q46", "União Europeia": "Q458", "União Européia": "Q458",
    "União Soviética": "Q15180", "EUA": "Q30", "Estados Unidos": "Q30",
    "Congo": "Q974", "RDC": "Q974", "República Democrática do Congo": "Q974",
    "Kinshasa": "Q3838", "Bukavu": "Q222279"
}

BLACKLIST = {
    "estado", "casa", "novo", "terra", "rio", "país", "câmara", "senado", "república",
    "justiça", "norte", "sul", "leste", "oeste", "centro", "defesa", "conselho", "ação",
    "democracia", "progresso", "saúde", "educação", "nacional"
}

# Inicializar caches e dicionários em falta
WIKIDATA_CACHE = {}

def carregar_descricoes_fixas(qids_dict):
    """Vai buscar as descrições reais em PORTUGUÊS à Wikidata em lotes de 50 QIDs."""
    qids_unicos = list(set(qids_dict.values()))
    mapa_descricoes = {}
    url = "https://www.wikidata.org/w/api.php"
    headers = {"User-Agent": "FactNews-NLP-Project/1.0"}

    print(f"A obter descrições oficiais em PT para {len(qids_unicos)} QIDs fixos...")
    for i in range(0, len(qids_unicos), 50):
        lote = qids_unicos[i:i+50]
        params = {
            "action": "wbgetentities",
            "ids": "|".join(lote),
            "props": "labels|descriptions",
            "languages": "pt",
            "uselang": "pt",
            "format": "json"
        }
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=20).json()
            for qid, dados in resp.get("entities", {}).items():
                desc = dados.get("descriptions", {}).get("pt", {}).get("value", "")
                label = dados.get("labels", {}).get("pt", {}).get("value", qid)
                mapa_descricoes[qid] = f"{label}: {desc}." if desc else f"{label}."
        except Exception as e:
            print(f"Aviso ao obter lote de QIDs: {e}")
    return mapa_descricoes

# Carregar descrições oficiais para QIDs Fixos
DESCRICOES_QIDS_FIXOS = carregar_descricoes_fixas(QIDS_FIXOS)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "FactNews-NLP-Project/1.0 (https://uc.pt)"})

def search_wikidata_heuristic_pt(entity_text, spacy_label):
    """Pesquisa na Wikidata em português, com retry em rate-limit e sem guardar erros na cache."""
    chave = (entity_text.lower(), spacy_label)
    if chave in WIKIDATA_CACHE:
        return WIKIDATA_CACHE[chave]

    url = "https://www.wikidata.org/w/api.php"
    params = {
        "action": "wbsearchentities",
        "search": entity_text,
        "language": "pt",
        "uselang": "pt",
        "format": "json",
        "limit": 5
    }

    for tentativa in range(3):
        try:
            response = SESSION.get(url, params=params, timeout=20)

            # Se a Wikidata pedir para abrandar (HTTP 429), espera e tenta de novo
            if response.status_code == 429:
                espera = int(response.headers.get("Retry-After", 5))
                time.sleep(espera)
                continue

            response.raise_for_status()
            results = response.json().get("search", [])

            resultado = (None, None, None)
            for res in results:
                desc = res.get("description", "").lower()
                if not desc:
                    continue
                qid = res.get("id")
                label = res.get("label")

                if spacy_label == "PER":
                    if any(w in desc for w in ["político", "política", "pessoa", "ator", "atriz", "jornalista", "jogador", "futebolista", "escritor", "escritora", "ministro", "presidente", "governador", "senador", "deputado", "juiz", "advogado", "nadador", "técnico"]):
                        resultado = (qid, label, desc)
                        break
                elif spacy_label == "LOC":
                    if any(w in desc for w in ["país", "cidade", "capital", "estado", "município", "província", "aeroporto", "região", "continente", "distrito"]):
                        resultado = (qid, label, desc)
                        break
                elif spacy_label == "ORG":
                    if any(w in desc for w in ["organização", "empresa", "partido", "banco", "universidade", "instituto", "ministério", "tribunal", "órgão", "agência", "emissora", "jornal", "revista", "polícia", "força"]):
                        resultado = (qid, label, desc)
                        break

            # Só guarda na cache se o pedido teve sucesso!
            WIKIDATA_CACHE[chave] = resultado
            time.sleep(0.35)
            return resultado

        except Exception:
            time.sleep(2)

    # Se falhou as 3 tentativas, devolve None mas NÃO guarda na cache
    return (None, None, None)

def search_dhbb(word):
    """Procura correspondência rigorosa no DHBB já resumido."""
    w_low = word.lower()
    if len(w_low) < 2:
        return None, None
    pattern = None
    for dhbb_title, t_low, desc in DHBB_ITEMS:
        if w_low in t_low or t_low in w_low:
            if pattern is None:
                pattern = re.compile(r'\b' + re.escape(w_low) + r'\b')
            if pattern.search(t_low) or re.search(r'\b' + re.escape(t_low) + r'\b', w_low):
                return f"DHBB_{dhbb_title}", desc
    return None, None

def process_dataset(input_path, output_path):
    df = pd.read_csv(input_path)

    # Retomar do checkpoint se o ficheiro já existir
    if os.path.exists(output_path):
        df_done = pd.read_csv(output_path)
        df_done['entities'] = df_done['entities'].apply(ast.literal_eval)
        start_idx = len(df_done)
        results = df_done.to_dict('records')
        print(f"A retomar da frase {start_idx} de {len(df)} (faltam {len(df) - start_idx})...")
    else:
        start_idx = 0
        results = []

    df_restante = df.iloc[start_idx:]
    desempates_count = 0
    stats = {"fixed_dict": 0, "only_dhbb": 0, "only_wiki": 0, "both_dhbb_won": 0, "both_wiki_won": 0}

    for idx, row in tqdm(df_restante.iterrows(), total=len(df_restante), desc="A processar V6"):
        sentence = str(row['sentences']).replace('"""', '').strip()
        doc = nlp(sentence)
        entities_found = []
        sent_emb = None

        for ent in doc.ents:
            word = ent.text

            # 1. Blacklist
            if word.lower() in BLACKLIST:
                continue

            # 2. Dicionário Fixo (100% verificado)
            if word in QIDS_FIXOS:
                qid = QIDS_FIXOS[word]
                desc = DESCRICOES_QIDS_FIXOS.get(qid, f"{word}.")
                entities_found.append({
                    'word': word, 'qid': qid, 'description': desc, 'source': 'Fixed_Dict',
                    'start_char': ent.start_char, 'end_char': ent.end_char
                })
                stats["fixed_dict"] += 1
                continue

            # 3. Recolher candidatos do DHBB (resumido) e da Wikidata (PT)
            dhbb_qid, dhbb_desc = search_dhbb(word)
            wiki_qid, wiki_label, wiki_desc_raw = search_wikidata_heuristic_pt(word, ent.label_)
            wiki_desc = f"{wiki_label}: {wiki_desc_raw}." if wiki_qid else None

            # 4. Decisão: se ambos existem, desempatar por similaridade de cosseno
            if dhbb_qid and wiki_qid:
                if sent_emb is None:
                    sent_emb = embedder.encode(sentence, convert_to_tensor=True, show_progress_bar=False)

                cand_embs = embedder.encode([dhbb_desc, wiki_desc], convert_to_tensor=True, show_progress_bar=False)
                sim_dhbb = util.cos_sim(sent_emb, cand_embs[0]).item()
                sim_wiki = util.cos_sim(sent_emb, cand_embs[1]).item()

                desempates_count += 1
                vencedor = "DHBB" if sim_dhbb >= sim_wiki else "Wikidata_Heuristic"

                if desempates_count <= 5 or desempates_count % 25 == 0:
                    msg = (
                        f"\n--- [Desempate #{desempates_count}] Entidade: '{word}' ---\n"
                        f"Frase:    {sentence}\n"
                        f"DHBB     ({sim_dhbb:.3f}): {dhbb_desc}\n"
                        f"Wikidata ({sim_wiki:.3f}): {wiki_desc}\n"
                        f"-> Vencedor: {vencedor}\n"
                    )
                    tqdm.write(msg)

                if sim_dhbb >= sim_wiki:
                    stats["both_dhbb_won"] += 1
                    entities_found.append({
                        'word': word, 'qid': dhbb_qid, 'description': dhbb_desc,
                        'source': 'DHBB', 'start_char': ent.start_char, 'end_char': ent.end_char
                    })
                else:
                    stats["both_wiki_won"] += 1
                    entities_found.append({
                        'word': word, 'qid': wiki_qid, 'description': wiki_desc,
                        'source': 'Wikidata_Heuristic', 'start_char': ent.start_char, 'end_char': ent.end_char
                    })

            elif dhbb_qid:
                stats["only_dhbb"] += 1
                entities_found.append({
                    'word': word, 'qid': dhbb_qid, 'description': dhbb_desc,
                    'source': 'DHBB', 'start_char': ent.start_char, 'end_char': ent.end_char
                })

            elif wiki_qid:
                stats["only_wiki"] += 1
                entities_found.append({
                    'word': word, 'qid': wiki_qid, 'description': wiki_desc,
                    'source': 'Wikidata_Heuristic', 'start_char': ent.start_char, 'end_char': ent.end_char
                })

        results.append({
            'id_sente': row['id_sente'],
            'classe': row['classe'],
            'sentence': sentence,
            'entities': entities_found
        })

        if len(results) % 100 == 0:
            pd.DataFrame(results).to_csv(output_path, index=False)

    df_results = pd.DataFrame(results)
    df_results.to_csv(output_path, index=False)

    total_both = stats["both_dhbb_won"] + stats["both_wiki_won"]
    print("\n" + "="*50)
    print("RELATÓRIO DE COBERTURA E DESEMPATES (V6 FINAL)")
    print("="*50)
    print(f"Fixed_Dict (direto):          {stats['fixed_dict']}")
    print(f"Só DHBB tinha candidato:      {stats['only_dhbb']}")
    print(f"Só Wikidata tinha candidato:  {stats['only_wiki']}")
    print(f"Ambas tinham (Desempates):    {total_both}")
    if total_both > 0:
        print(f"  -> DHBB ganhou:             {stats['both_dhbb_won']} ({stats['both_dhbb_won']/total_both*100:.1f}%)")
        print(f"  -> Wikidata ganhou:         {stats['both_wiki_won']} ({stats['both_wiki_won']/total_both*100:.1f}%)")
    return df_results

def show_statistics(df_results):
    print("\n" + "="*50)
    print("DATASET STATISTICS (V6 FINAL - DHBB RESUMIDO)")
    print("="*50)
    df_results['num_entities'] = df_results['entities'].apply(len)
    total = len(df_results)
    with_ents = (df_results['num_entities'] > 0).sum()
    print(f"Frases com entidades ligadas: {with_ents} ({(with_ents/total)*100:.2f}%)")
    print("\nMédia por classe:")
    print(df_results.groupby('classe')['num_entities'].agg(['mean', 'std', 'count']))

    sources = [e['source'] for ent_list in df_results['entities'] for e in ent_list]
    if sources:
        print("\nOrigem das Entidades:")
        print(pd.Series(sources).value_counts())

if __name__ == "__main__":
    df_results = process_dataset(INPUT_CSV, OUTPUT_CSV)
    show_statistics(df_results)