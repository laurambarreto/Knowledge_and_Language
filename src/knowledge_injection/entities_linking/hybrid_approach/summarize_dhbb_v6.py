import os
import json
import re
import torch
import spacy
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from google.colab import drive

# --- 1. Montar Drive e caminhos ---
drive.mount('/content/drive')

BASE_DIR = "/content/drive/MyDrive/FactNews_Project"
INPUT_CSV = f"{BASE_DIR}/factnews.csv"
DHBB_INPUT_JSON = f"{BASE_DIR}/dhbb_corpus.json"
DHBB_OUTPUT_JSON = f"{BASE_DIR}/dhbb_corpus_summarized_v6.json"
MODEL_NAME = "csebuetnlp/mT5_multilingual_XLSum"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"A usar dispositivo: {device}")

# --- 2. Carregar DHBB original ---
with open(DHBB_INPUT_JSON, "r", encoding="utf-8") as f:
    dhbb_corpus = json.load(f)
print(f"Total de entidades no DHBB: {len(dhbb_corpus)}")

# --- 3. Extrair entidades do dataset ---
print("A identificar entidades relevantes no factnews.csv com spaCy...")
nlp = spacy.load("pt_core_news_lg")
df = pd.read_csv(INPUT_CSV)

entidades_dataset = set()
for sentence in tqdm(df['sentences'].dropna(), desc="A extrair entidades"):
    doc = nlp(str(sentence).replace('"""', '').strip())
    for ent in doc.ents:
        entidades_dataset.add(ent.text)

# --- 4. Cruzamento ULTRA-RÁPIDO (2 segundos em vez de 20 min) ---
dhbb_lower = [(title, title.lower(), text) for title, text in dhbb_corpus.items()]
dhbb_relevantes = {}

for word in tqdm(entidades_dataset, desc="A cruzar com DHBB"):
    w_low = word.lower()
    if len(w_low) < 2:
        continue
    pattern = None
    for title, t_low, text in dhbb_lower:
        if title in dhbb_relevantes:
            continue
        # Filtro instantâneo em C antes de correr regex
        if w_low in t_low or t_low in w_low:
            if pattern is None:
                pattern = re.compile(r'\b' + re.escape(w_low) + r'\b')
            if pattern.search(t_low) or re.search(r'\b' + re.escape(t_low) + r'\b', w_low):
                dhbb_relevantes[title] = text
                break

print(f"Entidades do DHBB a resumir: {len(dhbb_relevantes)}")

# --- 5. Retomar checkpoint se já existir ---
if os.path.exists(DHBB_OUTPUT_JSON):
    with open(DHBB_OUTPUT_JSON, "r", encoding="utf-8") as f:
        dhbb_summarized = json.load(f)
    print(f"Checkpoint encontrado! A retomar a partir de {len(dhbb_summarized)} resumos já feitos.")
else:
    dhbb_summarized = {}

# Filtrar apenas os que faltam resumir
pendentes = {k: v for k, v in dhbb_relevantes.items() if k not in dhbb_summarized}
print(f"Faltam resumir: {len(pendentes)} entidades.")

# --- 6. Carregar modelo de Sumarização ---
if pendentes:
    print(f"A carregar modelo {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    def resumir_texto(texto, max_length=65, min_length=15):
        texto_limpo = re.sub(r'\s+', ' ', texto).strip()
        if len(texto_limpo.split()) < 20:
            return texto_limpo

        inputs = tokenizer(
            texto_limpo,
            max_length=512,
            truncation=True,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            summary_ids = model.generate(
                inputs["input_ids"],
                max_length=max_length,
                min_length=min_length,
                num_beams=4,
                no_repeat_ngram_size=2,
                early_stopping=True
            )
        return tokenizer.decode(summary_ids[0], skip_special_tokens=True)

    # --- 7. Gerar resumos, mostrar exemplos e guardar de 50 em 50 ---
    feitos_agora = 0
    for title, text in tqdm(pendentes.items(), desc="A resumir verbetes"):
        resumo = resumir_texto(text)
        dhbb_summarized[title] = f"{title}: {resumo}"
        feitos_agora += 1

        # Mostrar os primeiros 10 e depois 1 a cada 25 para validar a qualidade
        if feitos_agora <= 10 or feitos_agora % 25 == 0:
            tqdm.write(f"\n[{feitos_agora}] {dhbb_summarized[title]}")

        # Guardar checkpoint de 50 em 50
        if feitos_agora % 50 == 0:
            with open(DHBB_OUTPUT_JSON, "w", encoding="utf-8") as f:
                json.dump(dhbb_summarized, f, ensure_ascii=False, indent=2)

    # Guardar no final
    with open(DHBB_OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(dhbb_summarized, f, ensure_ascii=False, indent=2)

print(f"\nConcluído! Total de {len(dhbb_summarized)} resumos guardados em: {DHBB_OUTPUT_JSON}")