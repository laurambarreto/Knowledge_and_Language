# Importação de bibliotecas padrão e externas para ficheiros, expressões regulares, PyTorch, spaCy, pandas e embeddings semânticos
import os
import json
import re
import torch
import spacy
import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, util
from google.colab import drive

# --- 1. Montar Drive e caminhos ---
# Monta o Google Drive em /content/drive para ler dados e guardar o resultado final
drive.mount('/content/drive')

# Define os diretórios e caminhos dos ficheiros de entrada e saída do projeto
BASE_DIR = "/content/drive/MyDrive/FactNews_Project"
INPUT_CSV = f"{BASE_DIR}/factnews.csv"
DHBB_INPUT_JSON = f"{BASE_DIR}/dhbb_corpus.json"
DHBB_OUTPUT_JSON = f"{BASE_DIR}/dhbb_corpus_summarized_v7.json"

# Seleciona GPU (CUDA) se disponível, caso contrário, utiliza CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"A usar dispositivo: {device}")

# --- 2. Carregar DHBB original ---
# Carrega o corpus DHBB completo a partir de um ficheiro JSON
with open(DHBB_INPUT_JSON, "r", encoding="utf-8") as f:
    dhbb_corpus = json.load(f)
print(f"Total de entidades no DHBB: {len(dhbb_corpus)}")

# --- 3. Extrair entidades do dataset e cruzar com DHBB ---
# Carrega o modelo spaCy para português e lê o CSV com as frases do dataset
nlp = spacy.load("pt_core_news_lg")
df = pd.read_csv(INPUT_CSV)

# Extrai todas as entidades nomeadas únicas identificadas nas frases válidas da coluna 'sentences'
entidades_dataset = set()
for sentence in tqdm(df['sentences'].dropna(), desc="A extrair entidades"):
    doc = nlp(str(sentence).replace('"""', '').strip())
    for ent in doc.ents:
        entidades_dataset.add(ent.text)

# Prepara os títulos do DHBB em minúsculas para acelerar o cruzamento com as entidades extraídas
dhbb_lower = [(title, title.lower(), text) for title, text in dhbb_corpus.items()]
dhbb_relevantes = {}

# Cruza cada entidade encontrada no dataset com os títulos do DHBB usando filtro de substring e fronteira de palavra
for word in tqdm(entidades_dataset, desc="A cruzar com DHBB"):
    w_low = word.lower()
    # Ignora entidades com menos de 2 caracteres
    if len(w_low) < 2:
        continue
    pattern = None
    for title, t_low, text in dhbb_lower:
        # Evita reprocessar títulos já selecionados
        if title in dhbb_relevantes:
            continue
        # Verifica primeiro se há inclusão de substring antes de aplicar expressão regular
        if w_low in t_low or t_low in w_low:
            if pattern is None:
                pattern = re.compile(r'\b' + re.escape(w_low) + r'\b')
            # Garante correspondência por palavra completa (não apenas parte de outra palavra)
            if pattern.search(t_low) or re.search(r'\b' + re.escape(t_low) + r'\b', w_low):
                dhbb_relevantes[title] = text
                break

print(f"Entidades do DHBB a resumir: {len(dhbb_relevantes)}")

# --- 4. Carregar Sentence-BERT (mesmo modelo da V5) ---
# Carrega o modelo multilingue de embeddings de frases para calcular similaridade semântica
embedder = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2', device=device)

# Gera um resumo extrativo selecionando as frases mais próximas do centroide semântico do texto
def resumo_extrativo(texto, max_frases=2, max_chars=280):
    # Normaliza espaços em branco e segmenta o texto em frases com o spaCy
    texto_limpo = re.sub(r'\s+', ' ', texto).strip()
    doc = nlp(texto_limpo)
    
    # Separar em frases reais (ignorando fragmentos muito curtos)
    frases = [sent.text.strip() for sent in doc.sents if len(sent.text.strip()) > 25]
    # Trata casos limite com poucas ou nenhumas frases segmentadas
    if not frases:
        return texto_limpo[:max_chars]
    if len(frases) == 1:
        return frases[0][:max_chars]

    # Filtrar frases puramente de nascimento/filiação (se existirem outras)
    frases_uteis = [
        f for f in frases 
        if not any(p in f.lower() for p in ["nasceu em", "filho de", "filha de"])
    ]
    # Usa as frases filtradas se houver pelo menos uma, caso contrário, mantém todas as frases
    candidatas = frases_uteis if len(frases_uteis) >= 1 else frases

    # Calcular embeddings das frases e o centroide (tema central da descrição)
    embs = embedder.encode(candidatas, convert_to_tensor=True, show_progress_bar=False)
    centroide = embs.mean(dim=0, keepdim=True)
    # Calcula a similaridade do cosseno entre cada frase candidata e o centroide
    scores = util.cos_sim(embs, centroide).squeeze(1)

    # Ordenar índices por relevância (do maior score para o menor)
    indices_ordenados = torch.argsort(scores, descending=True).tolist()

    # Escolher até max_frases respeitando max_chars
    escolhidas = []
    tamanho_atual = 0
    for idx in indices_ordenados:
        frase = candidatas[idx]
        if len(escolhidas) == 0:
            # A primeira frase mais relevante entra sempre (cortada se passar muito do limite)
            escolhidas.append((idx, frase[:max_chars]))
            tamanho_atual += len(frase)
        elif len(escolhidas) < max_frases and (tamanho_atual + len(frase) + 1) <= max_chars:
            escolhidas.append((idx, frase))
            tamanho_atual += len(frase) + 1

    # Manter a ordem original do texto para fazer sentido ao ler
    escolhidas.sort(key=lambda x: x[0])
    # Junta as frases escolhidas num único resumo em texto corrido
    return " ".join([f for _, f in escolhidas])

# --- 5. Gerar resumos extrativos e guardar ---
# Cria os resumos para cada descrição relevante e imprime os 10 primeiros exemplos
dhbb_summarized = {}
for i, (title, text) in enumerate(tqdm(dhbb_relevantes.items(), desc="A gerar resumos extrativos"), 1):
    resumo = resumo_extrativo(text, max_frases=2, max_chars=280)
    dhbb_summarized[title] = f"{title}: {resumo}"

    if i <= 10:
        tqdm.write(f"\n[{i}] {dhbb_summarized[title]}")

# Guarda todos os resumos gerados num ficheiro JSON codificado em UTF-8
with open(DHBB_OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(dhbb_summarized, f, ensure_ascii=False, indent=2)

print(f"\nConcluído! {len(dhbb_summarized)} resumos limpos guardados em: {DHBB_OUTPUT_JSON}")