# Importação de bibliotecas padrão e de terceiros para manipulação de ficheiros, regex, deep learning, NLP, dados e Google Colab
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
# Monta o Google Drive no diretório /content/drive para aceder e guardar ficheiros persistentes
drive.mount('/content/drive')

# Define os caminhos base do projeto e dos ficheiros de entrada/saída, e o modelo de sumarização
BASE_DIR = "/content/drive/MyDrive/FactNews_Project"
INPUT_CSV = f"{BASE_DIR}/factnews.csv"
DHBB_INPUT_JSON = f"{BASE_DIR}/dhbb_corpus.json"
DHBB_OUTPUT_JSON = f"{BASE_DIR}/dhbb_corpus_summarized_v6.json"
MODEL_NAME = "csebuetnlp/mT5_multilingual_XLSum"

# Seleciona a GPU (CUDA) se disponível, caso contrário, utiliza o CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"A usar dispositivo: {device}")

# --- 2. Carregar DHBB original ---
# Lê o ficheiro JSON com o corpus DHBB completo para memória
with open(DHBB_INPUT_JSON, "r", encoding="utf-8") as f:
    dhbb_corpus = json.load(f)
print(f"Total de entidades no DHBB: {len(dhbb_corpus)}")

# --- 3. Extrair entidades do dataset ---
# Carrega o modelo grande de língua portuguesa do spaCy e lê o CSV do dataset
print("A identificar entidades relevantes no factnews.csv com spaCy...")
nlp = spacy.load("pt_core_news_lg")
df = pd.read_csv(INPUT_CSV)

# Percorre as frases não nulas da coluna 'sentences', limpa aspas triplas e recolhe as entidades nomeadas únicas
entidades_dataset = set()
for sentence in tqdm(df['sentences'].dropna(), desc="A extrair entidades"):
    doc = nlp(str(sentence).replace('"""', '').strip())
    for ent in doc.ents:
        entidades_dataset.add(ent.text)

# --- 4. Cruzamento das entidades com os títulos do DHBB ---
# Pré-calcula versões em minúsculas dos títulos do DHBB para acelerar as comparações
dhbb_lower = [(title, title.lower(), text) for title, text in dhbb_corpus.items()]
dhbb_relevantes = {}

# Cruza cada entidade extraída do dataset com os títulos do DHBB
for word in tqdm(entidades_dataset, desc="A cruzar com DHBB"):
    w_low = word.lower()
    # Ignora entidades muito curtas (menos de 2 caracteres)
    if len(w_low) < 2:
        continue
    pattern = None
    for title, t_low, text in dhbb_lower:
        # Salta títulos já adicionados aos relevantes
        if title in dhbb_relevantes:
            continue
        # Filtro instantâneo em C antes de correr regex
        if w_low in t_low or t_low in w_low:
            # Compila a expressão regular de fronteira de palavra apenas quando o filtro de substring passa
            if pattern is None:
                pattern = re.compile(r'\b' + re.escape(w_low) + r'\b')
            # Confirma correspondência exata por fronteira de palavra num ou noutro sentido
            if pattern.search(t_low) or re.search(r'\b' + re.escape(t_low) + r'\b', w_low):
                dhbb_relevantes[title] = text
                break

print(f"Entidades do DHBB a resumir: {len(dhbb_relevantes)}")

# --- 5. Retomar checkpoint se já existir ---
# Carrega resumos previamente guardados para não repetir trabalho em caso de interrupção
if os.path.exists(DHBB_OUTPUT_JSON):
    with open(DHBB_OUTPUT_JSON, "r", encoding="utf-8") as f:
        dhbb_summarized = json.load(f)
    print(f"Checkpoint encontrado! A retomar a partir de {len(dhbb_summarized)} resumos já feitos.")
else:
    dhbb_summarized = {}

# Filtrar apenas os que faltam resumir
# Cria um dicionário apenas com as entidades relevantes ainda ausentes do ficheiro de saída
pendentes = {k: v for k, v in dhbb_relevantes.items() if k not in dhbb_summarized}
print(f"Faltam resumir: {len(pendentes)} entidades.")

# --- 6. Carregar modelo de Sumarização ---
# Só carrega o tokenizador e o modelo Seq2Seq se existirem entidades pendentes
if pendentes:
    print(f"A carregar modelo {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)
    # Coloca o modelo em modo de avaliação
    model.eval()

    # Define a função auxiliar para limpar e resumir o texto de uma descrição
    def resumir_texto(texto, max_length=65, min_length=15):
        # Normaliza espaços em branco e quebras de linha num único espaço
        texto_limpo = re.sub(r'\s+', ' ', texto).strip()
        # Se o texto tiver menos de 20 palavras, devolve-o diretamente sem resumir
        if len(texto_limpo.split()) < 20:
            return texto_limpo

        # Tokeniza e trunca a entrada até 512 tokens, enviando os tensores para o dispositivo ativo
        inputs = tokenizer(
            texto_limpo,
            max_length=512,
            truncation=True,
            return_tensors="pt"
        ).to(device)

        # Gera a sequência resumida sem calcular gradientes usando beam search
        with torch.no_grad():
            summary_ids = model.generate(
                inputs["input_ids"],
                max_length=max_length,
                min_length=min_length,
                num_beams=4,
                no_repeat_ngram_size=2,
                early_stopping=True
            )
        # Descodifica os IDs gerados para texto limpo, removendo tokens especiais
        return tokenizer.decode(summary_ids[0], skip_special_tokens=True)

    # --- 7. Gerar resumos, mostrar exemplos e guardar de 50 em 50 ---
    feitos_agora = 0
    for title, text in tqdm(pendentes.items(), desc="A resumir descrições"):
        # Gera o resumo e formata a entrada com o título da entidade
        resumo = resumir_texto(text)
        dhbb_summarized[title] = f"{title}: {resumo}"
        feitos_agora += 1

        # Mostrar os primeiros 10 e depois 1 a cada 25 para validar a qualidade
        if feitos_agora <= 10 or feitos_agora % 25 == 0:
            tqdm.write(f"\n[{feitos_agora}] {dhbb_summarized[title]}")

        # Guardar checkpoint de 50 em 50
        # Persiste o progresso no JSON a cada 50 descrições processadas nesta execução
        if feitos_agora % 50 == 0:
            with open(DHBB_OUTPUT_JSON, "w", encoding="utf-8") as f:
                json.dump(dhbb_summarized, f, ensure_ascii=False, indent=2)

    # Guardar no final
    # Grava o dicionário completo atualizado no ficheiro JSON de saída ao terminar o ciclo
    with open(DHBB_OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(dhbb_summarized, f, ensure_ascii=False, indent=2)

# Exibe a mensagem final com o total acumulado de resumos guardados
print(f"\nConcluído! Total de {len(dhbb_summarized)} resumos guardados em: {DHBB_OUTPUT_JSON}")