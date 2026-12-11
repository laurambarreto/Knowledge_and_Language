'''
=======================================================
RESULTADOS FINAIS - GNN (GraphSAGE + BERTimbau + V7)
=======================================================
              precision    recall  f1-score   support

Citação (-1)     0.8470    0.9161    0.8802       417
   Facto (0)     0.9397    0.8696    0.9033      1273
    Viés (1)     0.4367    0.5952    0.5038       168

    accuracy                         0.8552      1858
   macro avg     0.7411    0.7936    0.7624      1858
weighted avg     0.8734    0.8552    0.8620      1858

Matriz de Confusão:
[[ 382   16   19]
 [  56 1107  110]
 [  13   55  100]]
 '''
# Instalar dependências no Colab se necessário:
# !pip install torch_geometric transformers scikit-learn pandas tqdm

import os
import ast
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv

# ==========================================
# 1. CONFIGURAÇÕES E CAMINHOS
# ==========================================

INPUT_CSV =  "/content/drive/MyDrive/FactNews_Project/final_extracted_entities_v7.csv"
CACHE_EMB_PATH = "gnn_embeddings_v7.pt"

MODEL_NAME = "neuralmind/bert-base-portuguese-cased"
BATCH_SIZE = 64
EPOCHS = 150
LR = 1e-3
WEIGHT_DECAY = 5e-4
HIDDEN_DIM = 256
DROPOUT = 0.4
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"A usar dispositivo: {device}")

# ==========================================
# 2. CARREGAR DATASET E EXTRAIR ENTIDADES
# ==========================================
df = pd.read_csv(INPUT_CSV)

# Deteta automaticamente se a coluna se chama 'entities' ou 'filtered_entities'
ent_col = "filtered_entities" if "filtered_entities" in df.columns else "entities"
df[ent_col] = df[ent_col].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else [])

# Mapear classes: -1 (Citação) -> 0 | 0 (Facto) -> 1 | 1 (Viés) -> 2
label_map = {-1: 0, 0: 1, 1: 2}
target_names = ["Citação (-1)", "Facto (0)", "Viés (1)"]
y_sentences = df["classe"].map(label_map).values

# Recolher entidades únicas (por QID) e construir arestas Frase <-> Entidade
entity_to_idx = {}
entity_texts = []
edges_src = []
edges_dst = []

num_sentences = len(df)

for sent_idx, ent_list in enumerate(df[ent_col]):
    for ent in ent_list:
        qid = ent.get("qid")
        desc = ent.get("description") or ent.get("word", "")
        if not qid or not desc:
            continue

        if qid not in entity_to_idx:
            entity_to_idx[qid] = num_sentences + len(entity_texts)
            entity_texts.append(str(desc))

        ent_node_idx = entity_to_idx[qid]
        # Aresta bidirecional: Frase <-> Entidade
        edges_src.extend([sent_idx, ent_node_idx])
        edges_dst.extend([ent_node_idx, sent_idx])

num_entities = len(entity_texts)
print(f"Nós de Frase: {num_sentences} | Nós de Entidade únicos: {num_entities} | Arestas: {len(edges_src)}")

# ==========================================
# 3. GERAR OU CARREGAR EMBEDDINGS (BERTimbau)
# ==========================================
@torch.no_grad()
def encode_texts(texts, tokenizer, model, batch_size=64, max_len=128):
    all_embs = []
    for i in tqdm(range(0, len(texts), batch_size), desc="A gerar embeddings"):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt"
        ).to(device)
        out = model(**enc)
        # Mean pooling com máscara de atenção
        mask = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
        pooled = torch.sum(out.last_hidden_state * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
        all_embs.append(pooled.cpu())
    return torch.cat(all_embs, dim=0)

if os.path.exists(CACHE_EMB_PATH):
    print(f"A carregar embeddings em cache de {CACHE_EMB_PATH}...")
    x = torch.load(CACHE_EMB_PATH)
else:
    print(f"A carregar {MODEL_NAME} para extrair embeddings...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    bert_model = AutoModel.from_pretrained(MODEL_NAME).to(device)
    bert_model.eval()

    sent_col = "sentence" if "sentence" in df.columns else "sentences"
    sent_texts = df[sent_col].fillna("").astype(str).tolist()

    sent_embs = encode_texts(sent_texts, tokenizer, bert_model, batch_size=BATCH_SIZE, max_len=128)
    ent_embs = encode_texts(entity_texts, tokenizer, bert_model, batch_size=BATCH_SIZE, max_len=96)

    x = torch.cat([sent_embs, ent_embs], dim=0)
    torch.save(x, CACHE_EMB_PATH)
    print(f"Embeddings guardados em {CACHE_EMB_PATH}!")

# ==========================================
# 4. CONSTRUIR GRAFO E SPLITS ESTRATIFICADOS
# ==========================================
edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long)

# Rótulos: entidades recebem -100 (ignoradas na loss)
y_all = torch.full((num_sentences + num_entities,), -100, dtype=torch.long)
y_all[:num_sentences] = torch.tensor(y_sentences, dtype=torch.long)

indices = np.arange(num_sentences)

# 70% treino+val / 30% teste
train_val_idx, test_idx = train_test_split(
    indices, test_size=0.30, stratify=y_sentences, random_state=SEED
)
# Dos 70%, tirar ~10% do total para validação
train_idx, val_idx = train_test_split(
    train_val_idx, test_size=0.143, stratify=y_sentences[train_val_idx], random_state=SEED
)

train_mask = torch.zeros(num_sentences + num_entities, dtype=torch.bool)
val_mask = torch.zeros(num_sentences + num_entities, dtype=torch.bool)
test_mask = torch.zeros(num_sentences + num_entities, dtype=torch.bool)

train_mask[train_idx] = True
val_mask[val_idx] = True
test_mask[test_idx] = True

data = Data(x=x, edge_index=edge_index, y=y_all).to(device)
train_mask, val_mask, test_mask = train_mask.to(device), val_mask.to(device), test_mask.to(device)

# ==========================================
# 5. DEFINIR MODELO GNN (GraphSAGE 2 Camadas)
# ==========================================
class FactNewsGNN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, dropout=0.4):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels // 2)
        self.bn2 = nn.BatchNorm1d(hidden_channels // 2)
        self.classifier = nn.Linear(hidden_channels // 2, out_channels)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        return self.classifier(x)

# Pesos de classe para mitigar desbalanceamento (foco na classe Viés)
class_weights = compute_class_weight(
    class_weight="balanced", classes=np.array([0, 1, 2]), y=y_sentences[train_idx]
)
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)

model = FactNewsGNN(
    in_channels=data.x.size(1),
    hidden_channels=HIDDEN_DIM,
    out_channels=3,
    dropout=DROPOUT
).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

# ==========================================
# 6. TREINO E AVALIAÇÃO (EARLY STOPPING EM MACRO-F1)
# ==========================================
best_val_f1 = 0.0
best_state = None

for epoch in range(1, EPOCHS + 1):
    model.train()
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    loss = criterion(out[train_mask], data.y[train_mask])
    loss.backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        val_preds = logits[val_mask].argmax(dim=1).cpu().numpy()
        val_true = data.y[val_mask].cpu().numpy()
        val_f1 = f1_score(val_true, val_preds, average="macro")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if epoch % 20 == 0 or epoch == 1:
        print(f"Época {epoch:03d} | Loss: {loss.item():.4f} | Val Macro-F1: {val_f1:.4f}")

# ==========================================
# 7. RESULTADOS FINAIS NO TEST SET
# ==========================================
model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    logits = model(data.x, data.edge_index)
    test_preds = logits[test_mask].argmax(dim=1).cpu().numpy()
    test_true = data.y[test_mask].cpu().numpy()

print("\n" + "=" * 55)
print("RESULTADOS FINAIS - GNN (GraphSAGE + BERTimbau + V7)")
print("=" * 55)
print(classification_report(test_true, test_preds, target_names=target_names, digits=4))
print("Matriz de Confusão:")
print(confusion_matrix(test_true, test_preds))