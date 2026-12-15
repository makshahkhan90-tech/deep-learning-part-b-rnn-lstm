"""
Train RNN and LSTM on SAME splits - Part B
- Same train/val/test split for both models (seed=42, stratified 70/15/15)
- Same vocab, same preprocessing, same epochs, same optimizer
- Saves: rnn_weights.pth, lstm_weights.pth, training_curves.png, results.json

Run:
  python generate_dataset.py
  pip install torch scikit-learn matplotlib
  python train.py

Author: Shah Khan Aslam (F25-016) - Individual work, AI + Internet help allowed.
"""
import json, re, random, collections
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
try:
    from model import RNNFromScratch, LSTMFromScratch
except ImportError:
    from Model import RNNFromScratch, LSTMFromScratch
import csv

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

def clean(text):
    text = text.lower()
    text = re.sub(r"[^a-z ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# Load dataset
rows = []
with open("dataset.csv", encoding="utf-8") as f:
    r = csv.DictReader(f)
    for row in r:
        rows.append((clean(row["text"]), int(row["label"])))

texts = [t for t,_ in rows]
labels = [l for _,l in rows]

# Build vocab
counter = collections.Counter()
for t in texts:
    counter.update(t.split())
vocab = {"<pad>":0, "<unk>":1}
for w,_ in counter.most_common():
    vocab[w] = len(vocab)
print(f"Vocab size: {len(vocab)}, Dataset: {len(rows)}")

MAX_LEN = 20
def encode(text):
    ids = [vocab.get(w,1) for w in text.split()][:MAX_LEN]
    ids += [0]*(MAX_LEN-len(ids))
    return ids

X = [encode(t) for t in texts]
y = labels

# SAME split for both models - this is required by sir
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=SEED, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp)
print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

class DS(Dataset):
    def __init__(self, X, y): self.X, self.y = X, y
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return torch.tensor(self.X[i]), torch.tensor(self.y[i])

train_loader = DataLoader(DS(X_train, y_train), batch_size=32, shuffle=True)
val_loader = DataLoader(DS(X_val, y_val), batch_size=32)
test_loader = DataLoader(DS(X_test, y_test), batch_size=32)

def train_one(ModelClass, name):
    model = ModelClass(len(vocab), embed_dim=100, hidden_dim=128)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    crit = nn.CrossEntropyLoss()
    train_losses, val_accs = [], []
    for epoch in range(20):
        model.train(); total_loss=0
        for xb, yb in train_loader:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward(); opt.step()
            total_loss += loss.item()
        # val
        model.eval(); correct=0; total=0
        with torch.no_grad():
            for xb, yb in val_loader:
                pred = model(xb).argmax(1)
                correct += (pred==yb).sum().item(); total+=len(yb)
        acc = correct/total
        train_losses.append(total_loss/len(train_loader)); val_accs.append(acc)
        print(f"{name} Epoch {epoch+1}/20 Loss {total_loss/len(train_loader):.4f} Val Acc {acc:.4f}")
    # test
    model.eval(); preds=[]; trues=[]
    with torch.no_grad():
        for xb, yb in test_loader:
            preds.extend(model(xb).argmax(1).tolist()); trues.extend(yb.tolist())
    acc = accuracy_score(trues, preds); f1 = f1_score(trues, preds)
    print(f"\n{name} TEST Accuracy: {acc:.4f} F1: {f1:.4f}")
    print(classification_report(trues, preds, target_names=["Negative","Positive"]))
    torch.save(model.state_dict(), f"{name.lower()}_weights.pth")
    print(f"Saved {name.lower()}_weights.pth")
    return train_losses, val_accs, acc, f1, preds

rnn_loss, rnn_val, rnn_acc, rnn_f1, rnn_preds = train_one(RNNFromScratch, "RNN")
lstm_loss, lstm_val, lstm_acc, lstm_f1, lstm_preds = train_one(LSTMFromScratch, "LSTM")

# Curves
plt.figure(figsize=(10,4))
plt.subplot(1,2,1); plt.plot(rnn_loss, label="RNN"); plt.plot(lstm_loss, label="LSTM"); plt.title("Training Loss"); plt.legend()
plt.subplot(1,2,2); plt.plot(rnn_val, label="RNN"); plt.plot(lstm_val, label="LSTM"); plt.title("Validation Accuracy"); plt.legend()
plt.tight_layout(); plt.savefig("training_curves.png", dpi=150); print("Saved training_curves.png")

# Example predictions
print("\n--- Example Predictions (Test Set) ---")
_, X_test_texts, _, y_test_texts = train_test_split(texts, labels, test_size=0.15, random_state=SEED, stratify=labels)
for t, true in list(zip(X_test_texts, y_test_texts))[:10]:
    print(f"Text: {t} | True: {'Positive' if true==1 else 'Negative'}")

with open("results.json","w") as f:
    json.dump({"rnn_test_accuracy": rnn_acc, "rnn_f1": rnn_f1, "lstm_test_accuracy": lstm_acc, "lstm_f1": lstm_f1,
               "train": len(X_train), "val": len(X_val), "test": len(X_test), "vocab": len(vocab)}, f, indent=2)
print("\nDone. Check results.json")
