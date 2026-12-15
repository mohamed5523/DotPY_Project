"""
Session 1 · DotPy LLM Track
Sentiment classification on IMDB using an LSTM in PyTorch.
Simple, well-commented — meant to teach, not to win benchmarks.

Run:
    pip install torch torchtext==0.15.2  (or use the tf/keras version at the bottom)
    python sentiment_lstm.py
"""
import random
import re
from collections import Counter

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

# ------------------------------------------------------------------
# 1. Tiny toy dataset so the file runs anywhere (no downloads needed)
# ------------------------------------------------------------------
TOY = [
    ("this movie was absolutely wonderful and touching", 1),
    ("i loved the acting and the story was beautiful", 1),
    ("great film with an amazing soundtrack", 1),
    ("a masterpiece i will watch again", 1),
    ("boring plot bad acting waste of time", 0),
    ("i hated every minute of this awful movie", 0),
    ("terrible direction and a weak ending", 0),
    ("dull characters and predictable story", 0),
] * 40  # duplicate for a small training signal

random.shuffle(TOY)

# ------------------------------------------------------------------
# 2. Preprocessing: tokenize, build vocab, encode
# ------------------------------------------------------------------
def tokenize(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return text.split()

counter = Counter()
for txt, _ in TOY:
    counter.update(tokenize(txt))

# reserve 0 for <pad>, 1 for <unk>
vocab = {"<pad>": 0, "<unk>": 1}
for w, _ in counter.most_common():
    vocab[w] = len(vocab)

def encode(text, max_len=12):
    ids = [vocab.get(t, 1) for t in tokenize(text)][:max_len]
    ids += [0] * (max_len - len(ids))
    return ids

# ------------------------------------------------------------------
# 3. Dataset
# ------------------------------------------------------------------
class ReviewDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs
    def __len__(self):
        return len(self.pairs)
    def __getitem__(self, i):
        txt, lbl = self.pairs[i]
        return torch.tensor(encode(txt)), torch.tensor(lbl, dtype=torch.float)

train = ReviewDataset(TOY[:250])
test  = ReviewDataset(TOY[250:])
train_dl = DataLoader(train, batch_size=16, shuffle=True)
test_dl  = DataLoader(test,  batch_size=16)

# ------------------------------------------------------------------
# 4. Model: Embedding → LSTM → Linear → Sigmoid
# ------------------------------------------------------------------
class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, emb_dim=32, hidden=64):
        super().__init__()
        self.emb  = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True)
        self.fc   = nn.Linear(hidden, 1)
    def forward(self, x):
        e = self.emb(x)                    # (B, T, E)
        _, (h, _) = self.lstm(e)           # h: (1, B, H) — last hidden
        return self.fc(h.squeeze(0)).squeeze(-1)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentimentLSTM(len(vocab)).to(device)
opt   = torch.optim.Adam(model.parameters(), lr=1e-2)
loss_fn = nn.BCEWithLogitsLoss()

# ------------------------------------------------------------------
# 5. Train
# ------------------------------------------------------------------
for epoch in range(6):
    model.train()
    total_loss = 0
    for x, y in train_dl:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        opt.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1} · loss {total_loss/len(train_dl):.3f}")

# ------------------------------------------------------------------
# 6. Evaluate
# ------------------------------------------------------------------
model.eval()
correct = total = 0
with torch.no_grad():
    for x, y in test_dl:
        x, y = x.to(device), y.to(device)
        preds = (torch.sigmoid(model(x)) > 0.5).float()
        correct += (preds == y).sum().item()
        total   += y.numel()
print(f"Test accuracy: {correct/total:.2%}")

# ------------------------------------------------------------------
# 7. Try your own sentence
# ------------------------------------------------------------------
def predict(text):
    x = torch.tensor([encode(text)]).to(device)
    with torch.no_grad():
        prob = torch.sigmoid(model(x)).item()
    return "positive" if prob > 0.5 else "negative", prob

print(predict("this was a great movie"))
print(predict("what an awful boring film"))
