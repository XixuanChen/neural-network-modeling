# %% [markdown]
# # Review sentiment from text files
#
# Train a binary classifier on customer feedback and score a new review. Put one review per line in data/reviews.txt and its corresponding positive or negative label on the same line in data/labels.txt. Keep each review on a single line, even if it contains several sentences.

# %%
import re
from collections import Counter
from copy import deepcopy
from pathlib import Path
from random import Random

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PAD, UNK = 0, 1
MAX_LENGTH = 200
LABELS = {"negative": 0, "positive": 1}


def tokenize(text):
    return re.findall(r"\b[\w']+\b", text.lower())


def read_reviews(root="data"):
    root = Path(root)
    texts = (root / "reviews.txt").read_text(encoding="utf-8-sig").splitlines()
    labels = (root / "labels.txt").read_text(encoding="utf-8-sig").splitlines()
    if len(texts) != len(labels):
        raise ValueError("Review and label files must have the same number of lines.")

    rows = []
    for line, (text, label) in enumerate(zip(texts, labels), start=1):
        label = label.strip().lower()
        if not text.strip() and not label:
            continue
        if label not in LABELS:
            raise ValueError(f"Expected positive or negative on label line {line}.")
        if tokenize(text):
            rows.append((text, LABELS[label]))
    return rows

# %% [markdown]
# ## Split before building the vocabulary
#
# Shuffle within each label and reserve about 10% each for validation and testing. The minimum is one example of each class per split. Build token IDs only from the training rows. ID 0 is left padding and ID 1 represents words missing from the training vocabulary.

# %%
def split_reviews(rows, seed=42):
    rng = Random(seed)
    train, valid, test = [], [], []
    for label in (0, 1):
        group = [row for row in rows if row[1] == label]
        if len(group) < 3:
            raise ValueError("Each label needs at least three nonempty reviews.")
        rng.shuffle(group)
        n = max(1, round(0.1 * len(group)))
        valid.extend(group[:n])
        test.extend(group[n:2 * n])
        train.extend(group[2 * n:])
    for split in (train, valid, test):
        rng.shuffle(split)
    return train, valid, test


def build_vocabulary(train):
    counts = Counter(word for text, _ in train for word in tokenize(text))
    return {word: i for i, (word, _) in enumerate(counts.most_common(), start=2)}


def encode(text, vocabulary):
    words = tokenize(text)[:MAX_LENGTH]
    if not words:
        raise ValueError("Supply a review containing at least one word.")
    ids = [vocabulary.get(word, UNK) for word in words]
    return [PAD] * (MAX_LENGTH - len(ids)) + ids


def make_loader(rows, vocabulary, batch_size=50, shuffle=False):
    x = torch.tensor([encode(text, vocabulary) for text, _ in rows], dtype=torch.long)
    y = torch.tensor([label for _, label in rows], dtype=torch.float32)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle)

# %% [markdown]
# ## From words to one review score
#
# For a batch of B reviews, the embedding maps [B, 200] IDs to [B, 200, 400]. Two LSTM layers produce [B, 200, 256]. Left padding keeps the final retained word at index -1. Each forward call starts with a fresh state because reviews are independent.

# %%
class ReviewLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim=400, hidden_dim=256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, num_layers=2, dropout=0.5, batch_first=True
        )
        self.dropout = nn.Dropout(0.3)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, token_ids):
        sequence, _ = self.lstm(self.embedding(token_ids))
        return self.head(self.dropout(sequence[:, -1, :])).squeeze(-1)

# %% [markdown]
# ## Select a model on validation loss
#
# Supply an optimizer only for training. Clip gradient norms before each update and retain the lowest validation loss across epochs. The loss uses raw logits. A logit at or above zero corresponds to a positive probability of at least 0.5.

# %%
def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)
    device = next(model.parameters()).device
    criterion = nn.BCEWithLogitsLoss()
    loss_sum, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            loss_sum += loss.item() * y.numel()
            correct += ((logits >= 0) == y.bool()).sum().item()
            count += y.numel()
    return {"loss": loss_sum / count, "accuracy": correct / count}


def fit(model, train_loader, valid_loader, epochs=4):
    if epochs < 1:
        raise ValueError("Use at least one epoch.")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    history = []
    best_loss, best_state = float("inf"), None
    for epoch in range(1, epochs + 1):
        train = run_epoch(model, train_loader, optimizer)
        valid = run_epoch(model, valid_loader)
        history.append({"epoch": epoch, "train": train, "valid": valid})
        if valid["loss"] < best_loss:
            best_loss = valid["loss"]
            best_state = deepcopy(model.state_dict())
    if best_state is None:
        raise RuntimeError("No finite validation loss. Check the data and learning rate.")
    model.load_state_dict(best_state)
    return history


@torch.inference_mode()
def predict(model, text, vocabulary):
    model.eval()
    device = next(model.parameters()).device
    x = torch.tensor([encode(text, vocabulary)], device=device)
    probability = model(x).sigmoid().item()
    return {"label": "positive" if probability >= 0.5 else "negative",
            "positive_probability": probability}

# %% [markdown]
# ## Train, evaluate once, and score new text
#
# Run the example below after setting up the two files. Save the vocabulary with the weights. Loading a different word order would silently change the meaning of the embedding rows.

# %%
# torch.manual_seed(42)
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# train, valid, test = split_reviews(read_reviews("data"))
# vocabulary = build_vocabulary(train)
# model = ReviewLSTM(len(vocabulary) + 2).to(device)
# train_loader = make_loader(train, vocabulary, shuffle=True)
# valid_loader = make_loader(valid, vocabulary)
# history = fit(model, train_loader, valid_loader)
# print(min(history, key=lambda row: row["valid"]["loss"]))
# print(run_epoch(model, make_loader(test, vocabulary)))
# print(predict(model, "The order arrived early and works perfectly.", vocabulary))
# torch.save({"weights": model.state_dict(), "vocabulary": vocabulary}, "reviews.pt")
#
# saved = torch.load("reviews.pt", map_location=device, weights_only=True)
# vocabulary = saved["vocabulary"]
# restored = ReviewLSTM(len(vocabulary) + 2).to(device)
# restored.load_state_dict(saved["weights"])
# print(predict(restored, "The box was damaged.", vocabulary))
