# %% [markdown]
# # IMDb sentiment classification with an LSTM
#
# Classify reviews or support messages with a two-layer LSTM. Supply the text and aligned binary labels. The final hidden state summarizes each review up to its last real token.

# %%
import re
from collections import Counter

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, TensorDataset

PAD_ID = 0
UNKNOWN_ID = 1
MAX_LENGTH = 200
BATCH_SIZE = 64

# %% [markdown]
# ## Encode and batch reviews
#
# Split the reviews into training, validation, and test sets before building the vocabulary. Fit the vocabulary on training reviews and reuse it for every split. Short reviews receive right padding so packed sequences can skip those positions.

# %%
def tokenize(review):
    return re.findall(r"\b[\w']+\b", review.lower())


def build_vocabulary(train_reviews, min_count=2):
    counts = Counter(token for review in train_reviews for token in tokenize(review))
    tokens = [word for word, count in counts.most_common() if count >= min_count]
    return {token: index for index, token in enumerate(tokens, start=2)}


def encode_reviews(reviews, vocabulary, max_length=MAX_LENGTH):
    encoded = torch.full((len(reviews), max_length), PAD_ID, dtype=torch.long)
    lengths = torch.empty(len(reviews), dtype=torch.long)

    for index, review in enumerate(reviews):
        tokens = tokenize(review)[:max_length]
        ids = [vocabulary.get(token, UNKNOWN_ID) for token in tokens] or [UNKNOWN_ID]
        encoded[index, :len(ids)] = torch.tensor(ids)
        lengths[index] = len(ids)

    return encoded, lengths


def make_loader(reviews, labels, vocabulary, shuffle=False):
    tokens, lengths = encode_reviews(reviews, vocabulary)
    data = TensorDataset(tokens, lengths, torch.tensor(labels, dtype=torch.float32))
    return DataLoader(data, batch_size=BATCH_SIZE, shuffle=shuffle)

# %% [markdown]
# ## Model and gradient clipping
#
# The final LSTM hidden state summarizes the review. The classifier returns one logit per review for BCEWithLogitsLoss. Hidden state starts fresh for each batch because the reviews are independent.

# %%
class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=128, layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=layers,
            dropout=dropout if layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, token_ids, lengths):
        embedded = self.embedding(token_ids)
        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)
        return self.classifier(self.dropout(hidden[-1])).squeeze(-1)


def run_epoch(model, loader, device, optimizer=None, max_gradient_norm=5.0):
    training = optimizer is not None
    model.train(training)
    criterion = nn.BCEWithLogitsLoss()
    loss_sum, correct, count = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for token_ids, lengths, labels in loader:
            token_ids, labels = token_ids.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()

            logits = model(token_ids, lengths)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_gradient_norm)
                optimizer.step()

            loss_sum += loss.item() * labels.size(0)
            correct += ((logits >= 0) == labels.bool()).sum().item()
            count += labels.size(0)

    return {"loss": loss_sum / count, "accuracy": correct / count}


@torch.inference_mode()
def predict_sentiment(model, review, vocabulary, device):
    model.eval()
    tokens, lengths = encode_reviews([review], vocabulary)
    probability = model(tokens.to(device), lengths).sigmoid().item()
    return {"label": "positive" if probability >= 0.5 else "negative",
            "positive_probability": probability}

# %%
# Supply train_reviews, valid_reviews, test_reviews and the aligned 0/1 labels.
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# vocabulary = build_vocabulary(train_reviews)
# train = make_loader(train_reviews, train_labels, vocabulary, shuffle=True)
# valid = make_loader(valid_reviews, valid_labels, vocabulary)
# test = make_loader(test_reviews, test_labels, vocabulary)
# model = SentimentLSTM(len(vocabulary) + 2).to(device)
# optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
# for epoch in range(5):
#     print(run_epoch(model, train, device, optimizer))
#     print(run_epoch(model, valid, device))
# print(run_epoch(model, test, device))
