# %% [markdown]
# # IMDb sentiment classification with a Transformer encoder
#
# Classify feedback with a Transformer encoder that lets each token attend to other words in the review. Mask padding before attention and max pooling so only valid tokens contribute to the prediction.

# %%
import re
from collections import Counter

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PAD_ID = 0
UNKNOWN_ID = 1
MAX_LENGTH = 400
BATCH_SIZE = 32

# %% [markdown]
# ## Token IDs and padding
#
# Make the train, validation, and test splits before building the vocabulary from training reviews. Padding gets ID zero so it can be masked in attention and pooling. An empty review receives one unknown token.

# %%
def tokenize(review):
    return re.findall(r"\b[\w']+\b", review.lower())


def build_vocabulary(train_reviews, min_count=2):
    counts = Counter(token for review in train_reviews for token in tokenize(review))
    tokens = [word for word, count in counts.most_common() if count >= min_count]
    return {token: index for index, token in enumerate(tokens, start=2)}


def encode_reviews(reviews, vocabulary, max_length=MAX_LENGTH):
    encoded = torch.full((len(reviews), max_length), PAD_ID, dtype=torch.long)
    for index, review in enumerate(reviews):
        tokens = tokenize(review)[:max_length]
        ids = [vocabulary.get(token, UNKNOWN_ID) for token in tokens] or [UNKNOWN_ID]
        encoded[index, :len(ids)] = torch.tensor(ids)
    return encoded


def make_loader(reviews, labels, vocabulary, shuffle=False):
    tokens = encode_reviews(reviews, vocabulary)
    data = TensorDataset(tokens, torch.tensor(labels, dtype=torch.float32))
    return DataLoader(data, batch_size=BATCH_SIZE, shuffle=shuffle)

# %% [markdown]
# ## Embedding, encoder block, and classifier
#
# Add learned positional embeddings to the token embeddings. The attention mask excludes padding from the keys and values. The pooling mask excludes padding from the document representation.

# %%
class EncoderBlock(nn.Module):
    def __init__(self, embedding_dim, heads, hidden_dim):
        super().__init__()
        self.attention = nn.MultiheadAttention(embedding_dim, heads, batch_first=True)
        self.attention_norm = nn.LayerNorm(embedding_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.output_norm = nn.LayerNorm(embedding_dim)

    def forward(self, inputs, padding_mask):
        attended, _ = self.attention(
            inputs, inputs, inputs, key_padding_mask=padding_mask, need_weights=False
        )
        outputs = self.attention_norm(inputs + attended)
        return self.output_norm(outputs + self.feed_forward(outputs))


class SentimentTransformer(nn.Module):
    def __init__(self, vocab_size, embedding_dim=64, heads=4, hidden_dim=128):
        super().__init__()
        self.tokens = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        self.positions = nn.Embedding(MAX_LENGTH, embedding_dim)
        nn.init.zeros_(self.positions.weight)
        self.encoder = EncoderBlock(embedding_dim, heads, hidden_dim)
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(embedding_dim, 1)

    def forward(self, token_ids):
        padding_mask = token_ids.eq(PAD_ID)
        positions = torch.arange(token_ids.size(1), device=token_ids.device)
        embedded = self.tokens(token_ids) + self.positions(positions)
        encoded = self.encoder(embedded, padding_mask)
        masked = encoded.masked_fill(padding_mask.unsqueeze(-1), float("-inf"))
        pooled = masked.amax(dim=1)
        return self.classifier(self.dropout(pooled)).squeeze(-1)

# %% [markdown]
# ## Train, evaluate, and predict

# %%
def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    criterion = nn.BCEWithLogitsLoss()
    loss_sum, correct, count = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for token_ids, labels in loader:
            token_ids, labels = token_ids.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(token_ids)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            loss_sum += loss.item() * labels.size(0)
            correct += ((logits >= 0) == labels.bool()).sum().item()
            count += labels.size(0)

    return {"loss": loss_sum / count, "accuracy": correct / count}


@torch.inference_mode()
def predict_sentiment(model, review, vocabulary, device):
    model.eval()
    token_ids = encode_reviews([review], vocabulary).to(device)
    probability = model(token_ids).sigmoid().item()
    return {"label": "positive" if probability >= 0.5 else "negative",
            "positive_probability": probability}

# %%
# Supply train_reviews, valid_reviews, test_reviews and the aligned 0/1 labels.
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# vocabulary = build_vocabulary(train_reviews)
# train = make_loader(train_reviews, train_labels, vocabulary, shuffle=True)
# valid = make_loader(valid_reviews, valid_labels, vocabulary)
# test = make_loader(test_reviews, test_labels, vocabulary)
# model = SentimentTransformer(len(vocabulary) + 2).to(device)
# optimizer = torch.optim.Adam(model.parameters())
# for epoch in range(5):
#     print(run_epoch(model, train, device, optimizer))
#     print(run_epoch(model, valid, device))
# print(run_epoch(model, test, device))
