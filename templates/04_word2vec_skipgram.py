# %% [markdown]
# # Word2Vec skip-gram with negative sampling
#
# Find terms that share similar contexts in product reviews or support tickets. Train separate embedding tables for center and context words, then use the center vectors to explore related terms.

# %%
import re
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

CORPUS_PATH = Path("data/corpus.txt")
WINDOW_SIZE = 5
NEGATIVE_COUNT = 5
EMBEDDING_DIM = 128
BATCH_SIZE = 256
MIN_COUNT = 5

# %% [markdown]
# ## Prepare the vocabulary and skip-gram pairs
#
# Remove rare words and subsample frequent words. Draw negative context IDs with weights proportional to count raised to 0.75. Preserve the vocabulary order when saving embeddings.

# %%
def prepare_corpus(text, min_count=MIN_COUNT, threshold=1e-5, seed=42):
    tokens = re.findall(r"\b[\w']+\b", text.lower())
    counts = Counter(tokens)
    vocabulary = [word for word, count in counts.most_common() if count >= min_count]
    if len(vocabulary) < 2:
        raise ValueError("The corpus must contain at least two vocabulary words.")

    word_to_id = {word: index for index, word in enumerate(vocabulary)}
    token_ids = torch.tensor(
        [word_to_id[word] for word in tokens if word in word_to_id], dtype=torch.long
    )
    word_counts = torch.tensor([counts[word] for word in vocabulary], dtype=torch.float)
    frequency = word_counts / word_counts.sum()
    ratio = threshold / frequency
    keep_probability = (ratio.sqrt() + ratio).clamp(max=1)
    generator = torch.Generator().manual_seed(seed)
    keep = torch.rand(len(token_ids), generator=generator) < keep_probability[token_ids]
    noise_weights = word_counts.pow(0.75)
    return token_ids[keep].tolist(), vocabulary, noise_weights


def skipgram_batches(token_ids, window_size=WINDOW_SIZE, batch_size=BATCH_SIZE):
    centers, contexts = [], []
    for index, center_id in enumerate(token_ids):
        start = max(0, index - window_size)
        end = min(len(token_ids), index + window_size + 1)
        for context_index in range(start, end):
            if context_index == index:
                continue
            centers.append(center_id)
            contexts.append(token_ids[context_index])
            if len(centers) == batch_size:
                yield torch.tensor(centers), torch.tensor(contexts)
                centers, contexts = [], []

    if centers:
        yield torch.tensor(centers), torch.tensor(contexts)

# %% [markdown]
# ## Score positive and negative contexts
#
# Use dot products as logits. The positive loss raises the score for a real context word. The negative loss lowers the scores for sampled noise words.

# %%
class SkipGram(nn.Module):
    def __init__(self, vocab_size, embedding_dim=EMBEDDING_DIM):
        super().__init__()
        self.center_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.context_embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, centers, contexts, negatives):
        center_vectors = self.center_embedding(centers)
        positive_vectors = self.context_embedding(contexts)
        negative_vectors = self.context_embedding(negatives)

        positive = (center_vectors * positive_vectors).sum(dim=-1)
        negative = (center_vectors.unsqueeze(1) * negative_vectors).sum(dim=-1)
        return positive, negative


def train_epoch(model, token_ids, noise_weights, optimizer, device):
    model.train()
    loss_sum, pair_count = 0.0, 0
    for centers, contexts in skipgram_batches(token_ids):
        negatives = torch.multinomial(
            noise_weights, centers.numel() * NEGATIVE_COUNT, replacement=True
        ).reshape(-1, NEGATIVE_COUNT)
        positive, negative = model(centers.to(device), contexts.to(device), negatives.to(device))
        loss = -(F.logsigmoid(positive) + F.logsigmoid(-negative).sum(dim=1)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * centers.numel()
        pair_count += centers.numel()

    if not pair_count:
        raise ValueError("Subsampling left too few tokens to build context pairs.")
    return loss_sum / pair_count

# %% [markdown]
# ## Save and visualize embeddings
#
# t-SNE makes a two-dimensional plot for a small sample of the vocabulary. Use a corpus large enough to retain context pairs after subsampling.

# %%
def plot_embeddings(model, vocabulary, max_words=100):
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    count = min(max_words, len(vocabulary))
    vectors = model.center_embedding.weight[:count].detach().cpu().numpy()
    points = TSNE(
        n_components=2, perplexity=min(30, count - 1), random_state=42
    ).fit_transform(vectors)
    fig, ax = plt.subplots()
    ax.scatter(points[:, 0], points[:, 1])
    for word, (x, y) in zip(vocabulary[:count], points):
        ax.annotate(word, (x, y))
    return fig


# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# tokens, vocabulary, noise_weights = prepare_corpus(CORPUS_PATH.read_text(encoding="utf-8"))
# model = SkipGram(len(vocabulary)).to(device)
# optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
# for epoch in range(5):
#     print(train_epoch(model, tokens, noise_weights, optimizer, device))
# torch.save({"vocabulary": vocabulary, "model": model.state_dict()}, "word2vec.pt")
