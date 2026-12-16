# %% [markdown]
# # PyTorch reference
#
# Check tensor shapes, choose a device, and test a training loop on synthetic data. Use the checkpoint helpers to resume an experiment with the same model and optimizer state.

# %%
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# %% [markdown]
# ## Tensors, NumPy, and batch shapes
#
# A matrix multiplication applies weights to a batch of feature vectors. Keep the first dimension when flattening a batch of images. torch.from_numpy shares CPU memory with the original array.

# %%
def tensor_examples():
    array = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    features = torch.from_numpy(array)
    weights = torch.tensor([[0.2], [0.4], [0.6]])
    scores = features @ weights
    probabilities = torch.sigmoid(scores)

    images = torch.zeros(8, 1, 28, 28)
    flattened = images.flatten(start_dim=1)  # [8, 784]
    return probabilities.numpy(), flattened


def choose_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

# %% [markdown]
# ## Losses and layer patterns
#
# For multiclass labels, pass raw logits and integer class IDs to CrossEntropyLoss. With NLLLoss, first apply LogSoftmax. For binary labels, use raw logits and floating-point 0/1 targets with BCEWithLogitsLoss. Apply sigmoid or softmax when you need probabilities. L1Loss and MSELoss measure regression error.
#
# The snippets below show the input shapes and constructor arguments for convolutional, recurrent, and Transformer layers.

# %%
# Conv1d commonly uses [batch, channels, length].
# conv1d = nn.Conv1d(in_channels=8, out_channels=16, kernel_size=3)
# conv2d = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3)
# conv3d = nn.Conv3d(in_channels=1, out_channels=8, kernel_size=3)
#
# batch_first=True expects [batch, time, features] for LSTM and GRU.
# lstm = nn.LSTM(input_size=32, hidden_size=64, batch_first=True)
# gru = nn.GRU(input_size=32, hidden_size=64, batch_first=True)
# lstm_cell = nn.LSTMCell(input_size=32, hidden_size=64)
# gru_cell = nn.GRUCell(input_size=32, hidden_size=64)
#
# Transformer building blocks.
# enc_layer = nn.TransformerEncoderLayer(d_model=64, nhead=4, batch_first=True)
# encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
# dec_layer = nn.TransformerDecoderLayer(d_model=64, nhead=4, batch_first=True)
# decoder = nn.TransformerDecoder(dec_layer, num_layers=2)
# encoder_decoder = nn.Transformer(d_model=64, nhead=4, batch_first=True)

# %% [markdown]
# ## Small linear regression training loop
#
# Create a synthetic target with a slope and intercept. Use the training loop to see where batches, gradients, optimization steps, and evaluation belong.

# %%
class LinearRegression(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, features):
        return self.linear(features)


def train_linear_example(epochs=10, seed=42):
    torch.manual_seed(seed)
    device = choose_device()
    features = torch.linspace(0, 1, 100).unsqueeze(dim=1)
    labels = 0.7 * features + 0.3
    training = TensorDataset(features[:80], labels[:80])
    loader = DataLoader(training, batch_size=16, shuffle=True)

    model = LinearRegression().to(device)
    criterion = nn.L1Loss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    model.train()

    for _ in range(epochs):
        for batch_features, batch_labels in loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_features), batch_labels)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.inference_mode():
        val_loss = criterion(model(features[80:].to(device)), labels[80:].to(device))
    return model, optimizer, val_loss.item()

# %% [markdown]
# ## Save and restore a training checkpoint
#
# Create the same model and optimizer before restoring their states. For inference, you can keep only the model's state dictionary.

# %%
def save_checkpoint(path, model, optimizer, epoch):
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }, path)


def restore_checkpoint(path, model, optimizer, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    return checkpoint["epoch"]


# model, optimizer, val_loss = train_linear_example(epochs=10)
# print(f"Validation MAE {val_loss:.3f}")
# save_checkpoint("linear.pt", model, optimizer, epoch=10)
