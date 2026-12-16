# %% [markdown]
# # Image classification with a PyTorch MLP
#
# Start with a baseline for small grayscale images such as digits or clothing thumbnails. ImageMLP flattens each 28 × 28 image and returns one score per class. Compare validation scores before adding a more complex architecture.

# %%
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

DATA_DIR = Path("data")
BATCH_SIZE = 64
LEARNING_RATE = 0.003
EPOCHS = 10
SEED = 42

# %% [markdown]
# ## Data and model
#
# The validation split comes from the training data. The official test split is reserved for the final evaluation. The model flattens each image to 784 inputs and returns class logits for cross-entropy. For NLLLoss, apply LogSoftmax to the logits first.

# %%
def make_loaders(dataset_class=datasets.FashionMNIST):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    full_train = dataset_class(DATA_DIR, train=True, transform=transform, download=False)
    test_data = dataset_class(DATA_DIR, train=False, transform=transform, download=False)
    validation_size = len(full_train) // 5
    train_data, validation_data = random_split(
        full_train,
        [len(full_train) - validation_size, validation_size],
        generator=torch.Generator().manual_seed(SEED),
    )
    return (
        DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True),
        DataLoader(validation_data, batch_size=BATCH_SIZE),
        DataLoader(test_data, batch_size=BATCH_SIZE),
    )


class ImageMLP(nn.Module):
    def __init__(self, num_classes=10, dropout=0.2):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, images):
        return self.network(images)

# %% [markdown]
# ## Train, validate, and predict
#
# Set the model to training mode during optimization and to evaluation mode for validation or inference. This controls dropout. Convert logits to class probabilities after prediction.

# %%
def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, count = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            loss_sum += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            count += labels.size(0)

    return {"loss": loss_sum / count, "accuracy": correct / count}


@torch.inference_mode()
def predict_probabilities(model, image_batch, device):
    model.eval()
    return model(image_batch.to(device)).softmax(dim=1).cpu()

# %% [markdown]
# ## Example workflow
#
# Place the selected dataset in the configured data directory before using this workflow. The PyTorch reference shows how to save optimizer state when resuming training.

# %%
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# train_loader, validation_loader, test_loader = make_loaders()
# model = ImageMLP().to(device)
# criterion = nn.CrossEntropyLoss()
# optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
# for epoch in range(EPOCHS):
#     train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
#     validation_metrics = run_epoch(model, validation_loader, criterion, device)
#     print(epoch + 1, train_metrics, validation_metrics)
# torch.save(model.state_dict(), "mlp.pt")
# model.load_state_dict(torch.load("mlp.pt", map_location=device, weights_only=True))
# test_metrics = run_epoch(model, test_loader, criterion, device)
