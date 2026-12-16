# %% [markdown]
# # CIFAR-10 classification with a CNN
#
# Classify small color images with three convolution and pooling stages. Use the confusion matrix to see which categories the model mixes up. Only the training images receive random augmentations.

# %%
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

DATA_DIR = Path("data")
BATCH_SIZE = 64
VALIDATION_FRACTION = 0.2
SEED = 42

# %% [markdown]
# ## Data and model
#
# CIFAR-10 images are 32 × 32 with three channels. Load separate dataset views so only training samples receive random flips and rotations.

# %%
def make_loaders():
    normalize = transforms.Normalize((0.5,) * 3, (0.5,) * 3)
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        normalize,
    ])
    eval_transform = transforms.Compose([transforms.ToTensor(), normalize])
    train_data = datasets.CIFAR10(DATA_DIR, train=True, transform=train_transform)
    validation_data = datasets.CIFAR10(DATA_DIR, train=True, transform=eval_transform)
    test_data = datasets.CIFAR10(DATA_DIR, train=False, transform=eval_transform)

    indices = torch.randperm(
        len(train_data), generator=torch.Generator().manual_seed(SEED)
    ).tolist()
    validation_size = int(len(indices) * VALIDATION_FRACTION)
    train_subset = Subset(train_data, indices[validation_size:])
    validation_subset = Subset(validation_data, indices[:validation_size])
    return (
        DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True),
        DataLoader(validation_subset, batch_size=BATCH_SIZE),
        DataLoader(test_data, batch_size=BATCH_SIZE),
    )


class CifarCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(64 * 4 * 4, 500),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(500, num_classes),
        )

    def forward(self, images):
        return self.classifier(self.features(images))

# %% [markdown]
# ## Validation loss, checkpoint selection, and confusion matrix

# %%
def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, sample_count = 0.0, 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            loss = criterion(model(images), labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            sample_count += labels.size(0)

    return total_loss / sample_count


def fit(model, train_loader, val_loader, criterion, optimizer, device, epochs, path):
    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss = run_epoch(model, val_loader, criterion, device)
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), path)
        print(f"Epoch {epoch} | train {train_loss:.3f} | validation {val_loss:.3f}")


@torch.inference_mode()
def confusion_matrix(model, loader, device, num_classes=10):
    model.eval()
    counts = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for images, labels in loader:
        predicted = model(images.to(device)).argmax(dim=1).cpu()
        class_pairs = labels * num_classes + predicted
        counts += torch.bincount(
            class_pairs, minlength=num_classes ** 2
        ).reshape(num_classes, num_classes)
    return counts  # Rows are true classes. Columns are predicted classes.

# %%
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# train, validation, test = make_loaders()
# model = CifarCNN().to(device)
# criterion = nn.CrossEntropyLoss()
# optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
# fit(model, train, validation, criterion, optimizer, device, 10, "cifar10.pt")
# model.load_state_dict(torch.load("cifar10.pt", map_location=device, weights_only=True))
# counts = confusion_matrix(model, test, device)
# accuracy = counts.diag().sum().item() / counts.sum().item()
