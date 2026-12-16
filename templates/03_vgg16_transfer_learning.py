# %% [markdown]
# # VGG16 transfer learning for cats and dogs
#
# Adapt an ImageNet-pretrained VGG16 to a labeled image collection, such as product photos or pet breeds. Freeze the existing layers and train a new output layer for the folders in your dataset.

# %%
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, models

DATA_DIR = Path("data/pets")
WEIGHTS = models.VGG16_Weights.DEFAULT
BATCH_SIZE = 32

# %% [markdown]
# ## Load images and replace the final layer
#
# Use data/pets/train/<class_name>/ and data/pets/valid/<class_name>/. Keep the same class directories and class indices in both splits. The pretrained weights provide the expected image transforms.

# %%
def make_loaders(root=DATA_DIR):
    transform = WEIGHTS.transforms()
    train_data = datasets.ImageFolder(root / "train", transform=transform)
    valid_data = datasets.ImageFolder(root / "valid", transform=transform)
    if train_data.class_to_idx != valid_data.class_to_idx:
        raise ValueError("Training and validation folders must share class names.")

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(valid_data, batch_size=BATCH_SIZE)
    return train_loader, valid_loader, train_data.classes


def make_model(num_classes):
    model = models.vgg16(weights=WEIGHTS)
    model.requires_grad_(False)
    input_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(input_features, num_classes)
    return model

# %% [markdown]
# ## Train from images or cache frozen features
#
# The first approach sends each batch of images through VGG16. The optional cache stores the deterministic input to the last layer so later epochs need only that layer. Rebuild the cache when the images, transforms, or frozen weights change.

# %%
def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.eval()
    criterion = nn.CrossEntropyLoss()
    loss_sum, correct, count = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()

            logits = model(inputs)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            loss_sum += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            count += labels.size(0)

    return {"loss": loss_sum / count, "accuracy": correct / count}


@torch.no_grad()
def cache_features(model, loader, device):
    model.eval()
    feature_batches, label_batches = [], []
    frozen_classifier = model.classifier[:-1]

    for images, labels in loader:
        features = model.features(images.to(device))
        pooled = model.avgpool(features).flatten(start_dim=1)
        feature_batches.append(frozen_classifier(pooled).cpu())
        label_batches.append(labels)

    return TensorDataset(torch.cat(feature_batches), torch.cat(label_batches))

# %%
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# train_loader, valid_loader, class_names = make_loaders()
# model = make_model(len(class_names)).to(device)
# head = model.classifier[-1]
# optimizer = torch.optim.SGD(head.parameters(), lr=0.01)
# for epoch in range(5):
#     print(run_epoch(model, train_loader, device, optimizer))
#     print(run_epoch(model, valid_loader, device))
#
# Optional cached workflow using the same trainable head.
# cached_train = DataLoader(cache_features(model, train_loader, device),
#                           batch_size=BATCH_SIZE, shuffle=True)
# cached_valid = DataLoader(cache_features(model, valid_loader, device),
#                           batch_size=BATCH_SIZE)
# print(run_epoch(head, cached_train, device, optimizer))
# print(run_epoch(head, cached_valid, device))
