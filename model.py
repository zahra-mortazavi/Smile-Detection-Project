import os
import cv2
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from retinaface import RetinaFace
from torchvision import transforms
from PIL import Image
import timm
from tqdm import tqdm


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

DATA_DIR = "genki4k_cropped"  #  cropped and aligned data
BATCH_SIZE = 32
IMG_SIZE = 224
EPOCHS = 50
PATIENCE = 3

# Data Augmentation
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


class SmileDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.images = []
        self.labels = []
        self.transform = transform
        for idx, cls in enumerate(["smile", "non_smile"]):
            cls_dir = os.path.join(data_dir, cls)
            for f in os.listdir(cls_dir):
                self.images.append(os.path.join(cls_dir, f))
                self.labels.append(idx)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = self.labels[idx]
        return img, label


dataset = SmileDataset(DATA_DIR, transform=train_transform)
train_idx, val_idx = train_test_split(np.arange(len(dataset)), test_size=0.2, random_state=42, stratify=dataset.labels)

train_dataset = torch.utils.data.Subset(dataset, train_idx)
val_dataset = torch.utils.data.Subset(dataset, val_idx)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)


# EfficientNet-B3 pretrained

effnet_model = timm.create_model('efficientnet_b3', pretrained=True, num_classes=0).to(device)
effnet_model.eval()
embedding_size = effnet_model.num_features

# Fine-tune
for param in effnet_model.parameters():
    param.requires_grad = False
for layer in list(effnet_model.children())[-10:]:
    for param in layer.parameters():
        param.requires_grad = True


class SmileClassifier(nn.Module):
    def __init__(self, embedding_size=embedding_size, num_classes=2):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(embedding_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.fc(x)


classifier = SmileClassifier().to(device)


optimizer = torch.optim.Adam(
    list(classifier.parameters()) + list(filter(lambda p: p.requires_grad, effnet_model.parameters())), lr=1e-4)
criterion = nn.CrossEntropyLoss()
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2, verbose=True)


# Training Loop

best_val_acc = 0
counter = 0

for epoch in range(EPOCHS):
    # --- Training ---
    classifier.train()
    effnet_model.train()
    train_loss = 0
    for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch + 1} Training"):
        imgs, labels = imgs.to(device), labels.to(device)
        embeddings = effnet_model(imgs)
        outputs = classifier(embeddings)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    train_loss /= len(train_loader)

    # --- Validation ---
    classifier.eval()
    effnet_model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            embeddings = effnet_model(imgs)
            outputs = classifier(embeddings)
            preds = outputs.argmax(dim=1)
            y_pred.extend(preds.cpu().numpy())
            y_true.extend(labels.cpu().numpy())

    val_acc = accuracy_score(y_true, y_pred)
    scheduler.step(val_acc)
    print(f"Epoch {epoch + 1}: Train Loss={train_loss:.4f}, Val Accuracy={val_acc * 100:.2f}%")

    # --- Early Stopping ---
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        counter = 0
        torch.save(classifier.state_dict(), "best_smile_classifier.pth")
        torch.save(effnet_model.state_dict(), "best_effnet_b3.pth")
    else:
        counter += 1
        if counter >= PATIENCE:
            print("✔ Early stopping triggered")
            break

print(f"✔ Training finished. Best Val Accuracy: {best_val_acc * 100:.2f}%")
