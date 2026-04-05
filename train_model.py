import torch
from torchvision import datasets, transforms, models
from torch import nn, optim
from torch.utils.data import DataLoader
import os

# ========================
# PATH
# ========================
data_dir = "datasets/combined"   # ⚠️ lowercase (match your folder)

# ========================
# TRANSFORM
# ========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ========================
# LOAD DATA
# ========================
train_data = datasets.ImageFolder("datasets/train", transform=transform)
val_data = datasets.ImageFolder("datasets/val", transform=transform)

print("Classes:", train_data.classes)
print("Total train images:", len(train_data))
print("Total val images:", len(val_data))

# SAVE CLASS NAMES
os.makedirs("backend/data", exist_ok=True)

with open("backend/data/classes.txt", "w") as f:
    for c in train_data.classes:
        f.write(c + "\n")

train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
val_loader = DataLoader(val_data, batch_size=16)

# ========================
# MODEL
# ========================
model = models.mobilenet_v2(weights="IMAGENET1K_V1")

num_classes = len(train_data.classes)
print("Num classes:", num_classes)

model.classifier[1] = nn.Linear(model.last_channel, num_classes)

device = torch.device("cpu")
model = model.to(device)

# ========================
# TRAIN
# ========================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 1

for epoch in range(epochs):
    model.train()
    correct, total = 0, 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_acc = 100 * correct / total

    # VALIDATION
    model.eval()
    val_correct, val_total = 0, 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)

    val_acc = 100 * val_correct / val_total

    print(f"Epoch {epoch+1}: Train={train_acc:.2f}% | Val={val_acc:.2f}%")

# ========================
# SAVE MODEL
# ========================
torch.save(model.state_dict(), "backend/data/food_model.pth")

print("✅ Model saved")