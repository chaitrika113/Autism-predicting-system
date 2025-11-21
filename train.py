# train.py
import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import models, transforms
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import confusion_matrix, classification_report
from data_json import EyeTrackingDatasetJSON  # ✅ Import the correct dataset class


# -------------------------------
# 5️⃣ Custom classifier
# -------------------------------
class CustomResNet(nn.Module):
    def __init__(self, base_model):
        super(CustomResNet, self).__init__()
        self.base_model = nn.Sequential(*list(base_model.children())[:-1])
        self.fc = nn.Sequential(
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        x = self.base_model(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


# ✅ Only run training when executed directly
if __name__ == "__main__":
    # -------------------------------
    # 1️⃣ Transformations
    # -------------------------------
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # -------------------------------
    # 2️⃣ Dataset and Split
    # -------------------------------
    dataset = EyeTrackingDatasetJSON(
        image_dir='data/Images',
        json_path='data/Metadata/data.json',
        transform=transform
    )

    # Stratified split for train/validation
    labels_np = np.array(dataset.labels)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    for train_idx, val_idx in splitter.split(np.zeros(len(labels_np)), labels_np):
        train_set = Subset(dataset, train_idx)
        val_set = Subset(dataset, val_idx)

    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=32, shuffle=False)

    # -------------------------------
    # 3️⃣ Device setup
    # -------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # -------------------------------
    # 4️⃣ Model setup (ResNet18 base)
    # -------------------------------
    base_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    # Freeze lower layers, train only last blocks
    for name, param in base_model.named_parameters():
        if 'layer3' in name or 'layer4' in name or 'fc' in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    model = CustomResNet(base_model).to(device)

    # -------------------------------
    # 6️⃣ Loss, optimizer, scheduler
    # -------------------------------
    class_counts = np.bincount(labels_np)
    class_weights = 1. / class_counts
    weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = optim.AdamW(model.parameters(), lr=0.0005, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    # -------------------------------
    # 7️⃣ Training loop
    # -------------------------------
    num_epochs = 20
    best_loss = float('inf')
    patience = 5
    trigger_times = 0

    for epoch in range(num_epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for inputs, meta, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        epoch_loss = running_loss / len(train_loader)
        epoch_acc = correct / total
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.4f}")

        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, meta, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= len(val_loader)
        val_acc = val_correct / val_total
        print(f"Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_acc:.4f}")

        scheduler.step(val_loss)

        if val_loss < best_loss:
            best_loss = val_loss
            trigger_times = 0
            torch.save(model.state_dict(), 'asd_classifier_cnn.pth')
            print("✅ Model saved as asd_classifier_cnn.pth")
        else:
            trigger_times += 1
            if trigger_times >= patience:
                print("⏹️ Early stopping triggered.")
                break

    # -------------------------------
    # 8️⃣ Evaluation
    # -------------------------------
    y_true, y_pred = [], []
    model.eval()
    with torch.no_grad():
        for inputs, meta, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            y_true += labels.cpu().tolist()
            y_pred += preds.cpu().tolist()

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=["Non-ASD", "ASD"]))
