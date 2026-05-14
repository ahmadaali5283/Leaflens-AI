import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from micro_vim import MicroVim

# Configuration
DATA_DIR        = './data/plant_village_subset'
MODEL_SAVE_PATH = 'micro_vim_plant_model.pth'

# Model hyper-parameters (scaled for CPU training)
IMAGE_SIZE  = 64
PATCH_SIZE  = 8
DIM         = 64
DEPTH       = 4

# Training hyper-parameters
BATCH_SIZE  = 32
EPOCHS      = 20
LR          = 1e-3
WEIGHT_DECAY= 0.05

# Data Pipeline
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE + 8, IMAGE_SIZE + 8)),
    transforms.RandomCrop(IMAGE_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def create_dummy_data():
    print("Dataset not found. Creating dummy data for pipeline testing...")
    from PIL import Image
    classes = ['Tomato_healthy', 'Tomato_Early_blight', 'Tomato_Late_blight',
               'Tomato_Leaf_Mold', 'Tomato_Septoria_leaf_spot']
    for c in classes:
        os.makedirs(os.path.join(DATA_DIR, c), exist_ok=True)
        for i in range(30):
            img = Image.new('RGB', (IMAGE_SIZE, IMAGE_SIZE),
                            color=(50 + i * 2, 100 + i, 50 + i * 3 % 255))
            img.save(os.path.join(DATA_DIR, c, f"{c}_{i}.jpg"))

def train_model():
    if not os.path.exists(DATA_DIR) or len(os.listdir(DATA_DIR)) == 0:
        create_dummy_data()

    print("\n" + "="*60)
    print("  LeafLens.ai — Micro Vision Mamba Training")
    print("="*60)

    full_dataset = datasets.ImageFolder(root=DATA_DIR, transform=train_transform)
    num_classes  = len(full_dataset.classes)

    print(f"\n[Dataset]")
    print(f"  Classes ({num_classes}): {full_dataset.classes}")
    print(f"  Total samples: {len(full_dataset)}")

    train_size = int(0.8 * len(full_dataset))
    val_size   = len(full_dataset) - train_size
    train_data, val_data = random_split(full_dataset, [train_size, val_size])

    val_data.dataset.transform = val_transform

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE,
                              shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_data,   batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0, pin_memory=False)

    print(f"  Train: {train_size} | Val: {val_size}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n[Model]")
    print(f"  Architecture : Micro-Vim")
    print(f"  Image size   : {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"  Patch size   : {PATCH_SIZE}x{PATCH_SIZE}")
    print(f"  Dim (D)      : {DIM}")
    print(f"  Depth (L)    : {DEPTH} blocks")
    print(f"  Classes      : {num_classes}")
    print(f"  Device       : {device.type.upper()}")

    model = MicroVim(
        image_size=IMAGE_SIZE,
        patch_size=PATCH_SIZE,
        num_classes=num_classes,
        dim=DIM,
        depth=DEPTH
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total params : {total_params:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    print(f"\n[Training — {EPOCHS} Epochs]")
    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss    += loss.item()
            _, predicted   = torch.max(outputs, 1)
            train_total   += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        scheduler.step()

        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                val_total   += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        train_acc = 100 * train_correct / train_total
        val_acc   = 100 * val_correct   / val_total
        avg_loss  = train_loss / len(train_loader)

        print(f"  Epoch [{epoch:02d}/{EPOCHS}] "
              f"Loss: {avg_loss:.4f} | "
              f"Train Acc: {train_acc:.2f}% | "
              f"Val Acc: {val_acc:.2f}%"
              + (" (Best)" if val_acc > best_val_acc else ""))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch':            epoch,
                'model_state_dict': model.state_dict(),
                'classes':          full_dataset.classes,
                'val_acc':          val_acc,
                'architecture': {
                    'image_size': IMAGE_SIZE,
                    'patch_size': PATCH_SIZE,
                    'dim':        DIM,
                    'depth':      DEPTH,
                    'num_classes': num_classes,
                }
            }, MODEL_SAVE_PATH)

    print(f"\n[Done] Best validation accuracy: {best_val_acc:.2f}%")
    print(f"       Model saved to: {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train_model()
