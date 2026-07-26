# import torch
# import torch.nn as nn
# from torch.utils.data import DataLoader, Subset
# from torchvision import datasets, transforms, models
# import time
# import os
#
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print("Using device:", device)  # will print "cpu" for you — confirms no GPU is being used
#
# data_dir = "/home/sparrow/PycharmProjects/ResNet/New Plant Diseases Dataset(Augmented)"
#
# # ---------------------------
# # CPU-friendly settings
# # ---------------------------
# batch_size = 16          # reduced from 32 — lighter on RAM without a GPU
# img_size = 224
# stage1_epochs = 2        # reduced from 5 — verify pipeline works before committing to long runs
# stage2_epochs = 3        # reduced from 15 — same reasoning
# stage1_lr = 1e-3
# stage2_lr = 1e-5
# checkpoint_path = "best_resnet50_plant_disease.pth"
#
# # Set this to True the first time you run this — trains on a small slice of
# # data (a few hundred images) just to confirm the whole script runs without
# # errors, in minutes instead of hours. Set to False once you're ready for
# # a real run.
# USE_SUBSET = True
# SUBSET_SIZE = 500
#
# train_transform = transforms.Compose([
#     transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
#     transforms.RandomHorizontalFlip(),
#     transforms.RandomRotation(20),
#     transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
#     transforms.ToTensor(),
#     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
# ])
#
# val_transform = transforms.Compose([
#     transforms.Resize((img_size, img_size)),
#     transforms.ToTensor(),
#     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
# ])
#
# train_dataset = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_transform)
# val_dataset = datasets.ImageFolder(os.path.join(data_dir, "valid"), transform=val_transform)
#
# # class_names/num_classes must come from the FULL dataset, before subsetting,
# # so all 38 classes are still represented even if we only train on a slice.
# class_names = train_dataset.classes
# num_classes = len(class_names)
#
# if USE_SUBSET:
#     print(f"USE_SUBSET is True — training on only {SUBSET_SIZE} images to test the pipeline")
#     train_dataset = Subset(train_dataset, range(min(SUBSET_SIZE, len(train_dataset))))
#     val_dataset = Subset(val_dataset, range(min(SUBSET_SIZE // 4, len(val_dataset))))
#
# # num_workers=0 avoids multiprocessing worker issues common on CPU-only setups
# train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
# val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
#
# model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
# num_features = model.fc.in_features
# model.fc = nn.Linear(num_features, num_classes)
# model = model.to(device)
#
# criterion = nn.CrossEntropyLoss()
#
#
# def run_epoch(model, loader, optimizer=None):
#     is_train = optimizer is not None
#     model.train() if is_train else model.eval()
#     total_loss, correct, total = 0.0, 0, 0
#
#     with torch.set_grad_enabled(is_train):
#         for images, labels in loader:
#             images, labels = images.to(device), labels.to(device)
#
#             if is_train:
#                 optimizer.zero_grad()
#
#             outputs = model(images)
#             loss = criterion(outputs, labels)
#
#             if is_train:
#                 loss.backward()
#                 optimizer.step()
#
#             total_loss += loss.item() * images.size(0)
#             preds = outputs.argmax(dim=1)
#             correct += (preds == labels).sum().item()
#             total += labels.size(0)
#
#     return total_loss / total, correct / total
#
#
# print("=== Stage 1: training fc only ===")
# for param in model.parameters():
#     param.requires_grad = False
# for param in model.fc.parameters():
#     param.requires_grad = True
#
# optimizer = torch.optim.Adam(model.fc.parameters(), lr=stage1_lr)
# best_val_acc = 0.0
#
# for epoch in range(stage1_epochs):
#     epoch_start = time.time()
#     train_loss, train_acc = run_epoch(model, train_loader, optimizer)
#     val_loss, val_acc = run_epoch(model, val_loader)
#     epoch_time = time.time() - epoch_start
#     print(f"[Stage1 {epoch+1}/{stage1_epochs}] "
#           f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
#           f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
#           f"time={epoch_time:.1f}s")
#     if val_acc > best_val_acc:
#         best_val_acc = val_acc
#         torch.save(model.state_dict(), checkpoint_path)
#
# print("\n=== Stage 2: fine-tuning layer4 + fc ===")
# for param in model.fc.parameters():
#     param.requires_grad = True
# for param in model.layer4.parameters():
#     param.requires_grad = True
#
# trainable_params = [p for p in model.parameters() if p.requires_grad]
# optimizer = torch.optim.Adam(trainable_params, lr=stage2_lr)
# scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=stage2_epochs)
#
# for epoch in range(stage2_epochs):
#     epoch_start = time.time()
#     train_loss, train_acc = run_epoch(model, train_loader, optimizer)
#     val_loss, val_acc = run_epoch(model, val_loader)
#     scheduler.step()
#     epoch_time = time.time() - epoch_start
#     print(f"[Stage2 {epoch+1}/{stage2_epochs}] "
#           f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
#           f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
#           f"time={epoch_time:.1f}s")
#     if val_acc > best_val_acc:
#         best_val_acc = val_acc
#         torch.save(model.state_dict(), checkpoint_path)
#         print(f"  -> new best model saved (val_acc={val_acc:.4f})")
#
# print(f"\nBest validation accuracy: {best_val_acc:.4f}")
#
# with open("class_names.txt", "w") as f:
#     for name in class_names:
#         f.write(name + "\n")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import time
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ---------------------------
# SET THIS to wherever you extracted the PlantDoc zip on your machine.
# Run `ls` (Linux/Mac) or check File Explorer (Windows) on this folder first
# to confirm it directly contains "train" and "test" subfolders — if there's
# an extra nested folder level, include that in the path too.
# ---------------------------
DATA_DIR = "/home/sparrow/Downloads/plantdoc"  # <-- change this to your actual path

train_dir = os.path.join(DATA_DIR, "train")
test_dir = os.path.join(DATA_DIR, "test")

print("Train dir:", train_dir)
print("Test dir:", test_dir)
assert os.path.isdir(train_dir), "train_dir not found — check the folder names printed by download_plantdoc.py"
assert os.path.isdir(test_dir), "test_dir not found — check the folder names printed by download_plantdoc.py"

batch_size = 16
img_size = 224
stage1_epochs = 5
stage2_epochs = 15
stage1_lr = 1e-3
stage2_lr = 1e-5
checkpoint_path = "best_resnet50_plantdoc.pth"

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# No Subset/stratified sampling here — PlantDoc is small enough to use in full
train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
val_dataset = datasets.ImageFolder(test_dir, transform=val_transform)

class_names = train_dataset.classes
num_classes = len(class_names)
print(f"Found {num_classes} classes, {len(train_dataset)} train images, {len(val_dataset)} val images")

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, num_classes)
model = model.to(device)

criterion = nn.CrossEntropyLoss()


def run_epoch(model, loader, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            if is_train:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


print("\nRunning a quick timing check on a few batches...")
model.eval()
timing_start = time.time()
batches_tested = 0
with torch.no_grad():
    for images, labels in train_loader:
        images = images.to(device)
        _ = model(images)
        batches_tested += 1
        if batches_tested >= 5:
            break
time_per_batch = (time.time() - timing_start) / batches_tested
estimated_epoch_time = time_per_batch * len(train_loader)
print(f"~{time_per_batch:.2f}s per batch -> estimated ~{estimated_epoch_time/60:.1f} min per training epoch\n")

print("=== Stage 1: training fc only ===")
for param in model.parameters():
    param.requires_grad = False
for param in model.fc.parameters():
    param.requires_grad = True

optimizer = torch.optim.Adam(model.fc.parameters(), lr=stage1_lr)
best_val_acc = 0.0

for epoch in range(stage1_epochs):
    epoch_start = time.time()
    train_loss, train_acc = run_epoch(model, train_loader, optimizer)
    val_loss, val_acc = run_epoch(model, val_loader)
    epoch_time = time.time() - epoch_start
    print(f"[Stage1 {epoch+1}/{stage1_epochs}] "
          f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
          f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
          f"time={epoch_time/60:.1f}min")
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), checkpoint_path)

print("\n=== Stage 2: fine-tuning layer4 + fc ===")
for param in model.fc.parameters():
    param.requires_grad = True
for param in model.layer4.parameters():
    param.requires_grad = True

trainable_params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.Adam(trainable_params, lr=stage2_lr)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=stage2_epochs)

for epoch in range(stage2_epochs):
    epoch_start = time.time()
    train_loss, train_acc = run_epoch(model, train_loader, optimizer)
    val_loss, val_acc = run_epoch(model, val_loader)
    scheduler.step()
    epoch_time = time.time() - epoch_start
    print(f"[Stage2 {epoch+1}/{stage2_epochs}] "
          f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
          f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
          f"time={epoch_time/60:.1f}min")
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), checkpoint_path)
        print(f"  -> new best model saved (val_acc={val_acc:.4f})")

print(f"\nBest validation accuracy: {best_val_acc:.4f}")

with open("class_names.txt", "w") as f:
    for name in class_names:
        f.write(name + "\n")