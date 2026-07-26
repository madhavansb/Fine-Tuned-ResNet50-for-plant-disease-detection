"""
Evaluate the fine-tuned PlantDoc model: confusion matrix + per-class
precision/recall/F1, so you can see exactly which diseases the model
confuses with each other, rather than just one overall accuracy number.

Requires: pip install scikit-learn matplotlib --break-system-packages
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import os
import numpy as np
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    precision_recall_fscore_support, average_precision_score, roc_auc_score
)
import matplotlib.pyplot as plt

# CHECKPOINT_PATH = "best_resnet50_plantdoc.pth"
CHECKPOINT_PATH="/home/sparrow/PycharmProjects/ResNet/best_resnet50_plantdoc.pth"
CLASS_NAMES_PATH = "class_names.txt"
DATA_DIR = "/home/sparrow/Downloads/plantdoc"  # <-- same path you used for training
IMG_SIZE = 224
BATCH_SIZE = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

test_dir = os.path.join(DATA_DIR, "test")

# ---------------------------
# Load class names and rebuild architecture (same pattern as predict_plant_disease.py)
# ---------------------------
with open(CLASS_NAMES_PATH) as f:
    class_names = [line.strip() for line in f]
num_classes = len(class_names)

model = models.resnet50(weights=None)
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, num_classes)
model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

# ---------------------------
# Load test set with the SAME preprocessing used at validation time
# ---------------------------
eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

test_dataset = datasets.ImageFolder(test_dir, transform=eval_transform)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ---------------------------
# Run inference across the whole test set, collecting predictions + true labels
# ---------------------------
all_preds = []
all_labels = []
all_probs = []  # needed for AP / ROC-AUC — these require probability scores, not just the final predicted class

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)
        outputs = model(images)
        probs = F.softmax(outputs, dim=1).cpu().numpy()
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())
        all_probs.extend(probs)

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs = np.array(all_probs)  # shape: (num_samples, num_classes)

# ---------------------------
# Overall accuracy
# ---------------------------
overall_accuracy = accuracy_score(all_labels, all_preds)
print(f"\n=== Overall Accuracy: {overall_accuracy:.4f} ===")

# ---------------------------
# Macro / Micro / Weighted Precision, Recall, F1
# ---------------------------
# macro   = simple average across classes (treats every class equally, even rare ones)
# micro   = aggregate all predictions globally first, then compute (dominated by common classes)
# weighted = average across classes weighted by how many true samples each class has
for average_type in ["macro", "micro", "weighted"]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average=average_type, zero_division=0
    )
    print(f"[{average_type:8s}] precision={precision:.4f}  recall={recall:.4f}  f1={f1:.4f}")

# ---------------------------
# Per-class report (precision/recall/F1 broken out per disease class)
# ---------------------------
print("\n=== Per-class report ===")
print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))

# ---------------------------
# Average Precision per class + mean AP ("mAP" in the classification sense —
# NOT the object-detection IoU-based mAP; this is one-vs-rest AP averaged
# across classes, computed from predicted probabilities rather than hard labels.
# ---------------------------
labels_one_hot = np.eye(num_classes)[all_labels]  # convert integer labels to one-hot for one-vs-rest AP

ap_per_class = []
print("\n=== Per-class Average Precision (AP) ===")
for class_idx in range(num_classes):
    ap = average_precision_score(labels_one_hot[:, class_idx], all_probs[:, class_idx])
    ap_per_class.append(ap)
    print(f"  {class_names[class_idx]:35s} AP={ap:.4f}")

mean_ap = np.mean(ap_per_class)
print(f"\nMean Average Precision (mAP): {mean_ap:.4f}")

# ---------------------------
# ROC-AUC (macro, one-vs-rest) — another probability-based ranking metric,
# useful alongside AP for understanding how well-separated the classes are
# ---------------------------
try:
    roc_auc_macro = roc_auc_score(labels_one_hot, all_probs, average="macro", multi_class="ovr")
    print(f"ROC-AUC (macro, one-vs-rest): {roc_auc_macro:.4f}")
except ValueError as e:
    print(f"ROC-AUC could not be computed: {e}")


# ---------------------------
# Confusion matrix — save as an image since 27 classes won't fit readably in a terminal
# ---------------------------
cm = confusion_matrix(all_labels, all_preds)

fig, ax = plt.subplots(figsize=(14, 12))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(num_classes))
ax.set_yticks(range(num_classes))
ax.set_xticklabels(class_names, rotation=90, fontsize=6)
ax.set_yticklabels(class_names, fontsize=6)
ax.set_xlabel("Predicted class")
ax.set_ylabel("True class")
ax.set_title("Confusion Matrix — PlantDoc")
fig.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("\nConfusion matrix saved to confusion_matrix.png")

# ---------------------------
# Print the top confused class pairs — often more useful than staring at the full matrix
# ---------------------------
print("\n=== Most confused class pairs (excluding correct predictions) ===")
confused_pairs = []
for i in range(num_classes):
    for j in range(num_classes):
        if i != j and cm[i, j] > 0:
            confused_pairs.append((cm[i, j], class_names[i], class_names[j]))

confused_pairs.sort(reverse=True)
for count, true_class, pred_class in confused_pairs[:10]:
    print(f"  {count:3d}x  true='{true_class}'  ->  predicted='{pred_class}'")