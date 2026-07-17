from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.dataset import build_dataloaders
from models.efficientnet import build_model


def evaluate_model(weights_path: str, config_path: str) -> None:
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    classes = config.get("classes", ["blocked", "settled", "spinning"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, _, test_loader, _, _ = build_dataloaders(
        dataset_root=config.get("dataset_path", "dataset"),
        classes=classes,
        batch_size=int(config.get("batch_size", 16)),
        num_workers=int(config.get("num_workers", 4)),
        image_size=int(config.get("image_size", 224)),
        val_split=float(config.get("val_split", 0.1)),
        test_split=float(config.get("test_split", 0.1)),
        seed=int(config.get("seed", 42)),
        use_weighted_sampler=False,
    )

    model = build_model(
        model_name=config.get("model", "efficientnet-b0"),
        num_classes=len(classes),
        pretrained=False,
        device=device,
    )
    checkpoint = torch.load(weights_path, map_location=device)
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()

    all_preds: List[int] = []
    all_targets: List[int] = []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            autocast_context = torch.amp.autocast("cuda", enabled=device.type == "cuda") if device.type == "cuda" else nullcontext()
            with autocast_context:
                outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_targets.extend(labels.cpu().tolist())

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)

    print("Classification Report")
    print(classification_report(y_true, y_pred, target_names=classes, digits=4))
    print("Confusion Matrix")
    print(confusion_matrix(y_true, y_pred, labels=np.arange(len(classes))))

    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=np.arange(len(classes)), zero_division=0)
    print("Per-class Precision")
    print({cls: float(val) for cls, val in zip(classes, precision)})
    print("Per-class Recall")
    print({cls: float(val) for cls, val in zip(classes, recall)})
    print("Per-class F1")
    print({cls: float(val) for cls, val in zip(classes, f1)})
    print("Overall Accuracy")
    print(float(np.mean(y_true == y_pred)))

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(classes)))
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title("Confusion Matrix")
    ax.set_xticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=45)
    ax.set_yticks(np.arange(len(classes)))
    ax.set_yticklabels(classes)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(PROJECT_ROOT / "confusion_matrix.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained image classification model")
    parser.add_argument("--weights", type=str, default=str(PROJECT_ROOT / "best_model.pth"))
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    args = parser.parse_args()
    evaluate_model(args.weights, args.config)


if __name__ == "__main__":
    main()
