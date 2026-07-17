from __future__ import annotations

import argparse
import random
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.dataset import build_dataloaders
from models.efficientnet import build_model


def set_seed(seed: int, cudnn_benchmark: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = not cudnn_benchmark
    torch.backends.cudnn.benchmark = cudnn_benchmark


def _state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()


def _load_model_state(model: nn.Module, state_dict: Dict[str, torch.Tensor]) -> None:
    model_state = _state_dict(model)
    if any(key.startswith("module.") for key in state_dict) and not any(
        key.startswith("module.") for key in model_state
    ):
        state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
    elif not any(key.startswith("module.") for key in state_dict) and any(
        key.startswith("module.") for key in model_state
    ):
        state_dict = {f"module.{key}": value for key, value in state_dict.items()}
    model.load_state_dict(state_dict)


def _checkpoint_payload(
    epoch: int,
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler._LRScheduler,
    scaler: torch.amp.GradScaler,
    best_f1: float,
    epochs_without_improvement: int,
    classes: List[str],
) -> Dict[str, Any]:
    return {
        "epoch": epoch,
        "model_state_dict": _state_dict(model),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_f1": best_f1,
        "epochs_without_improvement": epochs_without_improvement,
        "classes": classes,
    }


def _make_device(config: Dict[str, Any]) -> torch.device:
    if torch.cuda.is_available() and config.get("device", "auto") == "auto":
        return torch.device("cuda")
    return torch.device("cpu")


def _build_optimizer(model: nn.Module, lr: float) -> optim.Optimizer:
    return optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: List[str]) -> Dict[str, Any]:
    labels = np.arange(len(classes))
    accuracy = accuracy_score(y_true, y_pred)
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    per_class_precision, per_class_recall, per_class_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    settled_idx = classes.index("settled") if "settled" in classes else None
    spinning_idx = classes.index("spinning") if "spinning" in classes else None
    settled_spinning_f1 = None
    if settled_idx is not None and spinning_idx is not None:
        settled_spinning_f1 = float(
            (per_class_f1[settled_idx] + per_class_f1[spinning_idx]) / 2.0
        )
    return {
        "accuracy": float(accuracy),
        "precision": float(weighted_precision),
        "recall": float(weighted_recall),
        "f1": float(weighted_f1),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "settled_spinning_f1": settled_spinning_f1,
        "per_class_precision": per_class_precision.tolist(),
        "per_class_recall": per_class_recall.tolist(),
        "per_class_f1": per_class_f1.tolist(),
        "confusion_matrix": cm,
    }


def _evaluate_epoch(model: nn.Module, loader: Any, criterion: nn.Module, device: torch.device, classes: List[str], use_amp: bool) -> Tuple[float, Dict[str, Any], np.ndarray, np.ndarray]:
    model.eval()
    losses: List[float] = []
    preds: List[int] = []
    targets: List[int] = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            autocast_context = torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda") if device.type == "cuda" else nullcontext()
            with autocast_context:
                outputs = model(images)
                loss = criterion(outputs, labels)
            losses.append(loss.item())
            pred = outputs.argmax(dim=1)
            preds.extend(pred.detach().cpu().tolist())
            targets.extend(labels.detach().cpu().tolist())

    metrics = _compute_metrics(np.array(targets), np.array(preds), classes)
    return float(np.mean(losses)), metrics, np.array(targets), np.array(preds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an EfficientNet-B0 image classifier")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs from the config file")
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    # allow CLI override of some config values
    if args.epochs is not None:
        config["epochs"] = int(args.epochs)

    set_seed(int(config.get("seed", 42)), cudnn_benchmark=bool(config.get("cudnn_benchmark", True)))

    device = _make_device(config)
    classes = config.get("classes", ["blocked", "settled", "spinning"])
    epochs = int(config.get("epochs", 30))
    warmup_epochs = int(config.get("warmup_epochs", 0))
    base_lr = float(config.get("learning_rate", 3e-4))
    use_amp = bool(config.get("use_amp", True)) and device.type == "cuda"
    use_weighted_sampler = bool(config.get("use_weighted_sampler", False))
    use_class_weighting = bool(config.get("class_weighting", False)) and not use_weighted_sampler
    log_dir = PROJECT_ROOT / config.get("log_dir", "runs")
    log_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader, _, _ = build_dataloaders(
        dataset_root=config.get("dataset_path", "dataset"),
        classes=classes,
        batch_size=int(config.get("batch_size", 16)),
        num_workers=int(config.get("num_workers", 4)),
        image_size=int(config.get("image_size", 224)),
        val_split=float(config.get("val_split", 0.1)),
        test_split=float(config.get("test_split", 0.1)),
        seed=int(config.get("seed", 42)),
        use_weighted_sampler=use_weighted_sampler,
    )

    if use_weighted_sampler and bool(config.get("class_weighting", False)):
        print("Using WeightedRandomSampler for class balance; skipping loss class weights to avoid double correction.")

    if device.type == "cuda":
        torch.cuda.empty_cache()
        print(f"Training on GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("CUDA not available; training on CPU.")

    model = build_model(
        model_name=config.get("model", "efficientnet-b0"),
        num_classes=len(classes),
        pretrained=True,
        device=device,
    )

    if device.type == "cuda" and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    if use_class_weighting:
        labels = [train_loader.dataset.dataset.samples[idx][1] for idx in train_loader.dataset.indices]
        class_counts = np.bincount(labels, minlength=len(classes))
        class_weights = torch.tensor(
            len(labels) / (len(classes) * np.maximum(class_counts, 1)),
            dtype=torch.float32,
        )
        criterion = nn.CrossEntropyLoss(
            weight=class_weights.to(device),
            label_smoothing=float(config.get("label_smoothing", 0.0)),
        )
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=float(config.get("label_smoothing", 0.0)))
    optimizer = _build_optimizer(model, base_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, epochs - warmup_epochs),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 0
    best_f1 = 0.0
    patience = int(config.get("patience", 15))
    epochs_without_improvement = 0

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        _load_model_state(model, checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = checkpoint.get("epoch", 0) + 1
        best_f1 = checkpoint.get("best_f1", 0.0)
        epochs_without_improvement = checkpoint.get("epochs_without_improvement", 0)
        print(f"Resumed from {args.resume} at epoch {start_epoch} (best macro F1: {best_f1:.4f})")

    writer = SummaryWriter(log_dir=str(log_dir))

    for epoch in range(start_epoch, epochs):
        model.train()
        running_loss = 0.0
        train_preds: List[int] = []
        train_targets: List[int] = []
        progress_bar = tqdm(total=len(train_loader), desc=f"Epoch {epoch + 1}/{epochs}")
        for step, (images, labels) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if warmup_epochs and epoch < warmup_epochs:
                progress = (epoch * len(train_loader) + step + 1) / (warmup_epochs * len(train_loader))
                warmup_lr = base_lr * progress
                for param_group in optimizer.param_groups:
                    param_group["lr"] = warmup_lr

            optimizer.zero_grad(set_to_none=True)
            autocast_context = torch.amp.autocast("cuda", enabled=use_amp) if device.type == "cuda" else nullcontext()
            with autocast_context:
                outputs = model(images)
                loss = criterion(outputs, labels)

            if device.type == "cuda":
                scaler.scale(loss).backward()
                if config.get("gradient_clip"):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.get("gradient_clip", 1.0)))
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if config.get("gradient_clip"):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.get("gradient_clip", 1.0)))
                optimizer.step()

            running_loss += loss.item()
            train_preds.extend(outputs.argmax(dim=1).detach().cpu().tolist())
            train_targets.extend(labels.detach().cpu().tolist())
            progress_bar.update(1)

        progress_bar.close()
        if epoch >= warmup_epochs:
            scheduler.step()

        train_loss = running_loss / max(1, len(train_loader))
        train_metrics = _compute_metrics(np.array(train_targets), np.array(train_preds), classes)

        val_loss, val_metrics, val_targets, val_preds = _evaluate_epoch(
            model, val_loader, criterion, device, classes, use_amp
        )
        current_lr = optimizer.param_groups[0]["lr"]
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("LearningRate", current_lr, epoch)
        writer.add_scalar("Accuracy/train", train_metrics["accuracy"], epoch)
        writer.add_scalar("Accuracy/val", val_metrics["accuracy"], epoch)
        writer.add_scalar("F1/val_weighted", val_metrics["f1"], epoch)
        writer.add_scalar("F1/val_macro", val_metrics["macro_f1"], epoch)
        writer.add_scalar("Precision/val_macro", val_metrics["macro_precision"], epoch)
        writer.add_scalar("Recall/val_macro", val_metrics["macro_recall"], epoch)
        if val_metrics["settled_spinning_f1"] is not None:
            writer.add_scalar("F1/val_settled_spinning", val_metrics["settled_spinning_f1"], epoch)
        for class_name, class_f1, class_precision, class_recall in zip(
            classes,
            val_metrics["per_class_f1"],
            val_metrics["per_class_precision"],
            val_metrics["per_class_recall"],
        ):
            writer.add_scalar(f"PerClass/F1/{class_name}", class_f1, epoch)
            writer.add_scalar(f"PerClass/Precision/{class_name}", class_precision, epoch)
            writer.add_scalar(f"PerClass/Recall/{class_name}", class_recall, epoch)

        print(f"Epoch {epoch + 1}/{epochs} | LR: {current_lr:.6f}")
        print(f"  Training Loss: {train_loss:.4f} | Training Accuracy: {train_metrics['accuracy']:.4f}")
        print(
            f"  Validation Loss: {val_loss:.4f} | Validation Accuracy: {val_metrics['accuracy']:.4f} "
            f"| Macro F1: {val_metrics['macro_f1']:.4f}"
        )
        if val_metrics["settled_spinning_f1"] is not None:
            print(f"  Settled/Spinning F1: {val_metrics['settled_spinning_f1']:.4f}")
        print("  Per-class validation metrics:")
        for class_name, class_precision, class_recall, class_f1 in zip(
            classes,
            val_metrics["per_class_precision"],
            val_metrics["per_class_recall"],
            val_metrics["per_class_f1"],
        ):
            print(f"    {class_name:8s} P={class_precision:.4f} R={class_recall:.4f} F1={class_f1:.4f}")
        print("  Confusion Matrix (rows=true, cols=pred)")
        print(val_metrics["confusion_matrix"])
        settled_idx = classes.index("settled") if "settled" in classes else None
        spinning_idx = classes.index("spinning") if "spinning" in classes else None
        if settled_idx is not None and spinning_idx is not None:
            cm = val_metrics["confusion_matrix"]
            print(
                f"  Settled<->Spinning confusion: settled->spinning={cm[settled_idx, spinning_idx]}, "
                f"spinning->settled={cm[spinning_idx, settled_idx]}"
            )

        torch.save(
            _checkpoint_payload(
                epoch, model, optimizer, scheduler, scaler, best_f1, epochs_without_improvement, classes
            ),
            PROJECT_ROOT / "last_model.pth",
        )

        if val_metrics["macro_f1"] > best_f1 + 1e-6:
            best_f1 = val_metrics["macro_f1"]
            epochs_without_improvement = 0
            torch.save(
                _checkpoint_payload(
                    epoch, model, optimizer, scheduler, scaler, best_f1, epochs_without_improvement, classes
                ),
                PROJECT_ROOT / "best_model.pth",
            )
            print(f"  Saved new best model (macro F1: {best_f1:.4f})")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping triggered after {epoch + 1} epochs (no macro F1 improvement for {patience} epochs).")
                break

    writer.close()

    print(f"Best validation macro F1: {best_f1:.4f}")

    if (PROJECT_ROOT / "best_model.pth").exists():
        print(f"Saved best model to {PROJECT_ROOT / 'best_model.pth'}")
    if (PROJECT_ROOT / "last_model.pth").exists():
        print(f"Saved last model to {PROJECT_ROOT / 'last_model.pth'}")


if __name__ == "__main__":
    main()
