from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn


def _ensure_efficientnet_repo_on_path() -> None:
    """Add the local EfficientNet-PyTorch repository to sys.path if present."""
    candidates = [
        Path("/home/ankit-upadhyay/Image classification script"),
        Path("/home/ankit-upadhyay/Image classification script/efficientnet_pytorch"),
    ]
    for candidate in candidates:
        if candidate.exists():
            sys.path.insert(0, str(candidate))


_ensure_efficientnet_repo_on_path()

try:
    from efficientnet_pytorch import EfficientNet as EfficientNetBackbone
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "EfficientNet-PyTorch could not be imported. Install the repository or add it to the Python path."
    ) from exc


def build_model(
    model_name: str = "efficientnet-b0",
    num_classes: int = 3,
    pretrained: bool = True,
    checkpoint_path: Optional[str] = None,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """Create an EfficientNet-B0 backbone with a 3-way classifier head."""
    if model_name != "efficientnet-b0":
        raise ValueError("This project targets EfficientNet-B0 only.")

    try:
        model = EfficientNetBackbone.from_pretrained(model_name) if pretrained else EfficientNetBackbone.from_name(model_name)
    except Exception:
        model = EfficientNetBackbone.from_name(model_name)

    in_features = model._fc.in_features
    model._fc = nn.Linear(in_features, num_classes)

    if checkpoint_path:
        state_dict = torch.load(checkpoint_path, map_location=device or "cpu")
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        if isinstance(state_dict, dict):
            incompatible = model.load_state_dict(state_dict, strict=False)
            if incompatible.missing_keys:
                raise RuntimeError(f"Missing keys while loading checkpoint: {incompatible.missing_keys}")
        else:
            raise TypeError("Checkpoint does not contain a state_dict payload.")

    if device is not None:
        model.to(device)
    return model


def load_checkpoint(model: nn.Module, checkpoint_path: str, device: torch.device) -> nn.Module:
    """Load a checkpoint into the provided model and return it."""
    state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    if isinstance(state, dict):
        model.load_state_dict(state, strict=False)
    else:
        raise TypeError("Checkpoint format is unsupported.")
    return model
