from __future__ import annotations

import shutil
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.transforms import build_transforms
from models.efficientnet import build_model

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
CLASS_NAMES = ("blocked", "settled", "spinning")
MODE_DIRS = ("normal", "free_spins")


def _load_model_state(model: torch.nn.Module, state_dict: Dict[str, torch.Tensor]) -> None:
    model_state = model.state_dict()
    if any(key.startswith("module.") for key in state_dict) and not any(
        key.startswith("module.") for key in model_state
    ):
        state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
    model.load_state_dict(state_dict, strict=False)


class ImageClassifier:
    def __init__(self, weights_path: str, config_path: str) -> None:
        with open(config_path, "r", encoding="utf-8") as handle:
            self.config = yaml.safe_load(handle)

        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
        self.classes: List[str] = checkpoint.get("classes") or self.config.get(
            "classes", ["blocked", "settled", "spinning"]
        )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_model(
            model_name=self.config.get("model", "efficientnet-b0"),
            num_classes=len(self.classes),
            pretrained=False,
            device=self.device,
        )
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        _load_model_state(self.model, state_dict)
        self.model.eval()

        image_size = int(self.config.get("image_size", 224))
        self.transform = build_transforms(image_size)["test"]
        self.use_amp = bool(self.config.get("use_amp", True)) and self.device.type == "cuda"

    def predict(self, image: Image.Image) -> Tuple[str, Dict[str, float]]:
        if image.mode != "RGB":
            image = image.convert("RGB")

        tensor = self.transform(image).unsqueeze(0).to(self.device)
        autocast_context = (
            torch.amp.autocast("cuda", enabled=self.use_amp) if self.device.type == "cuda" else nullcontext()
        )
        with torch.no_grad():
            with autocast_context:
                outputs = self.model(tensor)
            probs = F.softmax(outputs, dim=1).squeeze(0).cpu().tolist()

        percentages = {name: round(prob * 100, 2) for name, prob in zip(self.classes, probs)}
        predicted = max(percentages, key=percentages.get)
        return predicted, percentages

    def predict_file(self, image_path: Path) -> Tuple[str, Dict[str, float]]:
        with Image.open(image_path) as image:
            return self.predict(image)


def _unique_destination(dest: Path) -> Path:
    if not dest.exists():
        return dest
    stem, suffix = dest.stem, dest.suffix
    counter = 1
    while dest.exists():
        dest = dest.with_name(f"{stem}_{counter}{suffix}")
        counter += 1
    return dest


def distribute_image(
    image_path: Path,
    predicted_class: str,
    destination_dir: Path,
    *,
    move: bool = True,
) -> Path:
    """Copy or move an image into a class folder."""
    destination_dir.mkdir(parents=True, exist_ok=True)
    target = _unique_destination(destination_dir / image_path.name)
    if move:
        shutil.move(str(image_path), str(target))
    else:
        shutil.copy2(image_path, target)
    return target
