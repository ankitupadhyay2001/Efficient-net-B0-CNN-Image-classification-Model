from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.efficientnet import build_model


def export_onnx(weights_path: str, config_path: str, output_path: str) -> None:
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    classes = config.get("classes", ["blocked", "settled", "spinning"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    if isinstance(model, torch.nn.DataParallel):
        model = model.module

    dummy_input = torch.randn(1, 3, int(config.get("image_size", 224)), int(config.get("image_size", 224)), device=device)
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
    print(f"Exported ONNX model to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a trained EfficientNet-B0 model to ONNX")
    parser.add_argument("--weights", type=str, default=str(PROJECT_ROOT / "best_model.pth"))
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    parser.add_argument("--output", type=str, default=str(PROJECT_ROOT / "model.onnx"))
    args = parser.parse_args()
    export_onnx(args.weights, args.config, args.output)


if __name__ == "__main__":
    main()
