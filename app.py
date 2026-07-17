from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr
from PIL import Image

from predict import ImageClassifier

PROJECT_ROOT = Path(__file__).resolve().parent
CLASS_COLORS = {
    "blocked": "#ef4444",
    "settled": "#22c55e",
    "spinning": "#3b82f6",
}


def format_results(predicted: str, percentages: dict[str, float]) -> str:
    lines = [
        f"### Predicted: **{predicted}** ({percentages[predicted]:.1f}%)",
        "",
        "| Class | Confidence |",
        "|-------|------------|",
    ]
    for name in sorted(percentages, key=percentages.get, reverse=True):
        pct = percentages[name]
        bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
        marker = " ←" if name == predicted else ""
        lines.append(f"| **{name}** | {pct:5.1f}% `{bar}`{marker} |")
    return "\n".join(lines)


def _example_images() -> list[str]:
    examples: list[str] = []
    dataset_root = PROJECT_ROOT / "dataset"
    if not dataset_root.exists():
        return examples

    for class_name in ("blocked", "settled", "spinning"):
        for mode in ("normal", "free_spins"):
            class_dir = dataset_root / mode / class_name
            if not class_dir.is_dir():
                continue
            for image_path in class_dir.iterdir():
                if image_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    examples.append(str(image_path))
                    break
            if len(examples) >= 6:
                return examples
    return examples[:6]


def build_app(classifier: ImageClassifier) -> gr.Blocks:
    def run_inference(image: Image.Image | None) -> str:
        if image is None:
            return "Upload an image to get predictions."
        predicted, percentages = classifier.predict(image)
        return format_results(predicted, percentages)

    with gr.Blocks(title="Slot Image Classifier") as demo:
        gr.Markdown(
            "# Slot Image Classifier\n"
            "Upload a screenshot to see predicted class probabilities for "
            "**blocked**, **settled**, and **spinning**."
        )
        with gr.Row():
            image_input = gr.Image(type="pil", label="Upload image")
            result_output = gr.Markdown(label="Prediction")

        image_input.change(run_inference, inputs=image_input, outputs=result_output)
        examples = _example_images()
        if examples:
            gr.Examples(
                examples=[[path] for path in examples],
                inputs=image_input,
                label="Example images",
            )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Run image classification inference UI")
    parser.add_argument("--weights", type=str, default=str(PROJECT_ROOT / "last_model.pth"))
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    classifier = ImageClassifier(args.weights, args.config)
    demo = build_app(classifier)
    demo.launch(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()
