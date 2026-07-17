from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from predict import IMAGE_EXTENSIONS, ImageClassifier, distribute_image


def gather_images(folder: Path) -> List[Path]:
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch predict images in a folder and copy them into class folders")
    parser.add_argument("--weights", type=str, default=str(PROJECT_ROOT / "last_model.pth"))
    parser.add_argument("--input", type=str, required=True, help="Image file or folder to predict")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    parser.add_argument("--output-dir", type=str, required=True, help="Base folder to save classified copies")
    parser.add_argument("--move", action="store_true", help="Move files instead of copying them")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)

    if not input_path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    classifier = ImageClassifier(args.weights, args.config)
    images = [input_path] if input_path.is_file() else gather_images(input_path)
    if not images:
        print("No images found to process.")
        return

    for image_path in tqdm(images, desc="Predicting"):
        predicted, percentages = classifier.predict_file(image_path)
        saved = distribute_image(
            image_path,
            predicted,
            output_dir / predicted,
            move=args.move,
        )
        confidence = percentages[predicted]
        print(f"{image_path} -> {predicted} ({confidence:.2f}%) saved: {saved}")


if __name__ == "__main__":
    main()
