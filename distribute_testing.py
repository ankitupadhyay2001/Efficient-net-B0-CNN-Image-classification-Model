from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from predict import CLASS_NAMES, IMAGE_EXTENSIONS, MODE_DIRS, ImageClassifier, distribute_image


def gather_images(folder: Path) -> List[Path]:
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def discover_settled_folders(root: Path) -> List[Tuple[str, str, Path]]:
    """Return (game_id, mode, settled_dir) for each game under testing/."""
    targets: List[Tuple[str, str, Path]] = []

    for game_dir in sorted(root.iterdir()):
        if not game_dir.is_dir():
            continue

        for mode_name in MODE_DIRS:
            mode_dir = game_dir / mode_name
            settled_dir = mode_dir / "settled"
            if settled_dir.is_dir():
                targets.append((game_dir.name, mode_name, settled_dir))

    return targets


def ensure_class_folders(mode_dir: Path) -> None:
    for class_name in CLASS_NAMES:
        (mode_dir / class_name).mkdir(parents=True, exist_ok=True)


def distribute_game_settled_images(
    classifier: ImageClassifier,
    game_id: str,
    mode_name: str,
    settled_dir: Path,
    *,
    move: bool,
    dry_run: bool,
) -> Dict[str, int]:
    mode_dir = settled_dir.parent
    ensure_class_folders(mode_dir)

    images = gather_images(settled_dir)
    counts: Counter[str] = Counter()

    label = f"{game_id}/{mode_name}"
    for image_path in tqdm(images, desc=label):
        predicted, percentages = classifier.predict_file(image_path)
        counts[predicted] += 1

        if dry_run:
            confidence = percentages[predicted]
            print(f"[dry-run] {image_path.name} -> {predicted} ({confidence:.1f}%)")
            continue

        destination_dir = mode_dir / predicted
        if predicted == "settled":
            continue

        distribute_image(image_path, predicted, destination_dir, move=move)

    return dict(counts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Read images from testing/{game_id}/{normal|free_spins}/settled and "
            "distribute them into blocked, spinning, or settled folders."
        )
    )
    parser.add_argument("--root", type=str, default=str(PROJECT_ROOT / "testing"))
    parser.add_argument("--weights", type=str, default=str(PROJECT_ROOT / "last_model.pth"))
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    parser.add_argument("--copy", action="store_true", help="Copy files instead of moving them")
    parser.add_argument("--dry-run", action="store_true", help="Predict only; do not move or copy files")
    args = parser.parse_args()

    root = Path(args.root)
    if not root.exists():
        raise FileNotFoundError(f"Testing root not found: {root}")

    targets = discover_settled_folders(root)
    if not targets:
        print(f"No settled folders found under {root}")
        return

    classifier = ImageClassifier(args.weights, args.config)
    move = not args.copy and not args.dry_run

    print(f"Found {len(targets)} game folder(s) to process")
    print(f"Weights: {args.weights}")
    print(f"Mode: {'dry-run' if args.dry_run else 'copy' if args.copy else 'move'}")

    summary: Dict[str, Dict[str, int]] = defaultdict(dict)
    total_images = 0

    for game_id, mode_name, settled_dir in targets:
        images = gather_images(settled_dir)
        total_images += len(images)
        if not images:
            print(f"Skipping {game_id}/{mode_name}/settled (no images)")
            continue

        counts = distribute_game_settled_images(
            classifier,
            game_id,
            mode_name,
            settled_dir,
            move=move,
            dry_run=args.dry_run,
        )
        summary[f"{game_id}/{mode_name}"] = counts

    print("\nSummary:")
    for scope, counts in summary.items():
        blocked = counts.get("blocked", 0)
        settled = counts.get("settled", 0)
        spinning = counts.get("spinning", 0)
        print(
            f"  {scope}: total={blocked + settled + spinning} "
            f"blocked={blocked} settled={settled} spinning={spinning}"
        )
    print(f"Processed {total_images} image(s)")


if __name__ == "__main__":
    main()
