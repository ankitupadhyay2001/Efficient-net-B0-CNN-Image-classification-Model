# Slot Screenshot Image Classification

EfficientNet-B0 classifier for slot-game screenshots with 3 classes: `blocked`, `settled`, `spinning`.

## Setup

```bash
cd /home/arpit/Ankit/image-classification-service
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Project layout

```text
image-classification-service/
├── dataset/                  # training data
├── testing/                  # per-game test folders for auto-sorting
├── configs/config.yaml       # training & inference config
├── best_model.pth            # best validation macro F1 checkpoint
├── last_model.pth            # latest epoch checkpoint (default for inference)
├── model.onnx                # exported ONNX model
├── train.py
├── evaluate.py
├── predict.py
├── app.py                    # Gradio upload UI
├── distribute_testing.py     # sort testing/ images into class folders
├── batch_predict.py          # batch predict any folder
├── export_onnx.py
└── run_training.sh           # start training in background
```

### Dataset layout (training)

```text
dataset/
└── {game_name}/
    ├── normal/
    │   ├── blocked/
    │   ├── settled/
    │   └── spinning/
    └── free_spins/
        ├── blocked/
        ├── settled/
        └── spinning/
```

### Testing folder layout (auto-distribution)

```text
testing/
└── {game_id}/
    └── normal/               # or free_spins
        ├── settled/          # all images start here
        ├── blocked/          # model moves blocked images here
        └── spinning/         # model moves spinning images here
```

---

## Training

### Start fresh (50 epochs)

```bash
source venv/bin/activate
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  python train.py --config configs/config.yaml --epochs 50 2>&1 | tee training.log
```

### Start in background (persistent)

```bash
./run_training.sh
```

Or manually:

```bash
nohup bash -c 'source venv/bin/activate && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 python train.py --config configs/config.yaml --epochs 50' >> training.log 2>&1 &
```

### Resume from last checkpoint

```bash
source venv/bin/activate
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  python train.py --config configs/config.yaml --resume last_model.pth --epochs 50 2>&1 | tee -a training.log
```

### Monitor training

```bash
tail -f training.log
tensorboard --logdir runs
```

### Training outputs

| File | Description |
|------|-------------|
| `best_model.pth` | Best validation macro F1 |
| `last_model.pth` | Latest epoch (used by default for inference) |
| `training.log` | Console log |
| `runs/` | TensorBoard logs |

**Note:** On a GTX 1650 (4GB), use `batch_size: 16` in config. Full 50 epochs takes ~6–7 hours.

---

## Evaluation

Run on the held-out test set:

```bash
source venv/bin/activate
python evaluate.py --weights last_model.pth --config configs/config.yaml
```

With best checkpoint:

```bash
python evaluate.py --weights best_model.pth --config configs/config.yaml
```

---

## Inference UI (upload image)

Start the Gradio web app (defaults to `last_model.pth`):

```bash
source venv/bin/activate
python app.py
```

Open: **http://localhost:7860**

Custom weights / port:

```bash
python app.py --weights last_model.pth --config configs/config.yaml --host 0.0.0.0 --port 7860
```

```bash
python app.py --weights best_model.pth
```

---

## Distribute testing images

Read all images from `testing/{game_id}/{normal|free_spins}/settled/` and move them into `blocked/`, `spinning/`, or leave in `settled/` based on model prediction.

### Preview (no file changes)

```bash
source venv/bin/activate
python distribute_testing.py --dry-run
```

### Move images into class folders

```bash
python distribute_testing.py
```

### Copy instead of move

```bash
python distribute_testing.py --copy
```

### Custom paths / weights

```bash
python distribute_testing.py \
  --root testing \
  --weights last_model.pth \
  --config configs/config.yaml
```

---

## Batch predict (any folder)

Predict all images in a folder and save copies into class subfolders:

```bash
source venv/bin/activate
python batch_predict.py \
  --input /path/to/images \
  --output-dir /path/to/output
```

Move instead of copy:

```bash
python batch_predict.py \
  --input /path/to/images \
  --output-dir /path/to/output \
  --move
```

Custom weights:

```bash
python batch_predict.py \
  --weights last_model.pth \
  --input testing/vs10bbdiam1000/normal/settled \
  --output-dir /tmp/sorted
```

---

## ONNX export

```bash
source venv/bin/activate
python export_onnx.py \
  --weights last_model.pth \
  --config configs/config.yaml \
  --output model.onnx
```

---

## Check game image counts (testing/)

### Per-game spinning, settled, blocked counts

```bash
source venv/bin/activate
python - <<'PY'
from pathlib import Path

root = Path("testing")
exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

def count_dir(d):
    if not d.is_dir():
        return 0
    return sum(1 for p in d.iterdir() if p.is_file() and p.suffix.lower() in exts)

for game_dir in sorted(root.iterdir()):
    if not game_dir.is_dir():
        continue
    for mode in ("normal", "free_spins"):
        mode_dir = game_dir / mode
        if not (mode_dir / "settled").is_dir():
            continue
        spinning = count_dir(mode_dir / "spinning")
        settled = count_dir(mode_dir / "settled")
        blocked = count_dir(mode_dir / "blocked")
        flags = []
        if spinning < 10:
            flags.append("spin<10")
        if settled < 50:
            flags.append("settled<50")
        mark = f"  [{', '.join(flags)}]" if flags else ""
        print(f"{game_dir.name}/{mode}: spin={spinning:>3} settled={settled:>3} blocked={blocked:>3}{mark}")
PY
```

### Games with spinning < 10

```bash
python - <<'PY'
from pathlib import Path
exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
def c(d):
    return sum(1 for p in d.iterdir() if p.is_file() and p.suffix.lower() in exts) if d.is_dir() else 0
for g in sorted(Path("testing").iterdir()):
    if not g.is_dir(): continue
    for mode in ("normal", "free_spins"):
        md = g / mode
        if not (md / "spinning").is_dir(): continue
        sp, s, b = c(md / "spinning"), c(md / "settled"), c(md / "blocked")
        if sp < 10:
            print(f"{g.name}/{mode}: spinning={sp}, settled={s}, blocked={b}")
PY
```

### Games with settled < 50

```bash
python - <<'PY'
from pathlib import Path
exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
def c(d):
    return sum(1 for p in d.iterdir() if p.is_file() and p.suffix.lower() in exts) if d.is_dir() else 0
for g in sorted(Path("testing").iterdir()):
    if not g.is_dir(): continue
    for mode in ("normal", "free_spins"):
        md = g / mode
        if not (md / "settled").is_dir(): continue
        sp, s, b = c(md / "spinning"), c(md / "settled"), c(md / "blocked")
        if s < 50:
            print(f"{g.name}/{mode}: spinning={sp}, settled={s}, blocked={b}")
PY
```

### Games with spinning < 10 AND settled < 50

```bash
python - <<'PY'
from pathlib import Path
exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
def c(d):
    return sum(1 for p in d.iterdir() if p.is_file() and p.suffix.lower() in exts) if d.is_dir() else 0
for g in sorted(Path("testing").iterdir()):
    if not g.is_dir(): continue
    for mode in ("normal", "free_spins"):
        md = g / mode
        if not (md / "settled").is_dir(): continue
        sp, s, b = c(md / "spinning"), c(md / "settled"), c(md / "blocked")
        if sp < 10 and s < 50:
            print(f"{g.name}/{mode}: spinning={sp}, settled={s}, blocked={b}")
PY
```

---

## Model weights

| File | When to use |
|------|-------------|
| `last_model.pth` | **Default** — latest trained weights (epoch 50) |
| `best_model.pth` | Best validation macro F1 during training |
| `model.onnx` | ONNX runtime deployment |

---

## Config (`configs/config.yaml`)

Key settings:

```yaml
batch_size: 16          # use 16 on 4GB GPU
epochs: 50
patience: 50            # early stopping patience
classes:
  - blocked
  - settled
  - spinning
```

---

## Quick reference

| Task | Command |
|------|---------|
| Train | `python train.py --config configs/config.yaml --epochs 50` |
| Resume | `python train.py --resume last_model.pth --epochs 50` |
| Background train | `./run_training.sh` |
| Evaluate | `python evaluate.py --weights last_model.pth` |
| Inference UI | `python app.py` |
| Sort testing images | `python distribute_testing.py` |
| Preview sort | `python distribute_testing.py --dry-run` |
| Batch predict | `python batch_predict.py --input DIR --output-dir OUT` |
| Export ONNX | `python export_onnx.py --weights last_model.pth --output model.onnx` |
| Monitor log | `tail -f training.log` |
| TensorBoard | `tensorboard --logdir runs` |
