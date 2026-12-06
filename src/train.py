"""Fine-tune COCO-pretrained YOLO11n on VisDrone with one fixed recipe.

Every run uses the same data, seed handling, schedule and augmentation; only the flags passed
here change, so a comparison between two runs isolates the flag that differs. Each run writes
its weights and logs to runs/<name>/ and its settings and wall-clock time to runs/<name>/run.json,
then copies run.json and the per-epoch results.csv to results/training/<name>/ for git.

Usage: python src/train.py --name img640 --imgsz 640 --epochs 30
"""

import argparse
import json
import platform
import shutil
import time
from pathlib import Path

from ultralytics import settings

REPO = Path(__file__).resolve().parents[1]
settings.update({"sync": False})  # turn off Ultralytics' anonymous usage analytics

import torch  # noqa: E402
import ultralytics  # noqa: E402
from ultralytics import YOLO  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="run name, used as the folder under runs/")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--fraction", type=float, default=1.0, help="share of training images (for timing runs)")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else None)
    ap.add_argument("--model", default="yolo11n.pt")
    args = ap.parse_args()

    start = time.time()
    model = YOLO(args.model)
    model.train(
        data="VisDrone.yaml",
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        fraction=args.fraction,
        seed=args.seed,
        deterministic=True,
        device=args.device,
        workers=8,
        project=str(REPO / "runs"),
        name=args.name,
        exist_ok=False,
    )
    minutes = (time.time() - start) / 60

    save_dir = Path(model.trainer.save_dir)
    record = {
        **vars(args),
        "minutes": round(minutes, 1),
        "save_dir": str(save_dir.relative_to(REPO)),
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "machine": platform.platform(),
    }
    (save_dir / "run.json").write_text(json.dumps(record, indent=2))
    keep = REPO / "results" / "training" / save_dir.name
    keep.mkdir(parents=True, exist_ok=True)
    for f in ("run.json", "results.csv"):
        shutil.copy2(save_dir / f, keep / f)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
