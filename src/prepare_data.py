"""Download VisDrone2019-DET in YOLO format, plus the raw val and test-dev annotations.

The Ultralytics conversion drops VisDrone's ignored regions, so our evaluator
(visdrone_eval.py) rebuilds ground truth from the raw annotation files. This script
fetches both. Data goes to Ultralytics' datasets folder (`yolo settings` shows it), outside git.

Usage: python src/prepare_data.py
"""

import urllib.request
import zipfile
from pathlib import Path

from ultralytics import settings

settings.update({"sync": False})  # turn off Ultralytics' anonymous usage analytics

from ultralytics.data.utils import check_det_dataset  # noqa: E402
from ultralytics.utils import ASSETS_URL  # noqa: E402

RAW_SPLITS = ["VisDrone2019-DET-val", "VisDrone2019-DET-test-dev"]


def main():
    data = check_det_dataset("VisDrone.yaml")
    root = Path(data["path"])
    for split in ("train", "val", "test"):
        n = len(list((root / "images" / split).glob("*.jpg")))
        print(f"YOLO {split}: {n} images")

    raw_root = root.parent / "VisDrone-raw"  # same place the notebook uses
    raw_root.mkdir(parents=True, exist_ok=True)
    for name in RAW_SPLITS:
        if not (raw_root / name / "annotations").exists():
            zip_path = raw_root / f"{name}.zip"
            urllib.request.urlretrieve(f"{ASSETS_URL}/{name}.zip", zip_path)
            with zipfile.ZipFile(zip_path) as z:
                z.extractall(raw_root)
            zip_path.unlink()
        n = len(list((raw_root / name / "annotations").glob("*.txt")))
        print(f"raw {name}: {n} annotation files")


if __name__ == "__main__":
    main()
