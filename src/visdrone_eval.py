"""VisDrone-aware COCO evaluation for YOLO detections.

Why this exists: Ultralytics' VisDrone conversion deletes the dataset's "ignored regions"
(score 0: unlabelled crowds and the "others" class). Its built-in mAP therefore counts a
correct detection inside such a region as a false positive. It also reports no accuracy by
object size, although most VisDrone objects are tiny.

This module rebuilds ground truth from the raw VisDrone annotations. It marks ignored regions
as COCO crowd regions, so detections there count as neither true nor false positives. This is
an adapted COCO evaluation: it carries VisDrone's rule that ignored regions are not scored into
COCO's crowd mechanism, and is not the official VisDrone toolkit. It then runs pycocotools'
COCOeval, allowing up to 500 detections per image as VisDrone does, and reports AP overall, by
object size and by class.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

CLASS_NAMES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]
MAX_DETS = [10, 100, 500]  # COCOeval reports AP at the last value


def load_visdrone_gt(raw_split_dir):
    """Build a COCO-format ground-truth dict from one raw VisDrone-DET split directory.

    raw_split_dir contains images/*.jpg and annotations/*.txt. Each annotation line is:
    x, y, w, h, score, category, truncation, occlusion (pixels, top-left corner).
    """
    raw_split_dir = Path(raw_split_dir)
    images, annotations = [], []
    ann_files = sorted((raw_split_dir / "annotations").glob("*.txt"))
    if not ann_files:
        raise FileNotFoundError(f"No VisDrone annotation files in {raw_split_dir / 'annotations'}")
    for img_id, ann_file in enumerate(ann_files, start=1):
        width, height = Image.open(raw_split_dir / "images" / f"{ann_file.stem}.jpg").size
        images.append({"id": img_id, "file_name": f"{ann_file.stem}.jpg", "width": width, "height": height})
        for line in ann_file.read_text(encoding="utf-8").strip().splitlines():
            x, y, w, h, score, category = map(int, line.split(",")[:6])
            if w <= 0 or h <= 0:
                continue
            base = {"image_id": img_id, "bbox": [x, y, w, h], "area": w * h}
            if score == 1 and 1 <= category <= len(CLASS_NAMES):
                annotations.append({**base, "category_id": category, "iscrowd": 0})
            else:
                # Ignored region: COCO crowd regions are per class, so add one for every class
                # so that no detection inside it is penalised.
                for c in range(1, len(CLASS_NAMES) + 1):
                    annotations.append({**base, "category_id": c, "iscrowd": 1})
    for ann_id, ann in enumerate(annotations, start=1):
        ann["id"] = ann_id
    categories = [{"id": i + 1, "name": name} for i, name in enumerate(CLASS_NAMES)]
    return {"images": images, "annotations": annotations, "categories": categories}


def load_ultralytics_predictions(pred_json, gt):
    """Read the predictions.json written by model.val(save_json=True) and match image ids to gt.

    Ultralytics writes image_id as the file stem and category_id as class index + 1, with boxes
    in original-image pixels, which matches load_visdrone_gt.
    """
    stem_to_id = {Path(im["file_name"]).stem: im["id"] for im in gt["images"]}
    detections, unmatched = [], set()
    for det in json.loads(Path(pred_json).read_text()):
        stem = str(det["image_id"])
        if stem not in stem_to_id:
            unmatched.add(stem)
            continue
        detections.append({
            "image_id": stem_to_id[stem],
            "category_id": int(det["category_id"]),
            "bbox": det["bbox"],
            "score": det["score"],
        })
    if unmatched:
        raise ValueError(f"{len(unmatched)} predicted images are not in the ground truth, e.g. {sorted(unmatched)[:3]}")
    return detections


def run_cocoeval(gt, detections, verbose=False):
    """Run pycocotools' COCOeval with params.maxDets = MAX_DETS; return it evaluated and accumulated.

    With verbose, also print COCOeval's summary table. Its first line (AP@[.50:.95]) uses 100
    detections per image whatever params.maxDets says; summary() reports every metric at 500.
    """
    coco_gt = COCO()
    coco_gt.dataset = gt
    coco_gt.createIndex()
    if not detections:
        raise ValueError("No detections to evaluate")
    coco_dt = coco_gt.loadRes(detections)
    E = COCOeval(coco_gt, coco_dt, iouType="bbox")
    E.params.maxDets = MAX_DETS
    E.evaluate()
    E.accumulate()
    if verbose:
        E.summarize()
    return E


def _mean_valid(values):
    """Mean of the entries COCOeval filled in; it marks a class with no labelled object as -1."""
    valid = values > -1
    return float(values[valid].mean()) if valid.any() else float("nan")


def summary(E):
    """Overall, size-stratified and per-class AP and AR@500 (fractions) from a run_cocoeval result.

    Every value is read from E.eval at the last maxDets entry (500 detections per image), averaging
    only filled-in entries as COCOeval does. E.stats is not used: pycocotools' summarize() takes its
    first value, AP50-95, at a fixed 100 detections per image.
    """
    p = E.params
    m = len(p.maxDets) - 1
    area = {label: i for i, label in enumerate(p.areaRngLbl)}
    t50 = np.where(p.iouThrs == 0.5)[0]
    t75 = np.where(p.iouThrs == 0.75)[0]
    # precision has shape [IoU thresholds, recall points, classes, area ranges, maxDets]
    precision = E.eval["precision"][..., m]
    recall = E.eval["recall"][:, :, area["all"], m]  # [IoU thresholds, classes]
    pa = precision[:, :, :, area["all"]]
    per_class = {name: _mean_valid(pa[:, :, k]) for k, name in enumerate(CLASS_NAMES)}
    return {
        "AP50-95": _mean_valid(pa),
        "AP50": _mean_valid(pa[t50]),
        "AP75": _mean_valid(pa[t75]),
        "AP_small": _mean_valid(precision[:, :, :, area["small"]]),
        "AP_medium": _mean_valid(precision[:, :, :, area["medium"]]),
        "AP_large": _mean_valid(precision[:, :, :, area["large"]]),
        f"AR@{p.maxDets[-1]}": _mean_valid(recall),
        "per_class_AP50-95": per_class,
    }


def evaluate(gt, detections, verbose=True):
    """Run COCOeval and return overall, size-stratified and per-class AP (each as a fraction)."""
    return summary(run_cocoeval(gt, detections, verbose=verbose))
