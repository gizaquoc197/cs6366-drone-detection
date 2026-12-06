"""Score a trained model, or compare two, and write the results files docs/results_format.md defines.

  python src/evaluate.py run --run img640 --split val
  python src/evaluate.py run --run img640 --split test --final
  python src/evaluate.py compare --a img640 --b img1280 --split val

run predicts with Ultralytics (on the CPU by default), scores the predictions with our VisDrone-aware
evaluator (src/visdrone_eval.py), adds scene-level bootstrap confidence intervals (src/bootstrap.py)
and writes results/<run>__<split>.json. compare rescores the two saved prediction files and writes
a paired bootstrap of the difference to results/compare__<a>__<b>__<split>.json. Both resample
scenes, not images: frames of one VisDrone video sequence are strongly correlated.

The test split is VisDrone's held-out test-dev split. run refuses it without --final, and refuses it
again once results/<run>__test.json exists, so each model is scored on it once.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from ultralytics import settings

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
settings.update({"sync": False})  # turn off Ultralytics' anonymous usage analytics

import bootstrap  # noqa: E402
import visdrone_eval as ve  # noqa: E402

RAW_SPLITS = {"val": "VisDrone2019-DET-val", "test": "VisDrone2019-DET-test-dev"}
LEVEL = 0.95  # confidence level of every bootstrap interval
UNIT = "scene"  # bootstrap resampling unit
METRIC_KEYS = list(bootstrap.METRICS) + [f"AR@{ve.MAX_DETS[-1]}"]
SPEED_KEYS = ("preprocess", "inference", "postprocess")


def scene_ids(E):
    """Each evaluated image's scene, in E.params.imgIds order: its file name before the first "_"."""
    return [Path(E.cocoGt.imgs[i]["file_name"]).stem.split("_")[0] for i in E.params.imgIds]


def results_path(run, split):
    return RESULTS / f"{run}__{split}.json"


def check_test_guard(path, split, final):
    """Keep the held-out test-dev split to one deliberate evaluation per model."""
    if split != "test":
        return
    if not final:
        sys.exit("--split test is the held-out test-dev split; add --final for the model's one final evaluation")
    if path.exists():
        sys.exit(f"{rel(path)} already exists; each model is evaluated on test-dev only once")


def rel(path):
    """Path relative to the repository root, or absolute if it lies outside the repository."""
    path = Path(path).resolve()
    try:
        return path.relative_to(REPO).as_posix()
    except ValueError:
        return str(path)


def resolve_settings(args):
    """Weights path and input size for a run, from the flags or the run's own folder."""
    run_dir = REPO / "runs" / args.run
    weights = Path(args.weights) if args.weights else run_dir / "weights" / "last.pt"
    if not weights.exists():
        sys.exit(f"weights not found: {weights}")
    imgsz = args.imgsz
    if imgsz is None:
        run_json = run_dir / "run.json"
        if not run_json.exists():
            sys.exit(f"--imgsz is required: {rel(run_json)} does not exist")
        imgsz = int(json.loads(run_json.read_text())["imgsz"])
    return weights, imgsz


def predict(weights, split, imgsz, device, name):
    """Ultralytics validation, which also saves predictions.json; returns its metrics object."""
    from ultralytics import YOLO

    return YOLO(str(weights)).val(
        data="VisDrone.yaml", split=split, imgsz=imgsz, conf=0.001, iou=0.7, max_det=500,
        save_json=True, batch=16, device=device, project=str(REPO / "runs" / "eval"), name=name,
        exist_ok=True, plots=True,
    )


def raw_split_dir(split):
    """The raw VisDrone annotations of a split, which our evaluator uses as ground truth."""
    from ultralytics.data.utils import check_det_dataset

    return Path(check_det_dataset("VisDrone.yaml")["path"]).parent / "VisDrone-raw" / RAW_SPLITS[split]


def build_results(run, split, weights, imgsz, n_images, ours, ultralytics_metrics, speed, device,
                  ci, n, seed, level, n_units, predictions):
    """The one-model results record, in the layout of docs/results_format.md."""
    return {
        "run": run,
        "split": split,
        "weights": weights,
        "imgsz": imgsz,
        "n_images": n_images,
        "metrics": {k: ours[k] for k in METRIC_KEYS},
        "per_class_AP50-95": {name: ours["per_class_AP50-95"][name] for name in ve.CLASS_NAMES},
        "ultralytics_metrics": {"mAP50-95": ultralytics_metrics["mAP50-95"], "mAP50": ultralytics_metrics["mAP50"]},
        "speed_ms_per_image": {k: speed[k] for k in SPEED_KEYS},
        "device": device,
        "bootstrap": {
            "n": n, "seed": seed, "level": level, "unit": UNIT, "n_units": n_units,
            "ci": {m: list(ci[m]) for m in bootstrap.METRICS},
        },
        "predictions": predictions,
    }


def build_compare(run_a, run_b, split, n, seed, level, n_units, diff):
    """The two-model comparison record, in the layout of docs/results_format.md."""
    return {
        "run_a": run_a,
        "run_b": run_b,
        "split": split,
        "n": n, "seed": seed, "level": level, "unit": UNIT, "n_units": n_units,
        "diff": {
            m: {"estimate": diff[m]["estimate"], "ci": list(diff[m]["ci"]), "share_b_better": diff[m]["share_b_better"]}
            for m in bootstrap.METRICS
        },
    }


def _json_ready(x):
    """Plain Python values for json, with NaN written as null."""
    if isinstance(x, dict):
        return {k: _json_ready(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_ready(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if math.isnan(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def write_json(path, record, exclusive=False):
    """Write a record as JSON; exclusive refuses to replace an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_ready(record), indent=2, allow_nan=False) + "\n"
    with open(path, "x" if exclusive else "w", encoding="utf-8") as f:
        f.write(text)


def cmd_run(args):
    out = results_path(args.run, args.split)
    check_test_guard(out, args.split, args.final)
    weights, imgsz = resolve_settings(args)
    val = predict(weights, args.split, imgsz, args.device, f"{args.run}__{args.split}")
    pred_json = Path(val.save_dir) / "predictions.json"

    gt = ve.load_visdrone_gt(raw_split_dir(args.split))
    E = ve.run_cocoeval(gt, ve.load_ultralytics_predictions(pred_json, gt), verbose=True)
    ours = ve.summary(E)

    scenes = scene_ids(E)
    start = time.time()
    ci = bootstrap.bootstrap_ci(E, n=args.n_boot, seed=args.seed, level=LEVEL, units=scenes)
    print(f"Bootstrap: {args.n_boot} resamples of {len(set(scenes))} scenes in {time.time() - start:.1f} s")
    point = bootstrap.point_estimates(E)
    gap = max(abs(point[m] - ours[m]) for m in bootstrap.METRICS)
    print(f"Bootstrap point estimates against the evaluator: max |difference| = {gap:.3g}")

    record = build_results(
        run=args.run, split=args.split, weights=rel(weights), imgsz=imgsz, n_images=len(gt["images"]),
        ours=ours, ultralytics_metrics={"mAP50-95": float(val.box.map), "mAP50": float(val.box.map50)},
        speed={k: float(val.speed[k]) for k in SPEED_KEYS}, device=args.device,
        ci=ci, n=args.n_boot, seed=args.seed, level=LEVEL, n_units=len(set(scenes)), predictions=rel(pred_json),
    )
    write_json(out, record, exclusive=args.split == "test")
    print(f"Wrote {rel(out)}")
    print(json.dumps(_json_ready(record["metrics"]), indent=2))


def cmd_compare(args):
    runs = [args.a, args.b]
    records = []
    for run in runs:
        path = results_path(run, args.split)
        if not path.exists():
            sys.exit(f"{rel(path)} not found; run `python src/evaluate.py run --run {run} --split {args.split}` first")
        records.append(json.loads(path.read_text()))

    gt = ve.load_visdrone_gt(raw_split_dir(args.split))
    evals = [ve.run_cocoeval(gt, ve.load_ultralytics_predictions(REPO / r["predictions"], gt)) for r in records]

    scenes = scene_ids(evals[0])
    start = time.time()
    diff = bootstrap.paired_bootstrap(evals[0], evals[1], n=args.n_boot, seed=args.seed, level=LEVEL, units=scenes)
    print(f"Paired bootstrap: {args.n_boot} resamples of {len(set(scenes))} scenes in {time.time() - start:.1f} s")

    out = RESULTS / f"compare__{args.a}__{args.b}__{args.split}.json"
    write_json(out, build_compare(args.a, args.b, args.split, args.n_boot, args.seed, LEVEL, len(set(scenes)), diff))
    print(f"Wrote {rel(out)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="score one model on one split")
    r.add_argument("--run", required=True, help="training run name, the folder under runs/")
    r.add_argument("--split", required=True, choices=["val", "test"])
    r.add_argument("--weights", help="default: runs/<run>/weights/last.pt")
    r.add_argument("--imgsz", type=int, help="default: imgsz in runs/<run>/run.json")
    r.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    r.add_argument("--n-boot", type=int, default=1000)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--final", action="store_true", help="required for the one test-dev evaluation")

    c = sub.add_parser("compare", help="paired bootstrap of model b minus model a")
    c.add_argument("--a", required=True, help="run name of model a")
    c.add_argument("--b", required=True, help="run name of model b")
    c.add_argument("--split", required=True, choices=["val", "test"])
    c.add_argument("--n-boot", type=int, default=1000)
    c.add_argument("--seed", type=int, default=0)

    args = ap.parse_args(argv)
    {"run": cmd_run, "compare": cmd_compare}[args.command](args)


if __name__ == "__main__":
    main()
