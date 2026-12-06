# Results file format

`src/evaluate.py` writes these files and `src/report.py` (and any analysis notebook) reads them.
This document is the contract between the two sides: change it here first, then change both.

All AP and AR values are fractions between 0 and 1, computed by our VisDrone-aware evaluator
(`src/visdrone_eval.py`): COCO AP with ignored regions treated as crowd regions and up to
500 detections per image. Paths are relative to the repository root.

## One model on one split: `results/<run>__<split>.json`

`<run>` is the training run's folder name under `runs/` (for example `img640`), and `<split>`
is `val` or `test` (`test` is VisDrone's test-dev split).

```json
{
  "run": "img640",
  "split": "val",
  "weights": "runs/img640/weights/last.pt",
  "imgsz": 640,
  "n_images": 548,
  "metrics": {
    "AP50-95": 0.0, "AP50": 0.0, "AP75": 0.0,
    "AP_small": 0.0, "AP_medium": 0.0, "AP_large": 0.0,
    "AR@500": 0.0
  },
  "per_class_AP50-95": {
    "pedestrian": 0.0, "people": 0.0, "bicycle": 0.0, "car": 0.0, "van": 0.0,
    "truck": 0.0, "tricycle": 0.0, "awning-tricycle": 0.0, "bus": 0.0, "motor": 0.0
  },
  "ultralytics_metrics": { "mAP50-95": 0.0, "mAP50": 0.0 },
  "bootstrap": {
    "n": 1000, "seed": 0, "level": 0.95,
    "ci": {
      "AP50-95": [0.0, 0.0], "AP50": [0.0, 0.0], "AP75": [0.0, 0.0],
      "AP_small": [0.0, 0.0], "AP_medium": [0.0, 0.0], "AP_large": [0.0, 0.0]
    }
  },
  "predictions": "runs/eval/img640__val/predictions.json"
}
```

- `metrics` and `per_class_AP50-95` are point estimates on the full split.
- `ultralytics_metrics` are Ultralytics' own built-in numbers for the same predictions, which
  ignore VisDrone's ignored regions. They are kept only to show how much that choice changes
  the score.
- `bootstrap.ci` holds percentile confidence intervals `[low, high]` from resampling the split's
  images with replacement `n` times.
- A per-class value is `null` when the split has no labelled object of that class.

## Two models on one split: `results/compare__<run_a>__<run_b>__<split>.json`

A paired bootstrap: each resample draws one set of images and scores both models on it, so the
interval reflects the difference between the models rather than the variation between images.

```json
{
  "run_a": "img640",
  "run_b": "img1280",
  "split": "val",
  "n": 1000, "seed": 0, "level": 0.95,
  "diff": {
    "AP50-95": { "estimate": 0.0, "ci": [0.0, 0.0], "share_b_better": 0.0 },
    "AP50": { "estimate": 0.0, "ci": [0.0, 0.0], "share_b_better": 0.0 },
    "AP75": { "estimate": 0.0, "ci": [0.0, 0.0], "share_b_better": 0.0 },
    "AP_small": { "estimate": 0.0, "ci": [0.0, 0.0], "share_b_better": 0.0 },
    "AP_medium": { "estimate": 0.0, "ci": [0.0, 0.0], "share_b_better": 0.0 },
    "AP_large": { "estimate": 0.0, "ci": [0.0, 0.0], "share_b_better": 0.0 }
  }
}
```

- `estimate` is `b − a` on the full split, and `ci` is the percentile interval of `b − a`
  across resamples.
- `share_b_better` is the share of resamples in which `b − a > 0`.

## Training logs: `results/training/<run>/`

At the end of each run, `src/train.py` copies Ultralytics' per-epoch log `results.csv` (with
columns such as `epoch`, `time` and `metrics/mAP50-95(B)`) and its own `run.json` (the run's
settings and wall-clock minutes) from `runs/<run>/` to `results/training/<run>/`, because
`runs/` is not committed.
