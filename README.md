# Object Detection in Drone Imagery (VisDrone)

CS6366 Neural Networks and Deep Learning, final project.
Example project: **Bounding Box**.

## Summary

We fine-tune a COCO-pretrained YOLO11 detector in PyTorch, using the Ultralytics library, to predict bounding boxes for pedestrians and vehicles in drone imagery from the VisDrone2019-DET dataset. Drone images are hard for detectors because most objects are tiny and crowded together: in VisDrone, most labelled objects fall in COCO's "small" size bin.

Ultralytics makes the training itself simple, so the core of our work is a **rigorous evaluation**:

- **VisDrone-aware scoring.** Ultralytics' VisDrone conversion deletes the dataset's *ignored regions*, so its built-in mAP counts correct detections inside unlabelled crowds as false positives. Our evaluator (`src/visdrone_eval.py`) rebuilds ground truth from the raw annotations, treats ignored regions as COCO crowd regions so that detections inside them are not scored, and allows 500 detections per image. It is an adapted COCO evaluation, not the official VisDrone toolkit.
- **Accuracy by object size and class.** COCO AP for small, medium and large objects, and for each of the 10 classes.
- **One controlled experiment.** We change one design choice, the input size (640 against 1280 pixels), and keep everything else fixed: the model (YOLO11n), the training recipe and the schedule (50 epochs). Each input size is trained with three seeds (0, 1 and 2).
- **Uncertainty and a held-out test set.** 95% confidence intervals from a bootstrap over *scenes*: VisDrone's images come in series from the same scene, so resampling single images would understate the uncertainty. Models with the same seed are compared pairwise on the same resampled scenes, and the three seeds show the spread from training itself. We develop on the validation split and evaluate each final model once on the held-out test-dev split.

## Results

Six YOLO11n runs (input size 640 or 1280, seeds 0, 1 and 2, 50 epochs each), each scored once on the held-out **test-dev** split (1,610 images in 61 scenes) with the VisDrone-aware evaluator. Each row is the mean of the three runs of one input size; ± gives the standard deviation between them.

| Input size | AP50-95 | AP50 | AP small | AP medium | AP large | CPU inference (ms per image) | Training (min per run) |
|---|---|---|---|---|---|---|---|
| 640 px | 0.145 ± 0.000 | 0.263 ± 0.000 | 0.059 ± 0.000 | 0.227 ± 0.002 | 0.352 ± 0.003 | 7.3 | 102 |
| 1280 px | 0.230 ± 0.001 | 0.398 ± 0.001 | 0.131 ± 0.001 | 0.336 ± 0.001 | 0.454 ± 0.015 | 26.5 | 321 |

Paired differences on test-dev, 1280 px minus 640 px, for the two runs with the same seed scored on the same resampled scenes (95% scene-level bootstrap intervals, 1,000 resamples):

| Metric | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| AP50-95 | +0.086 [+0.077, +0.099] | +0.084 [+0.076, +0.095] | +0.085 [+0.077, +0.098] |
| AP50 | +0.136 [+0.121, +0.158] | +0.134 [+0.118, +0.152] | +0.134 [+0.119, +0.156] |
| AP small | +0.073 [+0.065, +0.098] | +0.072 [+0.064, +0.094] | +0.072 [+0.063, +0.094] |

- **1280 px beats 640 px in every seed pair**, and every interval lies well above zero. Training noise is small next to the effect: the three runs of one size differ by less than 0.003 in AP50-95.
- **Small objects gain the most relative to where they start:** their AP more than doubles (0.059 to 0.131). In absolute terms, medium objects gain the most (+0.109).
- **The cost:** 4.1 times the compute (6.6 to 27.1 GFLOPs per image for our 10-class models), 3.6 times the inference time (Ultralytics' per-image timing on the CPU of an Apple M5 Max) and 3.2 times the training time (Apple GPU through MPS).
- **The validation split agrees:** mean AP50-95 0.176 against 0.292, with a paired gain of +0.113 to +0.118 across the three seeds.

![AP per run with scene-level intervals on test-dev](figures/test/F1_headline.png)

![Paired difference per seed pair on test-dev](figures/test/F4_paired_difference.png)

All tables, including AP per class and Ultralytics' own metrics, are in [`figures/test/summary.md`](figures/test/summary.md) and [`figures/val/summary.md`](figures/val/summary.md), with every figure beside them. The numbers come from the files in [`results/`](results/).

## Team

| Name | GitHub |
|---|---|
| Quoc Nguyen | [@gizaquoc197](https://github.com/gizaquoc197) |
| Daniil Leonov | [@dleoleo](https://github.com/dleoleo) |
| Mukendi Patrick Tshiswaka | [@MukendiPatrick](https://github.com/MukendiPatrick) |

## Datasets

- **VisDrone2019-DET** (training and evaluation data): <https://github.com/VisDrone/VisDrone-Dataset>.
  P. Zhu, L. Wen, D. Du, X. Bian, H. Fan, Q. Hu and H. Ling, "Detection and Tracking Meet Drones Challenge," *IEEE TPAMI*, vol. 44, no. 11, pp. 7380–7399, 2021.
  We download it through Ultralytics' [VisDrone dataset config](https://docs.ultralytics.com/datasets/detect/visdrone/). The data is not stored in this repository.
- **COCO** (used only through the pretrained YOLO11 weights): <https://cocodataset.org/>

## Notebooks

[`notebooks/01_data_and_baseline.ipynb`](notebooks/01_data_and_baseline.ipynb)
([open in Colab](https://colab.research.google.com/github/gizaquoc197/cs6366-drone-detection/blob/main/notebooks/01_data_and_baseline.ipynb))
covers the project's first stage:

1. Downloads VisDrone and audits its labels: objects per class, objects per image, object sizes, and how many objects shrink below YOLO11's finest 8-pixel stride at input sizes 640 and 1280.
2. Fine-tunes YOLO11n on a share of one epoch, to check the pipeline end to end and time an epoch on the available GPU.
3. Evaluates that model with both Ultralytics' built-in mAP and our VisDrone-aware evaluator.

The smoke-test model is not a result. The experiment below produces the results.

[`notebooks/02_model_architecture.ipynb`](notebooks/02_model_architecture.ipynb)
([open in Colab](https://colab.research.google.com/github/gizaquoc197/cs6366-drone-detection/blob/main/notebooks/02_model_architecture.ipynb))
explains the model: YOLO11n's backbone, neck and detection head, the three feature maps (strides 8, 16 and 32) that the head predicts from, and why the input size matters for tiny objects, which can only be found on the stride-8 map.

[`notebooks/03_demo.ipynb`](notebooks/03_demo.ipynb)
([open in Colab](https://colab.research.google.com/github/gizaquoc197/cs6366-drone-detection/blob/main/notebooks/03_demo.ipynb))
shows the two seed-0 models at work. It picks six validation images before looking at any prediction: the three images, from different scenes, with the most tiny objects, and three more sampled from other scenes. It runs both models on the CPU, matches predictions to labelled objects at IoU 0.5 with the evaluator's rule for ignored regions, and draws the objects each model finds and misses, and its false alarms, side by side. It also counts the tiny objects found at each input size, and ends with `compare(path)`, which runs both models on any image. These counts illustrate the result; the measured result is the AP in [Results](#results).

The notebooks run on Colab: they clone this repository and install `requirements.txt`. To run them locally, install the requirements in a Python 3.10–3.12 environment and start Jupyter from the repository root.

## Reproducing the results

From the repository root, in a Python 3.10–3.12 environment:

```bash
pip install -r requirements.txt
python src/prepare_data.py     # VisDrone through Ultralytics, plus the raw val and test-dev annotations (about 2 GB)

bash src/run_experiments.sh    # the six training runs: input size 640 and 1280, seeds 0-2, 50 epochs each

# Validation: score each run, then compare the two input sizes for each seed
python src/evaluate.py run --run img640-s0 --split val
python src/evaluate.py compare --a img640-s0 --b img1280-s0 --split val

# Held-out test-dev: once per final model
python src/evaluate.py run --run img640-s0 --split test --final

# Figures and summary table
python src/report.py --groups 640=img640-s0,img640-s1,img640-s2 1280=img1280-s0,img1280-s1,img1280-s2 \
    --split val --out figures/val
python src/report.py --groups 640=img640-s0,img640-s1,img640-s2 1280=img1280-s0,img1280-s1,img1280-s2 \
    --split test --out figures/test

pytest -q tests
```

Training uses the Apple GPU (MPS) when there is one, and otherwise Ultralytics' default device, such as a CUDA GPU. Evaluation runs on the CPU by default. The results files are described in [`docs/results_format.md`](docs/results_format.md).

## Repository layout

```
src/prepare_data.py                    downloads VisDrone and the raw annotations with ignored regions
src/train.py                           one training run with the fixed recipe
src/run_experiments.sh                 the six runs of the controlled experiment, in seed pairs
src/visdrone_eval.py                   VisDrone-aware COCO evaluation
src/bootstrap.py                       scene-level bootstrap intervals and paired differences
src/evaluate.py                        scores one model or compares two; writes results/*.json
src/report.py                          figures and summary table from the results files
docs/results_format.md                 format of the results files
notebooks/01_data_and_baseline.ipynb   data audit, smoke test, evaluation harness
notebooks/02_model_architecture.ipynb  the model's layers, feature maps and strides
notebooks/03_demo.ipynb                both input sizes on six validation images, and a live comparison
results/                               scores, paired comparisons and training logs of the six runs
figures/val/, figures/test/            figures and summary tables for each split
tests/                                 tests for the bootstrap, evaluation and report code
requirements.txt                       pinned dependencies
```

## Related work

A previous CS6366 project ([erbayat/small-object-detection](https://github.com/erbayat/small-object-detection/)) compared YOLO11 model sizes on VisDrone, with and without sliced inference ([SAHI](https://github.com/obss/sahi)). We use a single small model and focus instead on evaluation rigor and one controlled training experiment.

## References

- J. Redmon, S. Divvala, R. Girshick and A. Farhadi, "You Only Look Once: Unified, Real-Time Object Detection," CVPR 2016. <https://arxiv.org/abs/1506.02640>
- Ultralytics YOLO: <https://github.com/ultralytics/ultralytics>
- PyTorch TorchVision Object Detection Finetuning Tutorial: <https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html>
