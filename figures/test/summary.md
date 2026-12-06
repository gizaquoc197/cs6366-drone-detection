# Results on the test-dev split

Groups: 640 px (img640-s0, img640-s1, img640-s2) and 1280 px (img1280-s0, img1280-s1, img1280-s2).

VisDrone-aware COCO AP from `src/visdrone_eval.py` (ignored regions treated as crowd regions, up to 500 detections per image) on the test-dev split (1,610 images in 61 scenes). Brackets give each run's 95% scene-level bootstrap intervals (1,000 resamples), bootstrap seed 0. Group rows give the mean of the runs and, after ±, the standard deviation between them.

## Metrics per run

| Run | AP50-95 | AP50 | AP75 | AP small | AP medium | AP large | AR@500 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| img640-s0 | 0.145 [0.127, 0.179] | 0.262 [0.233, 0.316] | 0.144 [0.122, 0.178] | 0.059 [0.047, 0.079] | 0.227 [0.207, 0.259] | 0.353 [0.319, 0.436] | 0.303 |
| img640-s1 | 0.145 [0.127, 0.181] | 0.263 [0.233, 0.319] | 0.143 [0.122, 0.178] | 0.059 [0.048, 0.080] | 0.226 [0.205, 0.259] | 0.354 [0.317, 0.445] | 0.302 |
| img640-s2 | 0.146 [0.128, 0.180] | 0.263 [0.233, 0.317] | 0.143 [0.121, 0.178] | 0.059 [0.047, 0.078] | 0.229 [0.208, 0.261] | 0.348 [0.313, 0.447] | 0.301 |
| **640 px mean of 3 runs** | 0.145 ± 0.000 | 0.263 ± 0.000 | 0.143 ± 0.001 | 0.059 ± 0.000 | 0.227 ± 0.002 | 0.352 ± 0.003 | 0.302 ± 0.001 |
| img1280-s0 | 0.231 [0.208, 0.273] | 0.399 [0.364, 0.465] | 0.233 [0.205, 0.274] | 0.133 [0.114, 0.174] | 0.337 [0.315, 0.368] | 0.460 [0.398, 0.564] | 0.423 |
| img1280-s1 | 0.229 [0.206, 0.271] | 0.396 [0.361, 0.462] | 0.230 [0.202, 0.273] | 0.131 [0.113, 0.172] | 0.335 [0.314, 0.365] | 0.437 [0.402, 0.532] | 0.422 |
| img1280-s2 | 0.231 [0.207, 0.273] | 0.397 [0.362, 0.462] | 0.232 [0.203, 0.273] | 0.130 [0.112, 0.170] | 0.337 [0.316, 0.369] | 0.465 [0.416, 0.551] | 0.422 |
| **1280 px mean of 3 runs** | 0.230 ± 0.001 | 0.398 ± 0.001 | 0.232 ± 0.001 | 0.131 ± 0.001 | 0.336 ± 0.001 | 0.454 ± 0.015 | 0.422 ± 0.000 |

## Ultralytics' metrics, speed and training

Ultralytics' built-in metrics ignore VisDrone's ignored regions; they are kept only for comparison.

| Run | Ultralytics mAP50-95 | Ultralytics mAP50 | Inference ms per image | Training minutes | Last-epoch Ultralytics val mAP50-95 | Epochs | Inference device | Weights |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| img640-s0 | 0.141 | 0.256 | 7.3 | 103.5 | 0.171 | 50 | cpu | `runs/img640-s0/weights/last.pt` |
| img640-s1 | 0.141 | 0.257 | 7.3 | 99.6 | 0.173 | 50 | cpu | `runs/img640-s1/weights/last.pt` |
| img640-s2 | 0.141 | 0.257 | 7.3 | 102.0 | 0.174 | 50 | cpu | `runs/img640-s2/weights/last.pt` |
| **640 px mean of 3 runs** | 0.141 ± 0.000 | 0.257 ± 0.000 | 7.3 ± 0.0 | 101.7 ± 2.0 | 0.173 ± 0.002 |  |  |  |
| img1280-s0 | 0.226 | 0.391 | 26.4 | 322.3 | 0.286 | 50 | cpu | `runs/img1280-s0/weights/last.pt` |
| img1280-s1 | 0.224 | 0.388 | 26.5 | 317.1 | 0.284 | 50 | cpu | `runs/img1280-s1/weights/last.pt` |
| img1280-s2 | 0.226 | 0.389 | 26.5 | 323.0 | 0.291 | 50 | cpu | `runs/img1280-s2/weights/last.pt` |
| **1280 px mean of 3 runs** | 0.225 ± 0.001 | 0.389 ± 0.001 | 26.5 ± 0.0 | 320.8 ± 3.2 | 0.287 ± 0.003 |  |  |  |

## AP50-95 per class

Point estimates on the full split; n/a means the split has no labelled object of that class.

| Class | img640-s0 | img640-s1 | img640-s2 | img1280-s0 | img1280-s1 | img1280-s2 | 640 px mean | 1280 px mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| car | 0.395 | 0.393 | 0.392 | 0.508 | 0.508 | 0.508 | 0.393 | 0.508 |
| bus | 0.321 | 0.319 | 0.322 | 0.434 | 0.435 | 0.437 | 0.320 | 0.435 |
| truck | 0.195 | 0.194 | 0.188 | 0.298 | 0.299 | 0.303 | 0.193 | 0.300 |
| van | 0.182 | 0.182 | 0.184 | 0.295 | 0.296 | 0.301 | 0.183 | 0.297 |
| motor | 0.083 | 0.084 | 0.084 | 0.174 | 0.172 | 0.173 | 0.083 | 0.173 |
| pedestrian | 0.081 | 0.082 | 0.079 | 0.164 | 0.163 | 0.163 | 0.080 | 0.164 |
| awning-tricycle | 0.073 | 0.073 | 0.080 | 0.139 | 0.137 | 0.133 | 0.075 | 0.136 |
| tricycle | 0.066 | 0.065 | 0.067 | 0.139 | 0.117 | 0.128 | 0.066 | 0.128 |
| people | 0.033 | 0.034 | 0.035 | 0.088 | 0.084 | 0.087 | 0.034 | 0.086 |
| bicycle | 0.026 | 0.025 | 0.027 | 0.072 | 0.079 | 0.078 | 0.026 | 0.076 |

## Paired differences: 1280 px minus 640 px

Each seed pair compares the two groups' runs with the same training seed. Intervals: 95% paired scene-level bootstrap intervals (1,000 resamples); each resample scores both runs on the same scenes. The last column is the share of resamples in which 1280 px scores higher.

| Metric | Seed pair | Difference | 95% interval | Share with 1280 px higher |
| --- | --- | --- | --- | --- |
| AP50-95 | seed 0 (img1280-s0 − img640-s0) | +0.086 | [+0.077, +0.099] | 100.0% |
| AP50-95 | seed 1 (img1280-s1 − img640-s1) | +0.084 | [+0.076, +0.095] | 100.0% |
| AP50-95 | seed 2 (img1280-s2 − img640-s2) | +0.085 | [+0.077, +0.098] | 100.0% |
| AP50 | seed 0 (img1280-s0 − img640-s0) | +0.136 | [+0.121, +0.158] | 100.0% |
| AP50 | seed 1 (img1280-s1 − img640-s1) | +0.134 | [+0.118, +0.152] | 100.0% |
| AP50 | seed 2 (img1280-s2 − img640-s2) | +0.134 | [+0.119, +0.156] | 100.0% |
| AP75 | seed 0 (img1280-s0 − img640-s0) | +0.089 | [+0.079, +0.104] | 100.0% |
| AP75 | seed 1 (img1280-s1 − img640-s1) | +0.087 | [+0.078, +0.100] | 100.0% |
| AP75 | seed 2 (img1280-s2 − img640-s2) | +0.089 | [+0.080, +0.103] | 100.0% |
| AP small | seed 0 (img1280-s0 − img640-s0) | +0.073 | [+0.065, +0.098] | 100.0% |
| AP small | seed 1 (img1280-s1 − img640-s1) | +0.072 | [+0.064, +0.094] | 100.0% |
| AP small | seed 2 (img1280-s2 − img640-s2) | +0.072 | [+0.063, +0.094] | 100.0% |
| AP medium | seed 0 (img1280-s0 − img640-s0) | +0.110 | [+0.094, +0.124] | 100.0% |
| AP medium | seed 1 (img1280-s1 − img640-s1) | +0.109 | [+0.096, +0.123] | 100.0% |
| AP medium | seed 2 (img1280-s2 − img640-s2) | +0.108 | [+0.095, +0.123] | 100.0% |
| AP large | seed 0 (img1280-s0 − img640-s0) | +0.107 | [+0.058, +0.156] | 100.0% |
| AP large | seed 1 (img1280-s1 − img640-s1) | +0.083 | [+0.043, +0.119] | 100.0% |
| AP large | seed 2 (img1280-s2 − img640-s2) | +0.117 | [+0.057, +0.144] | 99.9% |

### Mean over seed pairs

The spread between seed pairs shows how much the difference depends on the training seed.

| Metric | Pairs | Mean difference | SD between pairs | Min | Max | Intervals above zero | Intervals below zero |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AP50-95 | 3 | +0.085 | 0.001 | +0.084 | +0.086 | 3 | 0 |
| AP50 | 3 | +0.135 | 0.001 | +0.134 | +0.136 | 3 | 0 |
| AP75 | 3 | +0.088 | 0.001 | +0.087 | +0.089 | 3 | 0 |
| AP small | 3 | +0.073 | 0.001 | +0.072 | +0.073 | 3 | 0 |
| AP medium | 3 | +0.109 | 0.001 | +0.108 | +0.110 | 3 | 0 |
| AP large | 3 | +0.102 | 0.018 | +0.083 | +0.117 | 3 | 0 |

## Figures

- `F1_headline.png`
- `F2_ap_by_size.png`
- `F3_per_class.png`
- `F4_paired_difference.png`
- `F5_training_curves.png`
- `F6_ultralytics_vs_visdrone.png`
- `F7_cost.png`
