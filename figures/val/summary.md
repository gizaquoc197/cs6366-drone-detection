# Results on the val split

Groups: 640 px (img640-s0, img640-s1, img640-s2) and 1280 px (img1280-s0, img1280-s1, img1280-s2).

VisDrone-aware COCO AP from `src/visdrone_eval.py` (ignored regions treated as crowd regions, up to 500 detections per image) on the val split (548 images in 76 scenes). Brackets give each run's 95% scene-level bootstrap intervals (1,000 resamples), bootstrap seed 0. Group rows give the mean of the runs and, after ±, the standard deviation between them.

## Metrics per run

| Run | AP50-95 | AP50 | AP75 | AP small | AP medium | AP large | AR@500 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| img640-s0 | 0.174 [0.159, 0.191] | 0.311 [0.289, 0.335] | 0.166 [0.148, 0.185] | 0.088 [0.079, 0.100] | 0.267 [0.242, 0.299] | 0.453 [0.418, 0.602] | 0.327 |
| img640-s1 | 0.177 [0.162, 0.194] | 0.316 [0.293, 0.339] | 0.171 [0.154, 0.190] | 0.088 [0.079, 0.100] | 0.272 [0.247, 0.302] | 0.443 [0.424, 0.563] | 0.325 |
| img640-s2 | 0.177 [0.162, 0.195] | 0.316 [0.293, 0.340] | 0.173 [0.156, 0.192] | 0.088 [0.079, 0.100] | 0.273 [0.248, 0.304] | 0.448 [0.421, 0.602] | 0.327 |
| **640 px mean of 3 runs** | 0.176 ± 0.002 | 0.314 ± 0.003 | 0.170 ± 0.004 | 0.088 ± 0.000 | 0.271 ± 0.003 | 0.448 ± 0.005 | 0.326 ± 0.001 |
| img1280-s0 | 0.291 [0.274, 0.307] | 0.484 [0.462, 0.505] | 0.295 [0.271, 0.315] | 0.195 [0.184, 0.212] | 0.411 [0.387, 0.438] | 0.536 [0.511, 0.656] | 0.466 |
| img1280-s1 | 0.289 [0.272, 0.306] | 0.482 [0.459, 0.504] | 0.290 [0.267, 0.312] | 0.196 [0.185, 0.214] | 0.409 [0.385, 0.438] | 0.565 [0.516, 0.655] | 0.467 |
| img1280-s2 | 0.295 [0.276, 0.313] | 0.489 [0.466, 0.511] | 0.297 [0.271, 0.318] | 0.199 [0.186, 0.218] | 0.415 [0.391, 0.444] | 0.542 [0.492, 0.673] | 0.467 |
| **1280 px mean of 3 runs** | 0.292 ± 0.003 | 0.485 ± 0.004 | 0.294 ± 0.003 | 0.196 ± 0.002 | 0.412 ± 0.003 | 0.548 ± 0.015 | 0.467 ± 0.001 |

## Ultralytics' metrics, speed and training

Ultralytics' built-in metrics ignore VisDrone's ignored regions; they are kept only for comparison.

| Run | Ultralytics mAP50-95 | Ultralytics mAP50 | Inference ms per image | Training minutes | Last-epoch Ultralytics val mAP50-95 | Epochs | Inference device | Weights |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| img640-s0 | 0.169 | 0.304 | 8.7 | 103.5 | 0.171 | 50 | cpu | `runs/img640-s0/weights/last.pt` |
| img640-s1 | 0.172 | 0.309 | 8.0 | 99.6 | 0.173 | 50 | cpu | `runs/img640-s1/weights/last.pt` |
| img640-s2 | 0.173 | 0.309 | 9.1 | 102.0 | 0.174 | 50 | cpu | `runs/img640-s2/weights/last.pt` |
| **640 px mean of 3 runs** | 0.171 ± 0.002 | 0.307 ± 0.003 | 8.6 ± 0.6 | 101.7 ± 2.0 | 0.173 ± 0.002 |  |  |  |
| img1280-s0 | 0.284 | 0.473 | 26.1 | 322.3 | 0.286 | 50 | cpu | `runs/img1280-s0/weights/last.pt` |
| img1280-s1 | 0.282 | 0.470 | 26.9 | 317.1 | 0.284 | 50 | cpu | `runs/img1280-s1/weights/last.pt` |
| img1280-s2 | 0.288 | 0.478 | 23.5 | 323.0 | 0.291 | 50 | cpu | `runs/img1280-s2/weights/last.pt` |
| **1280 px mean of 3 runs** | 0.285 ± 0.003 | 0.474 ± 0.004 | 25.5 ± 1.8 | 320.8 ± 3.2 | 0.287 ± 0.003 |  |  |  |

## AP50-95 per class

Point estimates on the full split; n/a means the split has no labelled object of that class.

| Class | img640-s0 | img640-s1 | img640-s2 | img1280-s0 | img1280-s1 | img1280-s2 | 640 px mean | 1280 px mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| car | 0.479 | 0.480 | 0.481 | 0.606 | 0.605 | 0.605 | 0.480 | 0.605 |
| bus | 0.287 | 0.304 | 0.294 | 0.462 | 0.447 | 0.471 | 0.295 | 0.460 |
| van | 0.232 | 0.235 | 0.239 | 0.372 | 0.364 | 0.377 | 0.235 | 0.371 |
| truck | 0.189 | 0.190 | 0.200 | 0.287 | 0.287 | 0.300 | 0.193 | 0.291 |
| pedestrian | 0.139 | 0.137 | 0.136 | 0.280 | 0.282 | 0.279 | 0.138 | 0.280 |
| motor | 0.133 | 0.134 | 0.138 | 0.275 | 0.272 | 0.273 | 0.135 | 0.273 |
| tricycle | 0.110 | 0.103 | 0.108 | 0.199 | 0.199 | 0.208 | 0.107 | 0.202 |
| people | 0.084 | 0.083 | 0.084 | 0.183 | 0.183 | 0.181 | 0.084 | 0.182 |
| awning-tricycle | 0.057 | 0.066 | 0.065 | 0.126 | 0.128 | 0.133 | 0.063 | 0.129 |
| bicycle | 0.030 | 0.033 | 0.029 | 0.124 | 0.125 | 0.125 | 0.031 | 0.125 |

## Paired differences: 1280 px minus 640 px

Each seed pair compares the two groups' runs with the same training seed. Intervals: 95% paired scene-level bootstrap intervals (1,000 resamples); each resample scores both runs on the same scenes. The last column is the share of resamples in which 1280 px scores higher.

| Metric | Seed pair | Difference | 95% interval | Share with 1280 px higher |
| --- | --- | --- | --- | --- |
| AP50-95 | seed 0 (img1280-s0 − img640-s0) | +0.117 | [+0.108, +0.126] | 100.0% |
| AP50-95 | seed 1 (img1280-s1 − img640-s1) | +0.113 | [+0.103, +0.121] | 100.0% |
| AP50-95 | seed 2 (img1280-s2 − img640-s2) | +0.118 | [+0.107, +0.127] | 100.0% |
| AP50 | seed 0 (img1280-s0 − img640-s0) | +0.173 | [+0.159, +0.185] | 100.0% |
| AP50 | seed 1 (img1280-s1 − img640-s1) | +0.166 | [+0.153, +0.177] | 100.0% |
| AP50 | seed 2 (img1280-s2 − img640-s2) | +0.174 | [+0.160, +0.186] | 100.0% |
| AP75 | seed 0 (img1280-s0 − img640-s0) | +0.129 | [+0.117, +0.140] | 100.0% |
| AP75 | seed 1 (img1280-s1 − img640-s1) | +0.119 | [+0.106, +0.131] | 100.0% |
| AP75 | seed 2 (img1280-s2 − img640-s2) | +0.124 | [+0.108, +0.135] | 100.0% |
| AP small | seed 0 (img1280-s0 − img640-s0) | +0.108 | [+0.099, +0.118] | 100.0% |
| AP small | seed 1 (img1280-s1 − img640-s1) | +0.107 | [+0.099, +0.119] | 100.0% |
| AP small | seed 2 (img1280-s2 − img640-s2) | +0.110 | [+0.100, +0.124] | 100.0% |
| AP medium | seed 0 (img1280-s0 − img640-s0) | +0.144 | [+0.127, +0.153] | 100.0% |
| AP medium | seed 1 (img1280-s1 − img640-s1) | +0.137 | [+0.119, +0.148] | 100.0% |
| AP medium | seed 2 (img1280-s2 − img640-s2) | +0.142 | [+0.125, +0.153] | 100.0% |
| AP large | seed 0 (img1280-s0 − img640-s0) | +0.083 | [−0.007, +0.142] | 94.1% |
| AP large | seed 1 (img1280-s1 − img640-s1) | +0.122 | [+0.015, +0.154] | 99.2% |
| AP large | seed 2 (img1280-s2 − img640-s2) | +0.094 | [−0.002, +0.157] | 97.1% |

### Mean over seed pairs

The spread between seed pairs shows how much the difference depends on the training seed.

| Metric | Pairs | Mean difference | SD between pairs | Min | Max | Intervals above zero | Intervals below zero |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AP50-95 | 3 | +0.116 | 0.003 | +0.113 | +0.118 | 3 | 0 |
| AP50 | 3 | +0.171 | 0.004 | +0.166 | +0.174 | 3 | 0 |
| AP75 | 3 | +0.124 | 0.005 | +0.119 | +0.129 | 3 | 0 |
| AP small | 3 | +0.108 | 0.002 | +0.107 | +0.110 | 3 | 0 |
| AP medium | 3 | +0.141 | 0.003 | +0.137 | +0.144 | 3 | 0 |
| AP large | 3 | +0.100 | 0.020 | +0.083 | +0.122 | 1 | 0 |

## Figures

- `F1_headline.png`
- `F2_ap_by_size.png`
- `F3_per_class.png`
- `F4_paired_difference.png`
- `F5_training_curves.png`
- `F6_ultralytics_vs_visdrone.png`
- `F7_cost.png`
