"""The image-level bootstrap against pycocotools' COCOeval on synthetic VisDrone-like data.

Every image holds objects of three classes in all three COCO size bins, plus an ignored (crowd)
region that, as in load_visdrone_gt, is marked for all ten classes. Scores have no ties.
"""

import copy

import numpy as np
import pytest

import bootstrap as bs
import visdrone_eval as ve

OBJECT_CATS = (1, 4, 6)  # pedestrian, car, truck; the other classes appear only as crowd regions
SIDES = (20, 50, 110)  # areas 400, 2500 and 12100: COCO's small, medium and large bins
CELL, COLS, ROWS = 130, 8, 6
FLOOD_IMAGE, FLOOD_CAT, FLOOD_N = 1, 1, 150  # one image-class with more than 100 detections


def _cell_box(cell, side, rng=None, jitter=0.0, scale=(1.0, 1.0)):
    c, r = cell % COLS, cell // COLS
    s = side * (rng.uniform(*scale) if rng is not None else 1.0)
    dx, dy = rng.uniform(-jitter, jitter, 2) * side if rng is not None else (0.0, 0.0)
    return [float(c * CELL + (CELL - s) / 2 + dx), float(r * CELL + (CELL - s) / 2 + dy), float(s), float(s)]


def make_scene(n_images=24, seed=0):
    """Ground truth in load_visdrone_gt's format, and each image's objects and free grid cells."""
    rng = np.random.default_rng(seed)
    images, anns, layout = [], [], {}
    for img_id in range(1, n_images + 1):
        images.append({"id": img_id, "file_name": f"{img_id:04d}.jpg", "width": COLS * CELL, "height": ROWS * CELL})
        cells = list(rng.permutation(COLS * ROWS))
        objects = []
        for cat in OBJECT_CATS:
            for side in SIDES:
                for _ in range(rng.integers(1, 3)):
                    cell = cells.pop()
                    objects.append((cat, side, cell))
                    box = _cell_box(cell, side)
                    anns.append({"image_id": img_id, "bbox": box, "area": box[2] * box[3], "category_id": cat, "iscrowd": 0})
        crowd = cells.pop()
        crowd_box = _cell_box(crowd, 120)
        for cat in range(1, len(ve.CLASS_NAMES) + 1):
            anns.append({"image_id": img_id, "bbox": crowd_box, "area": 120 * 120, "category_id": cat, "iscrowd": 1})
        layout[img_id] = {"objects": objects, "crowd": crowd, "free": cells}
    for ann_id, ann in enumerate(anns, start=1):
        ann["id"] = ann_id
    categories = [{"id": i + 1, "name": name} for i, name in enumerate(ve.CLASS_NAMES)]
    return {"images": images, "annotations": anns, "categories": categories}, layout


def _with_unique_scores(dets_and_keys):
    """Replace ranking keys by distinct scores in (0, 1), so no two detections tie."""
    keys = np.array([k for _, k in dets_and_keys])
    scores = np.empty(len(keys))
    scores[np.argsort(keys, kind="mergesort")] = (np.arange(len(keys)) + 1) / (len(keys) + 1)
    return [{**d, "score": float(s)} for (d, _), s in zip(dets_and_keys, scores)]


def noisy_detections(layout, seed=1):
    """Imperfect detector: jittered hits, misses, wrong classes, duplicates, crowd hits, false positives."""
    rng = np.random.default_rng(seed)
    out = []
    for img_id, lay in layout.items():
        for cat, side, cell in lay["objects"]:
            if rng.random() < 0.85:
                c = cat if rng.random() < 0.9 else int(rng.choice(OBJECT_CATS))
                box = _cell_box(cell, side, rng, jitter=0.2, scale=(0.85, 1.15))
                out.append(({"image_id": img_id, "category_id": c, "bbox": box}, 0.5 + rng.random()))
            if rng.random() < 0.2:
                box = _cell_box(cell, side, rng, jitter=0.4, scale=(0.7, 1.3))
                out.append(({"image_id": img_id, "category_id": cat, "bbox": box}, rng.random()))
        for _ in range(3):  # inside the ignored region: neither true nor false positives
            box = _cell_box(lay["crowd"], 30, rng, jitter=1.0, scale=(0.8, 1.2))
            out.append(({"image_id": img_id, "category_id": int(rng.choice(OBJECT_CATS)), "bbox": box}, rng.random()))
        for cell in lay["free"][:4]:
            box = _cell_box(cell, int(rng.choice(SIDES)), rng, jitter=0.1, scale=(0.6, 1.4))
            out.append(({"image_id": img_id, "category_id": int(rng.choice(OBJECT_CATS)), "bbox": box}, 0.9 * rng.random()))
        if img_id == FLOOD_IMAGE:  # top-ranked false positives push this image-class past 100 detections
            for j in range(FLOOD_N):
                box = _cell_box(lay["free"][4 + j % 8], 12, rng, jitter=3.0)
                out.append(({"image_id": img_id, "category_id": FLOOD_CAT, "bbox": box}, 2 + rng.random()))
    return _with_unique_scores(out)


def perfect_detections(layout, seed=2, top_false_positives=False):
    """Every object found exactly; optionally one top-scored false positive per class and size per image."""
    rng = np.random.default_rng(seed)
    out = []
    for img_id, lay in layout.items():
        for cat, side, cell in lay["objects"]:
            out.append(({"image_id": img_id, "category_id": cat, "bbox": _cell_box(cell, side)}, 1 + rng.random()))
        if top_false_positives:
            free = iter(lay["free"])
            for cat in OBJECT_CATS:
                for side in SIDES:
                    box = _cell_box(next(free), side)
                    out.append(({"image_id": img_id, "category_id": cat, "bbox": box}, 10 + rng.random()))
    return _with_unique_scores(out)


def cocoeval(gt, dets):
    # COCO and loadRes add fields to the dicts they are given, so evaluate copies.
    return ve.run_cocoeval(copy.deepcopy(gt), copy.deepcopy(dets))


def duplicate_images(gt, dets, counts):
    """The dataset a resample describes: image i repeated counts[i] times under new ids."""
    anns_by_img, dets_by_img = {}, {}
    for a in gt["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)
    for d in dets:
        dets_by_img.setdefault(d["image_id"], []).append(d)
    images, anns, new_dets = [], [], []
    for img, count in zip(sorted(gt["images"], key=lambda im: im["id"]), counts):
        for _ in range(int(count)):
            new_id = len(images) + 1
            images.append({**img, "id": new_id, "file_name": f"copy{new_id}.jpg"})
            anns += [{**a, "image_id": new_id} for a in anns_by_img.get(img["id"], [])]
            new_dets += [{**d, "image_id": new_id} for d in dets_by_img.get(img["id"], [])]
    anns = [{**a, "id": i} for i, a in enumerate(anns, start=1)]
    return {"images": images, "annotations": anns, "categories": gt["categories"]}, new_dets


@pytest.fixture(scope="module")
def scene():
    return make_scene()


@pytest.fixture(scope="module")
def noisy_eval(scene):
    gt, layout = scene
    return cocoeval(gt, noisy_detections(layout))


def _summary6(E):
    s = ve.summary(E)
    return np.array([s[m] for m in bs.METRICS])


def test_scene_has_no_ties_and_floods_one_image_class(scene):
    gt, layout = scene
    dets = noisy_detections(layout)
    scores = [d["score"] for d in dets]
    assert len(set(scores)) == len(scores)
    flood = [d for d in dets if d["image_id"] == FLOOD_IMAGE and d["category_id"] == FLOOD_CAT]
    assert len(flood) > 100


def test_unit_weights_reproduce_summary_at_500_detections(noisy_eval):
    point = bs.point_estimates(noisy_eval)
    expected = _summary6(noisy_eval)
    assert np.all(np.isfinite(expected))
    assert np.abs(np.array([point[m] for m in bs.METRICS]) - expected).max() < 1e-9


def test_summary_takes_ap50_95_at_500_not_100_detections(noisy_eval):
    # pycocotools' summarize() takes stats[0] at 100 detections and stats[1:6] at maxDets[-1].
    noisy_eval.summarize()
    ours = _summary6(noisy_eval)
    assert np.abs(ours[1:6] - noisy_eval.stats[1:6]).max() < 1e-12
    at_100 = noisy_eval.eval["precision"][:, :, :, 0, noisy_eval.params.maxDets.index(100)]
    assert abs(noisy_eval.stats[0] - at_100[at_100 > -1].mean()) < 1e-12
    assert abs(ours[0] - noisy_eval.stats[0]) > 1e-4  # the flooded image-class differs at 100 and 500


def test_weights_match_cocoeval_on_duplicated_images(scene, noisy_eval):
    gt, layout = scene
    dets = noisy_detections(layout)
    counts = bs.resample_counts(len(gt["images"]), 1, seed=7)[0]
    assert (counts == 0).any() and (counts >= 2).any()
    dup_gt, dup_dets = duplicate_images(gt, dets, counts)
    expected = _summary6(cocoeval(dup_gt, dup_dets))
    weighted = bs.weighted_metrics(noisy_eval, counts[None, :])[0]
    assert np.abs(weighted - expected).max() < 1e-9


def test_paired_bootstrap_of_identical_predictions_is_zero(scene):
    gt, layout = scene
    dets = noisy_detections(layout)
    diff = bs.paired_bootstrap(cocoeval(gt, dets), cocoeval(gt, dets), n=200, seed=0)
    for m in bs.METRICS:
        assert diff[m] == {"estimate": 0.0, "ci": [0.0, 0.0], "share_b_better": 0.0}


def test_paired_bootstrap_dominating_model_wins_every_resample(scene):
    gt, layout = scene
    E_a = cocoeval(gt, perfect_detections(layout, top_false_positives=True))
    E_b = cocoeval(gt, perfect_detections(layout))
    diff = bs.paired_bootstrap(E_a, E_b, n=200, seed=0)
    for m in bs.METRICS:
        assert diff[m]["share_b_better"] == 1.0
        assert diff[m]["estimate"] > 0 and diff[m]["ci"][0] > 0


def test_paired_bootstrap_requires_the_same_images(scene):
    gt, layout = scene
    dets = noisy_detections(layout)
    last = gt["images"][-1]["id"]
    fewer_gt = {
        **gt,
        "images": gt["images"][:-1],
        "annotations": [a for a in gt["annotations"] if a["image_id"] != last],
    }
    fewer_dets = [d for d in dets if d["image_id"] != last]
    with pytest.raises(ValueError, match="same image ids"):
        bs.paired_bootstrap(cocoeval(gt, dets), cocoeval(fewer_gt, fewer_dets), n=10)


def test_bootstrap_ci_is_reproducible_and_ordered(noisy_eval):
    a = bs.bootstrap_ci(noisy_eval, n=200, seed=3)
    assert a == bs.bootstrap_ci(noisy_eval, n=200, seed=3)
    for m in bs.METRICS:
        low, high = a[m]
        assert 0 <= low <= high <= 1


def test_resample_counts_draw_every_unit_slot():
    counts = bs.resample_counts(50, 20, seed=0)
    assert counts.shape == (20, 50)
    assert np.all(counts.sum(axis=1) == 50)


def test_scene_weights_are_shared_within_a_scene():
    units = ["a", "a", "b", "c", "c", "c"]
    w = bs.resample_weights(units, 200, seed=0)
    assert w.shape == (200, 6)
    assert np.all(w[:, 0] == w[:, 1]) and np.all(w[:, 3] == w[:, 4]) and np.all(w[:, 4] == w[:, 5])
    assert np.all(w[:, [0, 2, 3]].sum(axis=1) == 3)  # three scenes drawn per resample


def test_one_image_scenes_match_image_level_resampling(noisy_eval):
    scenes = [f"scene{i:03d}" for i in reversed(range(len(noisy_eval.params.imgIds)))]  # any distinct labels
    assert bs.bootstrap_ci(noisy_eval, n=200, seed=5, units=scenes) == bs.bootstrap_ci(noisy_eval, n=200, seed=5)


def test_scene_resampling_widens_intervals_for_correlated_images(scene):
    # Copies of one image are as correlated as frames can be: scene-level intervals must be wider.
    gt, layout = scene
    dets = noisy_detections(layout)
    gt4, dets4 = duplicate_images(gt, dets, np.full(len(gt["images"]), 4))
    E = cocoeval(gt4, dets4)
    scenes = [(i - 1) // 4 for i in E.params.imgIds]  # the four copies of an image form one scene
    by_image = bs.bootstrap_ci(E, n=300, seed=0)
    by_scene = bs.bootstrap_ci(E, n=300, seed=0, units=scenes)
    width = lambda ci: ci[1] - ci[0]  # noqa: E731
    assert width(by_scene["AP50-95"]) > 1.5 * width(by_image["AP50-95"])
