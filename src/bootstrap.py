"""Bootstrap confidence intervals for COCO AP, computed from one COCOeval run.

A resample draws units (single images, or scenes: groups of images from one video sequence) with
replacement. Rerunning COCOeval on each resample would take minutes per draw, so this module
reuses the per-image matching that COCOeval.evaluate() already stored in E.evalImgs: matching is
done image by image, so an image drawn twice simply contributes its detections and its ground
truth twice. A resample is therefore a vector of per-image counts (an image's count is how often
its unit was drawn), and weighting each detection and each image's ground-truth count by its
image's count reproduces COCOeval.accumulate() run on the duplicated images.

For each (category, area range) at the last maxDets entry, the detections of all images are
flattened once and sorted by score with the same stable sort accumulate() uses. Then, per
resample, it follows accumulate() exactly: cumulative true and false positives, precision
tp / (tp + fp + eps), its right-to-left running maximum, the precision at each recall threshold
(0 beyond the highest recall reached), and categories with no counted ground truth left out of
the mean. Only true-positive positions are evaluated: a false positive never raises precision and
never changes recall, so it cannot change the running maximum at any recall threshold.

All AP values use the last maxDets entry (500 for our evaluator), matching visdrone_eval.summary().
With every image weighted 1 the result equals that summary exactly, ties included, because the
detections are processed in accumulate()'s order. With tied scores and weights above 1, copies of
tied detections are ordered by image rather than interleaved, which can move AP by a rounding-level
amount; that ordering is as valid as any other.
"""

import numpy as np

METRICS = ("AP50-95", "AP50", "AP75", "AP_small", "AP_medium", "AP_large")
_CHUNK_ELEMENTS = 1 << 22  # upper bound on resamples x detections held in one array


class _Prepared:
    """The per-(category, area range) detection lists of one COCOeval run, ready for weighting."""

    def __init__(self, E):
        p = E.params
        self.img_ids = list(p.imgIds)
        self.rec_thrs = np.asarray(p.recThrs, dtype=float)
        I, K, A, T = len(p.imgIds), len(p.catIds), len(p.areaRng), len(p.iouThrs)
        if len(E.evalImgs) != K * A * I:
            raise ValueError("E.evalImgs does not match E.params; run evaluate() with unchanged params")
        self.shape = (T, K, A)
        self.t50 = np.where(p.iouThrs == 0.5)[0]
        self.t75 = np.where(p.iouThrs == 0.75)[0]
        area = {label: i for i, label in enumerate(p.areaRngLbl)}
        self.area_all, self.area_sml = area["all"], [area["small"], area["medium"], area["large"]]
        max_det = p.maxDets[-1]
        self.cells = []
        for k in range(K):
            for a in range(A):
                start = k * A * I + a * I  # COCOeval.evaluate() order: category, area range, image
                entries = [(i, e) for i, e in enumerate(E.evalImgs[start:start + I]) if e is not None]
                gt = np.zeros(I)
                for i, e in entries:
                    gt[i] = np.count_nonzero(np.asarray(e["gtIgnore"]) == 0)
                if not entries or not gt.any():
                    continue  # never any counted ground truth: always -1 in COCOeval, excluded
                scores = np.concatenate([np.asarray(e["dtScores"][:max_det], dtype=float) for _, e in entries])
                img = np.concatenate([np.full(len(e["dtScores"][:max_det]), i) for i, e in entries]).astype(int)
                dtm = np.concatenate([e["dtMatches"][:, :max_det] for _, e in entries], axis=1)
                dtig = np.concatenate([e["dtIgnore"][:, :max_det] for _, e in entries], axis=1)
                order = np.argsort(-scores, kind="mergesort")  # as accumulate() sorts
                img, dtm, dtig = img[order], dtm[:, order], dtig[:, order].astype(bool)
                tp = (dtm != 0) & ~dtig
                counted = ~dtig  # true or false positive
                keep = counted.any(axis=0)  # a detection ignored at every IoU threshold adds nothing
                img, tp, counted = img[keep], tp[:, keep], counted[:, keep].astype(float)
                tp_pos = [np.flatnonzero(tp[t]) for t in range(T)]
                self.cells.append((k, a, gt, img, counted, tp_pos))

    def metrics(self, weights):
        """METRICS for each row of weights (resamples x images); NaN where no category is scored."""
        weights = np.atleast_2d(np.asarray(weights, dtype=float))
        if weights.shape[1] != len(self.img_ids):
            raise ValueError(f"weights need {len(self.img_ids)} columns, one per image")
        B = len(weights)
        T, K, A = self.shape
        R = len(self.rec_thrs)
        q_sum = np.zeros((B, T, K, A))  # precision summed over recall thresholds
        valid = np.zeros((B, K, A), dtype=bool)
        for k, a, gt, img, counted, tp_pos in self.cells:
            npig = weights @ gt
            valid[:, k, a] = npig > 0
            step = max(1, _CHUNK_ELEMENTS // max(1, len(img)))
            for s in range(0, B, step):
                w = weights[s:s + step]
                wd = w[:, img]
                n = npig[s:s + step, None]
                for t in range(T):
                    pos = tp_pos[t]
                    if len(pos) == 0:
                        continue
                    total = np.cumsum(wd * counted[t], axis=1)[:, pos]  # tp + fp at each true positive
                    tp = np.cumsum(wd[:, pos], axis=1)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        rc = tp / n
                    pr = tp / (total + np.spacing(1))
                    env = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
                    q_sum[s:s + step, t, k, a] = _precision_sum(rc, env, self.rec_thrs)
        q_sum *= valid[:, None, :, :]  # categories without counted ground truth are left out
        every_t = np.arange(T)
        a_all = self.area_all
        specs = [(a_all, every_t), (a_all, self.t50), (a_all, self.t75)] + [(a, every_t) for a in self.area_sml]
        out = np.empty((B, len(METRICS)))
        with np.errstate(divide="ignore", invalid="ignore"):
            for j, (a, ts) in enumerate(specs):
                n_valid = valid[:, :, a].sum(axis=1)
                out[:, j] = q_sum[:, :, :, a][:, ts].sum(axis=(1, 2)) / (n_valid * len(ts) * R)
        return out  # 0/0 gives NaN when no category in that area range has counted ground truth


def _precision_sum(rc, env, rec_thrs):
    """Sum over recall thresholds of accumulate()'s precision, for each row of rc and env.

    accumulate() reads, for threshold r, the running maximum at the first position whose recall is
    at least r, or 0 if recall never reaches r. Positions are mapped to the number of thresholds
    their recall reaches (an integer, so rows can be offset into one sorted array) and a single
    searchsorted call finds that first position for every row and threshold at once.
    """
    B, D = rc.shape
    R = len(rec_thrs)
    reached = np.searchsorted(rec_thrs, rc, side="right")  # thresholds with r <= rc, as rc >= r
    offset = (np.arange(B) * (R + 1))[:, None]
    first = np.searchsorted((reached + offset).ravel(), (np.arange(R)[None, :] + offset).ravel(), side="right")
    first = first.reshape(B, R)
    inside = first < (np.arange(1, B + 1) * D)[:, None]
    q = np.where(inside, env.ravel()[np.minimum(first, B * D - 1)], 0.0)
    return q.sum(axis=1)


def point_estimates(E):
    """METRICS with every image weighted 1: the full-split values, equal to visdrone_eval.summary(E)."""
    return dict(zip(METRICS, _Prepared(E).metrics(np.ones(len(E.params.imgIds)))[0].tolist()))


def weighted_metrics(E, weights):
    """METRICS for each row of weights (resamples x images, in E.params.imgIds order)."""
    return _Prepared(E).metrics(weights)


def resample_counts(n_units, n, seed):
    """n bootstrap draws of n_units units with replacement, as per-unit counts (n x n_units)."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_units, size=(n, n_units))
    flat = (draws + np.arange(n)[:, None] * n_units).ravel()
    return np.bincount(flat, minlength=n * n_units).reshape(n, n_units).astype(float)


def resample_weights(units, n, seed):
    """Per-image weights (n x images) for n resamples of the units the images belong to.

    units holds one label per image, in E.params.imgIds order; images sharing a label (a scene)
    are drawn together, and each image's weight is the number of times its unit was drawn.
    Units are numbered in order of first appearance, so one unit per image gives the same draws
    as image-level resampling.
    """
    code = {}
    unit_of_image = np.array([code.setdefault(u, len(code)) for u in units])
    return resample_counts(len(code), n, seed)[:, unit_of_image]


def _units(E, units):
    img_ids = list(E.params.imgIds)
    if units is None:
        return img_ids
    if len(units) != len(img_ids):
        raise ValueError(f"units needs one label per image ({len(img_ids)}), got {len(units)}")
    return list(units)


def _interval(values, level):
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return [float("nan"), float("nan")]
    alpha = 1 - level
    low, high = np.percentile(finite, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return [float(low), float(high)]


def bootstrap_ci(E, n=1000, seed=0, level=0.95, units=None):
    """Percentile intervals {metric: [low, high]} from n resamples of one COCOeval run.

    units labels each image (in E.params.imgIds order) with its resampling unit, such as its
    scene; None makes every image its own unit. Resamples in which a metric is undefined (no
    category with counted ground truth in that area range) are left out of that metric's interval.
    """
    values = _Prepared(E).metrics(resample_weights(_units(E, units), n, seed))
    return {m: _interval(values[:, j], level) for j, m in enumerate(METRICS)}


def paired_bootstrap(E_a, E_b, n=1000, seed=0, level=0.95, units=None):
    """Paired bootstrap of b - a: each resample draws one set of units and scores both models.

    units is as in bootstrap_ci. Returns {metric: {"estimate": b - a on the full split, "ci":
    [low, high] of b - a across resamples, "share_b_better": share of resamples with b - a > 0}}.
    Resamples where the difference is undefined are left out of "ci" and "share_b_better".
    """
    if list(E_a.params.imgIds) != list(E_b.params.imgIds):
        raise ValueError("Both models must be evaluated on the same image ids in the same order")
    prep_a, prep_b = _Prepared(E_a), _Prepared(E_b)
    ones = np.ones(len(prep_a.img_ids))
    estimate = prep_b.metrics(ones)[0] - prep_a.metrics(ones)[0]
    weights = resample_weights(_units(E_a, units), n, seed)
    diff = prep_b.metrics(weights) - prep_a.metrics(weights)
    out = {}
    for j, m in enumerate(METRICS):
        d = diff[:, j]
        finite = d[np.isfinite(d)]
        out[m] = {
            "estimate": float(estimate[j]),
            "ci": _interval(d, level),
            "share_b_better": float((finite > 0).mean()) if finite.size else float("nan"),
        }
    return out
