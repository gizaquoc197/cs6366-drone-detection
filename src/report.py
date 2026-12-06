"""Slide-ready figures and a summary table from the evaluation results files.

Reads the files described in docs/results_format.md for one split. Runs come in groups, one
group per setting under comparison (here the input size) with one run per training seed:

  python src/report.py --split val \\
      --groups 640=img640-s0,img640-s1,img640-s2 1280=img1280-s0,img1280-s1,img1280-s2

The order of --groups fixes each group's color in every figure: the first is blue, the second
orange. A group may hold a single run, and a run given without "=" forms a group of its own
(--groups img640-s0). The runs of two groups are paired by their -s<seed> suffix (by position
when the names carry none), and each pair is read from results/compare__<a>__<b>__<split>.json.

Writes to --out:

  F1_headline.png                 AP50-95, AP50 and AP_small: each run with its interval, group means
  F2_ap_by_size.png               the same for small, medium and large objects
  F3_per_class.png                AP50-95 per class, mean over each group's runs
  F4_paired_difference.png        second group minus first per seed pair, and the mean (two groups)
  F5_training_curves.png          Ultralytics' validation mAP50-95 after each epoch, one curve per run
  F6_ultralytics_vs_visdrone.png  Ultralytics' built-in mAP50-95 next to our VisDrone-aware AP50-95
  F7_cost.png                     training minutes per run and inference milliseconds per image
  summary.md                      every metric per run, group means and the paired differences

A figure whose optional inputs (compare files, training logs, Ultralytics' metrics, speeds) are
all missing is skipped with a printed note, and a copy of it left in --out by an earlier call is
removed, so that the folder never mixes figures from different inputs.
"""

import argparse
import json
import math
import re
import statistics
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
import pandas as pd
from matplotlib import transforms
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

REPO = Path(__file__).resolve().parents[1]

# Chart style from notebooks/01_data_and_baseline.ipynb, with fonts sized for projected slides.
BLUE, ORANGE = "#2a78d6", "#eb6834"
GROUP_COLORS = (BLUE, ORANGE)  # by position in --groups, so a group keeps its color everywhere
INK, INK_2, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#898781", "#fcfcfb", "#e6e5e0"
TEXT_PT, TITLE_PT = 14, 18
FIGSIZE, DPI = (10, 5.6), 200  # 16:9 slide, 2000 x 1120 pixels
MARGIN_IN = 0.2  # blank border around the figure
LAYOUT_PAD = 0.5  # tight_layout padding, in multiples of the font size
# Marks, in points: a run on its own, a run among seeds (thin), and the mean over seeds.
LINE_W, MARKER, RING = 2.5, 11, 1.5
SEED_W, SEED_MARKER = 1.3, 7
MEAN_W = 4.5
STYLE = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titlelocation": "left",
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.size": TEXT_PT, "axes.labelsize": TEXT_PT, "axes.titlesize": TEXT_PT,
    "xtick.labelsize": TEXT_PT, "ytick.labelsize": TEXT_PT, "legend.fontsize": TEXT_PT,
    "legend.frameon": False, "legend.labelcolor": INK_2, "text.color": INK,
    "savefig.facecolor": SURFACE,
}

FIGURES = {
    "F1": "F1_headline.png",
    "F2": "F2_ap_by_size.png",
    "F3": "F3_per_class.png",
    "F4": "F4_paired_difference.png",
    "F5": "F5_training_curves.png",
    "F6": "F6_ultralytics_vs_visdrone.png",
    "F7": "F7_cost.png",
}
SPLIT_NAMES = {"val": "val", "test": "test-dev"}
INTERVAL_METRICS = ["AP50-95", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"]
HEADLINE_METRICS = ["AP50-95", "AP50", "AP_small"]  # F1 and F4
LABELS = {"AP_small": "AP small", "AP_medium": "AP medium", "AP_large": "AP large"}
SIZE_LABELS = {"AP_small": "small\n< 32² px", "AP_medium": "medium\n32² to 96² px", "AP_large": "large\n> 96² px"}
TRAIN_MAP = "metrics/mAP50-95(B)"  # Ultralytics' per-epoch validation mAP column in results.csv


# ---------------------------------------------------------------------------------------------
# Reading the inputs


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except json.JSONDecodeError as e:
        raise SystemExit(f"{path}: not valid JSON ({e})") from None


def _require(data, keys, where):
    missing = [k for k in keys if k not in data]
    if missing:
        raise SystemExit(f"{where}: missing {', '.join(missing)} (see docs/results_format.md)")


def parse_groups(specs):
    """Turn ["640=img640-s0,img640-s1", "img1280-s0"] into [("640", [...]), ("img1280-s0", [...])]."""
    groups = []
    for spec in specs:
        label, _, runs = spec.partition("=") if "=" in spec else (spec, "", spec)
        runs = [r for r in runs.split(",") if r]
        if not label or not runs:
            raise ValueError(f"--groups entry {spec!r}: expected LABEL=RUN[,RUN...] or RUN")
        groups.append((label, runs))
    all_runs = [r for _, runs in groups for r in runs]
    if not 1 <= len(groups) <= 2:
        raise ValueError("--groups takes one or two groups")
    if len({label for label, _ in groups}) != len(groups) or len(set(all_runs)) != len(all_runs):
        raise ValueError("--groups needs distinct group labels and no run listed twice")
    return groups


def load_run(results_dir, run, split):
    """Read results/<run>__<split>.json, which every figure needs."""
    path = results_dir / f"{run}__{split}.json"
    if not path.exists():
        raise SystemExit(f"Missing {path}: evaluate run {run} on the {split} split first")
    data = _read_json(path)
    _require(data, ["run", "split", "n_images", "metrics", "per_class_AP50-95", "bootstrap"], path)
    _require(data["bootstrap"], ["n", "level", "ci"], path)
    if data["run"] != run or data["split"] != split:
        raise SystemExit(f"{path}: holds run {data['run']!r} on split {data['split']!r}")
    return data


def load_compare(results_dir, run_a, run_b, split):
    """Read the paired comparison of run_b against run_a; return (data, None) or (None, why not)."""
    path = results_dir / f"compare__{run_a}__{run_b}__{split}.json"
    if not path.exists():
        why = f"no {path}"
        if (results_dir / f"compare__{run_b}__{run_a}__{split}.json").exists():
            why += f" (compare__{run_b}__{run_a}__{split}.json exists: swap the order of --groups)"
        return None, why
    data = _read_json(path)
    _require(data, ["run_a", "run_b", "split", "n", "level", "diff"], path)
    if (data["run_a"], data["run_b"], data["split"]) != (run_a, run_b, split):
        raise SystemExit(f"{path}: holds {data['run_b']} minus {data['run_a']} on {data['split']}")
    for metric, d in data["diff"].items():
        _require(d, ["estimate", "ci", "share_b_better"], f"{path}, {metric}")
    return data, None


def load_training(results_dir, run):
    """Read results/training/<run>/results.csv and run.json; each is None when absent."""
    folder = results_dir / "training" / run
    log = None
    if (folder / "results.csv").exists():
        log = pd.read_csv(folder / "results.csv")
        log.columns = log.columns.str.strip()  # older Ultralytics versions pad the column names
        _require(log.columns, ["epoch", TRAIN_MAP], folder / "results.csv")
    info = _read_json(folder / "run.json") if (folder / "run.json").exists() else None
    return log, info


def seed_pairs(runs_a, runs_b):
    """Pair two groups' runs by their -s<seed> suffix, or by position when the names carry none.

    Returns [(label, run_a, run_b)] and the runs left without a partner.
    """
    seed = lambda run: (m.group(1) if (m := re.search(r"-s(\d+)$", run)) else None)  # noqa: E731
    seeds_a, seeds_b = [seed(r) for r in runs_a], [seed(r) for r in runs_b]
    if None not in seeds_a + seeds_b and len(set(seeds_a)) == len(seeds_a) and len(set(seeds_b)) == len(seeds_b):
        by_seed = dict(zip(seeds_b, runs_b))
        pairs = [(f"seed {s}", a, by_seed[s]) for s, a in zip(seeds_a, runs_a) if s in by_seed]
    else:
        pairs = [(f"pair {i + 1}", a, b) for i, (a, b) in enumerate(zip(runs_a, runs_b))]
    paired = {r for _, a, b in pairs for r in (a, b)}
    return pairs, [r for r in runs_a + runs_b if r not in paired]


@dataclass
class Inputs:
    split: str
    groups: list  # [(label, [run, ...])] in --groups order
    results: dict  # run -> its results file
    logs: dict  # run -> results.csv as a DataFrame, for runs that have one
    infos: dict  # run -> run.json, for runs that have one
    pairs: list  # [(label, run_a, run_b, compare file)] between the two groups
    left_out: list = field(default_factory=list)  # labels of seed pairs with no compare file

    @property
    def every(self):
        """How a title says that a finding holds for each compared seed pair."""
        if len(self.pairs) < 2:
            return ""
        return " for every seed compared" if self.left_out else " for every seed"

    def left_out_note(self, sentence):
        """sentence with {} replaced by the seed pairs that have no compare file, or "" without any."""
        if not self.left_out:
            return ""
        text = sentence.format(" and ".join(self.left_out))
        return f" {text[0].upper()}{text[1:]}"

    @property
    def runs(self):
        return [r for _, runs in self.groups for r in runs]

    @property
    def names(self):
        return [show(label) for label, _ in self.groups]

    @property
    def ref(self):
        """The first run's results file, for facts shared by the split: images, scenes, bootstrap."""
        return self.results[self.groups[0][1][0]]

    @property
    def max_seeds(self):
        return max(len(runs) for _, runs in self.groups)


def show(label):
    """How a group is named in figures: an input size reads as "640 px"."""
    return f"{label} px" if label.isdigit() else label


# ---------------------------------------------------------------------------------------------
# Numbers and words


def _num(value):
    return math.nan if value is None else float(value)


def _finite(*values):
    return all(math.isfinite(v) for v in values)


def _mean(values):
    known = [v for v in values if math.isfinite(v)]
    return statistics.fmean(known) if known else math.nan


def _sd(values):
    known = [v for v in values if math.isfinite(v)]
    return statistics.stdev(known) if len(known) > 1 else math.nan


def _metric(result, name):
    """(point, low, high) for one metric of one run; NaN where the file has no value."""
    ci = result["bootstrap"]["ci"].get(name) or (None, None)
    return _num(result["metrics"].get(name)), _num(ci[0]), _num(ci[1])


def _fmt(value, signed=False):
    if not math.isfinite(value):
        return "n/a"
    return f"{value:+.3f}".replace("-", "−") if signed else f"{value:.3f}"


def _level(data):
    return f"{100 * data['level']:g}%"


def _plural(n, word):
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _split_text(inputs):
    ref, boot = inputs.ref, inputs.ref["bootstrap"]
    text = f"{SPLIT_NAMES[inputs.split]} split ({ref['n_images']:,} images"
    if "n_units" in boot:
        text += f" in {boot['n_units']:,} {boot.get('unit', 'image')}s"
    return text + ")"


def _interval_text(boot, paired=False):
    unit = boot.get("unit", "image")
    return f"{_level(boot)} {'paired ' if paired else ''}{unit}-level bootstrap intervals ({boot['n']:,} resamples)"


def _pair_sign(inputs, metric):
    """+1 when every seed pair's interval for metric lies above zero (second group higher), -1 when
    every one lies below, 0 otherwise, None without pairs; and the mean difference over pairs."""
    diffs = [c["diff"][metric] for *_, c in inputs.pairs if metric in c["diff"]]
    if not diffs:
        return None, math.nan
    mean = _mean([_num(d["estimate"]) for d in diffs])
    if all(_num(d["ci"][0]) > 0 for d in diffs):
        return 1, mean
    if all(_num(d["ci"][1]) < 0 for d in diffs):
        return -1, mean
    return 0, mean


# ---------------------------------------------------------------------------------------------
# Figure building blocks


def _figure(ncols=1, **kwargs):
    fig = Figure(figsize=FIGSIZE, dpi=DPI)
    FigureCanvasAgg(fig)
    return fig, fig.subplots(1, ncols, **kwargs)


def _fit_text(text, s, max_px, renderer, clauses=False):
    """Set text to s; if it is wider than max_px, break it between words, or with clauses=True
    after commas first, so that a list of facts breaks between facts."""
    text.set_text(s)
    if text.get_window_extent(renderer).width <= max_px:
        return
    lines = []
    for part in s.split(", ") if clauses else []:
        trial = f"{lines[-1]}, {part}" if lines else part
        text.set_text(trial)
        if lines and text.get_window_extent(renderer).width <= max_px:
            lines[-1] = trial
        else:
            if lines:
                lines[-1] += ","
            lines.append(part)
    text.set_text("\n".join(lines) or s)
    width = max(len(line) for line in lines or [s])
    while text.get_window_extent(renderer).width > max_px and width > 12:
        width -= 3
        text.set_text(textwrap.fill(s, width, break_on_hyphens=False, break_long_words=False))


def _finish(fig, title, subtitle, caption=None, after_layout=None):
    """Put the title and subtitle top left and any caption bottom left, then fit the axes between.

    after_layout() runs once the axes have their final size, for labels placed in screen units;
    the layout is then refitted around them.
    """
    renderer = fig.canvas.get_renderer()
    width, height = fig.bbox.width, fig.bbox.height
    margin, gap = MARGIN_IN * fig.dpi, 0.05 * fig.dpi
    x, max_px = margin / width, width - 2 * margin
    head = fig.text(x, 1 - margin / height, "", size=TITLE_PT, weight="bold", color=INK, va="top")
    _fit_text(head, title, max_px, renderer)
    sub = fig.text(x, (head.get_window_extent(renderer).y0 - gap) / height, "", color=INK_2, va="top")
    _fit_text(sub, subtitle, max_px, renderer, clauses=True)
    top = (sub.get_window_extent(renderer).y0 - gap) / height
    bottom = 0.0
    if caption:
        cap = fig.text(x, margin / height, "", color=INK_2, va="bottom")
        _fit_text(cap, caption, max_px, renderer)
        bottom = (cap.get_window_extent(renderer).y1 + gap) / height
    rect = (0, bottom, 1, top)
    fig.tight_layout(rect=rect, pad=LAYOUT_PAD)
    for ax in fig.axes:  # a legend wider than the figure goes onto more rows
        legend = ax.get_legend()
        while legend and legend.get_window_extent(renderer).x1 > width - margin and legend.source_ncol > 1:
            legend = _legend(ax, legend.source_handles, ncol=math.ceil(legend.source_ncol / 2))
            fig.tight_layout(rect=rect, pad=LAYOUT_PAD)
    if after_layout:
        after_layout()
        fig.tight_layout(rect=rect, pad=LAYOUT_PAD)


def _horizontal(ax):
    """Rows of categories down the y axis: no y gridlines, spine or tick marks."""
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)


def _legend(ax, handles, ncol=None):
    """A legend in one row above the plot, left-aligned with it (_finish wraps it if too wide)."""
    if not handles:
        return None
    ncol = ncol or len(handles)
    legend = ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.02), borderaxespad=0,
                       ncol=ncol, handletextpad=0.5, columnspacing=1.8, handlelength=1.4)
    legend.source_handles, legend.source_ncol = handles, ncol
    return legend


def _group_handles(inputs, line=False):
    if len(inputs.groups) < 2:
        return []
    if line:
        return [Line2D([], [], color=c, lw=LINE_W, label=n) for n, c in zip(inputs.names, GROUP_COLORS)]
    return [Line2D([], [], ls="none", marker="o", ms=MARKER, color=c, mec=SURFACE, label=n)
            for n, c in zip(inputs.names, GROUP_COLORS)]


def _seed_handles(inputs, run_label="one run, with interval"):
    if inputs.max_seeds < 2:
        return []
    return [Line2D([], [], color=INK_2, lw=SEED_W, marker="o", ms=SEED_MARKER, mec=SURFACE, label=run_label),
            Line2D([], [], ls="none", marker="|", ms=20, mew=MEAN_W, color=INK_2, label="mean of runs")]


def _point_interval(ax, y, point, low, high, color, thin=False):
    lw, ms, ring = (SEED_W, SEED_MARKER, 1.0) if thin else (LINE_W, MARKER, RING)
    if _finite(low, high):
        ax.plot([low, high], [y, y], color=color, lw=lw, solid_capstyle="round", zorder=2)
    if math.isfinite(point):
        ax.plot([point], [y], "o", color=color, ms=ms, mec=SURFACE, mew=ring, zorder=3)


def _mean_tick(ax, x, y, half, color):
    """The mean over seeds: a tall bar across the seeds' rows, ringed in the surface color."""
    for lw, c, z in ((MEAN_W + 2 * RING, SURFACE, 2.4), (MEAN_W, color, 2.5)):
        ax.plot([x, x], [y - half, y + half], color=c, lw=lw, solid_capstyle="round", zorder=z)


def _offsets(k):
    """Vertical offsets for k runs sharing one row, top to bottom."""
    spread = min(0.28, 0.14 * (k - 1))
    return [0.0] if k == 1 else [spread - 2 * spread * i / (k - 1) for i in range(k)]


def _seed_rows(ax, inputs, y, values, label_fmt=_fmt):
    """Draw one row per group at y, y-1, ...: each run as a thin point and interval on its own
    line, the group mean as a tall bar, and the mean's value to the right. A group of one run is
    drawn as a single bold point. values(run) -> (point, low, high). Returns the row positions
    and the right-most x drawn."""
    rows, right = [], 0.0
    for i, (_, runs) in enumerate(inputs.groups):
        color, k = GROUP_COLORS[i], len(runs)
        points, ends = [], []
        for run, dy in zip(runs, _offsets(k)):
            point, low, high = values(run)
            _point_interval(ax, y + dy, point, low, high, color, thin=k > 1)
            points.append(point)
            ends += [v for v in (point, high) if math.isfinite(v)]
        mean = _mean(points)
        if k > 1 and math.isfinite(mean):
            _mean_tick(ax, mean, y, _offsets(k)[0] + 0.12, color)
        if ends:
            ax.annotate(label_fmt(mean), (max(ends), y), xytext=(9, 0), textcoords="offset points",
                        va="center", color=INK_2)
            right = max(right, *ends)
        rows.append(y)
        y -= 1
    return rows, right


def _seed_forest(ax, inputs, sections):
    """Rows of (section label, values function), top to bottom, each drawn by _seed_rows. With two
    groups each section has one row per group, labelled with the group's name so that a row never
    depends on color alone, and the section's label in bold to the left of those names; with one
    group each section is one row labelled with the section."""
    two = len(inputs.groups) > 1
    renderer = ax.figure.canvas.get_renderer()
    probe = ax.text(0, 0, "\n".join(inputs.names))
    names_pt = probe.get_window_extent(renderer).width * 72 / ax.figure.dpi
    probe.remove()
    beside = transforms.blended_transform_factory(ax.transAxes, ax.transData)
    y, ticks, names, right = 0.0, [], [], 0.0
    for label, values in sections:
        rows, r = _seed_rows(ax, inputs, y, values)
        if two:
            ax.annotate(label, (0, sum(rows) / len(rows)), xycoords=beside, xytext=(-(names_pt + 26), 0),
                        textcoords="offset points", ha="right", va="center", weight="bold")
        ticks += rows
        names += inputs.names if two else [label]
        right = max(right, r)
        y = rows[-1] - (1.6 if two else 1)
    ax.set_yticks(ticks, names)
    ax.set_ylim(ticks[-1] - 0.6, 0.6)
    ax.set_xlim(0, right * 1.12 or 1)
    _horizontal(ax)


# ---------------------------------------------------------------------------------------------
# Figures


def _seed_caption(inputs):
    boot = inputs.ref["bootstrap"]
    unit = boot.get("unit", "image")
    if inputs.max_seeds < 2:
        return f"Lines: each run's {_interval_text(boot)}, which reflect the choice of test {unit}s."
    return (f"Thin lines: each run's {_interval_text(boot)}, the uncertainty from the choice of test "
            f"{unit}s. The spread between runs (training seeds) shows training noise. Bars: group means.")


def fig_headline(inputs):
    """F1: AP50-95, AP50 and AP_small: each run with its interval, and each group's mean."""
    fig, ax = _figure()
    sections = [(LABELS.get(m, m), lambda run, m=m: _metric(inputs.results[run], m)) for m in HEADLINE_METRICS]
    _seed_forest(ax, inputs, sections)
    ax.set_xlabel("Average precision (higher is better)")
    _legend(ax, _group_handles(inputs) + _seed_handles(inputs))
    caption = _seed_caption(inputs) + inputs.left_out_note("the title's comparison leaves out {}, which has no compare file.")
    _finish(fig, _headline_title(inputs), f"VisDrone-aware COCO AP, {_split_text(inputs)}", caption)
    return fig


def _headline_title(inputs):
    (la, runs_a), *rest = inputs.groups
    if not rest:
        mean = _mean([_metric(inputs.results[r], "AP50-95")[0] for r in runs_a])
        return f"{show(la)} scores {_fmt(mean)} AP50-95" + (f", mean of {len(runs_a)} runs" if len(runs_a) > 1 else "")
    a, b = inputs.names
    sign, mean = _pair_sign(inputs, "AP50-95")
    every = inputs.every
    average = "mean " if len(inputs.pairs) > 1 else ""
    if sign == 1:
        return f"{b} beats {a} on AP50-95{every}: {average}{_fmt(mean, signed=True)}"
    if sign == -1:
        return f"{a} beats {b} on AP50-95{every}: {average}{_fmt(-mean, signed=True)}"
    if sign == 0:
        return f"No {'consistent' if every else 'clear'} AP50-95 difference between {a} and {b}"
    return f"AP50-95, AP50 and small-object AP: {a} and {b}"


def fig_by_size(inputs):
    """F2: AP for small, medium and large objects: each run with its interval, and group means."""
    fig, ax = _figure()
    sizes = ["AP_small", "AP_medium", "AP_large"]
    _seed_forest(ax, inputs, [(SIZE_LABELS[m], lambda run, m=m: _metric(inputs.results[run], m)) for m in sizes])
    ax.set_xlabel("Average precision (higher is better)")
    _legend(ax, _group_handles(inputs) + _seed_handles(inputs))
    means = [[_mean([_metric(inputs.results[r], m)[0] for r in runs]) for m in sizes] for _, runs in inputs.groups]
    title = "Average precision by object size"
    if all(small < min(rest) for small, *rest in means):
        if len(means) == 1:
            title = f"Small objects score lowest: AP {_fmt(means[0][0])}, against {_fmt(means[0][2])} for large ones"
        else:
            title = f"Small objects score lowest for both {inputs.names[0]} and {inputs.names[1]}"
    caption = "Size bins follow COCO, by box area in original-image pixels. " + _seed_caption(inputs)
    _finish(fig, title, f"VisDrone-aware COCO AP, {_split_text(inputs)}", caption)
    return fig


def per_class_table(inputs):
    """Per-class AP50-95 averaged over each group's runs: {group label: {class: mean or NaN}}, and the
    classes sorted by the first group's mean, highest first, with classes it has no value for last."""
    classes = []
    for run in inputs.runs:
        classes += [c for c in inputs.results[run]["per_class_AP50-95"] if c not in classes]
    value = lambda run, c: _num(inputs.results[run]["per_class_AP50-95"].get(c))  # noqa: E731
    means = {label: {c: _mean([value(r, c) for r in runs]) for c in classes} for label, runs in inputs.groups}
    first = means[inputs.groups[0][0]]
    order = sorted(classes, key=lambda c: (math.isnan(first[c]), -first[c] if math.isfinite(first[c]) else 0))
    return order, means


def fig_per_class(inputs):
    """F3: per-class AP50-95, mean over each group's runs; a dumbbell for two groups."""
    fig, ax = _figure()
    order, means = per_class_table(inputs)
    labels = [label for label, _ in inputs.groups]
    ys = [-i for i in range(len(order))]
    label_row = None
    for y, c in zip(ys, order):
        row = [means[label][c] for label in labels]
        known = [v for v in row if math.isfinite(v)]
        if len(known) == 2:
            ax.plot([min(known), max(known)], [y, y], color=MUTED, lw=1.5, zorder=1)
            label_row = label_row or (y, row)
        for i, v in enumerate(row):
            _point_interval(ax, y, v, math.nan, math.nan, GROUP_COLORS[i])
        if not known:
            ax.annotate("no labelled objects in this split", (0, y), xytext=(6, 0),
                        textcoords="offset points", va="center", color=INK_2, style="italic")
    ax.set_yticks(ys, order)
    ax.set_ylim(ys[-1] - 0.6, 0.6)
    finite = [v for label in labels for v in means[label].values() if math.isfinite(v)]
    ax.set_xlim(0, max(finite, default=0) * 1.12 or 1)
    _horizontal(ax)
    ax.set_xlabel("AP50-95 (higher is better)")
    _legend(ax, _group_handles(inputs))

    after = None
    if len(labels) == 2:
        a, b = labels
        pairs = [(means[a][c], means[b][c]) for c in order if _finite(means[a][c], means[b][c])]
        n_b, n_a = sum(vb > va for va, vb in pairs), sum(va > vb for va, vb in pairs)
        if not pairs:
            title = "AP50-95 by class"
        elif n_a == n_b:
            title = f"{inputs.names[0]} and {inputs.names[1]} each score higher on {n_a} of {len(pairs)} classes"
        else:
            winner, wins = (inputs.names[1], n_b) if n_b > n_a else (inputs.names[0], n_a)
            title = f"{winner} scores higher on {wins} of {len(pairs)} classes"
        if label_row is not None:
            after = lambda: _label_dumbbell(ax, *label_row, inputs.names)  # noqa: E731
    else:
        known = [c for c in order if math.isfinite(means[labels[0]][c])]
        title = (f"{known[0].capitalize()} scores highest ({_fmt(means[labels[0]][known[0]])}), "
                 f"{known[-1]} lowest ({_fmt(means[labels[0]][known[-1]])})") if known else "AP50-95 by class"
    caption = "Point estimates on the full split; per-class values have no intervals."
    if inputs.max_seeds > 1:
        each = "each group's runs" if len(labels) > 1 else f"the {len(inputs.runs)} runs"
        caption = f"Mean of {each} (training seeds). {caption}"
    if any(not any(math.isfinite(means[label][c]) for label in labels) for c in order):
        caption += " A class with no labelled objects in the split has no value."
    _finish(fig, title, f"AP50-95 per class, VisDrone-aware COCO AP, {_split_text(inputs)}", caption, after)
    return fig


def _label_dumbbell(ax, y, row, names):
    """Name the two groups beside their dots in one row: the left dot on its left, the right dot on
    its right. A label that would cross the y axis is left out; the legend still names it."""
    renderer = ax.figure.canvas.get_renderer()
    (lo_i, lo_v), (hi_i, hi_v) = sorted(enumerate(row), key=lambda t: t[1])
    for i, v, dx, ha in ((lo_i, lo_v, -10, "right"), (hi_i, hi_v, 10, "left")):
        text = ax.annotate(names[i], (v, y), xytext=(dx, 0), textcoords="offset points",
                           ha=ha, va="center", color=INK_2)
        if text.get_window_extent(renderer).x0 < ax.bbox.x0:
            text.remove()


def fig_paired_difference(inputs):
    """F4: second group minus first per seed pair, with paired intervals, and the mean over pairs;
    one small panel per headline metric on a shared axis."""
    a, b = inputs.names
    metrics = [m for m in HEADLINE_METRICS if any(m in c["diff"] for *_, c in inputs.pairs)]
    fig, axes = _figure(len(metrics), sharex=True, sharey=True, squeeze=False)
    axes = axes[0]
    k = len(inputs.pairs)
    ys = [-i for i in range(k)] + ([-(k + 0.3)] if k > 1 else [])
    span = [0.0]  # every value drawn, and zero
    for ax, m in zip(axes, metrics):
        estimates = []
        for y, (_, _, _, comp) in zip(ys, inputs.pairs):
            if m not in comp["diff"]:
                continue
            d = comp["diff"][m]
            est, low, high = _num(d["estimate"]), _num(d["ci"][0]), _num(d["ci"][1])
            _point_interval(ax, y, est, low, high, INK if low > 0 or high < 0 else MUTED)
            estimates.append(est)
            span += [v for v in (est, low, high) if math.isfinite(v)]
        mean = _mean(estimates)
        if k > 1:
            ax.plot([mean], [ys[-1]], "D", color=INK, ms=MARKER, mec=SURFACE, mew=RING, zorder=3)
        ax.axvline(0, color=INK_2, lw=1.2, zorder=1)
        ax.set_title(f"{LABELS.get(m, m)}: {'mean ' if k > 1 else ''}{_fmt(mean, signed=True)}",
                     weight="bold", pad=10)
        _horizontal(ax)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    pad = 0.12 * (max(span) - min(span)) or 0.01
    axes[0].set_xlim(min(span) - pad, max(span) + pad)
    axes[0].set_ylim(ys[-1] - 0.6, 0.6)
    axes[0].set_yticks(ys, [label for label, *_ in inputs.pairs] + (["mean"] if k > 1 else []))
    if k > 1:
        axes[0].get_yticklabels()[-1].set_fontweight("bold")
    axes[len(axes) // 2].set_xlabel(f"Difference in AP, {b} minus {a} (right of zero: {b} higher)")

    b_wins = [LABELS.get(m, m) for m in metrics if _pair_sign(inputs, m)[0] == 1]
    a_wins = [LABELS.get(m, m) for m in metrics if _pair_sign(inputs, m)[0] == -1]
    every = inputs.every
    join = lambda names: ", ".join(names[:-1]) + (" and " if len(names) > 1 else "") + names[-1]  # noqa: E731
    if b_wins and not a_wins:
        title = f"{b} beats {a} on {join(b_wins)}{every}"
    elif a_wins and not b_wins:
        title = f"{a} beats {b} on {join(a_wins)}{every}"
    elif a_wins and b_wins:
        title = f"{b} wins on {join(b_wins)}, {a} on {join(a_wins)}{every}"
    else:
        title = f"No metric differs {'consistently' if k > 1 else 'clearly'} between {a} and {b}"
    boot = inputs.pairs[0][3]
    subtitle = f"Paired difference per seed pair, VisDrone-aware COCO AP, {_split_text(inputs)}, {_interval_text(boot, paired=True)}"
    caption = (f"Each row compares the two groups' runs with the same training seed, resampling the same "
               f"{boot.get('unit', 'image')}s for both. Gray: the interval includes zero.")
    if k > 1:
        caption += " Diamond: mean over seed pairs."
    caption += inputs.left_out_note("{} has no compare file and is not shown.")
    _finish(fig, title, subtitle, caption)
    return fig


def fig_training(inputs):
    """F5: Ultralytics' validation mAP50-95 after each epoch, one curve per run, colored by group."""
    fig, ax = _figure()
    ends, finals = [], []
    for i, (label, runs) in enumerate(inputs.groups):
        lw = SEED_W + 0.4 if len(runs) > 1 else LINE_W
        group = [(inputs.logs[r]["epoch"].to_numpy(), inputs.logs[r][TRAIN_MAP].to_numpy())
                 for r in runs if r in inputs.logs]
        for x, y in group:
            ax.plot(x, y, color=GROUP_COLORS[i], lw=lw, solid_capstyle="round", solid_joinstyle="round")
        if group:
            final = _mean([float(y[-1]) for _, y in group])
            finals.append((show(label), final, len(group)))
            ends.append((show(label), max(float(x[-1]) for x, _ in group), final))
    top = max(float(log[TRAIN_MAP].max()) for log in inputs.logs.values())
    ax.set_ylim(0, top * 1.15 or 1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Ultralytics val mAP50-95")
    _legend(ax, _group_handles(inputs, line=True))
    if len(finals) == 2:
        (na, ya, _), (nb, yb, _) = finals
        hi, lo = ((nb, yb), (na, ya)) if yb >= ya else ((na, ya), (nb, yb))
        mean = "mean " if max(f[2] for f in finals) > 1 else ""
        title = f"{hi[0]} ends training above {lo[0]}: {mean}{_fmt(hi[1])} against {_fmt(lo[1])}"
    else:
        name, final, n = finals[0]
        title = f"{name} ends training at {_fmt(final)} mAP50-95" + (f", mean of {n} runs" if n > 1 else "")
    subtitle = "Ultralytics' built-in validation mAP after each epoch, val split, one line per run"
    caption = ("Ultralytics' metric ignores VisDrone's ignored regions, so it reads lower than our "
               "VisDrone-aware AP; it is shown only to follow training.")
    after = (lambda: _end_labels(ax, ends)) if len(ends) > 1 else None
    _finish(fig, title, subtitle, caption, after)
    return fig


def _end_labels(ax, ends):
    """Name each group at the right end of its lines, spreading labels that would overlap and
    joining a moved label to its lines with a thin leader."""
    to_px = ax.transData.transform
    min_gap = 1.35 * TEXT_PT * ax.figure.dpi / 72
    points = sorted(((to_px((x, y))[1], text, x, y) for text, x, y in ends), key=lambda t: t[0])
    placed = []
    for py, *_ in points:
        placed.append(max(py, placed[-1] + min_gap) if placed else py)
    shift = (sum(p for p, *_ in points) - sum(placed)) / len(placed)  # keep the group centred
    for (py, text, x, y), ly in zip(points, placed):
        dy = (ly + shift - py) * 72 / ax.figure.dpi
        arrow = {"arrowstyle": "-", "color": MUTED, "lw": 1, "shrinkA": 2, "shrinkB": 4} if abs(dy) > 2 else None
        ax.annotate(text, (x, y), xytext=(14, dy), textcoords="offset points", va="center",
                    color=INK_2, arrowprops=arrow)


def fig_scoring(inputs):
    """F6: Ultralytics' built-in mAP50-95 next to our VisDrone-aware AP50-95, same predictions."""
    fig, ax = _figure()
    ys, names, deltas, right, y = [], [], [], 0.0, 0.0
    for i, (_, runs) in enumerate(inputs.groups):
        for run in runs:
            ours, low, high = _metric(inputs.results[run], "AP50-95")
            theirs = _num(inputs.results[run].get("ultralytics_metrics", {}).get("mAP50-95"))
            if _finite(ours, theirs):
                ax.plot([theirs, ours], [y, y], color=MUTED, lw=1.5, zorder=1)
                deltas.append(ours - theirs)
            _point_interval(ax, y, ours, low, high, GROUP_COLORS[i])
            if math.isfinite(theirs):
                ax.plot([theirs], [y], "o", ms=MARKER, mfc=SURFACE, mec=GROUP_COLORS[i], mew=2.5, zorder=3)
            end = max([v for v in (ours, high, theirs) if math.isfinite(v)], default=0.0)
            if _finite(ours, theirs):
                ax.annotate(_fmt(ours - theirs, signed=True), (end, y), xytext=(10, 0),
                            textcoords="offset points", va="center", color=INK_2)
            right = max(right, end)
            ys.append(y)
            names.append(run)
            y -= 1
        y -= 0.4
    ax.set_yticks(ys, names)
    ax.set_ylim(ys[-1] - 0.7, 0.7)
    ax.set_xlim(0, right * 1.12 or 1)
    _horizontal(ax)
    ax.set_xlabel("AP50-95 of the same predictions (higher is better)")
    handles = [
        Line2D([], [], ls="none", marker="o", ms=MARKER, mfc=SURFACE, mec=INK_2, mew=2.5, label="Ultralytics built-in"),
        Line2D([], [], color=INK_2, lw=LINE_W, marker="o", ms=MARKER, mec=SURFACE,
               label="VisDrone-aware, with interval"),
    ]
    _legend(ax, _group_handles(inputs) + handles)

    verb = "raises" if all(d > 0 for d in deltas) else "lowers" if all(d < 0 for d in deltas) else "changes"
    size = sorted(abs(d) for d in deltas) if verb != "changes" else sorted(deltas)
    amount = (_fmt(size[0], signed=verb == "changes") if len(size) == 1 or _fmt(size[0]) == _fmt(size[-1])
              else f"{_fmt(size[0], signed=verb == 'changes')} to {_fmt(size[-1], signed=verb == 'changes')}")
    title = f"VisDrone-aware scoring {verb} AP50-95 by {amount}"
    caption = ("Ultralytics drops VisDrone's ignored regions, so detections in unlabelled crowds count as "
               "false positives; VisDrone-aware scoring treats them as COCO crowd regions, which are not scored, "
               "and allows 500 detections per image. Numbers: the difference.")
    subtitle = f"Same predictions scored two ways, {_split_text(inputs)}, {_interval_text(inputs.ref['bootstrap'])}"
    _finish(fig, title, subtitle, caption)
    return fig


def _cost_values(inputs):
    """{panel title: (values(run), unit, label format)} for the cost panels that have data."""
    minutes = lambda run: _num((inputs.infos.get(run) or {}).get("minutes"))  # noqa: E731
    speed = lambda run: _num((inputs.results[run].get("speed_ms_per_image") or {}).get("inference"))  # noqa: E731
    panels = {}
    if any(math.isfinite(minutes(r)) for r in inputs.runs):
        panels["Training time per run"] = (minutes, "minutes", lambda v: f"{v:,.0f} min" if v >= 10 else f"{v:.1f} min")
    if any(math.isfinite(speed(r)) for r in inputs.runs):
        panels["Inference time per image"] = (speed, "milliseconds", lambda v: f"{v:.1f} ms")
    return panels


def _devices(inputs, source):
    found = []
    for run in inputs.runs:
        device = (inputs.infos.get(run) or {}).get("device") if source == "train" else inputs.results[run].get("device")
        if device and device not in found:
            found.append(device)
    return found


def fig_cost(inputs):
    """F7: training minutes per run and inference milliseconds per image, as two separate charts."""
    panels = _cost_values(inputs)
    fig, axes = _figure(len(panels), squeeze=False)
    ratios, single = [], []
    for ax, (name, (values, unit, label_fmt)) in zip(axes[0], panels.items()):
        rows, right = _seed_rows(ax, inputs, 0.0, lambda run: (values(run), math.nan, math.nan), label_fmt)
        ax.set_yticks(rows, inputs.names)
        ax.set_ylim(rows[-1] - 0.6, 0.6)
        ax.set_xlim(0, right * 1.3 or 1)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        _horizontal(ax)
        ax.set_title(name, weight="bold", pad=10)
        ax.set_xlabel(unit)
        if len(inputs.groups) == 2:
            a, b = (_mean([values(r) for r in runs]) for _, runs in inputs.groups)
            comparable = len(_devices(inputs, "train" if name.startswith("Training") else "infer")) <= 1
            if _finite(a, b) and a > 0 and b > 0 and comparable:
                verb = "trains" if name.startswith("Training") else "infers"
                ratios.append(f"{verb} {b / a:.1f}× slower" if b >= a else f"{verb} {a / b:.1f}× faster")
        else:
            mean = _mean([values(r) for r in inputs.runs])
            single.append(f"{label_fmt(mean)} {'training per run' if unit == 'minutes' else 'per image'}")
    if ratios:
        title = f"{inputs.names[1]} {' and '.join(ratios)} than {inputs.names[0]}"
    elif single:
        title = f"{inputs.names[0]}: {', '.join(single)}"
    else:
        title = "Training and inference cost per run"
    notes = []
    train = _devices(inputs, "train")
    if len(train) == 1:
        notes.append(f"Training on {train[0]}.")
    elif train:
        notes.append(f"Training ran on different devices ({', '.join(train)}), so the times do not compare.")
    infer = _devices(inputs, "infer")
    if len(infer) == 1:
        notes.append(f"Inference timed by Ultralytics during validation on {infer[0]}; "
                     f"speeds compare only on one device.")
    elif infer:
        notes.append(f"Inference was timed on different devices ({', '.join(infer)}), so the speeds do not compare.")
    if inputs.max_seeds > 1:
        notes.append("Dots: runs (training seeds); bars: group means.")
    shown = {"Training time per run": "wall-clock training minutes per run",
             "Inference time per image": "Ultralytics' inference milliseconds per image"}
    subtitle = " and ".join(shown[name] for name in panels)
    subtitle = f"{subtitle[0].upper()}{subtitle[1:]}, {SPLIT_NAMES[inputs.split]} split"
    _finish(fig, title, subtitle, " ".join(notes) or None)
    return fig


# ---------------------------------------------------------------------------------------------
# Summary table


def summary_markdown(inputs, made, skipped):
    ref, boot = inputs.ref, inputs.ref["bootstrap"]
    split_name = SPLIT_NAMES[inputs.split]
    groups = " and ".join(f"{show(label)} ({', '.join(runs)})" for label, runs in inputs.groups)
    lines = [
        f"# Results on the {split_name} split",
        "",
        f"Groups: {groups}.",
        "",
        f"VisDrone-aware COCO AP from `src/visdrone_eval.py` (ignored regions treated as crowd regions, "
        f"up to 500 detections per image) on the {_split_text(inputs)}. Brackets give each run's "
        f"{_interval_text(boot)}, bootstrap seed {boot.get('seed', 'n/a')}. Group rows give the mean of the runs "
        f"and, after ±, the standard deviation between them.",
        "",
    ]
    for run in inputs.runs:
        other = inputs.results[run]
        if (other["n_images"], other["bootstrap"]["n"]) != (ref["n_images"], boot["n"]):
            lines += [f"Warning: {run} was evaluated on {other['n_images']} images with "
                      f"{other['bootstrap']['n']} resamples, unlike {inputs.runs[0]}.", ""]

    def row(cells):
        lines.append("| " + " | ".join(cells) + " |")

    def table(header, body):
        row(header)
        row(["---"] * len(header))
        for cells in body:
            row(cells)

    def group_row(label, runs, values, fmt=_fmt):
        """Mean ± SD over a group's runs, for a list of per-run value functions."""
        cells = []
        for value in values:
            vals = [value(r) for r in runs]
            mean, sd = _mean(vals), _sd(vals)
            cells.append(fmt(mean) + (f" ± {fmt(sd)}" if math.isfinite(sd) else ""))
        return [f"**{show(label)} mean of {_plural(len(runs), 'run')}**", *cells]

    metrics = INTERVAL_METRICS + [m for m in ref["metrics"] if m not in INTERVAL_METRICS]
    point = lambda m: lambda run: _metric(inputs.results[run], m)[0]  # noqa: E731
    lines += ["## Metrics per run", ""]
    body = []
    for label, runs in inputs.groups:
        for run in runs:
            cells = []
            for m in metrics:
                p, low, high = _metric(inputs.results[run], m)
                cells.append(_fmt(p) + (f" [{_fmt(low)}, {_fmt(high)}]" if _finite(low, high) else ""))
            body.append([run, *cells])
        body.append(group_row(label, runs, [point(m) for m in metrics]))
    table(["Run", *(LABELS.get(m, m) for m in metrics)], body)

    one_decimal = lambda v: f"{v:.1f}" if math.isfinite(v) else "n/a"  # noqa: E731
    extras = [  # (column, value of a run, format)
        ("Ultralytics mAP50-95", lambda r: _num(inputs.results[r].get("ultralytics_metrics", {}).get("mAP50-95")), _fmt),
        ("Ultralytics mAP50", lambda r: _num(inputs.results[r].get("ultralytics_metrics", {}).get("mAP50")), _fmt),
        ("Inference ms per image",
         lambda r: _num((inputs.results[r].get("speed_ms_per_image") or {}).get("inference")), one_decimal),
        ("Training minutes", lambda r: _num((inputs.infos.get(r) or {}).get("minutes")), one_decimal),
        ("Last-epoch Ultralytics val mAP50-95",
         lambda r: float(inputs.logs[r][TRAIN_MAP].iloc[-1]) if r in inputs.logs else math.nan, _fmt),
    ]
    lines += ["", "## Ultralytics' metrics, speed and training", "",
              "Ultralytics' built-in metrics ignore VisDrone's ignored regions; they are kept only for comparison.", ""]
    body = []
    for label, runs in inputs.groups:
        for run in runs:
            info = inputs.infos.get(run) or {}
            body.append([run, *(fmt(value(run)) for _, value, fmt in extras),
                         str(info.get("epochs", "n/a")), str(inputs.results[run].get("device", "n/a")),
                         f"`{inputs.results[run].get('weights', 'n/a')}`"])
        means = [group_row(label, runs, [value], fmt)[1] for _, value, fmt in extras]
        body.append([f"**{show(label)} mean of {_plural(len(runs), 'run')}**", *means, "", "", ""])
    table(["Run", *(name for name, *_ in extras), "Epochs", "Inference device", "Weights"], body)

    order, means = per_class_table(inputs)
    lines += ["", "## AP50-95 per class", "",
              "Point estimates on the full split; n/a means the split has no labelled object of that class.", ""]
    per_class = lambda run, c: _fmt(_num(inputs.results[run]["per_class_AP50-95"].get(c)))  # noqa: E731
    table(["Class", *inputs.runs, *(f"{n} mean" for n in inputs.names)],
          [[c, *(per_class(r, c) for r in inputs.runs), *(_fmt(means[label][c]) for label, _ in inputs.groups)]
           for c in order])

    if inputs.pairs:
        a, b = inputs.names
        comp = inputs.pairs[0][3]
        lines += ["", f"## Paired differences: {b} minus {a}", "",
                  f"Each seed pair compares the two groups' runs with the same training seed. Intervals: "
                  f"{_interval_text(comp, paired=True)}; each resample scores both runs on the same "
                  f"{comp.get('unit', 'image')}s. The last column is the share of resamples in which {b} scores higher.", ""]
        body = []
        for m in [m for m in INTERVAL_METRICS if any(m in c["diff"] for *_, c in inputs.pairs)]:
            for label, ra, rb, c in inputs.pairs:
                if m in c["diff"]:
                    d = c["diff"][m]
                    low, high = _num(d["ci"][0]), _num(d["ci"][1])
                    body.append([LABELS.get(m, m), f"{label} ({rb} − {ra})", _fmt(_num(d["estimate"]), signed=True),
                                 f"[{_fmt(low, signed=True)}, {_fmt(high, signed=True)}]",
                                 f"{100 * d['share_b_better']:.1f}%"])
        table(["Metric", "Seed pair", "Difference", f"{_level(comp)} interval", f"Share with {b} higher"], body)

        lines += ["", "### Mean over seed pairs", "",
                  "The spread between seed pairs shows how much the difference depends on the training seed.", ""]
        body = []
        for m in [m for m in INTERVAL_METRICS if any(m in c["diff"] for *_, c in inputs.pairs)]:
            diffs = [c["diff"][m] for *_, c in inputs.pairs if m in c["diff"]]
            ests = [_num(d["estimate"]) for d in diffs]
            above = sum(_num(d["ci"][0]) > 0 for d in diffs)
            below = sum(_num(d["ci"][1]) < 0 for d in diffs)
            body.append([LABELS.get(m, m), str(len(diffs)), _fmt(_mean(ests), signed=True), _fmt(_sd(ests)),
                         _fmt(min(ests), signed=True), _fmt(max(ests), signed=True), str(above), str(below)])
        table(["Metric", "Pairs", "Mean difference", "SD between pairs", "Min", "Max",
               "Intervals above zero", "Intervals below zero"], body)

    lines += ["", "## Figures", ""]
    lines += [f"- `{p.name}`" for p in made]
    lines += [f"- {key} not drawn: {why}" for key, why in skipped.items()]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------
# Command line


def read_inputs(groups, split, results_dir):
    """Load every input the report reads, printing a note for each optional input that is missing."""
    runs = [r for _, rs in groups for r in rs]
    results = {r: load_run(results_dir, r, split) for r in runs}
    logs, infos = {}, {}
    for r in runs:
        log, info = load_training(results_dir, r)
        if log is not None:
            logs[r] = log
        if info is not None:
            infos[r] = info
    if logs and len(logs) < len(runs):
        missing = [r for r in runs if r not in logs]
        print(f"Note: no training log for {', '.join(missing)}; F5 draws the other runs")
    pairs, left_out = [], []
    if len(groups) == 2:
        candidates, unpaired = seed_pairs(groups[0][1], groups[1][1])
        if unpaired:
            print(f"Note: no partner run in the other group for {', '.join(unpaired)}")
        for label, a, b in candidates:
            compare, why = load_compare(results_dir, a, b, split)
            if compare is None:
                print(f"Note: {label} left out of F4: {why}")
                left_out.append(label)
            else:
                pairs.append((label, a, b, compare))
    return Inputs(split, groups, results, logs, infos, pairs, left_out)


def build_report(inputs, out_dir):
    """Write every figure the inputs allow and summary.md; return the paths written."""
    has_ultralytics = any(_finite(_metric(inputs.results[r], "AP50-95")[0],
                                  _num(inputs.results[r].get("ultralytics_metrics", {}).get("mAP50-95")))
                          for r in inputs.runs)
    if len(inputs.groups) < 2:
        no_pairs = "comparison figure; needs two groups, got one"
    else:
        no_pairs = None if inputs.pairs else "no compare file for any seed pair"
    jobs = [
        ("F1", fig_headline, None),
        ("F2", fig_by_size, None),
        ("F3", fig_per_class, None),
        ("F4", fig_paired_difference, no_pairs),
        ("F5", fig_training, None if inputs.logs else "no training log (results/training/<run>/results.csv) for any run"),
        ("F6", fig_scoring, None if has_ultralytics else "no run has Ultralytics' mAP50-95"),
        ("F7", fig_cost, None if _cost_values(inputs) else "no training minutes (run.json) or inference speed for any run"),
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    made, skipped = [], {}
    for key, make, skip in jobs:
        path = out_dir / FIGURES[key]
        if skip:
            skipped[key] = skip
            print(f"{key} skipped: {skip}")
            if path.exists():
                path.unlink()
                print(f"   removed {path} left from an earlier call")
            continue
        with matplotlib.rc_context(STYLE):
            make(inputs).savefig(path, dpi=DPI)
        made.append(path)
        print(f"{key} written: {path}")
    summary = out_dir / "summary.md"
    summary.write_text(summary_markdown(inputs, made, skipped))
    print(f"Summary written: {summary}")
    return made + [summary]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", nargs="+", required=True, metavar="LABEL=RUN[,RUN...]",
                    help="one or two groups of runs; the first is blue, the second orange")
    ap.add_argument("--split", required=True, choices=sorted(SPLIT_NAMES))
    ap.add_argument("--results-dir", type=Path, default=REPO / "results")
    ap.add_argument("--out", type=Path, default=REPO / "figures")
    args = ap.parse_args(argv)
    try:
        groups = parse_groups(args.groups)
    except ValueError as e:
        ap.error(str(e))
    build_report(read_inputs(groups, args.split, args.results_dir), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
