"""Tests for src/report.py, run on the synthetic results in tests/fixtures/report.

The fixtures hold six runs (input sizes 640 and 1280, seeds 0 to 2), one compare file per seed
pair and a training log and run.json for each run. Class awning-tricycle has no value in any run.
"""

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import report  # noqa: E402

FIXTURES = REPO / "tests" / "fixtures" / "report"
RUNS_640 = ["img640-s0", "img640-s1", "img640-s2"]
RUNS_1280 = ["img1280-s0", "img1280-s1", "img1280-s2"]
TWO_GROUPS = [("640", RUNS_640), ("1280", RUNS_1280)]
ALL_FIGURES = set(report.FIGURES.values())


@pytest.fixture
def results(tmp_path):
    """A private copy of the fixtures that a test may change."""
    return Path(shutil.copytree(FIXTURES, tmp_path / "results"))


def build(results_dir, out, groups=TWO_GROUPS, split="val"):
    report.build_report(report.read_inputs(groups, split, results_dir), out)
    return {p.name for p in out.glob("*.png")}


@pytest.fixture(scope="module")
def two_groups(tmp_path_factory):
    out = tmp_path_factory.mktemp("two_groups")
    build(FIXTURES, out)
    return out


def test_two_groups_write_every_figure_and_the_summary(two_groups):
    assert {p.name for p in two_groups.glob("*.png")} == ALL_FIGURES
    assert (two_groups / "summary.md").exists()
    for name in ALL_FIGURES:
        with Image.open(two_groups / name) as image:
            assert image.size == (2000, 1120)  # 10 x 5.6 in at 200 dpi


def test_titles_state_the_finding(two_groups):
    inputs = report.read_inputs(TWO_GROUPS, "val", FIXTURES)
    assert report._headline_title(inputs) == "1280 px beats 640 px on AP50-95 for every seed: mean +0.048"
    one = report.read_inputs([("1280", RUNS_1280)], "val", FIXTURES)
    assert report._headline_title(one) == "1280 px scores 0.230 AP50-95, mean of 3 runs"


def test_summary_has_runs_group_means_and_paired_differences(two_groups):
    text = (two_groups / "summary.md").read_text()
    for run in RUNS_640 + RUNS_1280:
        assert f"| {run} |" in text
    assert "| **640 px mean of 3 runs** |" in text
    assert "| **1280 px mean of 3 runs** |" in text
    assert "95% scene-level bootstrap intervals (1,000 resamples)" in text
    assert "95% paired scene-level bootstrap intervals" in text
    assert "| AP50-95 | seed 0 (img1280-s0 − img640-s0) |" in text
    assert "Share with 1280 px higher" in text  # share_b_better is kept in the summary
    assert "### Mean over seed pairs" in text
    assert "| AP50-95 | 3 | +0.048 |" in text


def test_one_group_skips_only_the_comparison(results, tmp_path, capsys):
    made = build(results, tmp_path / "out", groups=[("1280", RUNS_1280)])
    assert made == ALL_FIGURES - {report.FIGURES["F4"]}
    assert "F4 skipped: comparison figure; needs two groups, got one" in capsys.readouterr().out
    summary = (tmp_path / "out" / "summary.md").read_text()
    assert "Paired differences" not in summary
    assert "- F4 not drawn: comparison figure; needs two groups, got one" in summary


def test_a_single_run_still_reports(results, tmp_path):
    groups = report.parse_groups(["img640-s0"])
    assert groups == [("img640-s0", ["img640-s0"])]
    made = build(results, tmp_path / "out", groups=groups)
    assert made == ALL_FIGURES - {report.FIGURES["F4"]}


def test_missing_compare_files_skip_only_the_comparison(results, tmp_path, capsys):
    for path in results.glob("compare__*.json"):
        path.unlink()
    made = build(results, tmp_path / "out")
    assert made == ALL_FIGURES - {report.FIGURES["F4"]}
    out = capsys.readouterr().out
    assert "Note: seed 0 left out of F4: no " in out
    assert "F4 skipped: no compare file for any seed pair" in out


def test_one_missing_compare_file_leaves_the_other_pairs(results, tmp_path, capsys):
    (results / "compare__img640-s1__img1280-s1__val.json").unlink()
    inputs = report.read_inputs(TWO_GROUPS, "val", results)
    assert [label for label, *_ in inputs.pairs] == ["seed 0", "seed 2"]
    assert inputs.left_out == ["seed 1"]
    assert "Note: seed 1 left out of F4" in capsys.readouterr().out
    assert report._headline_title(inputs).startswith("1280 px beats 640 px on AP50-95 for every seed compared")
    made = build(results, tmp_path / "out")
    assert made == ALL_FIGURES


def test_reversed_group_order_names_the_fix(results, capsys):
    report.read_inputs(list(reversed(TWO_GROUPS)), "val", results)
    assert "swap the order of --groups" in capsys.readouterr().out


def test_missing_training_logs_skip_only_the_training_curves(results, tmp_path, capsys):
    for run in RUNS_640 + RUNS_1280:
        (results / "training" / run / "results.csv").unlink()
    made = build(results, tmp_path / "out")
    assert made == ALL_FIGURES - {report.FIGURES["F5"]}
    assert "F5 skipped: no training log" in capsys.readouterr().out
    inputs = report.read_inputs(TWO_GROUPS, "val", results)
    assert list(report._cost_values(inputs)) == ["Training time per run", "Inference time per image"]


def test_missing_training_folder_keeps_the_inference_cost(results, tmp_path):
    shutil.rmtree(results / "training")
    made = build(results, tmp_path / "out")
    assert made == ALL_FIGURES - {report.FIGURES["F5"]}
    inputs = report.read_inputs(TWO_GROUPS, "val", results)
    assert list(report._cost_values(inputs)) == ["Inference time per image"]


def test_a_later_one_group_call_removes_a_stale_comparison(results, tmp_path, capsys):
    out = tmp_path / "out"
    assert report.FIGURES["F4"] in build(results, out)
    made = build(results, out, groups=[("640", RUNS_640)])
    assert report.FIGURES["F4"] not in made
    assert "removed" in capsys.readouterr().out


def test_a_null_per_class_value_is_missing_not_zero(two_groups):
    inputs = report.read_inputs(TWO_GROUPS, "val", FIXTURES)
    order, means = report.per_class_table(inputs)
    assert order[-1] == "awning-tricycle"
    assert all(math.isnan(means[label]["awning-tricycle"]) for label, _ in TWO_GROUPS)
    assert means["640"]["car"] == pytest.approx((0.412 + 0.416 + 0.409) / 3, abs=1e-3)
    row = "| awning-tricycle | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |"
    assert row in (two_groups / "summary.md").read_text()


def test_seed_pairs_match_by_seed_then_by_position():
    pairs, unpaired = report.seed_pairs(["a-s0", "a-s1", "a-s2"], ["b-s2", "b-s0"])
    assert pairs == [("seed 0", "a-s0", "b-s0"), ("seed 2", "a-s2", "b-s2")]
    assert unpaired == ["a-s1"]
    pairs, unpaired = report.seed_pairs(["small", "x"], ["large"])
    assert pairs == [("pair 1", "small", "large")]
    assert unpaired == ["x"]


def test_parse_groups_rejects_bad_specs():
    assert report.parse_groups(["640=a,b", "1280=c"]) == [("640", ["a", "b"]), ("1280", ["c"])]
    for specs in (["a", "b", "c"], ["640="], ["640=a", "1280=a"], ["640=a", "640=b"]):
        with pytest.raises(ValueError):
            report.parse_groups(specs)


def test_a_compare_file_for_other_runs_is_rejected(results):
    path = results / "compare__img640-s0__img1280-s0__val.json"
    data = json.loads(path.read_text())
    data["run_a"] = "img640-s1"
    path.write_text(json.dumps(data))
    with pytest.raises(SystemExit, match="holds"):
        report.read_inputs(TWO_GROUPS, "val", results)


def test_a_missing_results_file_stops_with_a_message(results):
    (results / "img640-s2__val.json").unlink()
    with pytest.raises(SystemExit, match="evaluate run img640-s2"):
        report.read_inputs(TWO_GROUPS, "val", results)


def test_command_line(results, tmp_path):
    out = tmp_path / "figures"
    done = subprocess.run(
        [sys.executable, str(REPO / "src" / "report.py"), "--groups", "640=" + ",".join(RUNS_640),
         "1280=" + ",".join(RUNS_1280), "--split", "val", "--results-dir", str(results), "--out", str(out)],
        capture_output=True, text=True, timeout=300,
    )
    assert done.returncode == 0, done.stderr
    assert {p.name for p in out.glob("*.png")} == ALL_FIGURES
    assert (out / "summary.md").exists()
    bad = subprocess.run([sys.executable, str(REPO / "src" / "report.py"), "--groups", "a", "b", "c",
                          "--split", "val"], capture_output=True, text=True, timeout=60)
    assert bad.returncode == 2 and "one or two groups" in bad.stderr
