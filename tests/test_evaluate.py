"""The results files evaluate.py writes, checked against docs/results_format.md, and the test-dev guard."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import bootstrap as bs
import evaluate as ev
import visdrone_eval as ve

CONTRACT = Path(__file__).resolve().parents[1] / "docs" / "results_format.md"


def contract_examples():
    """The JSON examples in the contract: the one-model file, then the comparison file."""
    blocks = re.findall(r"```json\n(.*?)```", CONTRACT.read_text(encoding="utf-8"), flags=re.S)
    assert len(blocks) == 2
    return [json.loads(b) for b in blocks]


def assert_same_layout(ours, contract, where="record"):
    """Same keys at every level and same list lengths; leaf values may differ."""
    if isinstance(contract, dict):
        assert isinstance(ours, dict), where
        assert set(ours) == set(contract), f"{where}: keys differ by {sorted(set(ours) ^ set(contract))}"
        for key in contract:
            assert_same_layout(ours[key], contract[key], f"{where}.{key}")
    elif isinstance(contract, list):
        assert isinstance(ours, list) and len(ours) == len(contract), where
    else:
        assert not isinstance(ours, (dict, list)), where


def test_results_file_has_exactly_the_contract_keys(tmp_path):
    ours = {m: 0.1 for m in bs.METRICS}
    ours["AR@500"] = 0.3
    ours["per_class_AP50-95"] = {name: 0.2 for name in ve.CLASS_NAMES}
    ours["per_class_AP50-95"]["bus"] = float("nan")  # no labelled bus in the split
    record = ev.build_results(
        run="img640", split="val", weights="runs/img640/weights/last.pt", imgsz=640, n_images=548,
        ours=ours, ultralytics_metrics={"mAP50-95": 0.15, "mAP50": 0.3},
        speed={"preprocess": 0.4, "inference": 9.0, "postprocess": 1.2, "loss": 0.0}, device="cpu",
        ci={m: [0.05, 0.15] for m in bs.METRICS}, n=1000, seed=0, level=0.95, n_units=76,
        predictions="runs/eval/img640__val/predictions.json",
    )
    path = tmp_path / "img640__val.json"
    ev.write_json(path, record)
    written = json.loads(path.read_text())
    assert_same_layout(written, contract_examples()[0])
    assert written["per_class_AP50-95"]["bus"] is None
    assert written["metrics"]["AP50-95"] == 0.1 and written["bootstrap"]["ci"]["AP50"] == [0.05, 0.15]
    assert written["bootstrap"]["unit"] == "scene" and written["bootstrap"]["n_units"] == 76


def test_compare_file_has_exactly_the_contract_keys(tmp_path):
    diff = {m: {"estimate": 0.01, "ci": [-0.01, 0.03], "share_b_better": 0.8} for m in bs.METRICS}
    record = ev.build_compare("img640", "img1280", "val", 1000, 0, 0.95, 76, diff)
    path = tmp_path / "compare__img640__img1280__val.json"
    ev.write_json(path, record)
    written = json.loads(path.read_text())
    assert_same_layout(written, contract_examples()[1])
    assert written["unit"] == "scene" and written["n_units"] == 76


def test_scene_ids_follow_the_evaluated_image_order():
    imgs = {
        1: {"file_name": "0000001_02999_d_0000005.jpg"},
        2: {"file_name": "0000001_03499_d_0000006.jpg"},
        3: {"file_name": "0000022_00500_d_0000005.jpg"},
    }
    E = SimpleNamespace(cocoGt=SimpleNamespace(imgs=imgs), params=SimpleNamespace(imgIds=[3, 1, 2]))
    assert ev.scene_ids(E) == ["0000022", "0000001", "0000001"]


class ReachedPrediction(Exception):
    pass


@pytest.fixture
def guarded(tmp_path, monkeypatch):
    """evaluate.py with results in a temporary folder and prediction replaced by a marker."""
    monkeypatch.setattr(ev, "RESULTS", tmp_path)
    monkeypatch.setattr(ev, "resolve_settings", lambda args: (Path("last.pt"), 640))

    def predict(*args, **kwargs):
        raise ReachedPrediction

    monkeypatch.setattr(ev, "predict", predict)
    return tmp_path


def test_test_split_requires_final(guarded):
    with pytest.raises(SystemExit, match="--final"):
        ev.main(["run", "--run", "img640", "--split", "test"])


def test_test_split_refuses_an_existing_results_file(guarded):
    (guarded / "img640__test.json").write_text("{}")
    with pytest.raises(SystemExit, match="already exists"):
        ev.main(["run", "--run", "img640", "--split", "test", "--final"])


def test_guard_lets_a_first_final_test_evaluation_and_val_through(guarded):
    with pytest.raises(ReachedPrediction):
        ev.main(["run", "--run", "img640", "--split", "test", "--final"])
    (guarded / "img640__val.json").write_text("{}")  # val may be rescored freely
    with pytest.raises(ReachedPrediction):
        ev.main(["run", "--run", "img640", "--split", "val"])


def test_exclusive_write_never_replaces_a_file(tmp_path):
    path = tmp_path / "img640__test.json"
    ev.write_json(path, {"run": "img640"}, exclusive=True)
    with pytest.raises(FileExistsError):
        ev.write_json(path, {"run": "img640"}, exclusive=True)
