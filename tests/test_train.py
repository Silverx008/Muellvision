"""A run cut off by a Colab disconnect must be resumed, never counted as finished."""

import csv
import sys
import types

import pytest

from mv import explog
from mv.paths import CONFIGS
from mv.train import is_finished, train

CFG = CONFIGS / "train" / "smoke.yaml"


@pytest.fixture
def calls(monkeypatch, tmp_path):
    """Fake ultralytics: writes the files of one epoch, and stops halfway while calls.crash is True."""
    monkeypatch.setenv("MV_RUNS", str(tmp_path / "runs"))
    weights = tmp_path / "runs" / "detect" / "r" / "weights"
    log = types.SimpleNamespace(crash=False, train=[])

    class YOLO:
        def __init__(self, w):
            self.w = w

        def train(self, **kw):
            log.train.append(kw)
            weights.mkdir(parents=True, exist_ok=True)
            for f in (weights / "best.pt", weights / "last.pt", weights.parent / "results.csv"):
                f.write_text("x")
            if log.crash:
                raise KeyboardInterrupt

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=YOLO, __version__="0"))
    return log


def test_interrupted_run_is_resumed(calls, tmp_path):
    calls.crash = True
    with pytest.raises(KeyboardInterrupt):
        train("yolo26n", tmp_path / "d.yaml", CFG, "r", resume=True)
    assert not is_finished("r")
    calls.crash = False
    train("yolo26n", tmp_path / "d.yaml", CFG, "r", resume=True)
    assert calls.train[-1] == {"resume": True}
    assert is_finished("r")


def test_finished_run_is_not_trained_again(calls, tmp_path):
    train("yolo26n", tmp_path / "d.yaml", CFG, "r", resume=True)
    train("yolo26n", tmp_path / "d.yaml", CFG, "r", resume=True)
    assert len(calls.train) == 1


def test_log_row_is_also_kept_next_to_the_runs(monkeypatch, tmp_path):
    monkeypatch.setenv("MV_RUNS", str(tmp_path / "runs"))
    explog.append({"run": "r", "fold": 0}, path=tmp_path / "experiments.csv")
    for p in (tmp_path / "experiments.csv", tmp_path / "runs" / "experiments.csv"):
        assert [r["run"] for r in csv.DictReader(open(p))] == ["r"]
