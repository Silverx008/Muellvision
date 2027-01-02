import zipfile

from mv.import_runs import import_runs


def test_import_runs_keeps_finished_and_replaces_interrupted(tmp_path):
    z = tmp_path / "k.zip"
    with zipfile.ZipFile(z, "w") as f:
        for run in ("v1_a_f0", "v1_a_f1", "v1_a_f2"):
            f.writestr(f"detect/{run}/weights/best.pt", "new")
            if run != "v1_a_f2":
                f.writestr(f"detect/{run}/FINISHED", "")
        f.writestr("experiments.csv", "run,mAP50\nv1_a_f0,0.1\nv1_a_f1,0.2\n")
    runs = tmp_path / "runs"
    for run in ("v1_a_f0", "v1_a_f1"):
        (runs / "detect" / run / "weights").mkdir(parents=True)
        (runs / "detect" / run / "weights" / "best.pt").write_text("old")
    (runs / "detect" / "v1_a_f0" / "FINISHED").touch()
    out = import_runs(z, runs)
    assert out == {"v1_a_f0": "already there, kept", "v1_a_f1": "imported", "v1_a_f2": "not finished, skipped"}
    assert (runs / "detect/v1_a_f0/weights/best.pt").read_text() == "old"
    assert (runs / "detect/v1_a_f1/weights/best.pt").read_text() == "new"
    assert (runs / "detect/v1_a_f1/FINISHED").exists() and not (runs / "detect/v1_a_f2").exists()
    assert (runs / "interrupted/v1_a_f1/weights/best.pt").read_text() == "old"
    log = (runs / "experiments.csv").read_text()
    assert "v1_a_f1" in log and "v1_a_f0" not in log
