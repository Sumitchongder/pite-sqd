import math

from pitesqd.benchmark import BenchConfig, expand_grid, run_benchmark, setting_label, shots_to_target


def test_expand_grid():
    g = expand_grid({"kind": "pite", "x_units": [1, 2], "steps": [1, 2], "centre": "ccsd"})
    assert len(g) == 4 and all(d["centre"] == "ccsd" for d in g)
    assert setting_label(g[0]).startswith("pite,")


def test_shots_to_target():
    assert math.isclose(shots_to_target([10, 100, 1000], [1.0, 0.1, 0.01], 0.1), 100)
    assert math.isclose(shots_to_target([10, 100], [1.0, 0.01], 0.1), 10 ** 1.5)
    assert math.isinf(shots_to_target([10, 100], [1.0, 0.5], 0.1))
    assert shots_to_target([10, 100, 1000], [1.0, 0.05, 0.2], 0.1) < 100  # monotone envelope


def test_run_benchmark_small(hub4, tmp_path):
    cfg = BenchConfig(shots=[20, 60], select_seeds=1, eval_seeds=2, targets_mha=[10.0], primary_target_mha=10.0,
                      families={"LUCJ": [{"kind": "lucj", "n_reps": 1, "pairs": "all"}],
                                "PITE": [{"kind": "pite", "base": "hf", "x_units": [1, 2], "centre": "ccsd"}]})
    res = run_benchmark(hub4, cfg, tmp_path, workers=1)
    assert set(res["curves"]) == {"LUCJ", "PITE"} and res["kill_test"] is not None
    assert (tmp_path / "runs.csv").exists()


def test_run_benchmark_resumes_from_checkpoint(hub4, tmp_path):
    cfg = BenchConfig(shots=[20, 60], select_seeds=1, eval_seeds=2, targets_mha=[10.0], primary_target_mha=10.0,
                      families={"LUCJ": [{"kind": "lucj", "n_reps": 1, "pairs": "all"}],
                                "PITE": [{"kind": "pite", "base": "hf", "x_units": [1, 2], "centre": "ccsd"}]})
    first = run_benchmark(hub4, cfg, tmp_path, workers=1)
    lines = (tmp_path / "partial.jsonl").read_text().splitlines()
    (tmp_path / "partial.jsonl").write_text("\n".join(lines[:2]) + "\n")  # pretend the job died after 2 settings
    second = run_benchmark(hub4, cfg, tmp_path, workers=1)
    assert first["shots_to_target"] == second["shots_to_target"]
    assert len((tmp_path / "partial.jsonl").read_text().splitlines()) == 3
