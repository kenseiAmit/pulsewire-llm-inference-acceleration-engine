import json
from pathlib import Path
import pytest
from pulsewire.cli import main
from pulsewire.telemetry import load_benchmark_csv, load_k_sweep

ROOT = Path(__file__).resolve().parents[1]


def test_load_9stage_benchmark_and_ksweep():
    rows = load_benchmark_csv(ROOT / "benchmarks/benchmark_summary.csv")
    assert len(rows) == 9
    assert any(r["stage"] == "Tensor Parallelism (4-GPU Sim)" and r["throughput_tps"] == pytest.approx(94.11) for r in rows)
    ksweep = load_k_sweep(ROOT / "benchmarks/k_sweep.json")
    assert len(ksweep) == 3
    assert ksweep[0]["Throughput (tokens/s)"] == pytest.approx(24.56)


def test_cli_entrypoints(capsys):
    assert main(["report", "--csv", str(ROOT / "benchmarks/benchmark_summary.csv")]) == 0
    assert "Tensor Parallelism" in capsys.readouterr().out
    assert main(["device-map", "--layers", "16", "--gpus", "4"]) == 0
    assert json.loads(capsys.readouterr().out)["model.layers.8"] == 2
