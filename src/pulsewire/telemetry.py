"""Benchmark telemetry loader and speculative K-sweep reader."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List


def load_benchmark_csv(csv_path: str | Path) -> List[Dict[str, Any]]:
    """Load 9-stage T4 inference benchmark metrics from CSV."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Benchmark CSV not found: {path}")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    parsed: List[Dict[str, Any]] = []
    for r in rows:
        parsed.append({
            "stage": r["Stage"],
            "mean_latency_s": float(r["Mean Latency (s)"]),
            "median_latency_s": float(r["Median Latency (s)"]),
            "p99_latency_s": float(r["P99 Latency (s)"]),
            "throughput_tps": float(r["Throughput (tokens/s)"]),
            "rouge1": float(r["ROUGE-1"]),
            "rouge2": float(r["ROUGE-2"]),
            "rougel": float(r["ROUGE-L"]),
            "model_mem_mb": float(r["Model Memory (MB)"]),
            "peak_vram_mb": float(r["Peak VRAM (MB)"]),
            "per_gpu_mem_mb": float(r["Model Memory (MB)"]),
        })
    return parsed


def load_k_sweep(json_path: str | Path) -> List[Dict[str, Any]]:
    """Load speculative decoding draft-length K-sweep telemetry."""
    return json.loads(Path(json_path).read_text(encoding="utf-8"))
