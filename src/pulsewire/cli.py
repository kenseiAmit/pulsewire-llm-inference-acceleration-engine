"""CLI entrypoint for PulseWire benchmarks and multi-GPU pipeline inspection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from pulsewire.parallelism import build_explicit_pipeline_device_map, simulate_parallel_stage
from pulsewire.telemetry import load_benchmark_csv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pulsewire", description="PulseWire LLM Inference Acceleration CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_rep = sub.add_parser("report", help="Print verified 9-stage T4 LLM inference telemetry")
    p_rep.add_argument("--csv", default="benchmarks/benchmark_summary.csv")

    p_map = sub.add_parser("device-map", help="Emit contiguous pipeline-parallel device map")
    p_map.add_argument("--layers", type=int, default=16)
    p_map.add_argument("--gpus", type=int, default=4)

    p_sim = sub.add_parser("simulate-parallel", help="Simulate 4-GPU TP vs micro-batched PP")
    p_sim.add_argument("--mode", choices=["tp", "pp"], default="tp")
    p_sim.add_argument("--batch-size", type=int, default=1)
    p_sim.add_argument("--microbatches", type=int, default=1)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "report":
        for row in load_benchmark_csv(Path(args.csv)):
            print(f"{row['stage']:<34} | {row['mean_latency_s']:>6.4f}s | {row['throughput_tps']:>5.2f} tok/s | R1={row['rouge1']:.4f} | Mem={row['per_gpu_mem_mb']:>7.2f} MB")
        return 0
    if args.command == "device-map":
        print(json.dumps(build_explicit_pipeline_device_map(args.layers, args.gpus), indent=2))
        return 0
    if args.command == "simulate-parallel":
        res = simulate_parallel_stage(0.5859, 2357.13, mode=args.mode, batch_size=args.batch_size, microbatches=args.microbatches)
        print(json.dumps(res, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
