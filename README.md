<div align="center">

<img src="assets/hero-banner.svg" alt="PulseWire Hero Banner" width="100%" />

<p>
  <a href="https://github.com/kenseiAmit/pulsewire-llm-inference-acceleration-engine/actions/workflows/ci.yml">
    <img src="https://github.com/kenseiAmit/pulsewire-llm-inference-acceleration-engine/actions/workflows/ci.yml/badge.svg" alt="CI Status" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Llama--3.2-1B%20%26%203B%20Acceleration-06B6D4" alt="Llama 3.2" />
  <img src="https://img.shields.io/badge/License-MIT-10B981" alt="MIT License" />
</p>

</div>

## Architecture Blueprint

![PulseWire Architecture Blueprint](docs/images/architecture_blueprint.png)

## Overview

**PulseWire** benchmarks five major LLM inference acceleration techniques (`Llama-3.2-1B` & `Llama-3.2-3B` on NVIDIA Tesla T4, `N=50` HuffPost news summarization): **GQA KV-Caching**, **`lm_head`-safe L1 Unstructured Pruning**, **`bitsandbytes` 8-bit INT8 & 4-bit NF4 Quantization**, **4-GPU Tensor & Pipeline Parallelism**, and **Lossless Speculative Decoding (`3B + 1B`)**.

## Verified 9-Stage Benchmark Telemetry

| Optimization Stage | Mean Latency | P99 Latency | Throughput | ROUGE-1 | Static / Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (No Cache) | `0.7387 s` | `0.8995 s` | `33.54 tok/s` | `0.1874` | `2,357.1 / 2,385.3 MB` |
| **KV Caching (`use_cache=True`)** | **`0.5941 s`** | **`0.6103 s (-32.2%)`** | **`41.71 tok/s`** | **`0.1868`** | `2,357.1 / 2,390.3 MB` |
| Pruning (`30%` L1 Unstructured) | `0.5917 s` | `0.6242 s` | `41.95 tok/s` | `0.0851` | `2,357.1 / 2,390.3 MB` |
| Quantization (`8-bit LLM.int8()`) | `1.9147 s` | `1.9838 s` | `13.02 tok/s` | `0.2106` | `1,429.1 / 1,468.4 MB` |
| **Quantization (`4-bit NF4`)** | `1.0163 s` | `1.0552 s` | `24.42 tok/s` | `0.1644` | **`965.1 / 1,041.3 MB (-56.4%)`** |
| **Tensor Parallelism (`4-GPU Sim`)** | **`0.2633 s`** | **`0.2704 s`** | **`94.11 tok/s`** | `0.1868` | **`589.3 / 597.6 MB (-75%)`** |
| Pipeline Parallelism (`4-GPU, B=1`) | `0.6316 s` | `0.6467 s` | `39.23 tok/s` (`95.34` @ `B=16`) | `0.1868` | `589.3 / 597.6 MB` |
| Target Only (`Llama-3.2-3B`) | `1.0590 s` | `1.0888 s` | `23.61 tok/s` | `0.2187` | `6,127.8 / 6,184.6 MB` |
| **Speculative (`3B + 1B Draft`)** | `1.0475 s` | `1.2783 s` | `23.87 tok/s` (`24.56` @ `K=3`) | **`0.2187`** | `6,127.8 / 8,561.1 MB` |

<p align="center">
  <img src="assets/live-demo.svg" alt="PulseWire CLI Trace" width="92%" />
</p>

## Empirical Benchmark Charts

| Latency Comparison | Throughput Comparison |
| :---: | :---: |
| ![Latency](docs/images/charts/fig1_latency_comparison.png) | ![Throughput](docs/images/charts/fig2_throughput_comparison.png) |
| **Stage-Isolated Weight & Peak VRAM** | **ROUGE Quality Retention** |
| ![Memory](docs/images/charts/fig3_memory_footprint.png) | ![ROUGE](docs/images/charts/fig4_rouge_quality.png) |

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
pulsewire report
```
