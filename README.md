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
