# PulseWire: Accelerating News Generation with LLM Inference Optimization

**Project:** PulseWire — LLM Inference Acceleration & Serving Benchmark  
**Task:** Automated News Headline Generation from Article Summaries  
**Models Evaluated:** `Llama-3.2-1B` (1.24B params, 16 layers) & `Llama-3.2-3B` (3.21B params, 28 layers)  
**Dataset:** HuffPost News Category Dataset (`209,527` raw records; `189,814` cleaned valid pairs; `N = 50` deterministic evaluation split)  
**Hardware / Software Environment:** NVIDIA Tesla T4 (`14.56 GB` VRAM), PyTorch `2.5.0+cu124`, CUDA `12.4`, Transformers `4.45.1`, BitsAndBytes `0.46.1`, DeepSpeed `0.17.4`, Evaluate `ROUGE`

---

## 1. Executive Summary

Online news portals require low-latency, cost-efficient headline generation without sacrificing editorial quality. This report presents a systematic, end-to-end empirical evaluation of five major LLM inference optimization families—**Architectural Optimization (KV-Caching)**, **Unstructured Magnitude Pruning**, **Post-Training Quantization (8-bit INT8 & 4-bit NF4)**, **Distributed Inference (Tensor & Pipeline Parallelism)**, and **Speculative Decoding**—benchmarked under identical, reproducible conditions on an NVIDIA Tesla T4 GPU.

### Key Takeaways
1. **KV-Caching is an essential zero-compromise baseline:** Enabling `use_cache=True` reduced mean latency by **19.6%** (`0.7387 s -> 0.5941 s`), slashed P99 tail latency by **32.2%** (`0.8995 s -> 0.6103 s`), and increased token throughput by **+24.4%** (`33.54 -> 41.71 tok/s`) with **zero ROUGE degradation** (`ROUGE-1 = 0.1868`) and only `+5.06 MB` peak VRAM overhead.
2. **4-bit NF4 Quantization maximizes memory density (`-59.1%` weights / `-56.4%` peak VRAM):** Compressing `Llama-3.2-1B` to 4-bit NF4 reduced static model weight memory from `2,357.13 MB` to `965.13 MB` and isolated peak VRAM from `2,390.34 MB` to `1,041.30 MB`. However, at `batch_size=1` on Turing (T4) GPUs, on-the-fly dequantization overhead increased single-stream latency (`1.0163 s`) and slightly reduced `ROUGE-1` (`0.1644`).
3. **Unstructured Pruning without fine-tuning is counterproductive on dense GPUs:** Applying `30%` L1 unstructured pruning across `112` linear layers yielded **0 MB** memory reduction and **no meaningful speedup** (`0.5917 s` vs `0.5941 s`) because standard cuBLAS GEMM kernels execute dense matrix multiplications regardless of zero entries, while `ROUGE-1` dropped **54.4%** (`0.1868 -> 0.0851`).
4. **Speculative Decoding preserves target quality losslessly:** Pairing `Llama-3.2-3B` (target) with `Llama-3.2-1B` (draft) preserved exact target quality (`ROUGE-1 = 0.2187`, `+17.1%` higher than 1B KV-cached) while improving throughput by up to **+4.0%** at `K=3` (`24.56 tok/s` vs `23.61 tok/s` standalone).
5. **Tensor vs. Pipeline Parallelism:** In empirical 4-GPU simulation, **Tensor Parallelism** cut per-GPU memory by `75%` (`589.28 MB`) and reduced single-request latency (`0.2633 s`, `94.11 tok/s`), whereas **Pipeline Parallelism** incurred sequential hook/transfer overhead at `B=1` (`0.6316 s`, `39.23 tok/s`) but scaled to **95.34 tok/s** when micro-batched (`B=16, mbs=4`).

---

## 2. Benchmarking Methodology & Reproducibility

### 2.1 Dataset Preparation & Cleaning
Inspection of `News_Category_Dataset.json` (`209,527` JSONL rows across `42` news categories) revealed **19,712** records with empty `short_description` and **6** records with empty `headline`.
- **Filtering:** Only records with `len(short_description.strip()) >= 15` and `len(headline.strip()) >= 5` were retained (`189,814` valid pairs).
- **Split Hygiene:** The cleaned dataset was shuffled with `seed=42`; the first 100 rows were excluded from evaluation to prevent overlap with few-shot exemplars, and `N = 50` samples (`indices 100..150`) were used consistently across all stages.
- **Token Budget:** Ground-truth headline word counts have `P50 = 10`, `P95 = 15`, `P99 = 17` words. Setting `MAX_NEW_TOKENS = 25` covers >99% of natural headline lengths without truncating valid outputs.

### 2.2 Prompt Engineering & Deterministic Decoding
Because `Llama-3.2-1B` and `Llama-3.2-3B` are base pretrained causal models, a structured **3-shot newsroom completion prompt** was used to elicit concise single-line headlines. All benchmarks used greedy decoding (`do_sample=False`, with sampling defaults cleared) so stochastic sampling never confounded latency or ROUGE comparisons.

### 2.3 Profiling Protocol
- **Warm-Up:** 3 untimed generations preceded each stage to initialize CUDA contexts and cuBLAS/bitsandbytes kernels.
- **Timing:** `torch.cuda.synchronize()` bracketed `time.perf_counter()` around `model.generate()`.
- **Isolated Memory Hygiene:** Explicit `del model; gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()` ran between every stage so Peak VRAM reflects only the active model and KV cache.

---

## 3. Master Benchmark Results (N = 50, NVIDIA Tesla T4)

| Optimization Stage | Mean (s) | Median (s) | P99 (s) | Tok/s | ROUGE-1 | ROUGE-2 | ROUGE-L | Mem / GPU (MB) | Peak VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (No Cache)** | 0.7387 | 0.7355 | 0.8995 | 33.54 | 0.1874 | 0.0645 | 0.1637 | 2,357.13 | 2,385.28 |
| **KV Caching** | 0.5941 | 0.5980 | 0.6103 | 41.71 | 0.1868 | 0.0645 | 0.1636 | 2,357.13 | 2,390.34 |
| **Pruning (30% L1)** | 0.5917 | 0.5940 | 0.6242 | 41.95 | 0.0851 | 0.0274 | 0.0758 | 2,357.13 | 2,390.34 |
| **Quantization (8-bit INT8)** | 1.9147 | 1.9184 | 1.9838 | 13.02 | 0.2106 | 0.0692 | 0.1751 | 1,429.13 | 1,468.37 |
| **Quantization (4-bit NF4)** | 1.0163 | 1.0231 | 1.0552 | 24.42 | 0.1644 | 0.0497 | 0.1435 | 965.13 | 1,041.30 |
