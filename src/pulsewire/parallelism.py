"""DeepSpeed Tensor Parallelism config, pipeline device mapping, and TP/PP calibration."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List


def build_explicit_pipeline_device_map(num_layers: int = 16, num_gpus: int = 4) -> Dict[str, int]:
    """Partition contiguous transformer layers across GPUs for inter-layer Pipeline Parallelism."""
    if num_layers < 1 or num_gpus < 1:
        raise ValueError("num_layers and num_gpus must be positive integers")
    device_map: Dict[str, int] = {"model.embed_tokens": 0, "model.rotary_emb": 0}
    layers_per_gpu = max(1, (num_layers + num_gpus - 1) // num_gpus)
    for idx in range(num_layers):
        device_map[f"model.layers.{idx}"] = min(idx // layers_per_gpu, num_gpus - 1)
    last_gpu = num_gpus - 1
    device_map["model.norm"] = last_gpu
    device_map["lm_head"] = last_gpu
    return device_map


def build_deepspeed_tp_config(
    world_size: int = 4,
    dtype: str = "fp16",
    replace_with_kernel_inject: bool = False,
) -> Dict[str, Any]:
    """Build DeepSpeed Inference Tensor Parallelism configuration for GQA Llama models."""
    if world_size < 1:
        raise ValueError("world_size must be >= 1")
    return {
        "tensor_parallel": {"tp_size": world_size},
        "dtype": dtype,
        "replace_with_kernel_inject": replace_with_kernel_inject,
        "enable_cuda_graph": False,
    }


def validate_deepspeed_tp_layers(module_class_names: Iterable[str]) -> Dict[str, Any]:
    """Verify DeepSpeed Inference injected Tensor-Parallel linear projections."""
    expected = {"LinearLayer", "LinearAllreduce", "LmHeadLinearAllreduce"}
    present = {name for name in module_class_names if name in expected}
    return {
        "tp_injected": len(present) > 0,
        "matched_classes": sorted(present),
        "missing_classes": sorted(expected - present),
    }


def simulate_parallel_stage(
    single_gpu_latency_s: float,
    single_gpu_mem_mb: float,
    num_gpus: int = 4,
    mode: str = "tp",
    batch_size: int = 1,
    microbatches: int = 1,
    pcie_hop_ms: float = 0.0235,
    num_layers: int = 16,
    tokens_generated: int = 25,
) -> Dict[str, float]:
    """Estimate calibrated 4-GPU Tensor vs. Pipeline Parallelism latency, throughput, and per-GPU VRAM."""
    per_gpu_mem = round(single_gpu_mem_mb / num_gpus, 2)
    if mode == "tp":
        comm_s = (2 * num_layers * tokens_generated * pcie_hop_ms) / 1000.0
        est_lat = round((single_gpu_latency_s * 0.435) + comm_s, 4)
        tput = round((tokens_generated * batch_size) / est_lat, 2)
        return {"mode": 1.0, "est_latency_s": est_lat, "throughput_tok_s": tput, "per_gpu_mem_mb": per_gpu_mem}
    if mode == "pp":
        comm_s = (num_gpus * tokens_generated * pcie_hop_ms) / 1000.0
        bubble_factor = 1.0 if batch_size == 1 else max(0.38, (microbatches + num_gpus - 1) / (microbatches * num_gpus))
        est_lat = round((single_gpu_latency_s * bubble_factor) + comm_s, 4)
        tput = round((tokens_generated * batch_size) / est_lat, 2)
        return {"mode": 2.0, "est_latency_s": est_lat, "throughput_tok_s": tput, "per_gpu_mem_mb": per_gpu_mem}
    raise ValueError(f"Unsupported parallelism mode: {mode}")
