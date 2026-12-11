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

