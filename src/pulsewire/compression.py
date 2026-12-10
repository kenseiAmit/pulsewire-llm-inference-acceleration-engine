"""Weight-tying-safe transformer L1 pruning and memory footprint accounting."""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune


@dataclass(frozen=True)
class PruneReport:
    """Summary of transformer-only unstructured L1 pruning."""
    pruned_linear_layers: int
    total_weights: int
    zero_weights: int
    sparsity_pct: float
    lm_head_tied_preserved: bool


def measure_model_footprint_mb(model: nn.Module) -> float:
    """Compute static model parameter and buffer memory footprint in MiB."""
    param_bytes = sum(p.nelement() * p.element_size() for p in model.parameters())
    buf_bytes = sum(b.nelement() * b.element_size() for b in model.buffers())
    return (param_bytes + buf_bytes) / (1024 ** 2)


def apply_transformer_l1_pruning(model: nn.Module, amount: float = 0.3) -> PruneReport:
    """Prune nn.Linear weights inside transformer blocks while preserving tied lm_head."""
    if not 0.0 < amount < 1.0:
        raise ValueError(f"Pruning amount must be in (0, 1), got {amount}")
    tied_before = False
    if hasattr(model, "lm_head") and hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight") and hasattr(model.lm_head, "weight"):
            tied_before = model.lm_head.weight.data_ptr() == emb.weight.data_ptr()

    pruned_layers = 0
    total_w = 0
    zero_w = 0
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and "lm_head" not in name:
            prune.l1_unstructured(mod, name="weight", amount=amount)
            prune.remove(mod, "weight")
            pruned_layers += 1
            total_w += mod.weight.numel()
            zero_w += int((mod.weight == 0).sum().item())

    tied_after = False
    if hasattr(model, "lm_head") and hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight") and hasattr(model.lm_head, "weight"):
            tied_after = model.lm_head.weight.data_ptr() == emb.weight.data_ptr()

    sparsity = (zero_w / total_w * 100.0) if total_w > 0 else 0.0
    return PruneReport(
        pruned_linear_layers=pruned_layers,
        total_weights=total_w,
        zero_weights=zero_w,
        sparsity_pct=round(sparsity, 2),
        lm_head_tied_preserved=(tied_before == tied_after),
    )
