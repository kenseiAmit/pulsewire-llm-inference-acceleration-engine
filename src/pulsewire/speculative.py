"""Speculative decoding draft-length sweep analyzer."""

from __future__ import annotations

from typing import Dict, List


def evaluate_draft_sweep(
    target_tok_s: float,
    sweep_tok_s: Dict[int, float],
) -> Dict[str, object]:
    """Select optimal draft token count K and compute speedup percentage over target baseline."""
    if target_tok_s <= 0 or not sweep_tok_s:
        raise ValueError("target_tok_s must be positive and sweep_tok_s non-empty")
    best_k, best_tput = max(sweep_tok_s.items(), key=lambda kv: kv[1])
    speedup_pct = ((best_tput - target_tok_s) / target_tok_s) * 100.0
    return {
        "best_k": int(best_k),
        "best_tok_s": round(best_tput, 2),
        "baseline_tok_s": round(target_tok_s, 2),
        "speedup_pct": round(speedup_pct, 2),
    }
