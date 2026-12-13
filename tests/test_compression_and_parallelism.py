import pytest
import torch
import torch.nn as nn
from pulsewire.compression import apply_transformer_l1_pruning, measure_model_footprint_mb
from pulsewire.parallelism import (
    build_deepspeed_tp_config,
    build_explicit_pipeline_device_map,
    simulate_parallel_stage,
    validate_deepspeed_tp_layers,
)
from pulsewire.speculative import evaluate_draft_sweep


class TinyTiedLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(32, 16)
        self.block1 = nn.Linear(16, 16)
        self.block2 = nn.Linear(16, 16)
        self.lm_head = nn.Linear(16, 32, bias=False)
        self.lm_head.weight = self.embed.weight

    def get_input_embeddings(self):
        return self.embed


def test_l1_pruning_preserves_weight_tying():
    m = TinyTiedLM()
    assert measure_model_footprint_mb(m) > 0
    rep = apply_transformer_l1_pruning(m, amount=0.3)
    assert rep.pruned_linear_layers == 2
    assert rep.lm_head_tied_preserved is True


def test_deepspeed_tp_and_pipeline_map():
    cfg = build_deepspeed_tp_config(world_size=4)
    assert cfg["tensor_parallel"]["tp_size"] == 4
    val = validate_deepspeed_tp_layers(["LinearLayer", "LinearAllreduce", "LmHeadLinearAllreduce"])
    assert val["tp_injected"] is True
    assert val["missing_classes"] == []
    dmap = build_explicit_pipeline_device_map(num_layers=16, num_gpus=4)
    assert dmap["model.layers.15"] == 3
    tp = simulate_parallel_stage(0.5941, 2357.13, mode="tp")
    assert tp["per_gpu_mem_mb"] == pytest.approx(589.28, abs=0.05)


def test_speculative_sweep_selector():
    res = evaluate_draft_sweep(23.61, {3: 24.56, 5: 24.43, 8: 24.31})
    assert res["best_k"] == 3
    assert res["speedup_pct"] > 3.5
