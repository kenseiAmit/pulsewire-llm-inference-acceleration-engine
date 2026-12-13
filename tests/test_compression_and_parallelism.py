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
