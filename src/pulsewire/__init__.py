"""PulseWire: LLM Inference Acceleration & Speculative Decoding Engine."""

__version__ = "1.0.0"

from pulsewire.dataset import clean_news_records, format_headline_prompt
from pulsewire.compression import apply_transformer_l1_pruning, measure_model_footprint_mb
from pulsewire.parallelism import build_explicit_pipeline_device_map, simulate_parallel_stage
from pulsewire.telemetry import load_benchmark_csv

__all__ = [
    "__version__",
    "clean_news_records",
    "format_headline_prompt",
    "apply_transformer_l1_pruning",
    "measure_model_footprint_mb",
    "build_explicit_pipeline_device_map",
    "simulate_parallel_stage",
    "load_benchmark_csv",
]
