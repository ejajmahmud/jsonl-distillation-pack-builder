"""JSONL Distillation Pack Builder: Best-Fit Decreasing sequence packer with span isolation."""
from .core import (
    DistillationSample,
    PackedBin,
    PackerError,
    PackingReport,
    SequencePacker,
    parse_jsonl_samples,
)
__version__ = "0.1.0"
