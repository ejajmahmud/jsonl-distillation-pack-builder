"""CLI for JSONL Distillation Pack Builder."""
import argparse
import json
from dataclasses import asdict
from typing import List, Optional
from .core import DistillationSample, SequencePacker, parse_jsonl_samples


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Pack variable-length JSONL distillation samples via Best-Fit Decreasing")
    parser.add_argument("--max-seq-len", type=int, default=16, help="Fixed context bin length")
    parser.add_argument("--jsonl", type=str, default=None, help="Optional path to JSONL dataset")
    parser.add_argument("--overflow", default="error", choices=["error", "truncate"], help="Overflow policy")
    args = parser.parse_args(argv)

    if args.jsonl:
        with open(args.jsonl, "r", encoding="utf-8") as fh:
            samples = parse_jsonl_samples(fh)
    else:
        samples = [
            DistillationSample("d1", list(range(1, 11))),
            DistillationSample("d2", list(range(1, 7))),
            DistillationSample("d3", list(range(1, 9))),
            DistillationSample("d4", list(range(1, 9))),
        ]

    packer = SequencePacker(max_seq_len=args.max_seq_len, overflow_policy=args.overflow)
    bins, report = packer.pack(samples)
    print(json.dumps({
        "report": asdict(report),
        "bins": [
            {"bin_index": b.bin_index, "utilization": b.utilization, "spans": [asdict(s) for s in b.spans]}
            for b in bins
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
