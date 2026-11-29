import io
import json
import unittest
from contextlib import redirect_stdout
from jsonl_distillation_pack_builder import (
    DistillationSample,
    PackerError,
    SequencePacker,
    parse_jsonl_samples,
)
from jsonl_distillation_pack_builder.cli import main as cli_main


class TestJsonlDistillationPackBuilder(unittest.TestCase):
    def test_best_fit_decreasing_achieves_optimal_packing(self):
        # 6, 5, 4, 4, 1 in bins of 10 -> [6+4], [5+4+1] => 2 bins, 100% utilization!
        samples = [
            DistillationSample("a", [1] * 4),
            DistillationSample("b", [2] * 6),
            DistillationSample("c", [3] * 5),
            DistillationSample("d", [4] * 1),
            DistillationSample("e", [5] * 4),
        ]
        packer = SequencePacker(max_seq_len=10)
        bins, report = packer.pack(samples)
        self.assertEqual(len(bins), 2)
        self.assertEqual(report.total_padding_tokens, 0)
        self.assertEqual(report.utilization_ratio, 1.0)
        self.assertEqual(report.padding_saved_ratio, 1.0)

    def test_segment_and_position_ids_isolate_documents(self):
        samples = [
            DistillationSample("s1", [10, 11, 12], loss_mask=[0, 1, 1]),
            DistillationSample("s2", [20, 21], loss_mask=[1, 1]),
        ]
        packer = SequencePacker(max_seq_len=7, pad_token_id=99)
        bins, _ = packer.pack(samples)
        b = bins[0]
        self.assertEqual(b.segment_ids, [1, 1, 1, 2, 2, 0, 0])
        self.assertEqual(b.position_ids, [0, 1, 2, 0, 1, 0, 0])
        self.assertEqual(b.attention_mask, [1, 1, 1, 1, 1, 0, 0])
        self.assertEqual(b.loss_mask, [0, 1, 1, 1, 1, 0, 0])
        self.assertEqual(b.input_ids[-2:], [99, 99])

    def test_overflow_error_and_truncate_policies(self):
        oversized = [DistillationSample("big", [1, 2, 3, 4, 5, 6])]
        with self.assertRaises(PackerError):
            SequencePacker(max_seq_len=4, overflow_policy="error").pack(oversized)
        bins, rep = SequencePacker(max_seq_len=4, overflow_policy="truncate").pack(oversized)
        self.assertEqual(len(bins[0].input_ids), 4)
        self.assertEqual(rep.total_real_tokens, 4)

    def test_parse_jsonl_samples_and_malformed_errors(self):
        lines = [
            '{"id": "row1", "input_ids": [1, 2, 3]}',
            "",
            '{"sample_id": "row2", "token_ids": [4, 5], "loss_mask": [0, 1]}',
        ]
        parsed = parse_jsonl_samples(lines)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[1].loss_mask, (0, 1))
        with self.assertRaises(PackerError):
            parse_jsonl_samples(['{"bad": "no_tokens"}'])

    def test_cli_main_packs_demo_dataset(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--max-seq-len", "16"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["report"]["total_bins"], 2)
        self.assertEqual(data["report"]["utilization_ratio"], 1.0)


if __name__ == "__main__":
    unittest.main()
