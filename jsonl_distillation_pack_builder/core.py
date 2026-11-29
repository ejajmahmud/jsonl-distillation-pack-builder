"""Best-Fit Decreasing (BFD) sequence packer for SFT/distillation JSONL datasets."""
import json
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple


class PackerError(ValueError):
    """Raised on invalid max_seq_len, malformed JSONL records, or oversized samples."""


@dataclass(frozen=True)
class DistillationSample:
    """Single tokenized training/distillation example."""
    sample_id: str
    token_ids: Tuple[int, ...]
    loss_mask: Tuple[int, ...] = ()

    def __init__(
        self,
        sample_id: str,
        token_ids: Sequence[int],
        loss_mask: Optional[Sequence[int]] = None,
    ) -> None:
        if not sample_id:
            raise PackerError("sample_id must be non-empty")
        t_tuple = tuple(int(t) for t in token_ids)
        if not t_tuple:
            raise PackerError(f"Sample {sample_id!r} has empty token_ids")
        if loss_mask is None:
            m_tuple = tuple(1 for _ in t_tuple)
        else:
            m_tuple = tuple(int(m) for m in loss_mask)
            if len(m_tuple) != len(t_tuple):
                raise PackerError(f"Sample {sample_id!r} loss_mask length must match token_ids")
        object.__setattr__(self, "sample_id", sample_id)
        object.__setattr__(self, "token_ids", t_tuple)
        object.__setattr__(self, "loss_mask", m_tuple)

    @property
    def length(self) -> int:
        return len(self.token_ids)


@dataclass(frozen=True)
class SampleSpan:
    """Boundary metadata of a packed sample inside a fixed-context bin."""
    sample_id: str
    segment_id: int
    start_idx: int
    end_idx: int


@dataclass
class PackedBin:
    """Fixed-length packed sequence bin ready for block-diagonal FlashAttention."""
    bin_index: int
    max_seq_len: int
    input_ids: List[int]
    attention_mask: List[int]
    segment_ids: List[int]
    position_ids: List[int]
    loss_mask: List[int]
    spans: List[SampleSpan] = field(default_factory=list)
    padding_tokens: int = 0
    utilization: float = 0.0


@dataclass(frozen=True)
class PackingReport:
    """Efficiency comparison between Best-Fit Decreasing packing and naive padding."""
    total_samples: int
    total_bins: int
    max_seq_len: int
    total_real_tokens: int
    total_capacity_tokens: int
    total_padding_tokens: int
    utilization_ratio: float
    naive_padding_tokens: int
    padding_saved_ratio: float


def parse_jsonl_samples(lines: Iterable[str]) -> List[DistillationSample]:
    """Parse JSONL lines containing id and token_ids/input_ids into DistillationSample objects."""
    samples: List[DistillationSample] = []
    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise PackerError(f"Invalid JSON on line {idx}: {exc}") from exc
        if not isinstance(obj, dict):
            raise PackerError(f"JSONL line {idx} must be an object")
        sid = str(obj.get("id") or obj.get("sample_id") or f"row-{idx}")
        toks = obj.get("token_ids") if "token_ids" in obj else obj.get("input_ids")
        if not isinstance(toks, list):
            raise PackerError(f"JSONL line {idx} missing token_ids/input_ids list")
        mask = obj.get("loss_mask")
        samples.append(DistillationSample(sample_id=sid, token_ids=toks, loss_mask=mask))
    return samples


class SequencePacker:
    """Packs variable-length samples into fixed max_seq_len bins via Best-Fit Decreasing."""

    def __init__(
        self,
        max_seq_len: int,
        pad_token_id: int = 0,
        overflow_policy: str = "error",
    ) -> None:
        if max_seq_len <= 0:
            raise PackerError("max_seq_len must be positive")
        if overflow_policy not in ("error", "truncate"):
            raise PackerError(f"Unsupported overflow_policy: {overflow_policy!r}")
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id
        self.overflow_policy = overflow_policy

    def _prepare_sample(self, sample: DistillationSample) -> DistillationSample:
        if sample.length <= self.max_seq_len:
            return sample
        if self.overflow_policy == "error":
            raise PackerError(
                f"Sample {sample.sample_id!r} length {sample.length} exceeds max_seq_len {self.max_seq_len}"
            )
        return DistillationSample(
            sample_id=sample.sample_id,
            token_ids=sample.token_ids[: self.max_seq_len],
            loss_mask=sample.loss_mask[: self.max_seq_len],
        )

    def pack(self, samples: Sequence[DistillationSample]) -> Tuple[List[PackedBin], PackingReport]:
        """Pack samples using Best-Fit Decreasing and generate efficiency report."""
        if not samples:
            raise PackerError("samples must be non-empty")

        prepared = [self._prepare_sample(s) for s in samples]
        ordered = sorted(prepared, key=lambda s: (-s.length, s.sample_id))

        # Each bucket holds (remaining_space, [DistillationSample, ...])
        bin_buckets: List[List[DistillationSample]] = []
        bin_remaining: List[int] = []

        for sample in ordered:
            best_idx = -1
            best_rem = self.max_seq_len + 1
            for b_idx, rem in enumerate(bin_remaining):
                if sample.length <= rem and rem < best_rem:
                    best_rem = rem
                    best_idx = b_idx
                    if rem == sample.length:
                        break
            if best_idx == -1:
                bin_buckets.append([sample])
                bin_remaining.append(self.max_seq_len - sample.length)
            else:
                bin_buckets[best_idx].append(sample)
                bin_remaining[best_idx] -= sample.length

        packed_bins: List[PackedBin] = []
        total_real = 0

        for b_idx, bucket in enumerate(bin_buckets):
            input_ids: List[int] = []
            attention_mask: List[int] = []
            segment_ids: List[int] = []
            position_ids: List[int] = []
            loss_mask: List[int] = []
            spans: List[SampleSpan] = []

            cursor = 0
            for seg_num, smp in enumerate(bucket, start=1):
                input_ids.extend(smp.token_ids)
                attention_mask.extend([1] * smp.length)
                segment_ids.extend([seg_num] * smp.length)
                position_ids.extend(range(smp.length))
                loss_mask.extend(smp.loss_mask)
                spans.append(SampleSpan(smp.sample_id, seg_num, cursor, cursor + smp.length))
                cursor += smp.length

            pad_len = self.max_seq_len - cursor
            total_real += cursor
            if pad_len > 0:
                input_ids.extend([self.pad_token_id] * pad_len)
                attention_mask.extend([0] * pad_len)
                segment_ids.extend([0] * pad_len)
                position_ids.extend([0] * pad_len)
                loss_mask.extend([0] * pad_len)

            packed_bins.append(
                PackedBin(
                    bin_index=b_idx,
                    max_seq_len=self.max_seq_len,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    segment_ids=segment_ids,
                    position_ids=position_ids,
                    loss_mask=loss_mask,
                    spans=spans,
                    padding_tokens=pad_len,
                    utilization=round(cursor / self.max_seq_len, 4),
                )
            )

        total_cap = len(packed_bins) * self.max_seq_len
        total_pad = total_cap - total_real
        naive_pad = len(prepared) * self.max_seq_len - total_real
        saved_ratio = (naive_pad - total_pad) / naive_pad if naive_pad > 0 else 0.0

        report = PackingReport(
            total_samples=len(prepared),
            total_bins=len(packed_bins),
            max_seq_len=self.max_seq_len,
            total_real_tokens=total_real,
            total_capacity_tokens=total_cap,
            total_padding_tokens=total_pad,
            utilization_ratio=round(total_real / total_cap, 4),
            naive_padding_tokens=naive_pad,
            padding_saved_ratio=round(saved_ratio, 4),
        )
        return packed_bins, report
