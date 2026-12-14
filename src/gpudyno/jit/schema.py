"""Schemas and JSONL helpers for the gpudyno LLM JIT Compiler.

Core flow:
  1. `gpudyno jit proxy`   -> captures live OpenAI-compatible traffic into TrafficRecord JSONL
  2. `gpudyno jit analyze` -> computes TrafficAnalysis (measured traffic stats + deterministic VRAM fit)
  3. `gpudyno jit compile` -> creates leak-proof 80/20 SplitManifest + native OnlineEAGLE3Adapter workspace
  4. `gpudyno jit adapt`   -> runs OnlineEAGLE3Adapter TTT KL online adaptation and native safetensors export
  5. `gpudyno jit verify`  -> runs interleaved lossless parity + hardware-normalized dyno verification
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


@dataclass
class TrafficRecord:
    """Single captured LLM inference request/response pair with timing metadata."""

    request_id: str
    ts_utc: str
    endpoint: str  # "/v1/chat/completions" or "/v1/completions"
    model: str
    messages: list[dict[str, Any]]  # Chat messages (system/user/assistant); normalized even for /v1/completions
    completion_text: str
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    total_ms: float = 0.0
    stream: bool = False
    status_code: int = 200
    system_hash: str = ""
    prefix_hash: str = ""
    group_key: str = ""  # Prefix/session grouping key for leak-proof train/holdout splits
    redacted: bool = False
    temperature: float | None = None
    max_tokens: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TrafficRecord":
        fields = {k: raw[k] for k in cls.__dataclass_fields__ if k in raw}
        return cls(**fields)


def write_traffic_jsonl(records: list[TrafficRecord], path: Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
    return p


def append_traffic_record(record: TrafficRecord, path: Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


def load_traffic_jsonl(path: Path) -> list[TrafficRecord]:
    p = Path(path)
    out: list[TrafficRecord] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            out.append(TrafficRecord.from_dict(json.loads(s)))
    return out


@dataclass
class TrafficAnalysis:
    """JIT compilation readiness report computed from captured live traffic."""

    source_path: str
    total_requests: int
    valid_requests: int
    unique_models: list[str]
    target_model: str
    gpu_key: str
    dtype: str
    mean_prompt_tokens: float
    mean_completion_tokens: float
    p95_completion_tokens: float
    mean_ttft_ms: float | None
    mean_tpot_ms: float | None
    unique_system_prompts: int
    prefix_reuse_ratio: float  # Fraction of requests sharing a repeated prefix/system prompt
    output_trigram_predictability: float  # 0..1 structural repetitiveness across outputs
    json_or_code_ratio: float  # Fraction of completions containing structured JSON/code/SQL
    estimated_concurrency: float
    regime: str  # "HBM_DECODE_SWEET_SPOT" | "PREFILL_HEAVY" | "HIGH_CONCURRENCY_COMPUTE_BOUND"
    target_weights_gb: float
    eagle3_draft_gb: float
    gpu_vram_gb: float
    draft_fits_vram: bool
    evidence_level: str = "MEASURED_TRAFFIC_STATS_ONLY"
    jit_readiness: str = "READY"  # "READY" | "NEED_MORE_SAMPLES" | "LOW_GAIN_EXPECTED" | "VRAM_OOM"
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SplitManifest:
    """Leak-proof, frozen prefix-grouped train/holdout split manifest."""

    source_path: str
    created_utc: str
    total_valid_records: int
    train_count: int
    holdout_count: int
    holdout_ratio: float
    train_groups: int
    holdout_groups: int
    group_overlap_count: int  # MUST be 0 (enforced!)
    holdout_sha256: str
    train_sha256: str
    scaling_slices: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ArmMetrics:
    """Measured serving metrics for a single arm (stock / generic_eagle3 / jit_compiled)."""

    arm_name: str
    endpoint: str
    requests_completed: int
    requests_failed: int
    total_output_tokens: int
    total_wall_s: float
    mean_tok_s: float
    p50_ttft_ms: float
    p95_ttft_ms: float
    p99_ttft_ms: float
    p50_tpot_ms: float
    p95_tpot_ms: float
    p99_tpot_ms: float
    mean_accept_length: float | None = None
    spec_accept_rate: float | None = None
    prefix_cache_hit_rate: float | None = None
    preemptions_delta: float | None = None
    cost_per_1m_output_tokens_usd: float | None = None
    hw_probe_ratio: float = 1.0  # Hardware normalization factor vs reference (1.0 = nominal)
    hw_grade: str | None = None
    raw_per_req_tpot_ms: list[float] = field(default_factory=list)
    raw_per_req_ttft_ms: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Keep summary clean; omit huge raw arrays unless explicitly serialized elsewhere
        d.pop("raw_per_req_tpot_ms", None)
        d.pop("raw_per_req_ttft_ms", None)
        return d


@dataclass
class LosslessParityReport:
    """Mathematical/empirical lossless parity audit between stock target and spec-decoded arm."""

    prompts_checked: int
    exact_greedy_match_count: int
    exact_greedy_match_rate: float
    mean_common_prefix_ratio: float
    mean_output_len_ratio: float
    finish_reason_match_rate: float
    mean_topk_logprob_kl: float | None
    max_topk_logprob_kl: float | None
    passed: bool
    failure_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
