"""Drop-in OpenAI-compatible traffic proxy and live JIT readiness analyzer.

Sit `gpudyno jit proxy` in front of any SGLang or vLLM endpoint with zero code changes:
  gpudyno jit proxy --upstream http://127.0.0.1:30000 --port 8080 --out traces/traffic.jsonl

- Transparently forwards `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/metrics`, `/health`.
- Supports both non-streaming JSON responses and streaming SSE (`stream: true`) while measuring
  real TTFT (time to first token chunk) and TPOT (time per output token).
- Exposes live JIT readiness stats at `GET /_gpudyno/status`.
- Optional `--redact` scrubs API keys, bearer tokens, emails, and phone numbers before writing.
"""

from __future__ import annotations

import http.client
import json
import math
import re
import threading
import time
import urllib.parse
import urllib.request
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..advisor import resolve_model
from ..hardware import SPECS
from .schema import (
    TrafficAnalysis,
    TrafficRecord,
    append_traffic_record,
    load_traffic_jsonl,
    stable_text_hash,
    utc_now_iso,
)

# Conservative PII / secret redaction patterns when `--redact` is enabled
_REDACT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(sk-[A-Za-z0-9_\-]{16,})\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(Bearer\s+[A-Za-z0-9._\-]{16,})\b", re.IGNORECASE), "Bearer [REDACTED_TOKEN]"),
    (re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}\b"), "[REDACTED_PHONE]"),
]

_CODE_OR_JSON_HINTS = (
    "```",
    '{"',
    "def ",
    "class ",
    "SELECT ",
    "INSERT ",
    "UPDATE ",
    "function ",
    "import ",
    "diff --git",
    "@@ ",
    "<tool_call>",
)


def redact_text(text: str) -> str:
    out = text
    for pat, repl in _REDACT_PATTERNS:
        out = pat.sub(repl, out)
    return out


def redact_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        item = dict(msg)
        if isinstance(item.get("content"), str):
            item["content"] = redact_text(item["content"])
        cleaned.append(item)
    return cleaned


def _approx_token_count(text: str) -> int:
    if not text:
        return 0
    return max(1, int(round(len(text) / 3.8)))


def _extract_messages_and_hashes(endpoint: str, req_body: dict[str, Any]) -> tuple[list[dict[str, Any]], str, str, str]:
    """Normalize chat/completion prompt into messages + (system_hash, prefix_hash, group_key)."""
    if endpoint.endswith("/chat/completions") and isinstance(req_body.get("messages"), list):
        messages = [
            {"role": str(m.get("role", "user")), "content": m.get("content", "")}
            for m in req_body["messages"]
            if isinstance(m, dict)
        ]
    else:
        prompt = req_body.get("prompt", "")
        if isinstance(prompt, list):
            prompt = "\n".join(str(x) for x in prompt)
        messages = [{"role": "user", "content": str(prompt)}]

    sys_parts = [str(m.get("content", "")) for m in messages if m.get("role") == "system"]
    sys_text = "\n".join(sys_parts)
    system_hash = stable_text_hash(sys_text) if sys_text else "no_system"

    # Prefix hash covers system prompt + leading prefix of the first user turn (for prefix-reuse measurement)
    first_user = next((str(m.get("content", "")) for m in messages if m.get("role") == "user"), "")
    prefix_basis = f"{sys_text}\n---\n{first_user[:256]}"
    prefix_hash = stable_text_hash(prefix_basis)

    # Group key for leak-proof 80/20 splits: tie together identical/near-identical user tasks or sessions
    # Using normalized first user prompt (first 160 chars) + system hash ensures multi-turn threads
    # from the same session stay on the same side of the train/holdout boundary.
    norm_user = " ".join(first_user.lower().split())[:160]
    group_key = stable_text_hash(f"{system_hash}|{norm_user}")
    return messages, system_hash, prefix_hash, group_key


def _compute_trigram_predictability(texts: list[str]) -> float:
    """Measure structural repetitiveness of model outputs via out-of-sample token trigram concentration.

    Higher values (0.45 - 0.85+) indicate strong recurring templates, code/JSON syntax,
    or domain phrasing where traffic-compiled EAGLE-3 draft heads achieve high acceptance lengths.
    """
    if len(texts) < 2:
        return 0.0
    # Split texts into first half (reference) and second half (probe) to avoid memorizing a single output
    mid = max(1, len(texts) // 2)
    ref_trigrams: Counter[tuple[str, str, str]] = Counter()
    for t in texts[:mid]:
        toks = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", t)[:512]
        for i in range(len(toks) - 2):
            ref_trigrams[(toks[i], toks[i + 1], toks[i + 2])] += 1

    if not ref_trigrams:
        return 0.0

    hits = 0
    total = 0
    for t in texts[mid:]:
        toks = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", t)[:512]
        for i in range(len(toks) - 2):
            total += 1
            if (toks[i], toks[i + 1], toks[i + 2]) in ref_trigrams:
                hits += 1
    if total == 0:
        return 0.0
    return round(min(1.0, max(0.0, hits / total)), 4)


def _estimate_eagle3_draft_gb(target_params_b: float, hidden_dim: int) -> float:
    """Approximate VRAM footprint of a single-layer EAGLE-3 / P-EAGLE draft head (BF16).

    An EAGLE-3 drafter typically consists of a feature-fusion projection + 1 transformer decoder layer
    (reusing the frozen target LM head/embeddings or a compact vocab subset), roughly 0.35B - 1.4B params.
    """
    # Rough parameter estimate: fusion proj + 1 layer + optional draft LM head projection
    layer_params_b = max(0.25, min(1.5, (hidden_dim / 4096.0) ** 2 * 0.45 + target_params_b * 0.008))
    return round(layer_params_b * 2.0 + 0.35, 2)  # BF16 weights + small activation/workspace buffer


def analyze_traffic_records(
    records: list[TrafficRecord],
    source_path: str = "<memory>",
    target_model: str | None = None,
    gpu_key: str = "h200",
    dtype: str = "fp8",
) -> TrafficAnalysis:
    """Analyze captured traffic to report measured traffic stats and deterministic VRAM fit."""
    gk = gpu_key.lower()
    hw = SPECS.get(gk, SPECS["h200"])
    valid = [r for r in records if r.status_code == 200 and r.completion_text.strip()]
    unique_models = sorted({r.model for r in valid if r.model})
    resolved_model_name = target_model or (unique_models[0] if unique_models else "llama-3.3-70b")
    mspec = resolve_model(resolved_model_name)

    bytes_per_param = {"bf16": 2.0, "fp16": 2.0, "fp8": 1.0, "nvfp4": 0.55, "int4": 0.55}.get(dtype.lower(), 1.0)
    target_weights_gb = round(mspec.params_b * bytes_per_param, 2)
    draft_gb = _estimate_eagle3_draft_gb(mspec.params_b, mspec.hidden_dim)
    # Require weights + draft + >= 12 GB KV/runtime headroom
    draft_fits = (target_weights_gb + draft_gb + 12.0) <= hw.hbm_capacity_gb

    if not valid:
        return TrafficAnalysis(
            source_path=source_path,
            total_requests=len(records),
            valid_requests=0,
            unique_models=unique_models,
            target_model=resolved_model_name,
            gpu_key=gk,
            dtype=dtype,
            mean_prompt_tokens=0.0,
            mean_completion_tokens=0.0,
            p95_completion_tokens=0.0,
            mean_ttft_ms=None,
            mean_tpot_ms=None,
            unique_system_prompts=0,
            prefix_reuse_ratio=0.0,
            output_trigram_predictability=0.0,
            json_or_code_ratio=0.0,
            estimated_concurrency=0.0,
            regime="HBM_DECODE_SWEET_SPOT",
            target_weights_gb=target_weights_gb,
            eagle3_draft_gb=draft_gb,
            gpu_vram_gb=hw.hbm_capacity_gb,
            draft_fits_vram=draft_fits,
            jit_readiness="NEED_MORE_SAMPLES",
            recommendations=["Capture at least 100+ real traffic completions with `gpudyno jit proxy` before compiling."],
        )

    prompt_toks = [r.prompt_tokens or _approx_token_count(json.dumps(r.messages)) for r in valid]
    comp_toks = [r.completion_tokens or _approx_token_count(r.completion_text) for r in valid]
    ttfts = [r.ttft_ms for r in valid if r.ttft_ms is not None and r.ttft_ms > 0]
    tpots = [r.tpot_ms for r in valid if r.tpot_ms is not None and r.tpot_ms > 0]

    mean_p = sum(prompt_toks) / len(prompt_toks)
    mean_c = sum(comp_toks) / len(comp_toks)
    sorted_c = sorted(comp_toks)
    p95_c = float(sorted_c[min(len(sorted_c) - 1, int(math.ceil(0.95 * len(sorted_c))) - 1)])

    sys_counts = Counter(r.system_hash for r in valid if r.system_hash)
    prefix_counts = Counter(r.prefix_hash for r in valid if r.prefix_hash)
    repeated_prefix_reqs = sum(c for c in prefix_counts.values() if c > 1)
    # If system prompts are shared across many requests, also count that domain structure
    repeated_sys_reqs = sum(c for k, c in sys_counts.items() if k != "no_system" and c > 1)
    prefix_reuse = max(repeated_prefix_reqs, repeated_sys_reqs) / len(valid)

    trigram_pred = _compute_trigram_predictability([r.completion_text for r in valid])
    structured_hits = sum(
        1
        for r in valid
        if any(hint in r.completion_text for hint in _CODE_OR_JSON_HINTS)
        or (r.completion_text.lstrip().startswith("{") and r.completion_text.rstrip().endswith("}"))
    )
    json_code_ratio = structured_hits / len(valid)

    # Estimate effective concurrency from timestamps + total_ms if timestamps span > 1s
    est_conc = 1.0
    if len(valid) >= 4:
        try:
            times = sorted(datetime.fromisoformat(r.ts_utc.replace("Z", "+00:00")).timestamp() for r in valid)
            span_s = max(0.0, times[-1] - times[0])
            if span_s >= 1.0:
                total_busy_s = sum(max(0.01, r.total_ms / 1000.0) for r in valid)
                est_conc = round(max(1.0, total_busy_s / span_s), 2)
        except Exception:
            est_conc = 1.0

    # Determine physics regime from measured prompt/completion lengths and arrival concurrency
    if est_conc >= 48.0:
        regime = "HIGH_CONCURRENCY_COMPUTE_BOUND"
    elif mean_p > 8.0 * max(1.0, mean_c) and mean_c < 40.0:
        regime = "PREFILL_HEAVY"
    else:
        regime = "HBM_DECODE_SWEET_SPOT"

    recs: list[str] = []
    if not draft_fits:
        readiness = "VRAM_OOM"
        recs.append(
            f"Target ({target_weights_gb:.1f} GB) + EAGLE-3 draft ({draft_gb:.1f} GB) exceeds 1x {gk.upper()} "
            f"({hw.hbm_capacity_gb:.0f} GB) with KV headroom. Use FP8/NVFP4 or TP=2."
        )
    elif len(valid) < 50:
        readiness = "NEED_MORE_SAMPLES"
        recs.append(
            f"Captured {len(valid)} completions. Capture >= 1,000 requests (minimum 50 for smoke tests) "
            "before compiling a production EAGLE-3 drafter."
        )
    elif regime == "HIGH_CONCURRENCY_COMPUTE_BOUND":
        readiness = "LOW_GAIN_EXPECTED"
        recs.append(
            f"Estimated concurrency ({est_conc:.1f}) sits in the compute-bound regime; speculative draft gains "
            "shrink at high batch sizes. Consider P-EAGLE (K=3) or model distillation."
        )
    elif regime == "PREFILL_HEAVY":
        readiness = "LOW_GAIN_EXPECTED"
        recs.append(
            f"Traffic is prefill-dominated (mean {mean_p:.0f} prompt vs {mean_c:.0f} output tokens). "
            "Enable SGLang RadixAttention / vLLM automatic prefix caching first; spec decode mainly accelerates decode."
        )
    else:
        readiness = "READY"
        recs.append(
            f"Strong JIT candidate: decode-heavy traffic with {trigram_pred*100:.0f}% trigram predictability "
            f"and {json_code_ratio*100:.0f}% structured/code outputs."
        )
        recs.append(
            f"Next step: run `gpudyno jit compile {source_path} --target-model {resolved_model_name} --gpu {gk}` "
            "to build the leak-proof 80/20 split and online EAGLE-3 adaptation workspace, then measure real tok/s with `gpudyno jit verify`."
        )

    return TrafficAnalysis(
        source_path=source_path,
        total_requests=len(records),
        valid_requests=len(valid),
        unique_models=unique_models,
        target_model=resolved_model_name,
        gpu_key=gk,
        dtype=dtype,
        mean_prompt_tokens=round(mean_p, 1),
        mean_completion_tokens=round(mean_c, 1),
        p95_completion_tokens=round(p95_c, 1),
        mean_ttft_ms=round(sum(ttfts) / len(ttfts), 2) if ttfts else None,
        mean_tpot_ms=round(sum(tpots) / len(tpots), 2) if tpots else None,
        unique_system_prompts=len(sys_counts),
        prefix_reuse_ratio=round(prefix_reuse, 4),
        output_trigram_predictability=trigram_pred,
        json_or_code_ratio=round(json_code_ratio, 4),
        estimated_concurrency=est_conc,
        regime=regime,
        target_weights_gb=target_weights_gb,
        eagle3_draft_gb=draft_gb,
        gpu_vram_gb=hw.hbm_capacity_gb,
        draft_fits_vram=draft_fits,
        jit_readiness=readiness,
        recommendations=recs,
    )


def analyze_traffic_jsonl(
    path: Path,
    target_model: str | None = None,
    gpu_key: str = "h200",
    dtype: str = "fp8",
) -> TrafficAnalysis:
    records = load_traffic_jsonl(path)
    return analyze_traffic_records(
        records,
        source_path=str(path),
        target_model=target_model,
        gpu_key=gpu_key,
        dtype=dtype,
    )


@dataclass(frozen=True)
class UpstreamEndpoint:
    """Immutable snapshot of an active proxy upstream target."""

    url: str
    scheme: str
    host: str
    port: int
    base_path: str
    label: str = "blue"
    generation: int = 0


def parse_upstream_endpoint(upstream_url: str, *, label: str = "blue", generation: int = 0) -> UpstreamEndpoint:
    parsed = urllib.parse.urlparse(upstream_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid upstream URL: {upstream_url!r}")
    return UpstreamEndpoint(
        url=upstream_url.rstrip("/"),
        scheme=parsed.scheme,
        host=parsed.hostname,
        port=parsed.port or (443 if parsed.scheme == "https" else 80),
        base_path=parsed.path.rstrip("/"),
        label=label,
        generation=generation,
    )


def probe_upstream_health(upstream_url: str, timeout_s: float = 5.0) -> tuple[bool, int, str]:
    """Verify an upstream server responds 200 on `/health` or `/v1/models` before hot-swapping."""
    base = upstream_url.rstrip("/")
    last_err = ""
    for suffix in ("/health", "/v1/models"):
        try:
            req = urllib.request.Request(f"{base}{suffix}", method="GET")
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                if 200 <= resp.status < 300:
                    return True, int(resp.status), suffix
        except Exception as exc:
            last_err = f"{suffix}: {exc}"
    return False, 0, last_err


class JITProxyState:
    """Thread-safe live proxy capture, stats, and zero-downtime blue/green swap coordinator."""

    def __init__(
        self,
        upstream_url: str,
        output_jsonl: Path,
        redact: bool = False,
        target_model: str | None = None,
        gpu_key: str = "h200",
        dtype: str = "fp8",
        upstream_label: str = "blue",
    ) -> None:
        ep = parse_upstream_endpoint(upstream_url, label=upstream_label, generation=0)
        self._upstream = ep
        self.output_jsonl = Path(output_jsonl)
        self.redact = redact
        self.target_model = target_model
        self.gpu_key = gpu_key
        self.dtype = dtype
        self._lock = threading.Lock()
        self._drain_cond = threading.Condition(self._lock)
        self._inflight_by_url: Counter[str] = Counter()
        self.records: list[TrafficRecord] = []
        self.swap_history: list[dict[str, Any]] = []
        self.started_utc = utc_now_iso()

    @property
    def upstream_url(self) -> str:
        with self._lock:
            return self._upstream.url

    @property
    def upstream_scheme(self) -> str:
        with self._lock:
            return self._upstream.scheme

    @property
    def upstream_host(self) -> str:
        with self._lock:
            return self._upstream.host

    @property
    def upstream_port(self) -> int:
        with self._lock:
            return self._upstream.port

    @property
    def upstream_base_path(self) -> str:
        with self._lock:
            return self._upstream.base_path

    def acquire_upstream(self) -> UpstreamEndpoint:
        with self._lock:
            ep = self._upstream
            self._inflight_by_url[ep.url] += 1
            return ep

    def release_upstream(self, ep: UpstreamEndpoint) -> None:
        with self._drain_cond:
            if self._inflight_by_url[ep.url] > 0:
                self._inflight_by_url[ep.url] -= 1
            if self._inflight_by_url[ep.url] <= 0:
                self._inflight_by_url.pop(ep.url, None)
            self._drain_cond.notify_all()

    def swap_upstream(
        self,
        new_upstream_url: str,
        *,
        label: str = "green",
        health_check: bool = True,
        health_timeout_s: float = 5.0,
        drain_timeout_s: float = 30.0,
    ) -> dict[str, Any]:
        """Atomically flip new requests to `new_upstream_url` and drain in-flight requests on old upstream."""
        # Validate URL and optional health check BEFORE mutating active pointer
        probe_ep = parse_upstream_endpoint(new_upstream_url, label=label, generation=0)
        health_detail = "skipped"
        if health_check:
            ok, status_code, detail = probe_upstream_health(probe_ep.url, timeout_s=health_timeout_s)
            if not ok:
                raise RuntimeError(f"Green upstream health check failed for {probe_ep.url}: {detail}")
            health_detail = f"HTTP {status_code} ({detail})"

        t_swap = time.perf_counter()
        with self._drain_cond:
            old_ep = self._upstream
            new_gen = old_ep.generation + 1
            new_ep = parse_upstream_endpoint(probe_ep.url, label=label, generation=new_gen)
            self._upstream = new_ep
            inflight_at_swap = int(self._inflight_by_url.get(old_ep.url, 0))

            deadline = time.perf_counter() + max(0.0, float(drain_timeout_s))
            while self._inflight_by_url.get(old_ep.url, 0) > 0:
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    break
                self._drain_cond.wait(timeout=min(0.1, rem))

            remaining_inflight = int(self._inflight_by_url.get(old_ep.url, 0))
            drain_ms = round((time.perf_counter() - t_swap) * 1000.0, 2)
            event = {
                "ts_utc": utc_now_iso(),
                "generation": new_gen,
                "from_url": old_ep.url,
                "from_label": old_ep.label,
                "to_url": new_ep.url,
                "to_label": new_ep.label,
                "health_check": health_detail,
                "inflight_on_old_at_swap": inflight_at_swap,
                "remaining_inflight_after_drain": remaining_inflight,
                "drained_cleanly": remaining_inflight == 0,
                "drain_ms": drain_ms,
            }
            self.swap_history.append(event)
            return event

    def record(self, rec: TrafficRecord) -> None:
        with self._lock:
            self.records.append(rec)
            append_traffic_record(rec, self.output_jsonl)

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            snap = list(self.records)
            ep = self._upstream
            inflight = dict(self._inflight_by_url)
            swaps = list(self.swap_history)
        analysis = analyze_traffic_records(
            snap,
            source_path=str(self.output_jsonl),
            target_model=self.target_model,
            gpu_key=self.gpu_key,
            dtype=self.dtype,
        )
        return {
            "status": "ok",
            "started_utc": self.started_utc,
            "upstream": ep.url,
            "upstream_label": ep.label,
            "generation": ep.generation,
            "inflight_requests": inflight,
            "swap_count": len(swaps),
            "swap_history": swaps,
            "output_jsonl": str(self.output_jsonl),
            "redact_enabled": self.redact,
            "analysis": analysis.to_dict(),
        }


def _open_upstream_conn(endpoint: UpstreamEndpoint, timeout_s: float = 300.0) -> http.client.HTTPConnection:
    if endpoint.scheme == "https":
        return http.client.HTTPSConnection(endpoint.host, endpoint.port, timeout=timeout_s)
    return http.client.HTTPConnection(endpoint.host, endpoint.port, timeout=timeout_s)


def _forward_headers(raw_headers: Any) -> dict[str, str]:
    hop_by_hop = {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
    out: dict[str, str] = {}
    for k, v in raw_headers.items():
        if k.lower() not in hop_by_hop:
            out[k] = v
    return out


def create_jit_proxy_server(
    upstream_url: str,
    output_jsonl: Path,
    host: str = "127.0.0.1",
    port: int = 8080,
    redact: bool = False,
    target_model: str | None = None,
    gpu_key: str = "h200",
    dtype: str = "fp8",
) -> tuple[ThreadingHTTPServer, JITProxyState]:
    """Create a thread-safe OpenAI-compatible JIT capture proxy server."""
    state = JITProxyState(
        upstream_url=upstream_url,
        output_jsonl=output_jsonl,
        redact=redact,
        target_model=target_model,
        gpu_key=gpu_key,
        dtype=dtype,
    )

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            if path == "/_gpudyno/status":
                self._send_json(200, state.status_snapshot())
                return
            self._passthrough("GET", b"")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            path = urllib.parse.urlparse(self.path).path
            if path == "/_gpudyno/swap":
                self._handle_swap(body)
                return
            if path in ("/v1/chat/completions", "/v1/completions"):
                self._handle_completion(path, body)
                return
            self._passthrough("POST", body)

        def _handle_swap(self, body: bytes) -> None:
            try:
                payload = json.loads(body.decode("utf-8")) if body else {}
                new_url = str(payload.get("upstream_url") or "").strip()
                if not new_url:
                    self._send_json(400, {"error": "missing_upstream_url"})
                    return
                event = state.swap_upstream(
                    new_url,
                    label=str(payload.get("label") or "green"),
                    health_check=bool(payload.get("health_check", True)),
                    health_timeout_s=float(payload.get("health_timeout_s", 5.0)),
                    drain_timeout_s=float(payload.get("drain_timeout_s", 30.0)),
                )
                self._send_json(200, {"status": "swapped", "event": event})
            except Exception as exc:
                self._send_json(400, {"status": "swap_failed", "error": str(exc)})

        def _passthrough(self, method: str, body: bytes) -> None:
            ep = state.acquire_upstream()
            conn = _open_upstream_conn(ep)
            try:
                hdrs = _forward_headers(self.headers)
                if body:
                    hdrs["Content-Length"] = str(len(body))
                upstream_path = f"{ep.base_path}{self.path}"
                conn.request(method, upstream_path, body=body if body else None, headers=hdrs)
                resp = conn.getresponse()
                data = resp.read()
                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() not in ("transfer-encoding", "connection", "content-length"):
                        self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)
            except Exception as exc:
                self._send_json(502, {"error": f"upstream_error: {exc}"})
            finally:
                conn.close()
                state.release_upstream(ep)

        def _handle_completion(self, path: str, body: bytes) -> None:
            t0 = time.perf_counter()
            try:
                req_json = json.loads(body.decode("utf-8"))
            except Exception:
                self._passthrough("POST", body)
                return

            is_stream = bool(req_json.get("stream", False))
            req_model = str(req_json.get("model") or state.target_model or "unknown")
            messages, sys_hash, prefix_hash, group_key = _extract_messages_and_hashes(path, req_json)
            req_id = f"req_{uuid.uuid4().hex[:12]}"

            ep = state.acquire_upstream()
            conn = _open_upstream_conn(ep)
            try:
                hdrs = _forward_headers(self.headers)
                hdrs["Content-Length"] = str(len(body))
                upstream_path = f"{ep.base_path}{self.path}"
                conn.request("POST", upstream_path, body=body, headers=hdrs)
                resp = conn.getresponse()

                if not is_stream:
                    raw_resp = resp.read()
                    total_ms = (time.perf_counter() - t0) * 1000.0
                    self.send_response(resp.status)
                    for k, v in resp.getheaders():
                        if k.lower() not in ("transfer-encoding", "connection", "content-length"):
                            self.send_header(k, v)
                    self.send_header("Content-Length", str(len(raw_resp)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw_resp)

                    comp_text = ""
                    finish_reason = "stop"
                    p_toks = 0
                    c_toks = 0
                    resp_model = req_model
                    if resp.status == 200:
                        try:
                            rj = json.loads(raw_resp.decode("utf-8"))
                            resp_model = str(rj.get("model") or req_model)
                            choices = rj.get("choices") or []
                            if choices and isinstance(choices[0], dict):
                                ch0 = choices[0]
                                finish_reason = str(ch0.get("finish_reason") or "stop")
                                if "message" in ch0 and isinstance(ch0["message"], dict):
                                    comp_text = str(ch0["message"].get("content") or "")
                                else:
                                    comp_text = str(ch0.get("text") or "")
                            usage = rj.get("usage") or {}
                            p_toks = int(usage.get("prompt_tokens") or 0)
                            c_toks = int(usage.get("completion_tokens") or 0)
                        except Exception:
                            pass

                    if c_toks <= 0 and comp_text:
                        c_toks = _approx_token_count(comp_text)
                    tpot_ms = (total_ms / max(c_toks, 1)) if c_toks > 0 else None
                    final_msgs = redact_messages(messages) if state.redact else messages
                    final_comp = redact_text(comp_text) if state.redact else comp_text
                    state.record(
                        TrafficRecord(
                            request_id=req_id,
                            ts_utc=utc_now_iso(),
                            endpoint=path,
                            model=resp_model,
                            messages=final_msgs,
                            completion_text=final_comp,
                            finish_reason=finish_reason,
                            prompt_tokens=p_toks,
                            completion_tokens=c_toks,
                            ttft_ms=None,
                            tpot_ms=round(tpot_ms, 3) if tpot_ms is not None else None,
                            total_ms=round(total_ms, 3),
                            stream=False,
                            status_code=resp.status,
                            system_hash=sys_hash,
                            prefix_hash=prefix_hash,
                            group_key=group_key,
                            redacted=state.redact,
                            temperature=req_json.get("temperature"),
                            max_tokens=req_json.get("max_tokens"),
                        )
                    )
                    return

                # Streaming SSE path: forward line-by-line immediately while capturing exact TTFT & TPOT
                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() not in ("transfer-encoding", "connection", "content-length"):
                        self.send_header(k, v)
                self.send_header("Connection", "close")
                self.end_headers()

                ttft_ms: float | None = None
                chunks: list[str] = []
                finish_reason = "stop"
                p_toks = 0
                c_toks = 0
                resp_model = req_model
                token_events = 0

                while True:
                    line = resp.readline()
                    if not line:
                        break
                    self.wfile.write(line)
                    self.wfile.flush()
                    decoded = line.decode("utf-8", errors="replace").strip()
                    if not decoded.startswith("data:"):
                        continue
                    data_str = decoded[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        evt = json.loads(data_str)
                    except Exception:
                        continue
                    if evt.get("model"):
                        resp_model = str(evt["model"])
                    usage = evt.get("usage")
                    if isinstance(usage, dict):
                        p_toks = int(usage.get("prompt_tokens") or p_toks)
                        c_toks = int(usage.get("completion_tokens") or c_toks)
                    choices = evt.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        ch0 = choices[0]
                        if ch0.get("finish_reason"):
                            finish_reason = str(ch0["finish_reason"])
                        delta = ch0.get("delta") or {}
                        piece = ""
                        if isinstance(delta, dict) and delta.get("content"):
                            piece = str(delta["content"])
                        elif ch0.get("text"):
                            piece = str(ch0["text"])
                        if piece:
                            if ttft_ms is None:
                                ttft_ms = (time.perf_counter() - t0) * 1000.0
                            chunks.append(piece)
                            token_events += 1

                total_ms = (time.perf_counter() - t0) * 1000.0
                comp_text = "".join(chunks)
                if c_toks <= 0:
                    c_toks = max(token_events, _approx_token_count(comp_text))
                decode_ms = max(0.1, total_ms - (ttft_ms or 0.0))
                tpot_ms = (decode_ms / max(c_toks - 1, 1)) if c_toks > 1 else (total_ms if c_toks == 1 else None)

                final_msgs = redact_messages(messages) if state.redact else messages
                final_comp = redact_text(comp_text) if state.redact else comp_text
                state.record(
                    TrafficRecord(
                        request_id=req_id,
                        ts_utc=utc_now_iso(),
                        endpoint=path,
                        model=resp_model,
                        messages=final_msgs,
                        completion_text=final_comp,
                        finish_reason=finish_reason,
                        prompt_tokens=p_toks,
                        completion_tokens=c_toks,
                        ttft_ms=round(ttft_ms, 3) if ttft_ms is not None else None,
                        tpot_ms=round(tpot_ms, 3) if tpot_ms is not None else None,
                        total_ms=round(total_ms, 3),
                        stream=True,
                        status_code=resp.status,
                        system_hash=sys_hash,
                        prefix_hash=prefix_hash,
                        group_key=group_key,
                        redacted=state.redact,
                        temperature=req_json.get("temperature"),
                        max_tokens=req_json.get("max_tokens"),
                    )
                )
            except Exception as exc:
                try:
                    self._send_json(502, {"error": f"upstream_error: {exc}"})
                except Exception:
                    pass
            finally:
                conn.close()
                state.release_upstream(ep)

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server, state
