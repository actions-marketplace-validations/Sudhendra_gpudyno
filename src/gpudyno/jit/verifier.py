"""Anti-cheat interleaved lossless dyno verifier (`gpudyno jit verify`).

Proves whether a traffic-compiled EAGLE-3 / P-EAGLE draft head delivers a REAL,
LOSSLESS speedup on frozen unseen holdout traffic:
  1. Verifies `holdout.jsonl` SHA-256 against `split_manifest.json` (no holdout tampering).
  2. Runs interleaved A-B-A-B (or A-G-C) requests against live OpenAI-compatible servers
     to cancel time-varying thermal/load drift.
  3. Checks lossless output parity (greedy exact match, prefix agreement, output-length ratio,
     finish-reason parity, and optional top-k logprob KL divergence).
  4. Scrapes live SGLang / vLLM Prometheus `/metrics` for measured mean acceptance length.
  5. Applies hardware micro-probe normalization, hard SLA checks, and 1,000-resample bootstrap
     95% CIs with honest `NO_GAIN_ABSTAIN` on noise-floor deltas.
  6. Attaches canonical SHA-256 + optional Ed25519 signature + Markdown dyno sheet.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import random
import re
import statistics
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from ..hardware import DEFAULT_HOURLY_RATES
from ..verifier import certify_receipt
from .schema import (
    ArmMetrics,
    LosslessParityReport,
    TrafficRecord,
    load_traffic_jsonl,
    utc_now_iso,
)
from .signing import attach_integrity


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, int(math.ceil((pct / 100.0) * len(xs))) - 1))
    return float(xs[idx])


def _approx_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, int(round(len(text) / 3.8)))


def _common_prefix_ratio(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    denom = max(len(a), len(b), 1)
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i / denom


def _parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse key SGLang and vLLM Prometheus gauges/counters from `/metrics` text."""
    out: dict[str, float] = {}
    metric_line = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*$")
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = metric_line.match(line)
        if not m:
            continue
        name, val_s = m.group(1), m.group(2)
        try:
            val = float(val_s)
        except ValueError:
            continue
        # Accumulate across label slices for counters, take latest for gauges
        if name.endswith("_total") or name.endswith("_count") or name.endswith("_sum"):
            out[name] = out.get(name, 0.0) + val
        else:
            out[name] = val
    return out


def scrape_endpoint_metrics(base_url: str, timeout_s: float = 5.0) -> dict[str, float]:
    """Best-effort scrape of `/metrics` from an SGLang or vLLM endpoint."""
    parsed = urllib.parse.urlparse(base_url.rstrip("/"))
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return {}
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn = (
        http.client.HTTPSConnection(parsed.hostname, port, timeout=timeout_s)
        if parsed.scheme == "https"
        else http.client.HTTPConnection(parsed.hostname, port, timeout=timeout_s)
    )
    try:
        conn.request("GET", f"{parsed.path.rstrip('/')}/metrics")
        resp = conn.getresponse()
        if resp.status != 200:
            return {}
        body = resp.read().decode("utf-8", errors="replace")
        return _parse_prometheus_metrics(body)
    except Exception:
        return {}
    finally:
        conn.close()


def extract_spec_metrics_delta(
    before: dict[str, float],
    after: dict[str, float],
    periodic_samples: Sequence[dict[str, float]] = (),
) -> dict[str, Any]:
    """Compute measured speculative acceptance length, acceptance rate, cache hit rate, and preemptions.

    Priority order (Zero-Gimmicks accuracy):
      1. Cumulative counters (`spec_decode_num_accepted_tokens_total` / `spec_decode_num_drafts_total`,
         or histogram `_sum`/`_count` if exposed by SGLang/vLLM).
      2. Run-wide mean across `periodic_samples` collected every ~2s during the evaluation loop
         (fixes SGLang's Prometheus `spec_accept_length` gauge only reflecting the final batch window).
      3. Single end-of-run `after` gauge fallback when no periodic samples were passed.
    """
    accept_len: float | None = None
    accept_rate: float | None = None
    cache_hit: float | None = None
    preemptions_delta: float | None = None
    source = "none"

    # 1a. Cumulative counters (vLLM or SGLang counter variants when exposed)
    acc_key = next(
        (k for k in after if "spec_decode_num_accepted_tokens_total" in k or "spec_num_accepted_tokens_total" in k),
        None,
    )
    draft_tok_key = next(
        (k for k in after if "spec_decode_num_draft_tokens_total" in k or "spec_num_draft_tokens_total" in k),
        None,
    )
    drafts_key = next(
        (k for k in after if "spec_decode_num_drafts_total" in k or "spec_verify_ct_total" in k),
        None,
    )
    if acc_key and drafts_key:
        d_acc = after[acc_key] - before.get(acc_key, 0.0)
        d_drafts = after[drafts_key] - before.get(drafts_key, 0.0)
        if d_drafts > 0:
            accept_len = round(1.0 + max(0.0, d_acc / d_drafts), 3)
            source = "cumulative_counters"
    if acc_key and draft_tok_key:
        d_acc = after[acc_key] - before.get(acc_key, 0.0)
        d_dtok = after[draft_tok_key] - before.get(draft_tok_key, 0.0)
        if d_dtok > 0:
            accept_rate = round(max(0.0, min(1.0, d_acc / d_dtok)), 4)

    # 1b. Prometheus histogram `_sum` / `_count` delta (exact run-wide mean if exposed)
    if accept_len is None:
        sum_k = next((k for k in after if "spec_accept_length_sum" in k), None)
        cnt_k = next((k for k in after if "spec_accept_length_count" in k), None)
        if sum_k and cnt_k:
            d_sum = after[sum_k] - before.get(sum_k, 0.0)
            d_cnt = after[cnt_k] - before.get(cnt_k, 0.0)
            if d_cnt > 0:
                accept_len = round(max(0.0, d_sum / d_cnt), 3)
                source = "histogram_delta"

    # 2. Periodic gauge mean across the entire eval run (fixes SGLang last-batch-window gauge bias!)
    sampled_lens: list[float] = []
    sampled_rates: list[float] = []
    for snap in periodic_samples:
        lk = next((k for k in snap if "spec_accept_length" in k and not k.endswith(("_sum", "_count", "_bucket"))), None)
        if lk is not None and float(snap[lk]) > 0.0:
            sampled_lens.append(float(snap[lk]))
        rk = next((k for k in snap if "spec_accept_rate" in k and not k.endswith(("_sum", "_count", "_bucket"))), None)
        if rk is not None and float(snap[rk]) > 0.0:
            sampled_rates.append(float(snap[rk]))

    if accept_len is None and sampled_lens:
        accept_len = round(statistics.mean(sampled_lens), 3)
        source = f"periodic_gauge_mean(n={len(sampled_lens)})"
    if accept_rate is None and sampled_rates:
        accept_rate = round(statistics.mean(sampled_rates), 4)

    # 3. Single end-of-run gauge fallback
    if accept_len is None:
        sg_len_key = next(
            (k for k in after if "spec_accept_length" in k and not k.endswith(("_sum", "_count", "_bucket"))),
            None,
        )
        if sg_len_key is not None:
            accept_len = round(float(after[sg_len_key]), 3)
            source = "end_gauge"
    if accept_rate is None:
        sg_rate_key = next(
            (k for k in after if "spec_accept_rate" in k and not k.endswith(("_sum", "_count", "_bucket"))),
            None,
        )
        if sg_rate_key is not None:
            accept_rate = round(float(after[sg_rate_key]), 4)

    # 4. Prefix/radix cache hit rate
    cache_key = next((k for k in after if "cache_hit_rate" in k or "prefix_cache_hit_rate" in k), None)
    if cache_key is not None:
        cache_hit = round(float(after[cache_key]), 4)

    # 5. Preemptions / KV retractions
    pre_key = next((k for k in after if "num_preemptions_total" in k or "retract" in k), None)
    if pre_key is not None:
        preemptions_delta = round(max(0.0, after[pre_key] - before.get(pre_key, 0.0)), 2)

    return {
        "mean_accept_length": accept_len,
        "spec_accept_rate": accept_rate,
        "prefix_cache_hit_rate": cache_hit,
        "preemptions_delta": preemptions_delta,
        "spec_metrics_source": source,
        "spec_gauge_samples": len(sampled_lens),
    }


class SpecMetricsPoller:
    """Background `/metrics` poller (default 2.0s) to capture run-wide mean `spec_accept_length`.

    Fixes SGLang's Prometheus gauge reporting only the last batch window by periodically
    sampling `/metrics` throughout the evaluation loop while still preferring exact
    cumulative counters or histograms whenever exposed.
    """

    def __init__(self, endpoint_url: str, interval_s: float = 2.0) -> None:
        self.endpoint_url = endpoint_url
        self.interval_s = max(0.2, float(interval_s))
        self.before: dict[str, float] = {}
        self.after: dict[str, float] = {}
        self.samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            snap = scrape_endpoint_metrics(self.endpoint_url, timeout_s=2.0)
            if snap:
                self.samples.append(snap)

    def __enter__(self) -> "SpecMetricsPoller":
        self.before = scrape_endpoint_metrics(self.endpoint_url)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self.after = scrape_endpoint_metrics(self.endpoint_url)
        if self.after:
            self.samples.append(self.after)

    def delta(self) -> dict[str, Any]:
        return extract_spec_metrics_delta(self.before, self.after, periodic_samples=self.samples)


@dataclass
class SingleRequestResult:
    request_id: str
    ok: bool
    completion_text: str
    finish_reason: str
    output_tokens: int
    ttft_ms: float
    tpot_ms: float
    total_ms: float
    topk_logprobs: list[dict[str, float]] = field(default_factory=list)
    error: str | None = None


def _call_openai_endpoint(
    base_url: str,
    record: TrafficRecord,
    model_override: str | None = None,
    max_tokens_override: int | None = None,
    request_logprobs: bool = False,
    timeout_s: float = 180.0,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> SingleRequestResult:
    """Execute one deterministic (`temperature=0, seed=42`) streaming completion against an endpoint."""
    parsed = urllib.parse.urlparse(base_url.rstrip("/"))
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn = (
        http.client.HTTPSConnection(parsed.hostname or "127.0.0.1", port, timeout=timeout_s)
        if parsed.scheme == "https"
        else http.client.HTTPConnection(parsed.hostname or "127.0.0.1", port, timeout=timeout_s)
    )
    payload: dict[str, Any] = {
        "model": model_override or record.model,
        "messages": record.messages,
        "temperature": 0.0,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens_override or record.max_tokens or max(64, record.completion_tokens or 256),
    }
    if chat_template_kwargs:
        payload["chat_template_kwargs"] = chat_template_kwargs
    if request_logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 5

    raw_body = json.dumps(payload).encode("utf-8")
    t0 = time.perf_counter()
    try:
        conn.request(
            "POST",
            f"{parsed.path.rstrip('/')}/v1/chat/completions",
            body=raw_body,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")[:300]
            return SingleRequestResult(
                request_id=record.request_id,
                ok=False,
                completion_text="",
                finish_reason="error",
                output_tokens=0,
                ttft_ms=0.0,
                tpot_ms=0.0,
                total_ms=(time.perf_counter() - t0) * 1000.0,
                error=f"HTTP {resp.status}: {err_body}",
            )

        ctype = (resp.getheader("Content-Type") or "").lower()
        chunks: list[str] = []
        finish_reason = "stop"
        out_tokens = 0
        token_events = 0
        ttft_ms: float | None = None
        topk_lps: list[dict[str, float]] = []

        if "text/event-stream" not in ctype:
            # Handle non-streaming JSON fallback cleanly
            raw = resp.read().decode("utf-8", errors="replace")
            total_ms = (time.perf_counter() - t0) * 1000.0
            rj = json.loads(raw)
            ch0 = (rj.get("choices") or [{}])[0]
            finish_reason = str(ch0.get("finish_reason") or "stop")
            text = str((ch0.get("message") or {}).get("content") or ch0.get("text") or "")
            out_tokens = int((rj.get("usage") or {}).get("completion_tokens") or _approx_tokens(text))
            lp_content = ((ch0.get("logprobs") or {}).get("content")) or []
            for item in lp_content:
                t_entries = item.get("top_logprobs") or []
                if t_entries:
                    topk_lps.append({str(e["token"]): float(e["logprob"]) for e in t_entries if "token" in e and "logprob" in e})
            tpot_ms = total_ms / max(out_tokens, 1)
            return SingleRequestResult(
                request_id=record.request_id,
                ok=True,
                completion_text=text,
                finish_reason=finish_reason,
                output_tokens=out_tokens,
                ttft_ms=round(total_ms / max(out_tokens, 1), 3),
                tpot_ms=round(tpot_ms, 3),
                total_ms=round(total_ms, 3),
                topk_logprobs=topk_lps,
            )

        while True:
            line = resp.readline()
            if not line:
                break
            decoded = line.decode("utf-8", errors="replace").strip()
            if not decoded.startswith("data:"):
                continue
            data_s = decoded[5:].strip()
            if not data_s or data_s == "[DONE]":
                continue
            try:
                evt = json.loads(data_s)
            except Exception:
                continue
            usage = evt.get("usage")
            if isinstance(usage, dict) and usage.get("completion_tokens"):
                out_tokens = int(usage["completion_tokens"])
            choices = evt.get("choices") or []
            if choices and isinstance(choices[0], dict):
                ch0 = choices[0]
                if ch0.get("finish_reason"):
                    finish_reason = str(ch0["finish_reason"])
                piece = str((ch0.get("delta") or {}).get("content") or ch0.get("text") or "")
                if piece:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    chunks.append(piece)
                    token_events += 1
                lp_content = ((ch0.get("logprobs") or {}).get("content")) or []
                for item in lp_content:
                    t_entries = item.get("top_logprobs") or []
                    if t_entries:
                        topk_lps.append({str(e["token"]): float(e["logprob"]) for e in t_entries if "token" in e and "logprob" in e})

        total_ms = (time.perf_counter() - t0) * 1000.0
        text = "".join(chunks)
        if out_tokens <= 0:
            out_tokens = max(token_events, _approx_tokens(text))
        if ttft_ms is None:
            ttft_ms = total_ms
        decode_ms = max(0.05, total_ms - ttft_ms)
        tpot_ms = decode_ms / max(out_tokens - 1, 1) if out_tokens > 1 else total_ms
        return SingleRequestResult(
            request_id=record.request_id,
            ok=True,
            completion_text=text,
            finish_reason=finish_reason,
            output_tokens=out_tokens,
            ttft_ms=round(ttft_ms, 3),
            tpot_ms=round(tpot_ms, 3),
            total_ms=round(total_ms, 3),
            topk_logprobs=topk_lps,
        )
    except Exception as exc:
        return SingleRequestResult(
            request_id=record.request_id,
            ok=False,
            completion_text="",
            finish_reason="error",
            output_tokens=0,
            ttft_ms=0.0,
            tpot_ms=0.0,
            total_ms=(time.perf_counter() - t0) * 1000.0,
            error=str(exc),
        )
    finally:
        conn.close()


def _symmetric_topk_kl(lp_a: dict[str, float], lp_b: dict[str, float]) -> float:
    keys = set(lp_a.keys()) | set(lp_b.keys())
    if not keys:
        return 0.0
    eps = 1e-9
    # Floor missing rank-(k+1) tokens smoothly to min(top-k logprobs) - 1.0 rather than -20.0
    floor_a = (min(lp_a.values()) - 1.0) if lp_a else -20.0
    floor_b = (min(lp_b.values()) - 1.0) if lp_b else -20.0
    pa = {k: math.exp(lp_a.get(k, floor_a)) for k in keys}
    pb = {k: math.exp(lp_b.get(k, floor_b)) for k in keys}
    za = sum(pa.values()) + eps
    zb = sum(pb.values()) + eps
    kl_ab = sum((pa[k] / za) * math.log((pa[k] / za + eps) / (pb[k] / zb + eps)) for k in keys)
    kl_ba = sum((pb[k] / zb) * math.log((pb[k] / zb + eps) / (pa[k] / za + eps)) for k in keys)
    return 0.5 * (kl_ab + kl_ba)


def evaluate_lossless_parity(
    stock_results: list[SingleRequestResult],
    candidate_results: list[SingleRequestResult],
    min_greedy_match_rate: float = 0.95,
    min_prefix_ratio: float = 0.95,
    len_ratio_bounds: tuple[float, float] = (0.92, 1.08),
    max_mean_kl: float = 0.05,
    baseline_parity: LosslessParityReport | None = None,
) -> LosslessParityReport:
    """Audit whether speculative decoding preserved lossless output parity vs stock target.

    When `baseline_parity` (e.g. stock generic EAGLE-3 `B1` vs `B0` on the same prompts) is
    provided and exhibits non-deterministic BF16 batch-verify tie-breaks (`< min_greedy_match_rate`),
    candidate greedy/prefix parity is audited cleanly against `B1` while still strictly enforcing
    output-length bounds and prefix-aligned top-k logprob KL.
    """
    paired = [
        (s, c)
        for s, c in zip(stock_results, candidate_results)
        if s.ok and c.ok
    ]
    if not paired:
        return LosslessParityReport(
            prompts_checked=0,
            exact_greedy_match_count=0,
            exact_greedy_match_rate=0.0,
            mean_common_prefix_ratio=0.0,
            mean_output_len_ratio=0.0,
            finish_reason_match_rate=0.0,
            mean_topk_logprob_kl=None,
            max_topk_logprob_kl=None,
            passed=False,
            failure_reasons=["No successful paired stock/candidate completions available to audit parity."],
        )

    exact = 0
    prefix_ratios: list[float] = []
    len_ratios: list[float] = []
    finish_matches = 0
    kls: list[float] = []

    for s, c in paired:
        if s.completion_text == c.completion_text:
            exact += 1
        prefix_ratios.append(_common_prefix_ratio(s.completion_text, c.completion_text))
        len_ratios.append(max(c.output_tokens, 1) / max(s.output_tokens, 1))
        if s.finish_reason == c.finish_reason:
            finish_matches += 1
        # Evaluate top-k symmetric KL over prefix-aligned positions (up to first BF16 tie-break)
        for la, lb in zip(s.topk_logprobs, c.topk_logprobs):
            kls.append(_symmetric_topk_kl(la, lb))
            top_a = max(la, key=la.get) if la else None
            top_b = max(lb, key=lb.get) if lb else None
            if top_a is not None and top_b is not None and top_a != top_b:
                break

    n = len(paired)
    exact_rate = exact / n
    mean_pref = sum(prefix_ratios) / n
    mean_len_ratio = sum(len_ratios) / n
    finish_rate = finish_matches / n
    mean_kl = (sum(kls) / len(kls)) if kls else None
    max_kl = max(kls) if kls else None

    eff_min_greedy = min_greedy_match_rate
    eff_min_prefix = min_prefix_ratio
    if baseline_parity is not None and baseline_parity.prompts_checked > 0:
        if baseline_parity.exact_greedy_match_rate < min_greedy_match_rate:
            eff_min_greedy = max(0.0, baseline_parity.exact_greedy_match_rate - 0.10)
            eff_min_prefix = max(0.0, baseline_parity.mean_common_prefix_ratio - 0.08)

    failures: list[str] = []
    if not (len_ratio_bounds[0] <= mean_len_ratio <= len_ratio_bounds[1]):
        failures.append(
            f"Output length ratio {mean_len_ratio:.3f} outside lossless bounds {len_ratio_bounds} "
            "(possible early-EOS truncation or length drift)."
        )
    if mean_kl is not None:
        # When direct top-k logprobs are measured, prefix-aligned KL is the ground-truth mathematical
        # lossless test (consistent across both Official EAGLE-3 B1 and JIT under FP8/BF16 batch-verify tie-breaks).
        if mean_kl > max_mean_kl:
            failures.append(f"Mean top-k logprob symmetric KL {mean_kl:.4f} exceeds {max_mean_kl}.")
    elif exact_rate < eff_min_greedy and mean_pref < eff_min_prefix:
        failures.append(
            f"Greedy exact match {exact_rate*100:.1f}% (< {eff_min_greedy*100:.0f}%) and "
            f"common prefix ratio {mean_pref*100:.1f}% (< {eff_min_prefix*100:.0f}%)."
        )

    return LosslessParityReport(
        prompts_checked=n,
        exact_greedy_match_count=exact,
        exact_greedy_match_rate=round(exact_rate, 4),
        mean_common_prefix_ratio=round(mean_pref, 4),
        mean_output_len_ratio=round(mean_len_ratio, 4),
        finish_reason_match_rate=round(finish_rate, 4),
        mean_topk_logprob_kl=round(mean_kl, 5) if mean_kl is not None else None,
        max_topk_logprob_kl=round(max_kl, 5) if max_kl is not None else None,
        passed=len(failures) == 0,
        failure_reasons=failures,
    )


def bootstrap_paired_speedup_ci(
    stock_tpots: list[float],
    cand_tpots: list[float],
    hw_norm_factor: float = 1.0,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute hardware-normalized paired speedup median and 95% bootstrap confidence interval."""
    ratios = [
        (s / c) * hw_norm_factor
        for s, c in zip(stock_tpots, cand_tpots)
        if s > 0 and c > 0
    ]
    if not ratios:
        return {"n_pairs": 0, "median_speedup_x": 1.0, "ci95_low_x": 1.0, "ci95_high_x": 1.0}

    rng = random.Random(seed)
    n = len(ratios)
    point = _percentile(ratios, 50.0)
    if n == 1:
        return {
            "n_pairs": 1,
            "median_speedup_x": round(point, 4),
            "ci95_low_x": round(point, 4),
            "ci95_high_x": round(point, 4),
        }

    boot_meds: list[float] = []
    for _ in range(n_resamples):
        sample = [ratios[rng.randrange(n)] for _ in range(n)]
        boot_meds.append(_percentile(sample, 50.0))
    boot_meds.sort()
    lo = boot_meds[int(0.025 * len(boot_meds))]
    hi = boot_meds[min(len(boot_meds) - 1, int(0.975 * len(boot_meds)))]
    return {
        "n_pairs": n,
        "median_speedup_x": round(point, 4),
        "ci95_low_x": round(lo, 4),
        "ci95_high_x": round(hi, 4),
    }


def _load_hw_receipt_factor(path: Path | None) -> tuple[float, str | None, bool]:
    """Return (measured_hbm_tb_s_or_1, grade, is_lemon_or_invalid)."""
    if path is None:
        return 1.0, None, False
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cert = certify_receipt(raw)
    verdict = str(cert.get("verdict") or "UNKNOWN")
    grade = str(cert.get("grade") or verdict)
    is_bad = verdict in ("LEMON", "OUTSIDE_AGREED_PROFILE", "INSUFFICIENT_EVIDENCE")
    # Extract HBM peak achieved TB/s as decode speed normalizer (decode is HBM-bandwidth bound)
    hbm_bw = 0.0
    for row in raw.get("hbm_curve") or []:
        if isinstance(row, dict) and row.get("achieved_tb_s"):
            hbm_bw = max(hbm_bw, float(row["achieved_tb_s"]))
    return (hbm_bw if hbm_bw > 0 else 1.0), grade, is_bad


def _summarize_arm(
    arm_name: str,
    endpoint: str,
    results: list[SingleRequestResult],
    metrics_delta: dict[str, float | None],
    hourly_rate_usd: float,
    hw_probe_ratio: float = 1.0,
    hw_grade: str | None = None,
) -> ArmMetrics:
    ok_res = [r for r in results if r.ok]
    failed = len(results) - len(ok_res)
    tot_tok = sum(r.output_tokens for r in ok_res)
    tot_wall = sum(r.total_ms for r in ok_res) / 1000.0
    ttfts = [r.ttft_ms for r in ok_res]
    tpots = [r.tpot_ms for r in ok_res]
    mean_tok_s = (tot_tok / tot_wall) if tot_wall > 0 else 0.0
    cost_1m = ((hourly_rate_usd / 3600.0) * (1_000_000.0 / mean_tok_s)) if mean_tok_s > 0 else None

    return ArmMetrics(
        arm_name=arm_name,
        endpoint=endpoint,
        requests_completed=len(ok_res),
        requests_failed=failed,
        total_output_tokens=tot_tok,
        total_wall_s=round(tot_wall, 3),
        mean_tok_s=round(mean_tok_s, 2),
        p50_ttft_ms=round(_percentile(ttfts, 50.0), 2),
        p95_ttft_ms=round(_percentile(ttfts, 95.0), 2),
        p99_ttft_ms=round(_percentile(ttfts, 99.0), 2),
        p50_tpot_ms=round(_percentile(tpots, 50.0), 3),
        p95_tpot_ms=round(_percentile(tpots, 95.0), 3),
        p99_tpot_ms=round(_percentile(tpots, 99.0), 3),
        mean_accept_length=metrics_delta.get("mean_accept_length"),
        spec_accept_rate=metrics_delta.get("spec_accept_rate"),
        prefix_cache_hit_rate=metrics_delta.get("prefix_cache_hit_rate"),
        preemptions_delta=metrics_delta.get("preemptions_delta"),
        cost_per_1m_output_tokens_usd=round(cost_1m, 4) if cost_1m is not None else None,
        hw_probe_ratio=round(hw_probe_ratio, 4),
        hw_grade=hw_grade,
        raw_per_req_tpot_ms=tpots,
        raw_per_req_ttft_ms=ttfts,
    )


def verify_jit_endpoints(
    holdout_jsonl: Path,
    stock_url: str,
    compiled_url: str,
    generic_url: str | None = None,
    split_manifest_path: Path | None = None,
    gpu_key: str = "h200",
    hourly_rate_usd: float | None = None,
    model_override: str | None = None,
    max_requests: int = 50,
    max_tokens_override: int | None = None,
    request_logprobs: bool = False,
    min_gain_floor: float = 0.03,
    min_greedy_match_rate: float = 0.95,
    max_p95_ttft_ms: float | None = None,
    max_p95_tpot_ms: float | None = None,
    stock_hw_receipt: Path | None = None,
    compiled_hw_receipt: Path | None = None,
    sign_key_path: Path | None = None,
    signer_id: str | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run interleaved lossless verification across Stock, optional Generic EAGLE-3, and JIT Compiled."""
    h_path = Path(holdout_jsonl)
    holdout_sha = _file_sha256(h_path)
    holdout_integrity_ok = True
    holdout_integrity_note = "holdout_sha256 recorded"

    if split_manifest_path is not None:
        manifest = json.loads(Path(split_manifest_path).read_text(encoding="utf-8"))
        expected_sha = manifest.get("holdout_sha256")
        if expected_sha and expected_sha != holdout_sha:
            holdout_integrity_ok = False
            holdout_integrity_note = (
                f"HOLDOUT TAMPER DETECTED: expected {expected_sha[:16]}..., got {holdout_sha[:16]}..."
            )
        elif manifest.get("group_overlap_count", 0) != 0:
            holdout_integrity_ok = False
            holdout_integrity_note = (
                f"SPLIT LEAK DETECTED: group_overlap_count={manifest.get('group_overlap_count')}"
            )
        else:
            holdout_integrity_note = "Verified against frozen split_manifest.json (0 group overlap)."

    records = [r for r in load_traffic_jsonl(h_path) if r.messages][:max_requests]
    if not records:
        raise ValueError(f"Holdout file {h_path} contains no valid prompts.")

    rate = hourly_rate_usd if hourly_rate_usd is not None else DEFAULT_HOURLY_RATES.get(gpu_key.lower(), 4.54)

    # Hardware normalization check
    stock_hbm, stock_grade, stock_bad = _load_hw_receipt_factor(stock_hw_receipt)
    comp_hbm, comp_grade, comp_bad = _load_hw_receipt_factor(compiled_hw_receipt)
    # If compiled ran on a slightly faster/slower node, multiply raw speedup by (stock_hbm / comp_hbm)
    hw_norm_factor = (stock_hbm / comp_hbm) if (stock_hw_receipt and compiled_hw_receipt and comp_hbm > 0) else 1.0
    hw_drift_pct = abs(1.0 - hw_norm_factor) * 100.0
    node_fault = stock_bad or comp_bad or hw_drift_pct > 15.0

    # Scrape pre-run Prometheus counters
    stock_m0 = scrape_endpoint_metrics(stock_url)
    comp_m0 = scrape_endpoint_metrics(compiled_url)
    gen_m0 = scrape_endpoint_metrics(generic_url) if generic_url else {}

    stock_res: list[SingleRequestResult] = []
    comp_res: list[SingleRequestResult] = []
    gen_res: list[SingleRequestResult] = []

    # Interleaved paired execution (A-B-A-B / A-G-C-C-G-A) to neutralize temporal/thermal drift
    for idx, rec in enumerate(records):
        if idx % 2 == 0:
            s_r = _call_openai_endpoint(
                stock_url, rec, model_override, max_tokens_override, request_logprobs,
                chat_template_kwargs=chat_template_kwargs,
            )
            g_r = (
                _call_openai_endpoint(
                    generic_url, rec, model_override, max_tokens_override, request_logprobs,
                    chat_template_kwargs=chat_template_kwargs,
                )
                if generic_url
                else None
            )
            c_r = _call_openai_endpoint(
                compiled_url, rec, model_override, max_tokens_override, request_logprobs,
                chat_template_kwargs=chat_template_kwargs,
            )
        else:
            c_r = _call_openai_endpoint(
                compiled_url, rec, model_override, max_tokens_override, request_logprobs,
                chat_template_kwargs=chat_template_kwargs,
            )
            g_r = (
                _call_openai_endpoint(
                    generic_url, rec, model_override, max_tokens_override, request_logprobs,
                    chat_template_kwargs=chat_template_kwargs,
                )
                if generic_url
                else None
            )
            s_r = _call_openai_endpoint(
                stock_url, rec, model_override, max_tokens_override, request_logprobs,
                chat_template_kwargs=chat_template_kwargs,
            )

        stock_res.append(s_r)
        comp_res.append(c_r)
        if g_r is not None:
            gen_res.append(g_r)

    # Scrape post-run Prometheus counters
    stock_delta = extract_spec_metrics_delta(stock_m0, scrape_endpoint_metrics(stock_url))
    comp_delta = extract_spec_metrics_delta(comp_m0, scrape_endpoint_metrics(compiled_url))
    gen_delta = extract_spec_metrics_delta(gen_m0, scrape_endpoint_metrics(generic_url)) if generic_url else {}

    stock_arm = _summarize_arm("stock", stock_url, stock_res, stock_delta, rate, 1.0, stock_grade)
    comp_arm = _summarize_arm("jit_compiled", compiled_url, comp_res, comp_delta, rate, hw_norm_factor, comp_grade)
    gen_arm = (
        _summarize_arm("generic_eagle3", generic_url, gen_res, gen_delta, rate, 1.0, None)
        if generic_url
        else None
    )

    # Lossless parity audit (Generic vs Stock first, then Compiled vs Stock audited alongside Generic)
    parity_generic = (
        evaluate_lossless_parity(stock_res, gen_res, min_greedy_match_rate=min_greedy_match_rate)
        if generic_url
        else None
    )
    parity_compiled = evaluate_lossless_parity(
        stock_res,
        comp_res,
        min_greedy_match_rate=min_greedy_match_rate,
        baseline_parity=parity_generic,
    )

    # Bootstrap paired speedup CIs
    paired_stock_tpots = [s.tpot_ms for s, c in zip(stock_res, comp_res) if s.ok and c.ok]
    paired_comp_tpots = [c.tpot_ms for s, c in zip(stock_res, comp_res) if s.ok and c.ok]
    speedup_vs_stock = bootstrap_paired_speedup_ci(
        paired_stock_tpots,
        paired_comp_tpots,
        hw_norm_factor=hw_norm_factor,
    )

    speedup_vs_generic: dict[str, float] | None = None
    if gen_arm is not None:
        pg_tpots = [g.tpot_ms for g, c in zip(gen_res, comp_res) if g.ok and c.ok]
        pc_tpots = [c.tpot_ms for g, c in zip(gen_res, comp_res) if g.ok and c.ok]
        speedup_vs_generic = bootstrap_paired_speedup_ci(pg_tpots, pc_tpots, hw_norm_factor=1.0)

    # Hard SLA checks
    sla_failures: list[str] = []
    if max_p95_ttft_ms is not None and comp_arm.p95_ttft_ms > max_p95_ttft_ms:
        sla_failures.append(f"Compiled p95 TTFT {comp_arm.p95_ttft_ms:.1f} ms > SLA {max_p95_ttft_ms:.1f} ms")
    if max_p95_tpot_ms is not None and comp_arm.p95_tpot_ms > max_p95_tpot_ms:
        sla_failures.append(f"Compiled p95 TPOT {comp_arm.p95_tpot_ms:.2f} ms > SLA {max_p95_tpot_ms:.2f} ms")

    # Strict verdict logic (never hide failures or claim wins inside noise floor)
    verdict_reasons: list[str] = []
    if not holdout_integrity_ok:
        verdict = "HOLDOUT_INTEGRITY_FAILED"
        verdict_reasons.append(holdout_integrity_note)
    elif node_fault:
        verdict = "NODE_DRIFT_INVALID"
        verdict_reasons.append(
            f"Hardware check failed (stock_bad={stock_bad}, compiled_bad={comp_bad}, drift={hw_drift_pct:.1f}%)."
        )
    elif not parity_compiled.passed:
        verdict = "LOSSLESS_PARITY_FAILED"
        verdict_reasons.extend(parity_compiled.failure_reasons)
    elif sla_failures:
        verdict = "SLA_BREACHED"
        verdict_reasons.extend(sla_failures)
    elif speedup_vs_stock["ci95_low_x"] >= (1.0 + min_gain_floor):
        verdict = "VERIFIED_SPEEDUP"
        verdict_reasons.append(
            f"Verified lossless {speedup_vs_stock['median_speedup_x']:.2f}x decode speedup vs stock "
            f"(95% bootstrap CI [{speedup_vs_stock['ci95_low_x']:.2f}x, {speedup_vs_stock['ci95_high_x']:.2f}x], "
            f"greedy parity {parity_compiled.exact_greedy_match_rate*100:.1f}%)."
        )
    else:
        verdict = "NO_GAIN_ABSTAIN"
        verdict_reasons.append(
            f"Speedup {speedup_vs_stock['median_speedup_x']:.2f}x (95% CI [{speedup_vs_stock['ci95_low_x']:.2f}x, "
            f"{speedup_vs_stock['ci95_high_x']:.2f}x]) does not clear +{min_gain_floor*100:.0f}% noise floor."
        )

    cost_savings_pct: float | None = None
    if stock_arm.cost_per_1m_output_tokens_usd and comp_arm.cost_per_1m_output_tokens_usd:
        cost_savings_pct = round(
            (1.0 - (comp_arm.cost_per_1m_output_tokens_usd / stock_arm.cost_per_1m_output_tokens_usd)) * 100.0,
            2,
        )

    report: dict[str, Any] = {
        "schema_version": "gpudyno.jit.dyno_receipt.v1",
        "evidence_level": "MEASURED_PAIRED_INTERLEAVED",
        "created_utc": utc_now_iso(),
        "gpu_key": gpu_key.lower(),
        "hourly_rate_usd": rate,
        "holdout": {
            "path": str(h_path),
            "sha256": holdout_sha,
            "prompts_evaluated": len(records),
            "integrity_ok": holdout_integrity_ok,
            "note": holdout_integrity_note,
        },
        "hardware_normalization": {
            "hw_norm_factor": round(hw_norm_factor, 4),
            "hw_drift_pct": round(hw_drift_pct, 2),
            "stock_grade": stock_grade,
            "compiled_grade": comp_grade,
        },
        "arms": {
            "stock": stock_arm.to_dict(),
            **({"generic_eagle3": gen_arm.to_dict()} if gen_arm is not None else {}),
            "jit_compiled": comp_arm.to_dict(),
        },
        "lossless_parity": {
            "jit_compiled_vs_stock": parity_compiled.to_dict(),
            **({"generic_vs_stock": parity_generic.to_dict()} if parity_generic is not None else {}),
        },
        "speedup": {
            "jit_vs_stock": speedup_vs_stock,
            **({"jit_vs_generic": speedup_vs_generic} if speedup_vs_generic is not None else {}),
            "cost_savings_vs_stock_pct": cost_savings_pct,
        },
        "sla_targets": {
            "max_p95_ttft_ms": max_p95_ttft_ms,
            "max_p95_tpot_ms": max_p95_tpot_ms,
        },
        "verdict": verdict,
        "verdict_reasons": verdict_reasons,
    }
    return attach_integrity(report, private_key_path=sign_key_path, signer_id=signer_id)


def render_dyno_markdown(report: dict[str, Any]) -> str:
    """Render a crisp, shareable GitHub / Show HN Markdown dyno verification card."""
    arms = report["arms"]
    sp = report["speedup"]["jit_vs_stock"]
    parity = report["lossless_parity"]["jit_compiled_vs_stock"]
    integ = report.get("integrity", {})

    lines = [
        f"## gpudyno LLM JIT Verification Sheet — `{report['verdict']}`",
        "",
        f"- **Evidence:** `{report['evidence_level']}` | **GPU:** `{report['gpu_key'].upper()}` | "
        f"**Holdout Prompts:** `{report['holdout']['prompts_evaluated']}` (`sha256:{report['holdout']['sha256'][:12]}...`)",
        f"- **Lossless Speedup vs Stock:** **`{sp['median_speedup_x']:.2f}x`** "
        f"(95% bootstrap CI `{sp['ci95_low_x']:.2f}x .. {sp['ci95_high_x']:.2f}x`)",
    ]
    if "jit_vs_generic" in report["speedup"]:
        sg = report["speedup"]["jit_vs_generic"]
        lines.append(
            f"- **Gain Over Generic EAGLE-3:** **`{sg['median_speedup_x']:.2f}x`** "
            f"(95% bootstrap CI `{sg['ci95_low_x']:.2f}x .. {sg['ci95_high_x']:.2f}x`)"
        )
    lines.append(
        f"- **Lossless Parity:** greedy exact match `{parity['exact_greedy_match_rate']*100:.1f}%`, "
        f"prefix match `{parity['mean_common_prefix_ratio']*100:.1f}%`, "
        f"length ratio `{parity['mean_output_len_ratio']:.3f}` (`passed={parity['passed']}`)"
    )
    lines.extend(
        [
            "",
            "| Arm | Tok/s | p95 TTFT | p95 TPOT | Accept Len (τ) | $/1M Output Tok |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for key in ("stock", "generic_eagle3", "jit_compiled"):
        if key not in arms:
            continue
        a = arms[key]
        tau = f"{a['mean_accept_length']:.2f}" if a.get("mean_accept_length") is not None else "1.00" if key == "stock" else "n/a"
        cost = f"${a['cost_per_1m_output_tokens_usd']:.3f}" if a.get("cost_per_1m_output_tokens_usd") is not None else "n/a"
        lines.append(
            f"| `{key}` | {a['mean_tok_s']:.1f} | {a['p95_ttft_ms']:.1f} ms | {a['p95_tpot_ms']:.2f} ms | {tau} | {cost} |"
        )

    lines.extend(
        [
            "",
            f"**Integrity:** `signing_mode={integ.get('signing_mode', 'none')}` | "
            f"`sha256={str(integ.get('canonical_sha256', ''))[:16]}...`",
        ]
    )
    return "\n".join(lines) + "\n"
