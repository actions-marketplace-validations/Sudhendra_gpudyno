"""Empirical Concurrency Crossover Sweeper (`c in {1, 4, 8, 16, 32}`) for `gpudyno jit`.

Zero fabricated scaling curves: runs real concurrent OpenAI request waves against
Stock (`B0`), Generic EAGLE-3 (`B1`), and `gpudyno JIT` endpoints, records exact
per-request TTFT/TPOT, aggregate system throughput (`total_output_tokens / wall_s`),
and SGLang `/metrics` acceptance length `tau`, and computes the honest concurrency
crossover point where speculative decoding still wins vs where compute saturation
narrows or reverses throughput gains.
"""

from __future__ import annotations

import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from typing import Any, Sequence

from .schema import TrafficRecord
from .verifier import (
    SingleRequestResult,
    SpecMetricsPoller,
    _call_openai_endpoint,
)


@dataclass
class ConcurrencyPoint:
    """Measured telemetry for one `(arm, concurrency)` operating point."""

    arm_name: str
    concurrency: int
    requests_sent: int
    requests_ok: int
    wall_s: float
    total_output_tokens: int
    aggregate_tok_s: float
    per_user_mean_tok_s: float
    p50_tpot_ms: float
    p95_tpot_ms: float
    p50_ttft_ms: float
    usd_per_1m_output_tokens: float
    mean_accept_length: float | None = None
    spec_accept_rate: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return float(s[idx])


def measure_concurrency_point(
    *,
    arm_name: str,
    endpoint_url: str,
    records: Sequence[TrafficRecord],
    concurrency: int,
    hourly_rate_usd: float,
    model_override: str | None = None,
    max_tokens_override: int | None = None,
    timeout_s: float = 180.0,
    chat_template_kwargs: dict[str, Any] | None = None,
    warmup_requests: int = 2,
) -> tuple[ConcurrencyPoint, list[SingleRequestResult]]:
    """Execute a real concurrent wave of `len(records)` requests at `concurrency` workers."""
    c = max(1, int(concurrency))
    recs = list(records)
    if not recs:
        raise ValueError("records must be non-empty for concurrency measurement")

    for w_rec in recs[: max(0, min(warmup_requests, len(recs)))]:
        _call_openai_endpoint(
            endpoint_url,
            w_rec,
            model_override=model_override,
            max_tokens_override=min(64, max_tokens_override or 64),
            timeout_s=timeout_s,
            chat_template_kwargs=chat_template_kwargs,
        )

    t0 = time.perf_counter()
    results: list[SingleRequestResult] = [None] * len(recs)  # type: ignore[list-item]
    with SpecMetricsPoller(endpoint_url, interval_s=1.5) as poller:
        with ThreadPoolExecutor(max_workers=c) as pool:
            futs = {
                pool.submit(
                    _call_openai_endpoint,
                    endpoint_url,
                    rec,
                    model_override=model_override,
                    max_tokens_override=max_tokens_override,
                    timeout_s=timeout_s,
                    chat_template_kwargs=chat_template_kwargs,
                ): idx
                for idx, rec in enumerate(recs)
            }
            for fut in as_completed(futs):
                idx = futs[fut]
                results[idx] = fut.result()
    wall_s = max(1e-6, time.perf_counter() - t0)
    delta = poller.delta()

    ok_res = [r for r in results if r.ok and r.output_tokens > 0]
    total_out = sum(r.output_tokens for r in ok_res)
    agg_tok_s = total_out / wall_s
    per_user_tok_s = [r.output_tokens / max(1e-6, r.total_ms / 1000.0) for r in ok_res]
    tpots = [r.tpot_ms for r in ok_res if r.tpot_ms > 0]
    ttfts = [r.ttft_ms for r in ok_res if r.ttft_ms > 0]
    usd_per_1m = (hourly_rate_usd / 3600.0) * (1_000_000.0 / max(agg_tok_s, 1e-6))

    pt = ConcurrencyPoint(
        arm_name=arm_name,
        concurrency=c,
        requests_sent=len(recs),
        requests_ok=len(ok_res),
        wall_s=round(wall_s, 3),
        total_output_tokens=total_out,
        aggregate_tok_s=round(agg_tok_s, 2),
        per_user_mean_tok_s=round(statistics.mean(per_user_tok_s), 2) if per_user_tok_s else 0.0,
        p50_tpot_ms=round(_percentile(tpots, 50.0), 3),
        p95_tpot_ms=round(_percentile(tpots, 95.0), 3),
        p50_ttft_ms=round(_percentile(ttfts, 50.0), 3),
        usd_per_1m_output_tokens=round(usd_per_1m, 4),
        mean_accept_length=delta.get("mean_accept_length"),
        spec_accept_rate=delta.get("spec_accept_rate"),
    )
    return pt, results


def summarize_concurrency_crossover(
    stock_points: Sequence[ConcurrencyPoint],
    generic_points: Sequence[ConcurrencyPoint],
    jit_points: Sequence[ConcurrencyPoint],
) -> dict[str, Any]:
    """Compare Stock vs Generic EAGLE-3 vs JIT across concurrency levels and locate honest crossover `c*`."""
    s_map = {p.concurrency: p for p in stock_points}
    g_map = {p.concurrency: p for p in generic_points}
    j_map = {p.concurrency: p for p in jit_points}
    levels = sorted(set(s_map) & set(j_map))

    rows: list[dict[str, Any]] = []
    highest_jit_wins_stock: int | None = None
    first_stock_beats_jit: int | None = None

    for c in levels:
        sp = s_map[c]
        jp = j_map[c]
        gp = g_map.get(c)
        jit_vs_stock_agg = round(jp.aggregate_tok_s / max(sp.aggregate_tok_s, 1e-6), 3)
        jit_vs_stock_tpot = round(sp.p50_tpot_ms / max(jp.p50_tpot_ms, 1e-6), 3)
        jit_vs_gen_agg = round(jp.aggregate_tok_s / max(gp.aggregate_tok_s, 1e-6), 3) if gp else None
        jit_vs_gen_pct = round(((jp.aggregate_tok_s / max(gp.aggregate_tok_s, 1e-6)) - 1.0) * 100.0, 2) if gp else None

        if jit_vs_stock_agg > 1.03:
            highest_jit_wins_stock = c
        elif first_stock_beats_jit is None and jit_vs_stock_agg <= 1.0:
            first_stock_beats_jit = c

        rows.append(
            {
                "concurrency": c,
                "stock_agg_tok_s": sp.aggregate_tok_s,
                "generic_agg_tok_s": gp.aggregate_tok_s if gp else None,
                "jit_agg_tok_s": jp.aggregate_tok_s,
                "stock_p50_tpot_ms": sp.p50_tpot_ms,
                "generic_p50_tpot_ms": gp.p50_tpot_ms if gp else None,
                "jit_p50_tpot_ms": jp.p50_tpot_ms,
                "generic_tau": gp.mean_accept_length if gp else None,
                "jit_tau": jp.mean_accept_length,
                "jit_vs_stock_agg_x": jit_vs_stock_agg,
                "jit_vs_stock_tpot_x": jit_vs_stock_tpot,
                "jit_vs_generic_agg_x": jit_vs_gen_agg,
                "jit_vs_generic_gain_pct": jit_vs_gen_pct,
                "stock_usd_per_1m": sp.usd_per_1m_output_tokens,
                "jit_usd_per_1m": jp.usd_per_1m_output_tokens,
            }
        )

    return {
        "levels_evaluated": levels,
        "highest_concurrency_jit_beats_stock": highest_jit_wins_stock,
        "first_concurrency_stock_catches_jit": first_stock_beats_jit,
        "rows": rows,
    }


__all__ = [
    "ConcurrencyPoint",
    "measure_concurrency_point",
    "summarize_concurrency_crossover",
]
