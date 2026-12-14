"""Company / SME Workload Sizing & GPU Buying Advisor (`gpudyno size`).

Answers the exact questions a startup or enterprise asks before renting a GPU:
1. Will my model + users + context fit in VRAM, or will it OOM?
2. How fast will it feel (tok/s per user, total tok/s, time to first token)?
3. Which GPU gives the lowest cost (1x H200 vs 2x H100 vs 2x A100 vs L40S) in $/hr and $/1M tokens?
4. Clear plain-English verdict + exportable 1-page Markdown Pre-Flight Report.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .analytical import simulate_allreduce, simulate_attention, simulate_gemm
from .hardware import DEFAULT_HOURLY_RATES, SPECS, H200Spec


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_b: float
    active_params_b: float
    n_layers: int
    hidden_dim: int
    inter_dim: int
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    default_dtype: str = "bf16"
    is_moe: bool = False


MODEL_CATALOG: dict[str, ModelSpec] = {
    "llama-3-8b": ModelSpec("Llama-3 8B", 8.0, 8.0, 32, 4096, 14336, 32, 8, 128),
    "qwen-3-8b": ModelSpec("Qwen3 8B", 8.2, 8.2, 36, 4096, 12288, 32, 8, 128),
    "mistral-24b": ModelSpec("Mistral Small 24B", 24.0, 24.0, 40, 5120, 32768, 32, 8, 128),
    "gemma-2-27b": ModelSpec("Gemma-2 27B", 27.0, 27.0, 46, 4608, 36864, 32, 16, 128),
    "qwen-3-30b-a3b": ModelSpec("Qwen3 30B-A3B (MoE)", 30.5, 3.3, 48, 2048, 768, 32, 4, 128, is_moe=True),
    "qwen-2.5-32b": ModelSpec("Qwen-2.5 32B", 32.5, 32.5, 64, 5120, 27648, 40, 8, 128),
    "qwen-3-32b": ModelSpec("Qwen3 32B", 32.8, 32.8, 64, 5120, 25600, 64, 8, 128),
    "mixtral-8x7b": ModelSpec("Mixtral 8x7B (MoE)", 46.7, 12.9, 32, 4096, 14336, 32, 8, 128, is_moe=True),
    "llama-3-70b": ModelSpec("Llama-3 70B", 70.6, 70.6, 80, 8192, 28672, 64, 8, 128),
    "llama-3.3-70b": ModelSpec("Llama-3.3 70B", 70.6, 70.6, 80, 8192, 28672, 64, 8, 128),
    "qwen-2.5-72b": ModelSpec("Qwen-2.5 72B", 72.7, 72.7, 80, 8192, 29568, 64, 8, 128),
    "qwen-3-235b": ModelSpec("Qwen3 235B-A22B (MoE)", 235.0, 22.0, 94, 4096, 1536, 64, 4, 128, default_dtype="fp8", is_moe=True),
    "deepseek-v3": ModelSpec("DeepSeek-V3 671B (MoE)", 671.0, 37.0, 61, 7168, 2048, 128, 16, 128, default_dtype="fp8", is_moe=True),
    "deepseek-r1": ModelSpec("DeepSeek-R1 671B (MoE)", 671.0, 37.0, 61, 7168, 2048, 128, 16, 128, default_dtype="fp8", is_moe=True),
}


HF_CATALOG_ALIASES: dict[str, str] = {
    "meta-llama/meta-llama-3-8b-instruct": "llama-3-8b",
    "meta-llama/llama-3.1-8b-instruct": "llama-3-8b",
    "meta-llama/llama-3.3-70b-instruct": "llama-3.3-70b",
    "meta-llama/meta-llama-3-70b-instruct": "llama-3-70b",
    "redhatai/llama-3.3-70b-instruct-fp8-dynamic": "llama-3.3-70b",
    "neuralmagic/llama-3.3-70b-instruct-fp8-dynamic": "llama-3.3-70b",
    "qwen/qwen3-8b": "qwen-3-8b",
    "qwen/qwen3-30b-a3b": "qwen-3-30b-a3b",
    "qwen/qwen3-32b": "qwen-3-32b",
    "qwen/qwen2.5-32b-instruct": "qwen-2.5-32b",
    "qwen/qwen2.5-72b-instruct": "qwen-2.5-72b",
    "qwen/qwen3-235b-a22b": "qwen-3-235b",
    "deepseek-ai/deepseek-v3": "deepseek-v3",
    "deepseek-ai/deepseek-r1": "deepseek-r1",
    "deepseek-ai/deepseek-r1-distill-llama-70b": "llama-3.3-70b",
    "mistralai/mixtral-8x7b-instruct-v0.1": "mixtral-8x7b",
}


def resolve_model(name: str, params_b: float | None = None) -> ModelSpec:
    raw = name.strip()
    key = raw.lower()
    if key in MODEL_CATALOG:
        return MODEL_CATALOG[key]
    if key in HF_CATALOG_ALIASES:
        return MODEL_CATALOG[HF_CATALOG_ALIASES[key]]
    # Live HuggingFace repo ID (`org/model` or `hf://org/model`) or local `config.json` path
    if "/" in raw or raw.endswith(".json"):
        from .hf_models import fetch_hf_model_spec

        return fetch_hf_model_spec(raw)
    # Fuzzy prefix match
    for k, v in MODEL_CATALOG.items():
        if key in k or k in key:
            return v
    # Custom model estimated from parameter count
    pb = params_b or 32.0
    layers = int(round(32 * (pb / 8.0) ** 0.35))
    hidden = int(round(4096 * (pb / 8.0) ** 0.32 / 128.0) * 128)
    inter = int(hidden * 3.5)
    heads = max(16, hidden // 128)
    return ModelSpec(f"Custom {pb:g}B", pb, pb, layers, hidden, inter, heads, max(4, heads // 4), 128)


@dataclass
class GPUOptionEval:
    gpu_key: str
    gpu_name: str
    gpu_count: int
    vram_per_gpu_gb: float
    total_vram_gb: float
    required_vram_gb: float
    single_gpu_fits: bool
    fits: bool
    tok_s_per_user: float
    total_tok_s: float
    ttft_ms: float
    cost_per_hr: float
    total_run_cost: float
    cost_per_1m_tokens: float
    primary_bottleneck: str


@dataclass
class SizingReport:
    model: ModelSpec
    dtype: str
    users: int
    context_len: int
    prompt_len: int
    hours: float
    weights_gb: float
    kv_cache_gb: float
    overhead_gb: float
    required_vram_gb: float
    options: list[GPUOptionEval]
    recommended: GPUOptionEval
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.name,
            "dtype": self.dtype,
            "users": self.users,
            "context_len": self.context_len,
            "hours": self.hours,
            "memory_gb": {
                "weights": round(self.weights_gb, 1),
                "kv_cache": round(self.kv_cache_gb, 1),
                "overhead": round(self.overhead_gb, 1),
                "total_required": round(self.required_vram_gb, 1),
            },
            "recommended": vars(self.recommended),
            "verdict": self.verdict,
            "options": [vars(o) for o in self.options],
        }


def _min_tp_count(required_gb: float, vram_per_gpu: float) -> int:
    for n in (1, 2, 4, 8):
        if required_gb <= n * vram_per_gpu * 0.92:
            return n
    return 16


def evaluate_workload_sizing(
    model_name: str = "llama-3-70b",
    dtype: str | None = None,
    users: int = 8,
    context_len: int = 8192,
    prompt_len: int = 2048,
    hours: float = 4.0,
    params_b: float | None = None,
    rates: dict[str, float] | None = None,
) -> SizingReport:
    """Evaluate VRAM fit, speed, and dollar cost across H200, H100, A100, and L40S."""
    model = resolve_model(model_name, params_b=params_b)
    dt = (dtype or model.default_dtype).lower()
    rate_map = {**DEFAULT_HOURLY_RATES, **(rates or {})}

    # Exact VRAM breakdown
    w_bytes = 2.0 if dt in ("bf16", "fp16") else 1.0 if dt in ("fp8", "int8") else 0.5625
    kv_bytes = 1.0 if dt == "fp8" else 2.0
    weights_gb = (model.params_b * 1e9 * w_bytes) / 1e9
    kv_cache_gb = (
        2.0 * model.n_layers * model.n_kv_heads * model.head_dim * context_len * users * kv_bytes
    ) / 1e9
    overhead_gb = 2.5 + 0.08 * weights_gb
    required_vram_gb = weights_gb + kv_cache_gb + overhead_gb

    options: list[GPUOptionEval] = []
    for key in ("b200", "h200", "h100", "a100", "l40s"):
        hw: H200Spec = SPECS[key]
        single_fits = required_vram_gb <= hw.hbm_capacity_gb * 0.92
        n_gpus = _min_tp_count(required_vram_gb, hw.hbm_capacity_gb)
        fits = n_gpus <= 8

        # Simulate one decode layer on 1/n_gpus shard (TP)
        tp = max(1, min(n_gpus, 8))
        # Dense projections per layer (QKV + O + MLP gate/up/down)
        qkv_n = max(256, (model.hidden_dim + 2 * model.n_kv_heads * model.head_dim) // tp)
        mlp_inter = max(256, model.inter_dim // tp)
        # Active weight scale for MoE vs dense
        active_scale = model.active_params_b / max(model.params_b, 1e-6)

        g_qkv = simulate_gemm(m=users, n=qkv_n, k=model.hidden_dim, dtype=dt, hw=hw)
        g_o = simulate_gemm(m=users, n=model.hidden_dim, k=max(256, model.hidden_dim // tp), dtype=dt, hw=hw)
        g_mlp1 = simulate_gemm(m=users, n=2 * mlp_inter, k=model.hidden_dim, dtype=dt, hw=hw)
        g_mlp2 = simulate_gemm(m=users, n=model.hidden_dim, k=mlp_inter, dtype=dt, hw=hw)
        attn = simulate_attention(
            batch=users, q_len=1, kv_len=context_len // 2,
            n_q_heads=max(1, model.n_q_heads // tp), n_kv_heads=max(1, model.n_kv_heads // tp),
            head_dim=model.head_dim, dtype=dt, kv_dtype="fp8" if dt == "fp8" else "bf16", hw=hw,
        )
        ar_us = 0.0
        if tp > 1:
            ar = simulate_allreduce(msg_bytes=users * model.hidden_dim * 2, num_gpus=tp, hw=hw)
            ar_us = 2.0 * ar.predicted_us  # 2 all-reduces per transformer layer

        # Total decode step time (ms) across all layers
        mlp_part = (g_mlp1.predicted_us + g_mlp2.predicted_us) * (2.0 if model.is_moe else 1.0) * max(active_scale, 0.25)
        layer_us = g_qkv.predicted_us + g_o.predicted_us + mlp_part + attn.predicted_us + ar_us + 18.0
        step_ms = (layer_us * model.n_layers) / 1000.0
        tok_s_user = 1000.0 / max(step_ms, 0.1)
        total_tok_s = tok_s_user * users

        # Simulate prefill TTFT for prompt_len
        p_qkv = simulate_gemm(m=prompt_len, n=qkv_n, k=model.hidden_dim, dtype=dt, hw=hw)
        p_mlp = simulate_gemm(m=prompt_len, n=2 * mlp_inter, k=model.hidden_dim, dtype=dt, hw=hw)
        p_attn = simulate_attention(
            batch=1, q_len=prompt_len, kv_len=prompt_len,
            n_q_heads=max(1, model.n_q_heads // tp), n_kv_heads=max(1, model.n_kv_heads // tp),
            head_dim=model.head_dim, dtype=dt, kv_dtype="fp8" if dt == "fp8" else "bf16", hw=hw,
        )
        ttft_ms = ((p_qkv.predicted_us * 1.8 + p_mlp.predicted_us * 1.5 + p_attn.predicted_us + ar_us * 2.0) * model.n_layers) / 1000.0

        cost_hr = n_gpus * rate_map[key]
        total_cost = cost_hr * hours
        tokens_per_hr = total_tok_s * 3600.0
        cost_per_1m = (cost_hr / max(tokens_per_hr, 1.0)) * 1e6

        options.append(
            GPUOptionEval(
                gpu_key=key,
                gpu_name=hw.name,
                gpu_count=n_gpus,
                vram_per_gpu_gb=hw.hbm_capacity_gb,
                total_vram_gb=n_gpus * hw.hbm_capacity_gb,
                required_vram_gb=required_vram_gb,
                single_gpu_fits=single_fits,
                fits=fits,
                tok_s_per_user=round(tok_s_user, 1),
                total_tok_s=round(total_tok_s, 1),
                ttft_ms=round(ttft_ms, 0),
                cost_per_hr=round(cost_hr, 2),
                total_run_cost=round(total_cost, 2),
                cost_per_1m_tokens=round(cost_per_1m, 3),
                primary_bottleneck=g_mlp1.bottleneck,
            )
        )

    # Choose best option: lowest $/1M tokens among fitting configs (tie-break by fewest GPUs)
    valid = [o for o in options if o.fits]
    h200_opt = next(o for o in options if o.gpu_key == "h200")
    h100_opt = next(o for o in options if o.gpu_key == "h100")

    if not valid:
        recommended = max(options, key=lambda o: o.total_vram_gb)
        verdict = (
            f"NO SINGLE-NODE FIT: {model.name} ({dt.upper()}) requires {required_vram_gb:.1f} GB VRAM, "
            f"exceeding max evaluated capacity ({recommended.gpu_count}x {recommended.gpu_key.upper()} = {recommended.total_vram_gb:.0f} GB). "
            f"Use multi-node TP/PP or lower precision (fp8/nvfp4)."
        )
    else:
        recommended = min(valid, key=lambda o: (o.cost_per_1m_tokens, o.gpu_count))
        if recommended.gpu_key == "h200":
            extra = (
                f"Fits on a single 141 GB H200 (1x H100 would OOM and requires {h100_opt.gpu_count}x H100 at ${h100_opt.cost_per_hr:.2f}/hr)."
                if (h200_opt.gpu_count == 1 and not h100_opt.single_gpu_fits)
                else f"Delivers {h200_opt.tok_s_per_user:.1f} tok/s/user at ${h200_opt.cost_per_1m_tokens:.3f} per 1M tokens."
            )
            verdict = (
                f"RENT {h200_opt.gpu_count}x H200 (${h200_opt.cost_per_hr:.2f}/hr, ${h200_opt.total_run_cost:.2f} for {hours:g}h). {extra}"
            )
        else:
            verdict = (
                f"RENT {recommended.gpu_count}x {recommended.gpu_key.upper()} (${recommended.cost_per_hr:.2f}/hr, "
                f"${recommended.total_run_cost:.2f} for {hours:g}h). Cheaper per token (${recommended.cost_per_1m_tokens:.3f}/1M tok) "
                f"than {h200_opt.gpu_count}x H200 (${h200_opt.cost_per_1m_tokens:.3f}/1M tok) for this workload."
            )

    return SizingReport(
        model=model,
        dtype=dt,
        users=users,
        context_len=context_len,
        prompt_len=prompt_len,
        hours=hours,
        weights_gb=weights_gb,
        kv_cache_gb=kv_cache_gb,
        overhead_gb=overhead_gb,
        required_vram_gb=required_vram_gb,
        options=options,
        recommended=recommended,
        verdict=verdict,
    )


def export_sizing_markdown(rep: SizingReport, out_path: Path | str) -> Path:
    """Export a clean 1-page shareable Pre-Flight Report for customers or team review."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# GPU Pre-Flight Sizing Report: {rep.model.name} ({rep.dtype.upper()})",
        "",
        f"**Workload:** {rep.users} concurrent users | {rep.context_len:,} context tokens | {rep.hours:g}-hour run",
        f"**Estimated VRAM:** **{rep.required_vram_gb:.1f} GB** (Weights: {rep.weights_gb:.1f} GB, KV Cache: {rep.kv_cache_gb:.1f} GB, Runtime Overhead: {rep.overhead_gb:.1f} GB)",
        "",
        f"## Recommendation",
        f"> **{rep.verdict}**",
        "",
        "## Hardware Comparison",
        "| GPU Config | 1-GPU Fit? | Speed (tok/s/user) | Total tok/s | TTFT | $/hr | Run Cost | $/1M Tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for o in rep.options:
        fit_str = "FITS" if o.single_gpu_fits else f"OOM (needs {o.gpu_count}x)"
        lines.append(
            f"| {o.gpu_count}x {o.gpu_key.upper()} ({o.total_vram_gb:.0f} GB) | {fit_str} | "
            f"{o.tok_s_per_user:.1f} | {o.total_tok_s:,.0f} | {o.ttft_ms:,.0f} ms | "
            f"${o.cost_per_hr:.2f} | ${o.total_run_cost:.2f} | ${o.cost_per_1m_tokens:.3f} |"
        )
    lines += [
        "",
        "---",
        "*Generated offline on CPU by `gpudyno` (empirically calibrated NVIDIA H200 SXM simulator).*",
    ]
    p.write_text("\n".join(lines) + "\n")
    return p
