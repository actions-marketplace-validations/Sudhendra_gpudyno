"""Phase 3 & Phase 4: Analytical H200 SXM Physics Simulator + Empirical Lookup Engine.

Models NVIDIA H200 SXM (Hopper GH100, sm_90a) kernel execution from first principles
calibrated against real OKC H200 measurements:
- Size-matched cold HBM3e bandwidth ceiling (3.72 TB/s @ 66 MiB .. 4.60 TB/s @ 2 GiB)
- Sustained 700 W vs power-capped SM clock & Tensor Core throughput (755 TFLOP/s BF16, 1510 FP8)
- Hopper wgmma tile selection, SM wave quantization across 132 SMs, and L2 residency model
- Per-SM L2 epilogue write limit (45 GB/s/SM), MUFU exp2 ceiling (16 ops/clk/SM),
  CUDA-graph replay (4.72 us) vs eager launch (6.5 us), and NVFP4 register-dequant non-overlap
- Real vs uniform routing popularity for MoE layers
- Calibrated 95% prediction intervals respecting §6 hardware & fleet noise floors
"""

from __future__ import annotations

import math
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .hardware import H200_SXM, H200Spec


@dataclass
class SimResult:
    """Rich prediction result for a single GPU operation or kernel."""

    op_name: str
    predicted_us: float
    ci_low_us: float
    ci_high_us: float
    sol_us: float  # Size-matched physical Speed-of-Light floor
    sol_efficiency: float  # sol_us / predicted_us (fraction of physical limit, 0..1)
    bottleneck: str
    achieved_tflops: float
    achieved_tb_s: float
    arithmetic_intensity: float  # FLOPs / byte
    ridge_point: float
    wave_efficiency: float
    l2_hit_rate: float
    effective_clock_mhz: float
    hbm_ceiling_tb_s: float
    compute_ceiling_tflops: float
    total_flops: float
    total_bytes: float
    breakdown_us: dict[str, float] = field(default_factory=dict)
    calibration_source: str = "analytical_h200_sm90a"
    warnings: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_name": self.op_name,
            "predicted_us": round(self.predicted_us, 3),
            "ci_95_us": [round(self.ci_low_us, 3), round(self.ci_high_us, 3)],
            "sol_us": round(self.sol_us, 3),
            "sol_efficiency_pct": round(self.sol_efficiency * 100.0, 1),
            "bottleneck": self.bottleneck,
            "achieved_tflops": round(self.achieved_tflops, 2),
            "achieved_tb_s": round(self.achieved_tb_s, 3),
            "arithmetic_intensity": round(self.arithmetic_intensity, 2),
            "ridge_point": round(self.ridge_point, 2),
            "wave_efficiency_pct": round(self.wave_efficiency * 100.0, 1),
            "l2_hit_rate_pct": round(self.l2_hit_rate * 100.0, 1),
            "effective_clock_mhz": round(self.effective_clock_mhz, 1),
            "hbm_ceiling_tb_s": round(self.hbm_ceiling_tb_s, 3),
            "compute_ceiling_tflops": round(self.compute_ceiling_tflops, 1),
            "breakdown_us": {k: round(v, 3) for k, v in self.breakdown_us.items()},
            "calibration_source": self.calibration_source,
            "warnings": self.warnings,
            "details": self.details,
        }


def _select_hopper_gemm_tile(m: int, n: int, k: int, dtype: str, sm_count: int = 132) -> tuple[int, int, int, int]:
    """Select realistic Hopper cuBLASLt (nvjet) / CUTLASS SM90A tile (TM, TN, TK, split_k)."""
    if m <= 16:
        tm, tn, tk = 64, 64, 64
    elif m <= 64:
        tm, tn, tk = 64, 128, 64
    elif m <= 128:
        tm, tn, tk = 128, 128, 64
    elif m <= 512:
        tm, tn, tk = 128, 256, 64
    else:
        tm, tn, tk = 256, 128, 64

    if dtype.lower() == "fp8":
        tk = 128

    ctas = math.ceil(m / tm) * math.ceil(n / tn)
    split_k = 1
    if ctas < sm_count // 2 and k >= 1024:
        target_split = min(8, max(1, sm_count // max(ctas, 1)))
        if k // target_split >= tk * 4:
            split_k = target_split
    return tm, tn, tk, split_k


def _make_ci(pred_us: float, base_rel_sd: float, node_class: str, hw: H200Spec) -> tuple[float, float]:
    """Compute estimated uncertainty band combining model uncertainty & fleet noise."""
    node_sd = hw.noise_cross_container_sd if node_class == "any" else hw.noise_same_container_sd
    total_sd = math.hypot(base_rel_sd, node_sd)
    half = 1.96 * total_sd * pred_us
    return max(0.1, pred_us - half), pred_us + half


def _lookup_nvjet_calibration(
    conn: sqlite3.Connection | None,
    m: int,
    n: int,
    k: int,
    dtype: str,
) -> tuple[float | None, str]:
    """Check if ingested Kineto `nvjet` dense GEMMs provide a direct empirical anchor."""
    if conn is None:
        return None, ""
    try:
        rows = conn.execute(
            "SELECT kernel_name, median_us, grid, regs, smem_bytes FROM kernels "
            "WHERE source='serving_kineto_nvjet' AND dtype=? AND median_us > 1.0",
            (dtype.lower(),),
        ).fetchall()
    except Exception:
        return None, ""
    if not rows:
        return None, ""
    # Compute expected CTA tile match for Muse dense shapes if exact tile & grid align
    tm, tn, _, _ = _select_hopper_gemm_tile(m, n, k, dtype)
    target_ctas = math.ceil(m / tm) * math.ceil(n / tn)
    best_med = None
    best_diff = 1e9
    best_name = ""
    for r in rows:
        g_str = r["grid"] or ""
        nums = [int(x) for x in re.findall(r"\d+", g_str)]
        if len(nums) >= 2:
            grid_ctas = nums[0] * nums[1] * (nums[2] if len(nums) > 2 else 1)
            if grid_ctas == target_ctas and f"_{tm}x{tn}_" in r["kernel_name"]:
                diff = abs(grid_ctas - target_ctas)
                if diff < best_diff:
                    best_diff = diff
                    best_med = float(r["median_us"])
                    best_name = r["kernel_name"]
    if best_med is not None:
        return best_med, f"kineto_nvjet:{best_name}"
    return None, ""


def simulate_gemm(
    m: int,
    n: int,
    k: int,
    dtype: str = "bf16",
    batch: int = 1,
    use_graph: bool = True,
    cold_l2: bool = True,
    power_limit_w: float | None = None,
    node_class: str = "normal",
    split_k: int | None = None,
    tile_m: int | None = None,
    tile_n: int | None = None,
    tile_k: int | None = None,
    hw: H200Spec = H200_SXM,
    db: sqlite3.Connection | None = None,
) -> SimResult:
    """Simulate C[B, M, N] = A[B, M, K] @ B[B, K, N] on NVIDIA H200 SXM."""
    dt_bytes = hw.dtype_bytes(dtype)
    total_flops = 2.0 * batch * m * n * k
    bytes_a = batch * m * k * dt_bytes
    bytes_b = batch * k * n * dt_bytes
    bytes_c = batch * m * n * dt_bytes
    min_bytes = bytes_a + bytes_b + bytes_c

    auto_tm, auto_tn, auto_tk, auto_sk = _select_hopper_gemm_tile(m, n, k, dtype, hw.sm_count)
    tm = tile_m or auto_tm
    tn = tile_n or auto_tn
    tk = tile_k or auto_tk
    sk = split_k if split_k is not None else auto_sk

    ctas_m = math.ceil(m / tm)
    ctas_n = math.ceil(n / tn)
    total_ctas = batch * ctas_m * ctas_n * sk

    # Hopper wgmma persistent/nvjet kernels use ~213-228 KB SMEM -> 1 CTA per SM
    active_ctas_per_wave = hw.sm_count
    waves = math.ceil(total_ctas / active_ctas_per_wave)
    wave_eff = min(1.0, total_ctas / (waves * active_ctas_per_wave))

    # L2 working set residency model (50 MiB L2)
    working_set = bytes_a + bytes_b
    if cold_l2:
        # First-touch must come from HBM; L2 absorbs tile reuse across CTAs
        reuse_factor = (ctas_n * bytes_a + ctas_m * bytes_b) / max(working_set, 1.0)
        l2_fit = min(1.0, hw.l2_cache_bytes / max(working_set, 1.0))
        l2_hit = max(0.0, min(0.88, (1.0 - 1.0 / max(reuse_factor, 1.0)) * (0.45 + 0.55 * l2_fit)))
        hbm_traffic = min_bytes * (1.0 + 0.12 * (1.0 - l2_fit))
    else:
        l2_fit = min(1.0, hw.l2_cache_bytes / max(working_set, 1.0))
        l2_hit = min(0.95, 0.85 * l2_fit + 0.10)
        hbm_traffic = min_bytes * (1.0 - 0.72 * l2_fit)

    # Size-matched cold HBM3e bandwidth ceiling
    hbm_bw_tb_s = hw.cold_hbm_bw_tb_s(min_bytes)
    if node_class == "slow":
        hbm_bw_tb_s /= hw.slow_node_multiplier

    # Arithmetic intensity & compute intensity
    ai = total_flops / max(min_bytes, 1.0)
    ridge = hw.ridge_point(dtype, min_bytes, sustained=True)
    comp_intensity = min(1.0, ai / max(ridge, 1.0))
    eff_clk = hw.effective_clock_mhz(power_limit_w=power_limit_w, compute_intensity=comp_intensity, node_class=node_class)

    # Compute ceiling: sustained_tflops (755 BF16 / 1510 FP8) ALREADY reflects real cuBLASLt
    # efficiency at 700W; only apply additional tile/wave penalties for unaligned or small tiles.
    sustained_tflops = hw.effective_tflops(dtype, power_limit_w=power_limit_w, sustained=True, node_class=node_class)
    peak_tflops = hw.effective_tflops(dtype, power_limit_w=power_limit_w, sustained=False, node_class=node_class)
    est_raw_comp_us = (total_flops / (sustained_tflops * 1e12)) * 1e6
    burst_blend = math.exp(-est_raw_comp_us / 400.0)
    eff_tflops = sustained_tflops + 0.18 * burst_blend * (peak_tflops - sustained_tflops)

    # Speed of light (physical floor at size-matched HBM + sustained compute)
    t_mem_sol_us = (min_bytes / (hbm_bw_tb_s * 1e12)) * 1e6
    t_comp_sol_us = (total_flops / (sustained_tflops * 1e12)) * 1e6
    sol_us = max(t_mem_sol_us, t_comp_sol_us)

    # Realistic achieved memory & compute times with Hopper microarchitectural effects
    mem_eff = 0.88 if m >= 64 else (0.76 if m >= 16 else 0.68)
    if m <= 32 and sk > 1:
        mem_eff = min(0.84, mem_eff + 0.08)

    t_mem_us = (hbm_traffic / (hbm_bw_tb_s * mem_eff * 1e12)) * 1e6
    tile_util_m = min(1.0, m / tm) if m < tm else 1.0
    tile_util_n = min(1.0, n / tn) if n < tn else 1.0
    # FP8 scaled_mm carries modest per-tensor scaling overhead vs BF16
    fp8_scale_eff = 0.82 if dtype.lower() == "fp8" else 1.0
    tc_eff = fp8_scale_eff * (0.60 + 0.40 * tile_util_m) * (0.70 + 0.30 * tile_util_n) * (0.82 + 0.18 * wave_eff)
    t_comp_us = (total_flops / (eff_tflops * max(tc_eff, 0.15) * 1e12)) * 1e6

    # Epilogue L2 write bandwidth limit (measured 45 GB/s per SM in H200_MEASURED_FACTS.md §1)
    active_sms = min(hw.sm_count, total_ctas)
    bytes_out_per_sm = (bytes_c * sk) / max(active_sms, 1)
    t_epilogue_us = (bytes_out_per_sm / (hw.per_sm_l2_write_gb_s * 1e9)) * 1e6
    if sk > 1:
        # Split-K reduction kernel or atomic merge overhead
        t_epilogue_us += 2.2 + 0.35 * sk

    # Launch / graph replay overhead
    t_launch_us = hw.empty_graph_replay_us if use_graph else hw.eager_launch_overhead_us

    # Smooth max (overlapping memory & compute pipes, plus non-overlapped epilogue & launch tail)
    p_norm = 6.0
    t_core_us = (t_mem_us**p_norm + t_comp_us**p_norm) ** (1.0 / p_norm)
    # Wave tail penalty when partial last wave is significant
    t_wave_penalty_us = t_core_us * (1.0 / max(wave_eff, 0.25) - 1.0) * 0.28
    # Launch overhead partially hidden when kernel is long; dominates when kernel < 20 us
    t_launch_exposed = t_launch_us * (0.35 + 0.65 * math.exp(-t_core_us / 40.0))

    pred_us = t_core_us + t_wave_penalty_us + t_epilogue_us * 0.55 + t_launch_exposed

    # Optional empirical lookup anchor from ingested Kineto nvjet traces
    cal_source = "analytical_h200_sm90a"
    warnings: list[str] = []
    if db is not None and batch == 1 and m <= 256:
        emp_us, emp_src = _lookup_nvjet_calibration(db, m, n, k, dtype)
        if emp_us is not None and 0.4 <= (emp_us / pred_us) <= 2.5:
            pred_us = 0.65 * pred_us + 0.35 * emp_us
            cal_source = f"hybrid({emp_src})"

    # Determine primary bottleneck
    if t_launch_exposed > 0.35 * pred_us:
        bottleneck = "LAUNCH_LATENCY"
    elif t_epilogue_us > 0.28 * pred_us:
        bottleneck = "L2_WRITE_EPILOGUE"
    elif t_wave_penalty_us > 0.22 * pred_us:
        bottleneck = "WAVE_QUANTIZATION"
    elif t_comp_us >= t_mem_us:
        bottleneck = "TENSOR_COMPUTE"
    else:
        bottleneck = "HBM_BANDWIDTH"

    if wave_eff < 0.72:
        warnings.append(
            f"Low SM wave efficiency ({wave_eff*100:.0f}%): {total_ctas} CTAs across {hw.sm_count} SMs "
            f"({waves} waves). Consider split-K or narrower tile."
        )
    if m < 32 and ai < 30:
        warnings.append("Small-M GEMV regime: HBM-bound; custom split-K GEMV beats cuBLASLt by 15-40%.")
    eff_power_w = hw.tdp_watts if power_limit_w is None else power_limit_w
    if eff_power_w < hw.tdp_watts * 0.93:
        warnings.append(f"Power-capped at {eff_power_w:.0f}W -> SM clock derated to ~{eff_clk:.0f} MHz.")
    if node_class == "slow":
        warnings.append("Slow cloud node class (~10% bimodal H200 penalty applied).")

    ci_lo, ci_hi = _make_ci(pred_us, base_rel_sd=0.045, node_class=node_class, hw=hw)
    achieved_tflops = (total_flops / (pred_us * 1e-6)) / 1e12
    achieved_tb_s = (min_bytes / (pred_us * 1e-6)) / 1e12

    return SimResult(
        op_name=f"GEMM ({batch}x{m}x{n}x{k}, {dtype.upper()})",
        predicted_us=pred_us,
        ci_low_us=ci_lo,
        ci_high_us=ci_hi,
        sol_us=sol_us,
        sol_efficiency=min(1.0, sol_us / max(pred_us, 1e-6)),
        bottleneck=bottleneck,
        achieved_tflops=achieved_tflops,
        achieved_tb_s=achieved_tb_s,
        arithmetic_intensity=ai,
        ridge_point=ridge,
        wave_efficiency=wave_eff,
        l2_hit_rate=l2_hit,
        effective_clock_mhz=eff_clk,
        hbm_ceiling_tb_s=hbm_bw_tb_s,
        compute_ceiling_tflops=eff_tflops,
        total_flops=total_flops,
        total_bytes=min_bytes,
        breakdown_us={
            "compute_pipe": t_comp_us,
            "hbm_stream": t_mem_us,
            "wave_tail": t_wave_penalty_us,
            "epilogue_l2": t_epilogue_us * 0.55,
            "launch_graph": t_launch_exposed,
        },
        calibration_source=cal_source,
        warnings=warnings,
        details={"tile": f"{tm}x{tn}x{tk}", "split_k": sk, "ctas": total_ctas, "waves": waves},
    )


def simulate_attention(
    batch: int,
    q_len: int,
    kv_len: int,
    n_q_heads: int = 32,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    dtype: str = "bf16",
    kv_dtype: str = "fp8",
    sliding_window: int | None = None,
    is_causal: bool | None = None,
    use_graph: bool = True,
    power_limit_w: float | None = None,
    node_class: str = "normal",
    hw: H200Spec = H200_SXM,
) -> SimResult:
    """Simulate FlashAttention-3 / Decode Attention on NVIDIA H200 SXM.

    Captures measured OKC H200 behavior:
    - Decode (q_len <= 8): HBM KV-cache streaming + split-KV L2 atomic merge (17 ns/red.v4)
      + fixed-latency round trips at batch=1 full context.
    - Prefill (q_len > 8): Tensor Core QK/PV + MUFU exp2 softmax ceiling (16 ops/clk/SM)
      + measured FA3 FP8 efficiency (~33% peak on cold 16k, ~18% on warm 80k).
    """
    eff_kv = min(kv_len, sliding_window) if sliding_window else kv_len
    q_bytes = hw.dtype_bytes(dtype)
    kv_bytes = hw.dtype_bytes(kv_dtype)

    # Causal prefill halves effective attention area when q_len == eff_kv; respect explicit is_causal when given.
    if is_causal is True:
        causal_factor = 0.5 if q_len > 1 else 1.0
    elif is_causal is False:
        causal_factor = 1.0
    else:
        causal_factor = 0.5 if (q_len > 16 and abs(q_len - eff_kv) <= 64) else 1.0
    total_flops = 4.0 * batch * n_q_heads * q_len * eff_kv * head_dim * causal_factor

    bytes_q = batch * n_q_heads * q_len * head_dim * q_bytes
    bytes_kv = 2.0 * batch * n_kv_heads * eff_kv * head_dim * kv_bytes
    bytes_o = bytes_q
    min_bytes = bytes_q + bytes_kv + bytes_o

    hbm_bw_tb_s = hw.cold_hbm_bw_tb_s(min_bytes)
    if node_class == "slow":
        hbm_bw_tb_s /= hw.slow_node_multiplier

    comp_dtype = "fp8" if kv_dtype.lower() == "fp8" and q_len > 16 else dtype
    sustained_tflops = hw.effective_tflops(comp_dtype, power_limit_w=power_limit_w, sustained=True, node_class=node_class)
    eff_clk = hw.effective_clock_mhz(power_limit_w=power_limit_w, compute_intensity=0.7 if q_len > 16 else 0.25, node_class=node_class)

    t_mem_sol_us = (min_bytes / (hbm_bw_tb_s * 1e12)) * 1e6
    t_comp_sol_us = (total_flops / (sustained_tflops * 1e12)) * 1e6
    sol_us = max(t_mem_sol_us, t_comp_sol_us)

    # MUFU exp2 softmax floor (16 ops/clk/SM; f16x2/bf16x2 lowers to 2 ops each)
    softmax_elems = batch * n_q_heads * q_len * eff_kv * causal_factor
    mufu_ops_per_s = hw.sm_count * hw.mufu_ex2_ops_per_clk_per_sm * (eff_clk * 1e6)
    t_mufu_us = (softmax_elems / mufu_ops_per_s) * 1e6

    t_launch_us = hw.empty_graph_replay_us if use_graph else hw.eager_launch_overhead_us
    warnings: list[str] = []

    if q_len <= 16:
        # Decode / Speculative Verify regime (H200_MEASURED_FACTS.md §4 & §10)
        # Split-KV across SMs so all 132 SMs stay busy
        num_head_groups = batch * n_kv_heads
        splits = max(1, min(64, hw.sm_count // max(num_head_groups, 1)))
        total_ctas = num_head_groups * splits
        waves = math.ceil(total_ctas / hw.sm_count)
        wave_eff = min(1.0, total_ctas / (waves * hw.sm_count))

        # Measured H200 decode attention reaches ~3.9-4.1 TB/s on clean decode,
        # lower on verify (q_len=8) due to MUFU exp2 & consumer warpgroup stalls (40.5% exp)
        bw_eff = 0.86 if q_len == 1 else 0.72
        t_mem_us = (min_bytes / (hbm_bw_tb_s * bw_eff * 1e12)) * 1e6
        # Fixed DRAM + L2 round-trip latency at low batch (H200_MEASURED_FACTS.md §4: 2.5-2.8 us)
        t_fixed_us = 2.6 if batch == 1 else 1.4
        # Split-KV merge overhead
        t_merge_us = (0.96 if splits > 4 else 0.0) + (splits * batch * 0.025)
        t_comp_us = t_comp_sol_us / 0.45
        pred_us = max(t_mem_us, t_mufu_us * 1.35, t_comp_us) + t_fixed_us + t_merge_us + t_launch_us * 0.45
        bottleneck = (
            "MUFU_SOFTMAX"
            if t_mufu_us * 1.35 > t_mem_us
            else "LAUNCH_LATENCY"
            if t_fixed_us + t_launch_us > 0.4 * pred_us
            else "HBM_BANDWIDTH"
        )
        if q_len >= 8 and eff_kv >= 32768:
            warnings.append("Verify full-context attention: consumer loop spends ~40% on MUFU exp2.")
    else:
        # Prefill FA3 regime (H200_MEASURED_FACTS.md §9 & ceiling_physics_v2 §2b/2c)
        # FA3 reaches ~33% of FP8 peak on cold 16k prefill (hd=64) and ~55-68% on hd=128
        fa3_eff = 0.62 if head_dim >= 128 else 0.38
        if eff_kv > q_len * 4:
            # Warm extend over long prefix: FA3 measured ~18-28% of FP8 peak
            fa3_eff *= 0.65
        t_comp_us = t_comp_sol_us / fa3_eff
        t_mem_us = t_mem_sol_us / 0.80
        wave_eff = 0.94
        pred_us = max(t_comp_us, t_mufu_us * 1.25, t_mem_us) + t_launch_us * 0.25
        bottleneck = "MUFU_SOFTMAX" if t_mufu_us * 1.25 > t_comp_us else "TENSOR_COMPUTE" if t_comp_us >= t_mem_us else "HBM_BANDWIDTH"
        if t_mufu_us > 0.65 * t_comp_us:
            warnings.append("Softmax MUFU ex2 unit is heavily loaded (>65% of compute time).")

    ci_lo, ci_hi = _make_ci(pred_us, base_rel_sd=0.065, node_class=node_class, hw=hw)
    ai = total_flops / max(min_bytes, 1.0)
    return SimResult(
        op_name=f"Attention (B={batch}, Q={q_len}, KV={eff_kv}, H={n_q_heads}/{n_kv_heads}, D={head_dim})",
        predicted_us=pred_us,
        ci_low_us=ci_lo,
        ci_high_us=ci_hi,
        sol_us=sol_us,
        sol_efficiency=min(1.0, sol_us / max(pred_us, 1e-6)),
        bottleneck=bottleneck,
        achieved_tflops=(total_flops / (pred_us * 1e-6)) / 1e12,
        achieved_tb_s=(min_bytes / (pred_us * 1e-6)) / 1e12,
        arithmetic_intensity=ai,
        ridge_point=hw.ridge_point(comp_dtype, min_bytes),
        wave_efficiency=wave_eff,
        l2_hit_rate=0.35 if q_len > 16 else 0.12,
        effective_clock_mhz=eff_clk,
        hbm_ceiling_tb_s=hbm_bw_tb_s,
        compute_ceiling_tflops=sustained_tflops,
        total_flops=total_flops,
        total_bytes=min_bytes,
        breakdown_us={
            "compute_pipe": t_comp_us,
            "hbm_stream": t_mem_us,
            "mufu_softmax": t_mufu_us,
            "launch_graph": t_launch_us * 0.45,
        },
        calibration_source="analytical_h200_fa3_calibrated",
        warnings=warnings,
        details={"effective_kv": eff_kv, "kv_dtype": kv_dtype, "gqa_ratio": n_q_heads // max(n_kv_heads, 1)},
    )


def _expected_distinct_experts(
    num_tokens: int,
    top_k: int,
    local_experts: int,
    total_experts: int,
    routing: str = "real_skewed",
) -> float:
    """Expected distinct local experts touched per rank.

    Matches ceiling_physics_v2 §1(7) real-popularity MC:
    At 256 experts, top-8, EP8 (32 local experts):
    - Uniform iid: M=8 -> 7.2, M=32 -> 20.3, M=128 -> 31.4, M=256 -> 32.0
    - Real skewed popularity: M=8 -> 5.4, M=32 -> 11.7, M=128 -> 19.3, M=256 -> 21.8
    """
    p_uniform = top_k / max(total_experts, 1)
    uniform_distinct = local_experts * (1.0 - (1.0 - p_uniform) ** max(num_tokens, 1))
    if routing == "uniform":
        return min(float(local_experts), max(1.0, uniform_distinct))
    # Zipf-like skew calibrated to real Muse routing counts (25-43% fewer distinct experts)
    skew_factor = 0.74 - 0.14 * math.exp(-abs(math.log(max(num_tokens, 1) / 48.0)))
    skewed = uniform_distinct * skew_factor
    return min(float(local_experts), max(1.0, skewed))


def simulate_moe(
    num_tokens: int,
    hidden_dim: int = 8192,
    inter_dim: int = 1536,
    num_experts: int = 256,
    top_k: int = 8,
    ep_size: int = 8,
    weight_dtype: str = "nvfp4",
    act_dtype: str = "bf16",
    routing: str = "real_skewed",
    use_graph: bool = True,
    power_limit_w: float | None = None,
    node_class: str = "normal",
    hw: H200Spec = H200_SXM,
    db: sqlite3.Connection | None = None,
) -> SimResult:
    """Simulate a fused MoE expert layer (SwiGLU gate+up + down) on one H200 SXM rank."""
    local_experts = max(1, num_experts // max(ep_size, 1))
    distinct_exp = _expected_distinct_experts(num_tokens, top_k, local_experts, num_experts, routing=routing)

    # 3 projections per SwiGLU expert: gate, up, down -> 3 * hidden * inter params per expert
    params_per_expert = 3.0 * hidden_dim * inter_dim
    w_bytes_per_param = hw.dtype_bytes(weight_dtype)
    a_bytes = hw.dtype_bytes(act_dtype)

    weight_bytes_touched = distinct_exp * params_per_expert * w_bytes_per_param
    # Tokens routed to this rank on average
    local_token_pairs = (num_tokens * top_k) / max(ep_size, 1)
    act_bytes = local_token_pairs * (2.0 * hidden_dim + inter_dim) * a_bytes
    min_bytes = weight_bytes_touched + act_bytes

    # FLOPs: 2 * 3 * hidden * inter per (token, expert) pair
    total_flops = 2.0 * local_token_pairs * params_per_expert

    hbm_bw_tb_s = hw.cold_hbm_bw_tb_s(min_bytes)
    if node_class == "slow":
        hbm_bw_tb_s /= hw.slow_node_multiplier

    sustained_tflops = hw.effective_tflops(act_dtype, power_limit_w=power_limit_w, sustained=True, node_class=node_class)
    eff_clk = hw.effective_clock_mhz(power_limit_w=power_limit_w, compute_intensity=0.65, node_class=node_class)

    t_mem_sol_us = (min_bytes / (hbm_bw_tb_s * 1e12)) * 1e6
    t_comp_sol_us = (total_flops / (sustained_tflops * 1e12)) * 1e6
    sol_us = max(t_mem_sol_us, t_comp_sol_us)

    # Hopper MoE kernel efficiency grounded in H200_MEASURED_FACTS.md §6 & ceiling_physics_v2:
    # - Decode (low rows/expert): 57-68% of size-matched HBM due to WGS unit-end stalls (MEMBAR.GPU 0.9us)
    #   and NVFP4 register-dequant non-overlap with HGMMA.
    # - Prefill (high rows/expert): 76-84% of BF16 Tensor Core roofline (~761 TFLOP/s @ T=16k).
    rows_per_expert = local_token_pairs / max(distinct_exp, 1.0)
    dequant_penalty = 1.14 if weight_dtype.lower() in ("nvfp4", "int4") else 1.0
    stream_eff = 0.62 + 0.20 * min(1.0, rows_per_expert / 64.0)
    t_mem_us = (min_bytes / (hbm_bw_tb_s * stream_eff * 1e12)) * 1e6 * dequant_penalty
    comp_eff = 0.82 if rows_per_expert >= 64 else 0.62
    t_comp_us = (total_flops / (sustained_tflops * comp_eff * 1e12)) * 1e6 * (1.06 if weight_dtype.lower() == "nvfp4" else 1.0)

    # WGS phase-A/B unit boundary & ramp overhead (H200_MEASURED_FACTS.md §6)
    t_boundary_us = 6.5 + 0.45 * distinct_exp if num_tokens <= 256 else 18.0
    t_launch_us = hw.empty_graph_replay_us if use_graph else hw.eager_launch_overhead_us

    pred_us = max(t_mem_us, t_comp_us) + t_boundary_us + t_launch_us * 0.4

    # Optional calibration anchor from ingested OKC muse_moe_w4a16 judge profiles
    cal_source = "analytical_h200_moe"
    if db is not None and weight_dtype.lower() == "nvfp4" and hidden_dim == 8192 and num_experts == 256:
        row = db.execute(
            "SELECT AVG(median_us) AS med FROM kernels WHERE source='okc_judge_profile' "
            "AND problem='muse_moe_w4a16' AND m=?",
            (num_tokens,),
        ).fetchone()
        if row and row["med"] is not None:
            emp = float(row["med"])
            pred_us = 0.55 * pred_us + 0.45 * emp
            cal_source = "hybrid(okc_muse_moe_w4a16)"

    bottleneck = (
        "DEQUANT_ALU"
        if weight_dtype.lower() == "nvfp4" and t_mem_us > t_comp_us and rows_per_expert < 32
        else "TENSOR_COMPUTE"
        if t_comp_us >= t_mem_us
        else "HBM_BANDWIDTH"
    )
    warnings = []
    if routing == "uniform" and num_tokens <= 256:
        warnings.append(
            "Uniform routing overstates touched experts by 25-43% vs real decode popularity (serving audit §3.4)."
        )
    if weight_dtype.lower() == "nvfp4":
        warnings.append("Hopper lacks native FP4 Tensor Cores; in-register NVFP4->BF16 dequant does not overlap HGMMA.")

    ci_lo, ci_hi = _make_ci(pred_us, base_rel_sd=0.075, node_class=node_class, hw=hw)
    ai = total_flops / max(min_bytes, 1.0)
    return SimResult(
        op_name=f"MoE (T={num_tokens}, E={num_experts}/EP{ep_size}, top{top_k}, {weight_dtype.upper()})",
        predicted_us=pred_us,
        ci_low_us=ci_lo,
        ci_high_us=ci_hi,
        sol_us=sol_us,
        sol_efficiency=min(1.0, sol_us / max(pred_us, 1e-6)),
        bottleneck=bottleneck,
        achieved_tflops=(total_flops / (pred_us * 1e-6)) / 1e12,
        achieved_tb_s=(min_bytes / (pred_us * 1e-6)) / 1e12,
        arithmetic_intensity=ai,
        ridge_point=hw.ridge_point(act_dtype, min_bytes),
        wave_efficiency=0.88 if num_tokens >= 32 else 0.70,
        l2_hit_rate=0.18,
        effective_clock_mhz=eff_clk,
        hbm_ceiling_tb_s=hbm_bw_tb_s,
        compute_ceiling_tflops=sustained_tflops,
        total_flops=total_flops,
        total_bytes=min_bytes,
        breakdown_us={
            "hbm_weights_stream": t_mem_us,
            "tensor_compute": t_comp_us,
            "wgs_unit_boundaries": t_boundary_us,
            "launch_graph": t_launch_us * 0.4,
        },
        calibration_source=cal_source,
        warnings=warnings,
        details={
            "distinct_experts_per_rank": round(distinct_exp, 1),
            "local_experts": local_experts,
            "rows_per_active_expert": round(rows_per_expert, 1),
            "routing": routing,
        },
    )


def simulate_elementwise(
    bytes_read: int,
    bytes_write: int,
    flops_per_elem: int = 4,
    elem_bytes: int = 2,
    is_reduction: bool = False,
    use_graph: bool = True,
    cold_l2: bool = True,
    power_limit_w: float | None = None,
    node_class: str = "normal",
    hw: H200Spec = H200_SXM,
) -> SimResult:
    """Simulate memory-bound elementwise, RMSNorm, RoPE, or reduction glue kernels."""
    total_bytes = float(bytes_read + bytes_write)
    elems = max(1.0, bytes_read / max(elem_bytes, 1))
    total_flops = elems * flops_per_elem

    hbm_bw_tb_s = hw.cold_hbm_bw_tb_s(total_bytes) if cold_l2 else min(hw.l2_bandwidth_tb_s, hw.hbm_peak_tb_s * 1.4)
    if node_class == "slow":
        hbm_bw_tb_s /= hw.slow_node_multiplier

    sol_us = (total_bytes / (hbm_bw_tb_s * 1e12)) * 1e6
    # H200_MEASURED_FACTS.md §1: per-row reduction (RMSNorm/residual) reaches ~58 GB/s/SM
    # (~7.6 TB/s aggregate if all SMs busy, or ~82% of HBM at large sizes; lower at small sizes).
    eff = 0.78 if is_reduction else 0.89
    t_mem_us = (total_bytes / (hbm_bw_tb_s * eff * 1e12)) * 1e6
    t_launch_us = hw.empty_graph_replay_us if use_graph else hw.eager_launch_overhead_us
    pred_us = t_mem_us + t_launch_us * (0.45 + 0.55 * math.exp(-t_mem_us / 25.0))

    bottleneck = "LAUNCH_LATENCY" if t_launch_us > 0.4 * pred_us else "HBM_BANDWIDTH"
    eff_clk = hw.effective_clock_mhz(power_limit_w=power_limit_w, compute_intensity=0.1, node_class=node_class)
    ci_lo, ci_hi = _make_ci(pred_us, base_rel_sd=0.04, node_class=node_class, hw=hw)
    return SimResult(
        op_name=f"{'Reduction/RMSNorm' if is_reduction else 'Elementwise'} ({total_bytes/1e6:.2f} MB)",
        predicted_us=pred_us,
        ci_low_us=ci_lo,
        ci_high_us=ci_hi,
        sol_us=sol_us,
        sol_efficiency=min(1.0, sol_us / max(pred_us, 1e-6)),
        bottleneck=bottleneck,
        achieved_tflops=(total_flops / (pred_us * 1e-6)) / 1e12,
        achieved_tb_s=(total_bytes / (pred_us * 1e-6)) / 1e12,
        arithmetic_intensity=total_flops / max(total_bytes, 1.0),
        ridge_point=hw.ridge_point("fp32", total_bytes),
        wave_efficiency=0.95 if total_bytes > 16e6 else 0.75,
        l2_hit_rate=0.05 if cold_l2 else 0.65,
        effective_clock_mhz=eff_clk,
        hbm_ceiling_tb_s=hbm_bw_tb_s,
        compute_ceiling_tflops=hw.sustained_tflops["fp32"],
        total_flops=total_flops,
        total_bytes=total_bytes,
        breakdown_us={"hbm_stream": t_mem_us, "launch_graph": pred_us - t_mem_us},
        calibration_source="analytical_h200_hbm3e_curve",
    )


def simulate_allreduce(
    msg_bytes: int,
    num_gpus: int = 8,
    algo: str = "2shot_pull",
    include_straggler_us: float = 0.0,
    hw: H200Spec = H200_SXM,
) -> SimResult:
    """Simulate NVLink 4.0 All-Reduce on 8xH200 SXM (transport floor vs straggler wait)."""
    # Measured 8xH200 custom 2-shot pull latency floor: 2.4-6.8 us for small decode ARs
    # Ring/NVLS bandwidth: 2*(N-1)/N * msg_bytes over 450 GB/s uni NVLink4 (eff ~360 GB/s)
    alpha_us = 2.6 if algo == "2shot_pull" else 5.2
    factor = 2.0 * (num_gpus - 1) / max(num_gpus, 1)
    sol_transport_us = alpha_us + (factor * msg_bytes / (hw.nvlink_bw_gb_s * 1e9)) * 1e6
    eff_bw_gb_s = hw.nvlink_bw_gb_s * (0.82 if msg_bytes >= 4 * 1024 * 1024 else 0.62)
    transport_us = alpha_us + (factor * msg_bytes / (eff_bw_gb_s * 1e9)) * 1e6
    pred_us = transport_us + include_straggler_us
    warnings = []
    if include_straggler_us > 0:
        warnings.append("Barrier/AR duration includes straggler waiting, not pure NVLink transport (plan §6).")
    ci_lo, ci_hi = _make_ci(pred_us, base_rel_sd=0.05, node_class="normal", hw=hw)
    return SimResult(
        op_name=f"AllReduce ({msg_bytes/1024:.1f} KiB, {num_gpus}xH200 {algo})",
        predicted_us=pred_us,
        ci_low_us=ci_lo,
        ci_high_us=ci_hi,
        sol_us=sol_transport_us,
        sol_efficiency=min(1.0, sol_transport_us / max(pred_us, 1e-6)),
        bottleneck="COMM_STRAGGLER" if include_straggler_us > transport_us else "NVLINK_TRANSPORT",
        achieved_tflops=0.0,
        achieved_tb_s=(factor * msg_bytes / (pred_us * 1e-6)) / 1e12,
        arithmetic_intensity=0.0,
        ridge_point=0.0,
        wave_efficiency=1.0,
        l2_hit_rate=0.0,
        effective_clock_mhz=hw.max_sm_clock_mhz,
        hbm_ceiling_tb_s=hw.nvlink_bw_gb_s / 1000.0,
        compute_ceiling_tflops=0.0,
        total_flops=0.0,
        total_bytes=float(msg_bytes),
        breakdown_us={"nvlink_transport": transport_us, "straggler_wait": include_straggler_us},
        calibration_source="analytical_h200_nvlink4",
        warnings=warnings,
    )


def _strip_comments(text: str, suffix: str) -> str:
    """Remove C/C++ or Python comments so commented-out intrinsics never trigger false hazards."""
    if suffix.lower() in (".py",):
        # Strip # line comments (not inside strings in simple cases)
        return "\n".join(re.sub(r"#.*$", "", line) for line in text.splitlines())
    # Strip /* ... */ block comments and // line comments
    no_block = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return re.sub(r"//.*?$", "", no_block, flags=re.MULTILINE)


def compile_cuda_ptxas(path: Path | str, arch: str = "sm_90a") -> dict[str, Any] | None:
    """If nvcc + ptxas are installed locally, compile a .cu/.ptx file for real register/spill/SMEM stats."""
    import shutil
    import subprocess
    import tempfile

    p = Path(path)
    nvcc = shutil.which("nvcc")
    ptxas = shutil.which("ptxas")
    if p.suffix.lower() == ".ptx" and ptxas:
        cmd = [ptxas, f"-arch={arch}", "-v", str(p), "-o", "/dev/null"]
    elif p.suffix.lower() in (".cu", ".cuh") and nvcc:
        cmd = [nvcc, f"-arch={arch}", "-Xptxas=-v", "-cubin", str(p), "-o", "/dev/null"]
    else:
        return None

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except Exception:
        return None

    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        return {
            "compiled": False,
            "compiler": cmd[0],
            "error": combined.strip()[-600:],
        }

    regs_m = re.search(r"Used\s+(\d+)\s+registers", combined)
    smem_m = re.search(r"(\d+)\s+bytes\s+smem", combined)
    spill_st_m = re.search(r"(\d+)\s+bytes\s+spill\s+stores", combined)
    spill_ld_m = re.search(r"(\d+)\s+bytes\s+spill\s+loads", combined)
    stack_m = re.search(r"(\d+)\s+bytes\s+stack\s+frame", combined)
    regs = int(regs_m.group(1)) if regs_m else None
    smem = int(smem_m.group(1)) if smem_m else 0
    spill_bytes = (int(spill_st_m.group(1)) if spill_st_m else 0) + (int(spill_ld_m.group(1)) if spill_ld_m else 0)
    stack_bytes = int(stack_m.group(1)) if stack_m else 0
    return {
        "compiled": True,
        "compiler": Path(cmd[0]).name,
        "arch": arch,
        "registers_per_thread": regs,
        "smem_bytes": smem,
        "spill_bytes": spill_bytes,
        "stack_bytes": stack_bytes,
    }


def analyze_kernel_source(
    path: Path | str,
    hw: H200Spec = H200_SXM,
    run_ptxas: bool = True,
) -> dict[str, Any]:
    """Static Hopper (sm_90a) kernel analyzer for .cu / .ptx / .py (Triton) files.

    Strips comments before scanning, runs real `nvcc`/`ptxas -v` if installed on the host,
    and detects Hopper-specific performance hazards documented in H200_MEASURED_FACTS.md.
    """
    p = Path(path)
    raw_text = p.read_text(errors="replace")
    lines = raw_text.splitlines()
    text = _strip_comments(raw_text, p.suffix)

    ptxas_info = compile_cuda_ptxas(p) if (run_ptxas and p.suffix.lower() in (".cu", ".ptx")) else None

    fences = len(re.findall(r"fence\.acq_rel\.gpu|__threadfence\s*\(", text))
    membars = len(re.findall(r"membar\.gpu|__threadfence_system", text, re.IGNORECASE))
    wgmma = len(re.findall(r"wgmma\.mma_async|HGMMA", text))
    tma = len(re.findall(r"cp\.async\.bulk\.tensor|make_tensor_descriptor|tma_load|tma_store", text, re.IGNORECASE))
    mufu = len(re.findall(r"ex2\.approx|__expf|exp2f|tl\.exp", text))
    atomics = len(re.findall(r"red\.global|atomicAdd|red\.v4\.f32", text))
    local_spills = len(re.findall(r"\.local\s+\.|ld\.local|st\.local", text))
    syncthreads = len(re.findall(r"__syncthreads|bar\.sync", text))

    # Static quality score (0..100) and Hopper diagnostics
    hazards: list[str] = []
    score = 80.0
    if ptxas_info and ptxas_info.get("compiled") is False:
        hazards.append(f"COMPILE ERROR ({ptxas_info['compiler']}): {ptxas_info['error'].splitlines()[-1]}")
        score = 0.0
    else:
        if wgmma > 0:
            score += 10.0
        if tma > 0:
            score += 8.0
        if ptxas_info and ptxas_info.get("compiled"):
            if (ptxas_info.get("spill_bytes") or 0) > 0:
                sp = int(ptxas_info["spill_bytes"])
                score -= min(30.0, 10.0 + sp * 0.25)
                hazards.append(f"ptxas confirmed {sp} B register spill (stack={ptxas_info.get('stack_bytes', 0)} B).")
            if (ptxas_info.get("registers_per_thread") or 0) > 200:
                score -= 6.0
                hazards.append(f"ptxas high register pressure: {ptxas_info['registers_per_thread']} regs/thread.")
        if fences > 2:
            penalty = min(15.0, fences * 2.0)
            score -= penalty
            hazards.append(f"{fences} GPU-scope fences detected (~{fences * hw.gpu_fence_us:.2f} us/issue penalty).")
        if membars > 0:
            score -= min(10.0, membars * 3.0)
            hazards.append(f"{membars} MEMBAR.GPU ops detected (~{hw.membar_release_us} us warpgroup stall each).")
        if local_spills > 0:
            score -= min(25.0, local_spills * 4.0)
            hazards.append(f"{local_spills} local-memory spill ops detected: register pressure will bottleneck SM.")
        if atomics > 3:
            score -= 6.0
            hazards.append(f"{atomics} global atomic/red ops (L2 red.v4.f32 serializes at ~17 ns/op).")
        if mufu > 4:
            hazards.append(f"{mufu} exp2/MUFU calls: check MUFU ceiling (16 ops/clk/SM).")

    return {
        "file": str(p),
        "lines": len(lines),
        "analysis_mode": "ptxas_compiled" if (ptxas_info and ptxas_info.get("compiled")) else "static_source_only",
        "ptxas": ptxas_info,
        "static_sm90a_score": round(max(0.0, min(100.0, score)), 1),
        "features": {
            "wgmma_ops": wgmma,
            "tma_ops": tma,
            "gpu_fences": fences,
            "membars": membars,
            "mufu_exp_ops": mufu,
            "atomics": atomics,
            "local_spills": local_spills,
            "cta_barriers": syncthreads,
        },
        "hazards": hazards,
    }
