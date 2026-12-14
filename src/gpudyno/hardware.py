"""NVIDIA H200 SXM (Hopper GH100) architectural parameters and empirical hardware limits.

Every measured constant here is grounded in empirical H200 SXM measurements:
- Cold HBM3e read bandwidth curve (66 MiB .. 4 GiB) from OKC H200_MEASURED_FACTS.md
- Sustained BF16 matmul throughput at 700 W (~755 TFLOP/s @ 1.86-1.92 GHz) from stas00 MAMF
- Empty CUDA-graph replay (4.72 us), per-SM L2 write BW (45 GB/s), DSMEM (30 GB/s),
  MUFU ex2 (16 ops/clk/SM), fence & MEMBAR costs, and cluster residency limits.
- Cloud fleet noise floors and bimodal Modal node variance from the OKC serving audit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class H200Spec:
    """Complete architectural & empirically calibrated H200 SXM specification."""

    name: str = "NVIDIA H200 SXM (141GB HBM3e)"
    arch: str = "sm_90a (Hopper GH100)"
    calibration_status: str = "bare_metal_blind_validated"
    sm_count: int = 132
    cuda_cores_per_sm: int = 128
    tensor_cores_per_sm: int = 4
    warps_per_sm_max: int = 64
    registers_per_sm: int = 65536
    max_registers_per_thread: int = 255
    smem_per_sm_bytes: int = 228 * 1024  # 228 KiB configurable shared memory
    l2_cache_bytes: int = 60 * 1024 * 1024  # 60 MiB L2 (verified 62,914,560 B on real H200 SXM)
    hbm_capacity_gb: float = 141.0
    hbm_peak_tb_s: float = 4.80  # Theoretical HBM3e peak
    nvlink_bw_gb_s: float = 450.0  # Unidirectional NVLink 4.0 (900 GB/s bidirectional)
    pcie_bw_gb_s: float = 64.0  # PCIe Gen5 x16 unidirectional

    # Clocks (MHz)
    base_sm_clock_mhz: float = 1095.0
    max_sm_clock_mhz: float = 1980.0
    sustained_sm_clock_mhz: float = 1890.0  # 1.86-1.92 GHz @ 700W sustained BF16
    power_capped_prefill_clock_mhz: float = 1530.0  # Measured T=16384 power-capped GEMM
    mem_clock_mhz: float = 3201.0
    tdp_watts: float = 700.0

    # Peak dense TFLOP/s (at 1980 MHz boost)
    peak_tflops: dict[str, float] = field(
        default_factory=lambda: {
            "fp8": 1979.0,
            "bf16": 989.5,
            "fp16": 989.5,
            "tf32": 494.8,
            "fp32": 67.0,
            "fp64": 33.5,
            "nvfp4": 989.5,  # Hopper has no native FP4 TC; dequants in-register to BF16/FP8
            "int8": 1979.0,
        }
    )

    # Sustained dense TFLOP/s at 700W TDP (empirical MAMF / H200 measurements)
    sustained_tflops: dict[str, float] = field(
        default_factory=lambda: {
            "fp8": 1510.0,
            "bf16": 755.0,
            "fp16": 755.0,
            "tf32": 380.0,
            "fp32": 60.0,
            "fp64": 31.0,
            "nvfp4": 755.0,
            "int8": 1510.0,
        }
    )

    # Measured size-dependent cold HBM3e read bandwidth curve: (bytes, TB/s)
    # Grounded in H200_MEASURED_FACTS.md §1 (NCU + CUDA-event measurements)
    cold_hbm_curve: tuple[tuple[float, float], ...] = (
        (1 * 1024 * 1024, 1.95),
        (8 * 1024 * 1024, 2.75),
        (32 * 1024 * 1024, 3.35),
        (66 * 1024 * 1024, 3.72),  # Measured: 3.63-3.81 TB/s
        (128 * 1024 * 1024, 4.19),  # Measured: 4.19 TB/s
        (256 * 1024 * 1024, 4.33),  # Measured: 4.33 TB/s
        (512 * 1024 * 1024, 4.52),  # Measured: 4.52 TB/s
        (1024 * 1024 * 1024, 4.55),  # Measured: 4.51-4.56 TB/s
        (2048 * 1024 * 1024, 4.60),  # Measured: 4.60 TB/s
        (4096 * 1024 * 1024, 4.61),  # Measured: 4.61 TB/s
    )

    # Measured microarchitectural ceilings & overheads
    empty_graph_replay_us: float = 4.72  # 4.70-4.74 us
    eager_launch_overhead_us: float = 6.50
    per_sm_l2_write_gb_s: float = 45.0  # 40-50 GB/s per SM
    per_sm_dsmem_read_gb_s: float = 30.0  # ld.shared::cluster
    per_sm_tma_ring_gb_s: float = 165.0  # 140-207 GB/s bare TMA ring
    per_sm_ldg128_gb_s: float = 118.0  # 111-125 GB/s plain LDG.E.128
    per_sm_reduction_gb_s: float = 58.0  # Per-row RMSNorm/residual reduction
    l2_bandwidth_tb_s: float = 12.0  # Aggregate L2 bandwidth (~12 TB/s on Hopper)
    mufu_ex2_ops_per_clk_per_sm: float = 16.0  # Special function unit exp2
    l2_atomic_red_v4_ns: float = 17.0  # Same-address red.v4.f32 serialization
    gpu_fence_us: float = 0.13  # fence.acq_rel.gpu per issue
    membar_release_us: float = 0.90  # MEMBAR.GPU unit release
    grid_barrier_us: float = 1.35  # 1.0-1.7 us final grid barrier
    pdl_launch_dep_us: float = 1.10  # launch_dependents overhead

    # Cluster residency limits at ~200 KiB SMEM/CTA (H200_MEASURED_FACTS.md §1)
    cluster_max_clusters: dict[int, int] = field(
        default_factory=lambda: {1: 132, 2: 66, 4: 30, 6: 17, 7: 15, 8: 15}
    )

    # Empirical noise floors & biases (h200-simulator-plan.md §6)
    noise_same_container_sd: float = 0.0055  # 0.4-0.7%
    noise_paired_local_aa_sd: float = 0.0075  # 0.6-0.9%
    noise_cross_container_sd: float = 0.028  # 1.2-4.6% median
    noise_judge_stock_sd: float = 0.0055  # 0.4-0.7%
    noise_dense_gemm_trace_spread: float = 0.05  # 4-6% p90-p10
    slow_node_multiplier: float = 1.10  # ~10% slower Modal node class
    proxy_to_judge_divisor: float = 1.70  # Judge gain ~= proxy gain / 1.7
    abstention_threshold: float = 0.06  # Cannot settle <6% reliably without real HW

    def cold_hbm_bw_tb_s(self, total_bytes: float) -> float:
        """Size-matched cold HBM3e read bandwidth ceiling in TB/s (log-linear interpolation)."""
        if total_bytes <= 0:
            return self.cold_hbm_curve[0][1]
        curve = self.cold_hbm_curve
        if total_bytes <= curve[0][0]:
            # Below 1 MiB, latency-dominated effective BW scales down gently
            ratio = max(total_bytes / curve[0][0], 1e-4)
            return max(0.35, curve[0][1] * (ratio ** 0.22))
        if total_bytes >= curve[-1][0]:
            return curve[-1][1]
        log_b = math.log(total_bytes)
        for (b0, bw0), (b1, bw1) in zip(curve, curve[1:]):
            if b0 <= total_bytes <= b1:
                t = (log_b - math.log(b0)) / (math.log(b1) - math.log(b0))
                return bw0 + t * (bw1 - bw0)
        return curve[-1][1]

    def effective_clock_mhz(
        self,
        power_limit_w: float | None = None,
        compute_intensity: float = 0.5,
        node_class: str = "normal",
    ) -> float:
        """Estimate sustained SM clock (MHz) under power limit, workload intensity, and node class."""
        eff_w = self.tdp_watts if power_limit_w is None else power_limit_w
        clamped_w = max(self.tdp_watts * 0.35, min(self.tdp_watts, eff_w))
        # Power-cap frequency scaling (P ~ f^2.3 => f ~ (P/P0)^0.43)
        power_scale = (clamped_w / self.tdp_watts) ** 0.43
        # Intensity derating proportional to boost clock (120 MHz at 1980 MHz on H200)
        derate_mhz = 120.0 * (self.max_sm_clock_mhz / 1980.0)
        base_at_tdp = self.max_sm_clock_mhz - derate_mhz * max(0.0, min(1.0, compute_intensity))
        clock = base_at_tdp * power_scale
        if node_class == "slow":
            # Bimodal slow cloud nodes (~10% behind)
            clock *= 1.0 / self.slow_node_multiplier
        return max(self.base_sm_clock_mhz * 0.75, min(self.max_sm_clock_mhz, clock))

    def dtype_bytes(self, dtype: str) -> float:
        """Bytes per element for common ML dtypes."""
        table = {
            "fp64": 8.0,
            "fp32": 4.0,
            "tf32": 4.0,
            "bf16": 2.0,
            "fp16": 2.0,
            "fp8": 1.0,
            "int8": 1.0,
            "int4": 0.5,
            "nvfp4": 0.5625,  # 4-bit E2M1 + 1 byte E4M3 scale per 16 elements = 4.5 bits
        }
        return table.get(dtype.lower(), 2.0)

    def effective_tflops(
        self,
        dtype: str,
        power_limit_w: float | None = None,
        sustained: bool = True,
        node_class: str = "normal",
    ) -> float:
        """Compute ceiling in TFLOP/s adjusted for dtype, power limit, and node class."""
        key = dtype.lower()
        base = (self.sustained_tflops if sustained else self.peak_tflops).get(
            key, self.sustained_tflops["bf16"]
        )
        clk = self.effective_clock_mhz(power_limit_w=power_limit_w, compute_intensity=0.9, node_class=node_class)
        ref_clk = self.sustained_sm_clock_mhz if sustained else self.max_sm_clock_mhz
        return base * (clk / ref_clk)

    def ridge_point(self, dtype: str = "bf16", total_bytes: float = 512e6, sustained: bool = True) -> float:
        """Arithmetic intensity ridge point (FLOPs/Byte) at given dtype and working set size."""
        tflops = self.effective_tflops(dtype, sustained=sustained)
        bw = self.cold_hbm_bw_tb_s(total_bytes)
        return tflops / max(bw, 1e-6)


H200_SXM = H200Spec()

# NVIDIA B200 SXM (Blackwell, 180GB HBM3e, 8.0 TB/s peak, native FP4 Tensor Cores)
# Calibrated from bare-metal RunPod NVIDIA B200 (data/real_b200_runpod.json, torch 2.9.1+cu128)
B200_SXM = H200Spec(
    name="NVIDIA B200 SXM (180GB HBM3e)",
    arch="sm_100a (Blackwell)",
    calibration_status="bare_metal_calibrated",
    sm_count=148,
    l2_cache_bytes=126 * 1024 * 1024,
    hbm_capacity_gb=180.0,
    hbm_peak_tb_s=8.00,
    nvlink_bw_gb_s=900.0,  # NVLink 5.0 (1.8 TB/s bidirectional)
    base_sm_clock_mhz=1200.0,
    max_sm_clock_mhz=1965.0,
    sustained_sm_clock_mhz=1830.0,
    mem_clock_mhz=3996.0,
    tdp_watts=1000.0,
    empty_graph_replay_us=5.38,
    peak_tflops={
        "nvfp4": 9000.0,
        "fp8": 4500.0,
        "int8": 4500.0,
        "bf16": 2250.0,
        "fp16": 2250.0,
        "tf32": 1125.0,
        "fp32": 80.0,
        "fp64": 40.0,
    },
    sustained_tflops={
        "nvfp4": 6000.0,
        "fp8": 3250.0,
        "int8": 3250.0,
        "bf16": 1625.0,
        "fp16": 1625.0,
        "tf32": 815.0,
        "fp32": 72.0,
        "fp64": 36.0,
    },
    # Derived directly from bare-metal B200 cold-L2 SM streaming probe (16 MiB .. 2 GiB)
    cold_hbm_curve=(
        (1 * 1024 * 1024, 1.15),
        (8 * 1024 * 1024, 1.55),
        (16 * 1024 * 1024, 1.82),
        (66 * 1024 * 1024, 4.68),
        (128 * 1024 * 1024, 5.60),
        (256 * 1024 * 1024, 6.45),
        (512 * 1024 * 1024, 7.10),
        (1024 * 1024 * 1024, 7.37),
        (2048 * 1024 * 1024, 7.52),
        (4096 * 1024 * 1024, 7.55),
    ),
)

# NVIDIA H100 SXM5 (80GB HBM3, 3.35 TB/s peak): same Hopper GH100 compute die, 50 MiB L2, HBM3
# Calibrated from bare-metal RunPod NVIDIA H100 80GB HBM3 (data/real_h100_runpod.json, torch 2.9.1+cu128)
H100_SXM = H200Spec(
    name="NVIDIA H100 SXM5 (80GB HBM3)",
    arch="sm_90a (Hopper GH100)",
    calibration_status="bare_metal_calibrated",
    l2_cache_bytes=50 * 1024 * 1024,
    hbm_capacity_gb=80.0,
    hbm_peak_tb_s=3.35,
    mem_clock_mhz=2619.0,
    empty_graph_replay_us=9.25,
    sustained_tflops={
        "fp8": 1510.0,
        "bf16": 775.0,
        "fp16": 775.0,
        "tf32": 388.0,
        "fp32": 60.0,
        "fp64": 31.0,
        "nvfp4": 775.0,
        "int8": 1510.0,
    },
    # Derived directly from bare-metal H100 SXM5 cold-L2 SM streaming probe (16 MiB .. 2 GiB)
    cold_hbm_curve=(
        (1 * 1024 * 1024, 1.15),
        (16 * 1024 * 1024, 1.62),
        (66 * 1024 * 1024, 2.59),
        (128 * 1024 * 1024, 2.90),
        (256 * 1024 * 1024, 3.08),
        (512 * 1024 * 1024, 3.20),
        (1024 * 1024 * 1024, 3.26),
        (2048 * 1024 * 1024, 3.29),
        (4096 * 1024 * 1024, 3.30),
    ),
)

# NVIDIA A100 80GB SXM4 (Ampere, 2.04 TB/s HBM2e, 312 TF/s BF16)
# Calibrated from bare-metal RunPod NVIDIA A100-SXM4-80GB (data/real_a100_runpod.json, torch 2.9.1+cu128)
A100_SXM = H200Spec(
    name="NVIDIA A100 80GB SXM4",
    arch="sm_80 (Ampere)",
    calibration_status="bare_metal_calibrated",
    sm_count=108,
    l2_cache_bytes=40 * 1024 * 1024,
    hbm_capacity_gb=80.0,
    hbm_peak_tb_s=2.039,
    nvlink_bw_gb_s=300.0,
    base_sm_clock_mhz=765.0,
    max_sm_clock_mhz=1410.0,
    sustained_sm_clock_mhz=1350.0,
    mem_clock_mhz=1593.0,
    tdp_watts=400.0,
    empty_graph_replay_us=14.03,
    peak_tflops={"fp8": 312.0, "bf16": 312.0, "fp16": 312.0, "tf32": 156.0, "fp32": 19.5, "nvfp4": 312.0, "int8": 624.0},
    sustained_tflops={"fp8": 268.0, "bf16": 268.0, "fp16": 268.0, "tf32": 135.0, "fp32": 18.0, "nvfp4": 268.0, "int8": 536.0},
    # Derived directly from bare-metal A100 SXM4 cold-L2 SM streaming probe (16 MiB .. 2 GiB)
    cold_hbm_curve=(
        (1 * 1024 * 1024, 0.72),
        (16 * 1024 * 1024, 1.06),
        (66 * 1024 * 1024, 1.51),
        (128 * 1024 * 1024, 1.69),
        (512 * 1024 * 1024, 1.87),
        (1024 * 1024 * 1024, 1.88),
        (2048 * 1024 * 1024, 1.89),
        (4096 * 1024 * 1024, 1.90),
    ),
)

# NVIDIA L40S 48GB PCIe (Ada Lovelace, 0.864 TB/s GDDR6, 350W TDP)
# Calibrated from bare-metal RunPod NVIDIA L40S (data/real_l40s_runpod.json, torch 2.9.1+cu128)
L40S_PCIE = H200Spec(
    name="NVIDIA L40S 48GB PCIe",
    arch="sm_89 (Ada Lovelace)",
    calibration_status="bare_metal_calibrated",
    sm_count=142,
    l2_cache_bytes=96 * 1024 * 1024,
    hbm_capacity_gb=48.0,
    hbm_peak_tb_s=0.864,
    nvlink_bw_gb_s=32.0,  # PCIe Gen4 x16 only (no NVLink)
    base_sm_clock_mhz=1110.0,
    max_sm_clock_mhz=2520.0,
    sustained_sm_clock_mhz=2350.0,
    mem_clock_mhz=2250.0,
    tdp_watts=350.0,
    empty_graph_replay_us=7.22,
    peak_tflops={"fp8": 733.0, "bf16": 362.0, "fp16": 362.0, "tf32": 183.0, "fp32": 91.6, "nvfp4": 362.0, "int8": 733.0},
    sustained_tflops={"fp8": 420.0, "bf16": 225.0, "fp16": 225.0, "tf32": 120.0, "fp32": 72.0, "nvfp4": 225.0, "int8": 420.0},
    # Derived directly from bare-metal L40S cold-L2 SM streaming probe (16 MiB .. 2 GiB)
    cold_hbm_curve=(
        (1 * 1024 * 1024, 0.48),
        (16 * 1024 * 1024, 0.66),
        (66 * 1024 * 1024, 0.67),
        (128 * 1024 * 1024, 0.68),
        (512 * 1024 * 1024, 0.70),
        (1024 * 1024 * 1024, 0.71),
        (2048 * 1024 * 1024, 0.72),
        (4096 * 1024 * 1024, 0.73),
    ),
)

DEFAULT_HOURLY_RATES: dict[str, float] = {
    "b200": 6.50,
    "h200": 4.54,
    "h100": 3.00,
    "a100": 1.65,
    "l40s": 1.10,
}

SPECS: dict[str, H200Spec] = {
    "b200": B200_SXM,
    "h200": H200_SXM,
    "h100": H100_SXM,
    "a100": A100_SXM,
    "l40s": L40S_PCIE,
}


def spec_key_for(hw: H200Spec) -> str:
    """Resolve the canonical SKU key (e.g. 'h200', 'b200') for a given hardware spec."""
    for key, spec in SPECS.items():
        if hw is spec or hw.name == spec.name:
            return key
    low = hw.name.lower()
    for key in SPECS:
        if key in low:
            return key
    return "h200"


def default_rate_for(hw: H200Spec) -> float:
    """Return the default hourly USD rate for the given GPU spec."""
    return DEFAULT_HOURLY_RATES.get(spec_key_for(hw), DEFAULT_HOURLY_RATES["h200"])

