"""Phase 0 Receipt & Cloud GPU Hardware Certifier (v3) + Sim-vs-Real Comparator.

Generates a self-contained Python script (`verify_h200.py`) that runs on any real H200
(XGPU, RunPod, Modal, Lambda, bare-metal) with PyTorch + pynvml / nvidia-smi:
1. Captures the full Phase 0 Receipt (GPU UUID, serial, VBIOS, driver, CUDA, 20 Hz pynvml
   clock/power/temp/throttle sampler with decoded bitmasks + per-benchmark telemetry windows).
2. Runs the H200 Health & Node-Class Probe (pure streaming HBM3e @ 66 MiB / 512 MiB / 2 GiB,
   empty CUDA-graph replay) to classify normal vs slow bimodal H200 nodes.
3. Optional `--soak <seconds>` sustained GEMM + HBM thermal ramp test to catch "first-minute
   thermal throttling" (clocks collapsing after 10-30s once rack cooling saturates).
4. Captures NVML volatile ECC error deltas (SBE & DBE before vs after load) to catch degrading HBM3e.
5. Runs Host & I/O Pre-Flight checks (PCIe H2D/D2H pinned bandwidth, local NVMe read/write,
   optional `--net-url` throughput).
6. Benchmarks standard GEMM, Attention, Elementwise, AND 2 held-out multi-op PyTorch
   Transformer Blocks (fused vs unfused RMSNorm) with 128 MiB cold-L2 flush & CUDA-graph replay.
7. Embeds a canonical SHA-256 tamper-evident digest for `gpudyno certify` and `gpudyno compare`.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path
from typing import Any

from .analytical import simulate_attention, simulate_elementwise, simulate_gemm
from .hardware import H200_SXM, SPECS, H200Spec
from .ranker import kendall_tau_b

# SKU-specific hardware certification SLA thresholds (grounded in NVIDIA specs + sustained bare-metal floors)
CERT_PROFILES: dict[str, dict[str, Any]] = {
    "b200": {
        "spec_key": "b200",
        "label": "B200 SXM",
        "mem_label": "HBM3e",
        "hbm_check": "hbm3e_bandwidth",
        "hbm_fail_tb_s": 5.80,
        "hbm_warn_tb_s": 6.40,
        "plim_fail_w": 900.0,
        "expected_tdp_w": 1000.0,
        "sm_fail_mhz": 1750.0,
        "droop_fail_pct": 12.0,
    },
    "h200": {
        "spec_key": "h200",
        "label": "H200 SXM",
        "mem_label": "HBM3e",
        "hbm_check": "hbm3e_bandwidth",
        "hbm_fail_tb_s": 4.00,
        "hbm_warn_tb_s": 4.20,
        "plim_fail_w": 650.0,
        "expected_tdp_w": 700.0,
        "sm_fail_mhz": 1800.0,
        "droop_fail_pct": 12.0,
    },
    "h100": {
        "spec_key": "h100",
        "label": "H100 SXM",
        "mem_label": "HBM3",
        "hbm_check": "hbm3_bandwidth",
        "hbm_fail_tb_s": 2.65,
        "hbm_warn_tb_s": 2.85,
        "plim_fail_w": 650.0,
        "expected_tdp_w": 700.0,
        "sm_fail_mhz": 1800.0,
        "droop_fail_pct": 12.0,
    },
    "h100_pcie": {
        "spec_key": "h100",
        "label": "H100 PCIe",
        "mem_label": "HBM3",
        "hbm_check": "hbm3_bandwidth",
        "hbm_fail_tb_s": 1.55,
        "hbm_warn_tb_s": 1.70,
        "plim_fail_w": 315.0,
        "expected_tdp_w": 350.0,
        "sm_fail_mhz": 1600.0,
        "droop_fail_pct": 14.0,
    },
    "a100": {
        "spec_key": "a100",
        "label": "A100 SXM4",
        "mem_label": "HBM2e",
        "hbm_check": "hbm2e_bandwidth",
        "hbm_fail_tb_s": 1.55,
        "hbm_warn_tb_s": 1.70,
        "plim_fail_w": 350.0,
        "expected_tdp_w": 400.0,
        "sm_fail_mhz": 1300.0,
        "droop_fail_pct": 15.0,
    },
    "a100_pcie": {
        "spec_key": "a100",
        "label": "A100 PCIe",
        "mem_label": "HBM2e",
        "hbm_check": "hbm2e_bandwidth",
        "hbm_fail_tb_s": 1.45,
        "hbm_warn_tb_s": 1.60,
        "plim_fail_w": 270.0,
        "expected_tdp_w": 300.0,
        "sm_fail_mhz": 1300.0,
        "droop_fail_pct": 15.0,
    },
    "l40s": {
        "spec_key": "l40s",
        "label": "L40S PCIe",
        "mem_label": "GDDR6",
        "hbm_check": "gddr6_bandwidth",
        "hbm_fail_tb_s": 0.54,
        "hbm_warn_tb_s": 0.62,
        "plim_fail_w": 315.0,
        "expected_tdp_w": 350.0,
        "sm_fail_mhz": 2300.0,
        "droop_fail_pct": 15.0,
    },
}


def detect_gpu_profile(gpu_name: str, plim_w: float | None = None) -> tuple[str, dict[str, Any] | None]:
    """Identify the canonical SKU profile from a GPU name and optional enforced TDP."""
    low = (gpu_name or "").lower()
    if "b200" in low:
        return "b200", CERT_PROFILES["b200"]
    if "h200" in low:
        return "h200", CERT_PROFILES["h200"]
    if "h100" in low:
        if "pcie" in low or "nvl" in low or (plim_w is not None and plim_w <= 420.0):
            return "h100_pcie", CERT_PROFILES["h100_pcie"]
        return "h100", CERT_PROFILES["h100"]
    if "a100" in low:
        if "pcie" in low or (plim_w is not None and plim_w <= 320.0 and "sxm" not in low):
            return "a100_pcie", CERT_PROFILES["a100_pcie"]
        return "a100", CERT_PROFILES["a100"]
    if "l40s" in low:
        return "l40s", CERT_PROFILES["l40s"]
    return "custom", None

STANDARD_BENCH_SUITE: list[dict[str, Any]] = [
    {"id": "decode_qkv_m8_bf16", "op": "gemm", "m": 8, "n": 4096, "k": 8192, "dtype": "bf16"},
    {"id": "decode_qkv_m32_bf16", "op": "gemm", "m": 32, "n": 4096, "k": 8192, "dtype": "bf16"},
    {"id": "verify_proj_m256_bf16", "op": "gemm", "m": 256, "n": 8192, "k": 4096, "dtype": "bf16"},
    {"id": "prefill_mlp_m2048_bf16", "op": "gemm", "m": 2048, "n": 8192, "k": 8192, "dtype": "bf16"},
    {"id": "gemm_4096_bf16", "op": "gemm", "m": 4096, "n": 4096, "k": 4096, "dtype": "bf16"},
    {"id": "gemm_8192_bf16", "op": "gemm", "m": 8192, "n": 8192, "k": 8192, "dtype": "bf16"},
    {"id": "gemm_4096_fp8", "op": "gemm", "m": 4096, "n": 4096, "k": 4096, "dtype": "fp8"},
    {"id": "attn_decode_b1_kv80k", "op": "attention", "batch": 1, "q_len": 1, "kv_len": 80000, "n_q_heads": 32, "n_kv_heads": 8, "head_dim": 128},
    {"id": "attn_prefill_b1_q4096", "op": "attention", "batch": 1, "q_len": 4096, "kv_len": 4096, "n_q_heads": 32, "n_kv_heads": 8, "head_dim": 128},
    {"id": "rmsnorm_64mb_bf16", "op": "elementwise", "bytes_read": 33554432, "bytes_write": 33554432, "is_reduction": True},
    {"id": "hbm_stream_512mb", "op": "elementwise", "bytes_read": 268435456, "bytes_write": 268435456, "is_reduction": False},
    # Held-out multi-op end-to-end Transformer block benchmarks (validates FakeTensor dryrun!)
    {"id": "e2e_llama_block_fused", "op": "transformer_block", "fused_norm": True, "batch": 4, "seq": 512, "hidden": 4096, "inter": 14336, "n_q_heads": 32, "n_kv_heads": 8, "head_dim": 128, "dtype": "bf16"},
    {"id": "e2e_llama_block_unfused", "op": "transformer_block", "fused_norm": False, "batch": 4, "seq": 512, "hidden": 4096, "inter": 14336, "n_q_heads": 32, "n_kv_heads": 8, "head_dim": 128, "dtype": "bf16"},
]


VERIFY_SCRIPT_TEMPLATE = '''#!/usr/bin/env python3
"""Standalone Multi-GPU Bare-Metal Verification, Calibration & Hardware Certifier Probe (`gpudyno`).

Run on any NVIDIA GPU (B200, H200, H100, A100, L40S, or custom CUDA GPU) on RunPod, Modal, Lambda, or bare metal:
    python3 verify_gpu.py --soak 60 --out gpu_certified_receipt.json

Then score accuracy & issue a signed hardware certificate locally on CPU:
    gpudyno compare gpu_certified_receipt.json
    gpudyno certify gpu_certified_receipt.json
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import statistics
import subprocess
import tempfile
import threading
import time
import urllib.request
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore", category=FutureWarning)

SKU_THRESHOLDS = {
    "b200": {"hbm_fail": 5.80, "plim_fail": 900.0, "sm_fail": 1750.0, "droop_fail": 12.0},
    "h200": {"hbm_fail": 4.00, "plim_fail": 650.0, "sm_fail": 1800.0, "droop_fail": 12.0},
    "h100": {"hbm_fail": 2.65, "plim_fail": 650.0, "sm_fail": 1800.0, "droop_fail": 12.0},
    "h100_pcie": {"hbm_fail": 1.55, "plim_fail": 315.0, "sm_fail": 1600.0, "droop_fail": 14.0},
    "a100": {"hbm_fail": 1.55, "plim_fail": 350.0, "sm_fail": 1300.0, "droop_fail": 15.0},
    "a100_pcie": {"hbm_fail": 1.45, "plim_fail": 270.0, "sm_fail": 1300.0, "droop_fail": 15.0},
    "l40s": {"hbm_fail": 0.54, "plim_fail": 315.0, "sm_fail": 2300.0, "droop_fail": 15.0},
}


def _detect_gpu_key(gpu_name, plim_w=None):
    low = (gpu_name or "").lower()
    if "b200" in low:
        return "b200"
    if "h200" in low:
        return "h200"
    if "h100" in low:
        if "pcie" in low or "nvl" in low or (plim_w is not None and plim_w <= 420.0):
            return "h100_pcie"
        return "h100"
    if "a100" in low:
        if "pcie" in low or (plim_w is not None and plim_w <= 320.0 and "sxm" not in low):
            return "a100_pcie"
        return "a100"
    if "l40s" in low:
        return "l40s"
    return "custom"


def _sdpa_gqa(q, k, v, is_causal=True):
    """Call PyTorch SDPA with native enable_gqa on PyTorch 2.5+, or repeat_interleave fallback on 2.4."""
    qh, kvh = q.shape[1], k.shape[1]
    if qh == kvh:
        return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
    try:
        return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=True)
    except TypeError:
        rep = qh // kvh
        return F.scaled_dot_product_attention(
            q, k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1), is_causal=is_causal
        )

THROTTLE_BITS = {
    0x0000000000000001: "GPU_IDLE",
    0x0000000000000002: "APPLICATIONS_CLOCKS_SETTING",
    0x0000000000000004: "SW_POWER_CAP",
    0x0000000000000008: "HW_SLOWDOWN",
    0x0000000000000010: "SYNC_BOOST",
    0x0000000000000020: "SW_THERMAL_SLOWDOWN",
    0x0000000000000040: "HW_THERMAL_SLOWDOWN",
    0x0000000000000080: "HW_POWER_BRAKE",
    0x0000000000000100: "DISPLAY_CLOCK_SETTING",
}


def decode_throttles(mask):
    """Decode NVML throttle bitmask into human names, excluding benign GPU_IDLE (0x1)."""
    if isinstance(mask, str):
        try:
            mask = int(mask, 16) if mask.startswith("0x") else int(mask)
        except Exception:
            return []
    out = []
    for bit, name in THROTTLE_BITS.items():
        if bit == 0x1:
            continue
        if mask & bit:
            out.append(name)
    return out


def query_nvidia_smi(fields):
    cmd = ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"]
    out = subprocess.check_output(cmd, text=True).strip().splitlines()[0]
    return [x.strip() for x in out.split(",")]


def compute_canonical_sha256(receipt):
    payload = {k: v for k, v in receipt.items() if k != "integrity"}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class NVMLSampler:
    """High-frequency (20 Hz pynvml, or 4 Hz nvidia-smi fallback) GPU telemetry + ECC sampler."""

    FIELDS = [
        "clocks.current.sm",
        "clocks.current.memory",
        "power.draw.instant",
        "power.limit",
        "temperature.gpu",
        "pstate",
        "clocks_event_reasons.active",
    ]

    def __init__(self):
        self.samples = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._nvml = None
        self._handle = None
        self.sampler_backend = "nvidia-smi-4hz"
        self.energy_start_mj = None
        self.energy_end_mj = None
        self.ecc_before = None
        self.ecc_after = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self._nvml = pynvml
            self.sampler_backend = "pynvml-20hz"
        except Exception:
            self._nvml = None

    def read_ecc_counts(self):
        if self._nvml is not None:
            nv = self._nvml
            h = self._handle
            try:
                sbe = int(nv.nvmlDeviceGetTotalEccErrors(h, nv.NVML_MEMORY_ERROR_TYPE_CORRECTED, nv.NVML_VOLATILE_ECC))
                dbe = int(nv.nvmlDeviceGetTotalEccErrors(h, nv.NVML_MEMORY_ERROR_TYPE_UNCORRECTED, nv.NVML_VOLATILE_ECC))
                return {"sbe": sbe, "dbe": dbe, "source": "pynvml"}
            except Exception:
                pass
        try:
            vals = query_nvidia_smi(["ecc.errors.corrected.volatile.total", "ecc.errors.uncorrected.volatile.total"])
            sbe = int(vals[0]) if vals[0].isdigit() else 0
            dbe = int(vals[1]) if vals[1].isdigit() else 0
            return {"sbe": sbe, "dbe": dbe, "source": "nvidia-smi"}
        except Exception:
            return None

    def start(self):
        self.ecc_before = self.read_ecc_counts()
        if self._nvml is not None:
            try:
                self.energy_start_mj = self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._handle)
            except Exception:
                pass
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2.0)
        self.ecc_after = self.read_ecc_counts()
        if self._nvml is not None:
            try:
                self.energy_end_mj = self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._handle)
                self._nvml.nvmlShutdown()
            except Exception:
                pass

    def ecc_summary(self):
        if not self.ecc_before or not self.ecc_after:
            return {"available": False}
        return {
            "available": True,
            "source": self.ecc_after.get("source", "unknown"),
            "sbe_before": self.ecc_before["sbe"],
            "sbe_after": self.ecc_after["sbe"],
            "sbe_delta": max(0, self.ecc_after["sbe"] - self.ecc_before["sbe"]),
            "dbe_before": self.ecc_before["dbe"],
            "dbe_after": self.ecc_after["dbe"],
            "dbe_delta": max(0, self.ecc_after["dbe"] - self.ecc_before["dbe"]),
        }

    def _run(self):
        if self._nvml is not None:
            nv = self._nvml
            h = self._handle
            while not self._stop.is_set():
                try:
                    sm_clk = float(nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM))
                    mem_clk = float(nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM))
                    pwr = float(nv.nvmlDeviceGetPowerUsage(h)) / 1000.0
                    plim = float(nv.nvmlDeviceGetEnforcedPowerLimit(h)) / 1000.0
                    temp = float(nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU))
                    mask = int(nv.nvmlDeviceGetCurrentClocksThrottleReasons(h))
                    self.samples.append({
                        "ts": time.time(),
                        "sm_clk_mhz": sm_clk,
                        "mem_clk_mhz": mem_clk,
                        "power_w": pwr,
                        "power_limit_w": plim,
                        "temp_c": temp,
                        "throttle_names": decode_throttles(mask),
                    })
                except Exception:
                    pass
                time.sleep(0.05)
        else:
            while not self._stop.is_set():
                try:
                    vals = query_nvidia_smi(self.FIELDS)
                    self.samples.append({
                        "ts": time.time(),
                        "sm_clk_mhz": float(vals[0]),
                        "mem_clk_mhz": float(vals[1]),
                        "power_w": float(vals[2]),
                        "power_limit_w": float(vals[3]),
                        "temp_c": float(vals[4]),
                        "throttle_names": decode_throttles(vals[6]),
                    })
                except Exception:
                    pass
                time.sleep(0.25)

    def window_summary(self, t_start, t_end):
        win = [s for s in self.samples if t_start <= s["ts"] <= t_end]
        if not win:
            return {}
        throttles = sorted({t for s in win for t in s.get("throttle_names", [])})
        return {
            "n_samples": len(win),
            "sm_clk_med_mhz": round(statistics.median([s["sm_clk_mhz"] for s in win]), 1),
            "sm_clk_min_mhz": round(min(s["sm_clk_mhz"] for s in win), 1),
            "power_med_w": round(statistics.median([s["power_w"] for s in win]), 1),
            "power_max_w": round(max(s["power_w"] for s in win), 1),
            "temp_max_c": round(max(s["temp_c"] for s in win), 1),
            "throttles": throttles,
        }

    def summary(self):
        if not self.samples:
            return {}
        def stats(k):
            v = [s[k] for s in self.samples if isinstance(s.get(k), (int, float))]
            return {"min": round(min(v), 2), "median": round(statistics.median(v), 2), "max": round(max(v), 2)} if v else None
        throttles = sorted({t for s in self.samples for t in s.get("throttle_names", [])})
        energy_j = (
            round((self.energy_end_mj - self.energy_start_mj) / 1000.0, 2)
            if (self.energy_start_mj is not None and self.energy_end_mj is not None)
            else None
        )
        return {
            "backend": self.sampler_backend,
            "n_samples": len(self.samples),
            "sm_clock_mhz": stats("sm_clk_mhz"),
            "mem_clock_mhz": stats("mem_clk_mhz"),
            "power_w": stats("power_w"),
            "power_limit_w": stats("power_limit_w"),
            "temp_c": stats("temp_c"),
            "active_throttles": throttles,
            "energy_joules": energy_j,
        }


class BenchLlamaBlock(nn.Module):
    """Held-out Llama-style GQA + SwiGLU Transformer block (fused or unfused RMSNorm)."""

    def __init__(self, hidden, inter, n_q_heads, n_kv_heads, head_dim, fused_norm=True):
        super().__init__()
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.fused_norm = fused_norm
        self.norm1_w = nn.Parameter(torch.ones(hidden))
        self.norm2_w = nn.Parameter(torch.ones(hidden))
        self.qkv = nn.Linear(hidden, (n_q_heads + 2 * n_kv_heads) * head_dim, bias=False)
        self.o_proj = nn.Linear(n_q_heads * head_dim, hidden, bias=False)
        self.gate_up = nn.Linear(hidden, 2 * inter, bias=False)
        self.down = nn.Linear(inter, hidden, bias=False)

    def _norm(self, x, w):
        if self.fused_norm and hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), w, 1e-6)
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * w

    def forward(self, x):
        b, s, _ = x.shape
        h = self._norm(x, self.norm1_w)
        qkv = self.qkv(h)
        q_dim = self.n_q_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        q, k, v = torch.split(qkv, [q_dim, kv_dim, kv_dim], dim=-1)
        q = q.view(b, s, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        attn = _sdpa_gqa(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(b, s, q_dim)
        x = x + self.o_proj(attn)
        h2 = self._norm(x, self.norm2_w)
        gate, up = self.gate_up(h2).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)


def flush_l2(buf):
    buf.zero_()


def bench_graph(fn, flush_buf, sampler, warmup=8, repeats=30):
    """Time a callable inside a CUDA Graph with cold-L2 flush and per-op NVML window."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()

    t0 = time.time()
    runs_us = []
    for _ in range(repeats):
        flush_l2(flush_buf)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        runs_us.append(s.elapsed_time(e) * 1000.0)
    t1 = time.time()
    runs_sorted = sorted(runs_us)
    return {
        "median_us": statistics.median(runs_sorted),
        "p10_us": runs_sorted[int(0.1 * len(runs_sorted))],
        "p90_us": runs_sorted[min(len(runs_sorted) - 1, int(0.9 * len(runs_sorted)))],
        "runs_us": [round(x, 3) for x in runs_us],
        "telemetry": sampler.window_summary(t0, t1),
    }


def run_thermal_soak(duration_s, sampler, droop_fail_pct=12.0, vram_gb=80.0):
    """Sustained BF16 GEMM thermal ramp to catch first-minute throttling cliffs."""
    if duration_s <= 0:
        return None
    dim = 8192 if vram_gb >= 24.0 else 4096
    a = torch.randn((dim, dim), dtype=torch.bfloat16, device="cuda")
    b = torch.randn((dim, dim), dtype=torch.bfloat16, device="cuda")
    t_start = time.time()
    iters = 0
    while (time.time() - t_start) < duration_s:
        _ = torch.matmul(a, b)
        iters += 1
        if iters % 8 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    t_end = time.time()
    del a, b

    win = [s for s in sampler.samples if t_start <= s["ts"] <= t_end]
    if not win:
        return {"duration_s": round(t_end - t_start, 2), "iterations": iters, "n_samples": 0}
    n = len(win)
    first_slice = win[: max(1, n // 5)]
    last_slice = win[-max(1, n // 4):]
    init_clk = statistics.median([s["sm_clk_mhz"] for s in first_slice])
    sust_clk = statistics.median([s["sm_clk_mhz"] for s in last_slice])
    droop_pct = max(0.0, (init_clk - sust_clk) / max(init_clk, 1.0) * 100.0)
    throttles = sorted({t for s in win for t in s.get("throttle_names", [])})
    thermal_th = [t for t in throttles if "THERMAL" in t or "POWER_BRAKE" in t or "HW_SLOWDOWN" in t]
    max_temp = max(s["temp_c"] for s in win)
    return {
        "duration_s": round(t_end - t_start, 2),
        "iterations": iters,
        "n_samples": n,
        "initial_sm_clk_mhz": round(init_clk, 1),
        "sustained_sm_clk_mhz": round(sust_clk, 1),
        "min_sm_clk_mhz": round(min(s["sm_clk_mhz"] for s in win), 1),
        "clock_droop_pct": round(droop_pct, 2),
        "max_temp_c": round(max_temp, 1),
        "median_power_w": round(statistics.median([s["power_w"] for s in win]), 1),
        "throttles": throttles,
        "thermal_cliff_detected": bool(droop_pct > droop_fail_pct or max_temp >= 87.0 or thermal_th),
    }


def run_host_io_checks(io_dir=None, net_url=None):
    """Measure PCIe H2D/D2H pinned bandwidth, local NVMe read/write, and optional network speed."""
    out = {}
    # 1. PCIe H2D / D2H (256 MiB pinned host buffer)
    try:
        n_bytes = 256 * 1024 * 1024
        host_t = torch.empty(n_bytes // 4, dtype=torch.float32, pin_memory=True)
        dev_t = torch.empty(n_bytes // 4, dtype=torch.float32, device="cuda")
        torch.cuda.synchronize()
        h2d_times, d2h_times = [], []
        for _ in range(5):
            t0 = time.perf_counter()
            dev_t.copy_(host_t, non_blocking=False)
            torch.cuda.synchronize()
            h2d_times.append(time.perf_counter() - t0)
            t1 = time.perf_counter()
            host_t.copy_(dev_t, non_blocking=False)
            torch.cuda.synchronize()
            d2h_times.append(time.perf_counter() - t1)
        out["pcie_h2d_gb_s"] = round((n_bytes / statistics.median(h2d_times)) / 1e9, 2)
        out["pcie_d2h_gb_s"] = round((n_bytes / statistics.median(d2h_times)) / 1e9, 2)
        del host_t, dev_t
    except Exception as exc:
        out["pcie_error"] = str(exc)

    # 2. Local NVMe sequential write & read (128 MiB temp file, auto-deleted)
    try:
        chunk = os.urandom(4 * 1024 * 1024)
        chunks = 32  # 128 MiB
        total_b = len(chunk) * chunks
        with tempfile.NamedTemporaryFile(dir=io_dir, prefix="gpudyno_io_", delete=True) as tf:
            t0 = time.perf_counter()
            for _ in range(chunks):
                tf.write(chunk)
            tf.flush()
            os.fsync(tf.fileno())
            w_s = max(time.perf_counter() - t0, 1e-6)

            # Advise Linux kernel to drop page cache so read speed reflects real storage, not RAM cache
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    os.posix_fadvise(tf.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except Exception:
                    pass
            tf.seek(0)
            t1 = time.perf_counter()
            while tf.read(4 * 1024 * 1024):
                pass
            r_s = max(time.perf_counter() - t1, 1e-6)
        out["disk_write_mb_s"] = round((total_b / w_s) / 1e6, 1)
        out["disk_read_mb_s"] = round((total_b / r_s) / 1e6, 1)
    except Exception as exc:
        out["disk_error"] = str(exc)

    # 3. Optional outbound network check
    if net_url:
        try:
            t0 = time.perf_counter()
            req = urllib.request.Request(net_url, headers={"User-Agent": "gpudyno-certifier/3"})
            total_net = 0
            with urllib.request.urlopen(req, timeout=15) as resp:
                while total_net < 32 * 1024 * 1024:
                    buf = resp.read(1024 * 1024)
                    if not buf:
                        break
                    total_net += len(buf)
            dt_s = max(time.perf_counter() - t0, 1e-6)
            out["net_download_mb_s"] = round((total_net / dt_s) / 1e6, 1)
        except Exception as exc:
            out["net_error"] = str(exc)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", "--output", dest="out", default="gpu_measured_receipt.json")
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--soak", type=float, default=60.0, help="Sustained thermal soak seconds (default: 60)")
    ap.add_argument("--no-io-check", action="store_true", help="Skip PCIe and local NVMe I/O checks")
    ap.add_argument("--io-dir", default=None, help="Directory for local NVMe temp I/O test")
    ap.add_argument("--net-url", default=None, help="Optional URL for network throughput probe")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required!"
    dev = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev)
    vram_gb = round(props.total_memory / 1e9, 2)

    try:
        smi = query_nvidia_smi([
            "uuid", "serial", "name", "pci.bus_id", "vbios_version",
            "driver_version", "clocks.max.sm", "clocks.max.memory", "memory.total", "power.default_limit"
        ])
    except Exception:
        smi = ["unknown"] * 10

    try:
        default_plim = float(smi[9])
    except Exception:
        default_plim = None

    triton_ver = None
    try:
        import triton
        triton_ver = getattr(triton, "__version__", "installed")
    except Exception:
        pass

    gpu_key = _detect_gpu_key(props.name, plim_w=default_plim)
    cc = f"sm_{props.major}{props.minor}"
    machine = {
        "gpu_uuid": smi[0],
        "gpu_serial": smi[1],
        "gpu_name": props.name,
        "gpu_key": gpu_key,
        "compute_capability": cc,
        "pci_bus_id": smi[3],
        "vbios": smi[4],
        "driver": smi[5],
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "torch": torch.__version__,
        "triton": triton_ver,
        "python": platform.python_version(),
        "sm_count": props.multi_processor_count,
        "l2_bytes": props.L2_cache_size,
        "total_mem_gb": vram_gb,
        "max_sm_clock_mhz": smi[6],
        "max_mem_clock_mhz": smi[7],
        "default_power_limit_w": default_plim,
        "hostname": platform.node(),
    }

    sampler = NVMLSampler()
    sampler.start()
    # Size cold-L2 flush buffer to at least 2.5x L2 cache (e.g. 320 MiB on B200 128 MiB L2, 240 MiB on L40S 96 MiB L2)
    flush_bytes = max(128 * 1024 * 1024, min(512 * 1024 * 1024, int(props.L2_cache_size * 2.5)))
    flush_buf = torch.empty(flush_bytes // 4, dtype=torch.float32, device="cuda")

    # Health & Cold-HBM/GDDR6 Streaming Curve Probe (pure SM out-of-place add, avoiding DMA CE fallback)
    probe = {}
    probe_sizes = [
        ("hbm_16mb", 16 * 1024 * 1024),
        ("hbm_66mb", 66 * 1024 * 1024),
        ("hbm_128mb", 128 * 1024 * 1024),
        ("hbm_512mb", 512 * 1024 * 1024),
        ("hbm_1gb", 1024 * 1024 * 1024),
    ]
    if vram_gb >= 24.0:
        probe_sizes.append(("hbm_2gb", 2048 * 1024 * 1024))
    for label, total_bytes in probe_sizes:
        half_elems = (total_bytes // 2) // 4
        x = torch.randn(half_elems, dtype=torch.float32, device="cuda")
        y = torch.empty_like(x)
        res = bench_graph(lambda: torch.add(x, 1.0, out=y), flush_buf, sampler, warmup=5, repeats=20)
        bw_tb_s = (total_bytes / (res["median_us"] * 1e-6)) / 1e12
        probe[label] = {"median_us": round(res["median_us"], 2), "achieved_tb_s": round(bw_tb_s, 3)}
        print(f"[gpudyno-probe] {label:12s}  median={res['median_us']:8.2f} us  bw={bw_tb_s:.3f} TB/s")
        del x, y
    torch.cuda.empty_cache()

    empty_g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(empty_g):
        pass
    empty_times = []
    for _ in range(50):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); empty_g.replay(); e.record(); torch.cuda.synchronize()
        empty_times.append(s.elapsed_time(e) * 1000.0)
    probe["empty_graph_us"] = round(statistics.median(empty_times), 3)

    suite = json.loads("""__SUITE_JSON__""")
    results = []
    has_fp8_tc = (props.major > 8) or (props.major == 8 and props.minor >= 9)
    for item in suite:
        op = item["op"]
        try:
            if op == "gemm":
                m, n, k = item["m"], item["n"], item["k"]
                dt_str = item["dtype"]
                if dt_str == "fp8":
                    if not has_fp8_tc or not hasattr(torch, "_scaled_mm"):
                        print(f"[gpudyno-verify] {item['id']:25s}  SKIP (FP8 Tensor Cores require sm_89+, got {cc})")
                        continue
                    a = torch.randn((m, k), dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
                    b = torch.randn((n, k), dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn).t()
                    sa = torch.tensor(1.0, device="cuda", dtype=torch.float32)
                    sb = torch.tensor(1.0, device="cuda", dtype=torch.float32)
                    res = bench_graph(lambda: torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16), flush_buf, sampler, repeats=args.repeats)
                else:
                    a = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
                    b = torch.randn((k, n), dtype=torch.bfloat16, device="cuda")
                    res = bench_graph(lambda: torch.matmul(a, b), flush_buf, sampler, repeats=args.repeats)
                del a, b
            elif op == "attention":
                b_sz, ql, kvl = item["batch"], item["q_len"], item["kv_len"]
                qh, kvh, hd = item["n_q_heads"], item["n_kv_heads"], item["head_dim"]
                q = torch.randn((b_sz, qh, ql, hd), dtype=torch.bfloat16, device="cuda")
                k_t = torch.randn((b_sz, kvh, kvl, hd), dtype=torch.bfloat16, device="cuda")
                v_t = torch.randn((b_sz, kvh, kvl, hd), dtype=torch.bfloat16, device="cuda")
                is_causal = ql > 16 and ql == kvl
                res = bench_graph(
                    lambda: _sdpa_gqa(q, k_t, v_t, is_causal=is_causal),
                    flush_buf, sampler, repeats=args.repeats,
                )
                del q, k_t, v_t
            elif op == "elementwise":
                n_el = item["bytes_read"] // 2
                x = torch.randn(n_el, dtype=torch.bfloat16, device="cuda")
                if item.get("is_reduction"):
                    x2 = x.view(-1, 4096)
                    w = torch.ones(4096, dtype=torch.bfloat16, device="cuda")
                    if hasattr(F, "rms_norm"):
                        res = bench_graph(lambda: F.rms_norm(x2, (4096,), w, 1e-6), flush_buf, sampler, repeats=args.repeats)
                    else:
                        res = bench_graph(lambda: x2 * torch.rsqrt(x2.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(torch.bfloat16), flush_buf, sampler, repeats=args.repeats)
                    del w
                else:
                    y = torch.empty_like(x)
                    res = bench_graph(lambda: torch.add(x, 1.0, out=y), flush_buf, sampler, repeats=args.repeats)
                    del y
                del x
            elif op == "transformer_block":
                with torch.no_grad():
                    blk = BenchLlamaBlock(
                        hidden=item["hidden"], inter=item["inter"],
                        n_q_heads=item["n_q_heads"], n_kv_heads=item["n_kv_heads"],
                        head_dim=item["head_dim"], fused_norm=item.get("fused_norm", True),
                    ).to(device="cuda", dtype=torch.bfloat16).eval()
                    x = torch.randn((item["batch"], item["seq"], item["hidden"]), dtype=torch.bfloat16, device="cuda")
                    res = bench_graph(lambda: blk(x), flush_buf, sampler, repeats=args.repeats)
                    del blk, x
            else:
                continue
            results.append({**item, **res})
            tel = res.get("telemetry") or {}
            clk_s = f" clk={tel['sm_clk_med_mhz']:.0f}MHz" if tel.get("sm_clk_med_mhz") else ""
            print(f"[gpudyno-verify] {item['id']:25s}  median={res['median_us']:8.2f} us  (p10={res['p10_us']:.2f}, p90={res['p90_us']:.2f}){clk_s}")
        except Exception as exc:
            print(f"[gpudyno-verify] {item['id']:25s}  SKIP ({exc})")

    thresh = SKU_THRESHOLDS.get(gpu_key)
    droop_limit = thresh["droop_fail"] if thresh else 15.0
    soak = run_thermal_soak(args.soak, sampler, droop_fail_pct=droop_limit, vram_gb=vram_gb) if args.soak > 0 else None
    io_checks = None if args.no_io_check else run_host_io_checks(io_dir=args.io_dir, net_url=args.net_url)

    sampler.stop()
    gpu_state = sampler.summary()
    ecc = sampler.ecc_summary()

    hbm_peak_meas = max(
        probe.get("hbm_512mb", {}).get("achieved_tb_s", 0.0),
        probe.get("hbm_1gb", {}).get("achieved_tb_s", 0.0),
        probe.get("hbm_2gb", {}).get("achieved_tb_s", 0.0),
    )
    plim_med = (gpu_state.get("power_limit_w") or {}).get("median")
    sm_max = (gpu_state.get("sm_clock_mhz") or {}).get("max")
    active_th = gpu_state.get("active_throttles") or []
    severe_th = [t for t in active_th if "THERMAL" in t or "POWER_BRAKE" in t or "HW_SLOWDOWN" in t]
    soak_cliff = bool(soak and soak.get("thermal_cliff_detected"))
    ecc_dbe = bool(ecc.get("available") and (ecc.get("dbe_delta", 0) > 0 or ecc.get("dbe_after", 0) > 0))
    sku_bad = False
    if thresh:
        if hbm_peak_meas > 0 and hbm_peak_meas < thresh["hbm_fail"]:
            sku_bad = True
        if plim_med is not None and plim_med < thresh["plim_fail"]:
            sku_bad = True
        if sm_max is not None and sm_max < thresh["sm_fail"]:
            sku_bad = True
    node_class = "slow" if (sku_bad or severe_th or soak_cliff or ecc_dbe) else "normal"

    receipt = {
        "schema_version": "gpudyno-certifier-v3.1",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "gpu_key": gpu_key,
        "machine": machine,
        "gpu_state": gpu_state,
        "node_class": node_class,
        "probe": probe,
        "soak": soak,
        "ecc": ecc,
        "io": io_checks,
        "benchmarks": results,
    }
    receipt["integrity"] = {
        "algorithm": "sha256-canonical-json",
        "sha256": compute_canonical_sha256(receipt),
    }
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(receipt, f, indent=2)
    print(f"\\nWrote certified receipt for {props.name} ({gpu_key}, {cc}) -> {args.out} (node_class={node_class}, peak_bw={hbm_peak_meas:.3f} TB/s, sha256={receipt['integrity']['sha256'][:12]}...)")


if __name__ == "__main__":
    main()
'''


def compute_receipt_digest(data: dict[str, Any]) -> str:
    """Deterministic SHA-256 over canonical receipt contents (excluding `integrity`)."""
    payload = {k: v for k, v in data.items() if k != "integrity"}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def write_verify_script(out_path: Path | str) -> Path:
    """Write the standalone real-H200 verification & certification script to disk."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    content = VERIFY_SCRIPT_TEMPLATE.replace("__SUITE_JSON__", json.dumps(STANDARD_BENCH_SUITE, indent=4))
    p.write_text(content)
    return p


def certify_receipt(receipt_path: Path | str) -> dict[str, Any]:
    """Audit a bare-metal GPU receipt and issue a structured PASS / DEGRADED / LEMON certificate.

    Validates HBM3e bandwidth, power/clock caps, first-minute thermal soak droop,
    ECC SBE/DBE deltas, PCIe H2D/D2H bandwidth, local NVMe read/write speed, and
    tamper-evident SHA-256 receipt integrity.
    """
    data = json.loads(Path(receipt_path).read_text())
    machine = data.get("machine") or {}
    probe = data.get("probe") or {}
    gpu_state = data.get("gpu_state") or {}
    soak = data.get("soak")
    ecc = data.get("ecc")
    io_info = data.get("io")
    integrity = data.get("integrity")

    computed_sha = compute_receipt_digest(data)
    embedded_sha = integrity.get("sha256") if isinstance(integrity, dict) else None
    signature_valid: bool | None = (embedded_sha == computed_sha) if embedded_sha is not None else None

    checks: list[dict[str, Any]] = []
    failures: list[str] = []
    warnings: list[str] = []

    plim_hint = (gpu_state.get("power_limit_w") or {}).get("median") or machine.get("default_power_limit_w")
    gpu_profile_key, prof = detect_gpu_profile(str(machine.get("gpu_name") or data.get("gpu_key") or ""), plim_w=plim_hint)
    if prof is None:
        # Generic fallback for unknown GPUs: never falsely apply H200 SXM thresholds!
        max_sm_spec = None
        try:
            max_sm_spec = float(machine.get("max_sm_clock_mhz"))
        except Exception:
            max_sm_spec = None
        prof = {
            "spec_key": "h200",
            "label": str(machine.get("gpu_name") or "CUDA GPU"),
            "mem_label": "Memory",
            "hbm_check": "memory_bandwidth",
            "hbm_fail_tb_s": None,
            "hbm_warn_tb_s": None,
            "plim_fail_w": (float(machine["default_power_limit_w"]) * 0.88) if machine.get("default_power_limit_w") else None,
            "expected_tdp_w": float(machine["default_power_limit_w"]) if machine.get("default_power_limit_w") else None,
            "sm_fail_mhz": (max_sm_spec * 0.85) if max_sm_spec else None,
            "droop_fail_pct": 15.0,
        }

    if signature_valid is False:
        failures.append("Receipt SHA-256 integrity mismatch (file modified after hardware capture).")
        checks.append({"name": "receipt_integrity", "status": "FAIL", "detail": "SHA-256 mismatch"})
    elif signature_valid is True:
        checks.append({"name": "receipt_integrity", "status": "PASS", "detail": f"sha256:{computed_sha[:16]}"})
    else:
        checks.append({"name": "receipt_integrity", "status": "INFO", "detail": f"legacy receipt (computed sha256:{computed_sha[:16]})"})

    # 1. Cold memory streaming bandwidth (SKU-aware SLA)
    hbm_vals = [
        (probe.get(k) or {}).get("achieved_tb_s")
        for k in ("hbm_512mb", "hbm_1gb", "hbm_2gb")
        if (probe.get(k) or {}).get("achieved_tb_s") is not None
    ]
    hbm_peak = max(hbm_vals) if hbm_vals else None
    if hbm_peak is not None:
        hbm_fail = prof["hbm_fail_tb_s"]
        hbm_warn = prof["hbm_warn_tb_s"]
        mem_lbl = prof["mem_label"]
        chk_name = prof["hbm_check"]
        if hbm_fail is not None and hbm_peak < hbm_fail:
            failures.append(f"{mem_lbl} peak streaming bandwidth {hbm_peak:.3f} TB/s is below {hbm_fail:.2f} TB/s {prof['label']} SLA floor.")
            checks.append({"name": chk_name, "status": "FAIL", "value": f"{hbm_peak:.3f} TB/s", "threshold": f">= {hbm_fail:.2f} TB/s"})
        elif hbm_warn is not None and hbm_peak < hbm_warn:
            warnings.append(f"{mem_lbl} bandwidth {hbm_peak:.3f} TB/s is nominal but below {hbm_warn:.2f} TB/s Grade-A mark for {prof['label']}.")
            checks.append({"name": chk_name, "status": "WARN", "value": f"{hbm_peak:.3f} TB/s", "threshold": f">= {hbm_warn:.2f} TB/s"})
        else:
            thr = f">= {hbm_warn:.2f} TB/s" if hbm_warn is not None else "measured"
            checks.append({"name": chk_name, "status": "PASS", "value": f"{hbm_peak:.3f} TB/s", "threshold": thr})

    # 2. Power limit, SM clocks, and active hardware throttles (SKU-aware)
    plim = (gpu_state.get("power_limit_w") or {}).get("median")
    sm_max = (gpu_state.get("sm_clock_mhz") or {}).get("max")
    active_th = gpu_state.get("active_throttles") or []
    severe_th = [t for t in active_th if "THERMAL" in t or "POWER_BRAKE" in t or "HW_SLOWDOWN" in t]
    plim_fail = prof["plim_fail_w"]
    if plim is not None and plim_fail is not None and plim < plim_fail:
        exp_w = prof.get("expected_tdp_w") or plim_fail
        failures.append(f"Enforced GPU power limit capped at {plim:.0f}W (expected ~{exp_w:.0f}W {prof['label']}).")
        checks.append({"name": "power_limit", "status": "FAIL", "value": f"{plim:.0f} W", "threshold": f">= {plim_fail:.0f} W"})
    elif plim is not None:
        thr = f">= {plim_fail:.0f} W" if plim_fail is not None else "measured"
        checks.append({"name": "power_limit", "status": "PASS", "value": f"{plim:.0f} W", "threshold": thr})

    sm_fail = prof["sm_fail_mhz"]
    if sm_max is not None and sm_fail is not None and sm_max < sm_fail:
        failures.append(f"Max SM boost clock {sm_max:.0f} MHz is below {sm_fail:.0f} MHz {prof['label']} floor.")
        checks.append({"name": "sm_boost_clock", "status": "FAIL", "value": f"{sm_max:.0f} MHz", "threshold": f">= {sm_fail:.0f} MHz"})
    elif sm_max is not None:
        thr = f">= {sm_fail:.0f} MHz" if sm_fail is not None else "measured"
        checks.append({"name": "sm_boost_clock", "status": "PASS", "value": f"{sm_max:.0f} MHz", "threshold": thr})

    if severe_th:
        failures.append(f"Severe hardware throttle flags active: {', '.join(severe_th)}.")
        checks.append({"name": "hw_throttles", "status": "FAIL", "value": ", ".join(severe_th), "threshold": "none"})
    else:
        checks.append({"name": "hw_throttles", "status": "PASS", "value": "none", "threshold": "none"})

    # 3. First-minute thermal soak test
    droop_fail = float(prof.get("droop_fail_pct", 12.0))
    if isinstance(soak, dict) and soak.get("n_samples", 0) > 0:
        droop = float(soak.get("clock_droop_pct", 0.0))
        max_temp = float(soak.get("max_temp_c", 0.0))
        cliff = bool(soak.get("thermal_cliff_detected")) or droop > droop_fail or max_temp >= 87.0
        if cliff:
            failures.append(
                f"First-minute thermal cliff detected during {soak.get('duration_s')}s soak "
                f"(clock droop {droop:.1f}%: {soak.get('initial_sm_clk_mhz')} -> {soak.get('sustained_sm_clk_mhz')} MHz, max temp {max_temp:.1f}C)."
            )
            checks.append({"name": "thermal_soak", "status": "FAIL", "value": f"droop {droop:.1f}%, {max_temp:.1f}C", "threshold": f"droop <= {droop_fail:.0f}%, temp < 87C"})
        elif droop > min(8.0, droop_fail * 0.6) or max_temp >= 82.0:
            warnings.append(f"Elevated thermal soak droop ({droop:.1f}%, max {max_temp:.1f}C).")
            checks.append({"name": "thermal_soak", "status": "WARN", "value": f"droop {droop:.1f}%, {max_temp:.1f}C", "threshold": f"droop <= {min(8.0, droop_fail * 0.6):.0f}%"})
        else:
            checks.append({"name": "thermal_soak", "status": "PASS", "value": f"droop {droop:.1f}%, {max_temp:.1f}C", "threshold": f"droop <= {droop_fail:.0f}%"})

    # 4. ECC memory health
    if isinstance(ecc, dict) and ecc.get("available"):
        dbe_delta = int(ecc.get("dbe_delta", 0))
        dbe_after = int(ecc.get("dbe_after", 0))
        sbe_delta = int(ecc.get("sbe_delta", 0))
        if dbe_delta > 0 or dbe_after > 0:
            failures.append(f"Uncorrectable {prof['mem_label']} ECC double-bit errors detected (DBE delta={dbe_delta}, total={dbe_after}).")
            checks.append({"name": "ecc_memory", "status": "FAIL", "value": f"DBE={dbe_after} (+{dbe_delta}), SBE +{sbe_delta}", "threshold": "DBE == 0"})
        elif sbe_delta >= 10:
            warnings.append(f"Clustering single-bit ECC errors during run (+{sbe_delta} SBEs); {prof['mem_label']} may be degrading.")
            checks.append({"name": "ecc_memory", "status": "WARN", "value": f"DBE=0, SBE +{sbe_delta}", "threshold": "SBE delta < 10"})
        else:
            checks.append({"name": "ecc_memory", "status": "PASS", "value": f"DBE=0, SBE +{sbe_delta}", "threshold": "DBE == 0"})

    # 5. Host PCIe, Disk, and Network I/O
    if isinstance(io_info, dict):
        h2d = io_info.get("pcie_h2d_gb_s")
        d2h = io_info.get("pcie_d2h_gb_s")
        if h2d is not None and d2h is not None:
            min_pcie = min(float(h2d), float(d2h))
            if min_pcie < 10.0:
                failures.append(f"Severely degraded PCIe host transfer ({h2d:.1f} GB/s H2D, {d2h:.1f} GB/s D2H).")
                checks.append({"name": "pcie_bandwidth", "status": "FAIL", "value": f"H2D {h2d:.1f} / D2H {d2h:.1f} GB/s", "threshold": ">= 20 GB/s"})
            elif min_pcie < 20.0:
                warnings.append(f"Sub-optimal PCIe host transfer ({h2d:.1f} GB/s H2D, {d2h:.1f} GB/s D2H; expected Gen4/Gen5 >= 20 GB/s).")
                checks.append({"name": "pcie_bandwidth", "status": "WARN", "value": f"H2D {h2d:.1f} / D2H {d2h:.1f} GB/s", "threshold": ">= 20 GB/s"})
            else:
                checks.append({"name": "pcie_bandwidth", "status": "PASS", "value": f"H2D {h2d:.1f} / D2H {d2h:.1f} GB/s", "threshold": ">= 20 GB/s"})

        disk_r = io_info.get("disk_read_mb_s")
        disk_w = io_info.get("disk_write_mb_s")
        if disk_r is not None and disk_w is not None:
            if float(disk_r) < 150.0:
                failures.append(f"Local storage read speed critically slow ({disk_r:.0f} MB/s; checkpoint/dataset loading will stall GPUs).")
                checks.append({"name": "disk_io", "status": "FAIL", "value": f"R {disk_r:.0f} / W {disk_w:.0f} MB/s", "threshold": "R >= 500 MB/s"})
            elif float(disk_r) < 500.0:
                warnings.append(f"Local storage read speed modest ({disk_r:.0f} MB/s; expected NVMe >= 500 MB/s).")
                checks.append({"name": "disk_io", "status": "WARN", "value": f"R {disk_r:.0f} / W {disk_w:.0f} MB/s", "threshold": "R >= 500 MB/s"})
            else:
                checks.append({"name": "disk_io", "status": "PASS", "value": f"R {disk_r:.0f} / W {disk_w:.0f} MB/s", "threshold": "R >= 500 MB/s"})

        net_dl = io_info.get("net_download_mb_s")
        if net_dl is not None:
            if float(net_dl) < 50.0:
                warnings.append(f"Slow outbound network download ({net_dl:.1f} MB/s; weight pulls will be slow).")
                checks.append({"name": "network_io", "status": "WARN", "value": f"{net_dl:.1f} MB/s", "threshold": ">= 100 MB/s"})
            else:
                checks.append({"name": "network_io", "status": "PASS", "value": f"{net_dl:.1f} MB/s", "threshold": ">= 100 MB/s"})

    # Final Verdict & Grade (SKU-aware; fail closed when core hardware measurements are missing)
    node_class = data.get("node_class", "normal")
    lbl = prof["label"]
    hbm_warn = prof["hbm_warn_tb_s"]
    has_gpu_identity = bool(machine.get("gpu_name") or data.get("gpu_key"))
    has_core_measurements = (hbm_peak is not None) or (plim is not None and sm_max is not None)
    if failures or node_class == "slow":
        verdict = "LEMON"
        grade = "LEMON (Slow / Throttled / Defective Node)"
    elif not has_gpu_identity or not has_core_measurements:
        verdict = "INSUFFICIENT_EVIDENCE"
        grade = "INCOMPLETE (Missing required GPU identity or hardware probe measurements)"
        warnings.append("Receipt lacks required hardware probe measurements (memory bandwidth or power/clock telemetry).")
    elif warnings:
        verdict = "DEGRADED"
        grade = "B (Degraded / Partial Warning)"
    elif hbm_peak is not None and (hbm_warn is None or hbm_peak >= hbm_warn):
        verdict = "PASS"
        grade = f"A (Full-Speed {lbl})"
    else:
        verdict = "PASS"
        grade = f"A (Nominal {lbl})"

    gpu_id = f"{machine.get('gpu_name', 'Unknown GPU')} (UUID: {machine.get('gpu_uuid', 'unknown')}, host: {machine.get('hostname', 'unknown')})"
    if verdict == "LEMON":
        refund_summary = (
            f"gpudyno Node Certificate: LEMON on {gpu_id}. "
            f"Failures: {'; '.join(failures) or 'classified slow node'}. "
            f"Integrity SHA-256: {computed_sha[:16]}."
        )
    elif verdict == "INSUFFICIENT_EVIDENCE":
        refund_summary = (
            f"gpudyno Node Certificate: INSUFFICIENT_EVIDENCE on {gpu_id}. "
            f"Receipt is missing required hardware probe measurements. Integrity SHA-256: {computed_sha[:16]}."
        )
    elif verdict == "DEGRADED":
        refund_summary = (
            f"gpudyno Node Certificate: DEGRADED on {gpu_id}. "
            f"Warnings: {'; '.join(warnings)}. "
            f"Integrity SHA-256: {computed_sha[:16]}."
        )
    else:
        refund_summary = (
            f"gpudyno Node Certificate: PASS ({grade}) on {gpu_id}. "
            f"All measured hardware, thermal, and I/O checks passed. Integrity SHA-256: {computed_sha[:16]}."
        )

    return {
        "schema_version": data.get("schema_version", "unknown"),
        "gpu_key": gpu_profile_key,
        "verdict": verdict,
        "grade": grade,
        "node_class": node_class,
        "machine": machine,
        "receipt_sha256": computed_sha,
        "digest_valid": signature_valid,
        "signature_valid": signature_valid,
        "checks": checks,
        "failures": failures,
        "warnings": warnings,
        "refund_summary": refund_summary,
    }


def _simulate_transformer_block_item(
    bm: dict[str, Any], plim: float, node_class: str, hw: H200Spec = H200_SXM
) -> tuple[float, float, float, str]:
    """Predict a held-out Llama Transformer block using FakeTensor tracer if torch is available,
    falling back to layer-level analytical composition otherwise."""
    import tempfile

    from .dryrun import dryrun_file
    from .tracer import torch_available

    # Strictly coerce and validate all integer dims + dtype to prevent code injection via untrusted JSON receipts
    batch_i = max(1, min(1024, int(bm["batch"])))
    seq_i = max(1, min(131072, int(bm["seq"])))
    h_i = max(1, min(65536, int(bm["hidden"])))
    inter_i = max(1, min(262144, int(bm["inter"])))
    qh_i = max(1, min(512, int(bm["n_q_heads"])))
    kvh_i = max(1, min(512, int(bm["n_kv_heads"])))
    hd_i = max(1, min(1024, int(bm["head_dim"])))
    dt_clean = str(bm.get("dtype", "bf16")).lower()
    if dt_clean not in ("bf16", "fp16", "fp8", "fp32"):
        dt_clean = "bf16"

    if torch_available():
        fused = bool(bm.get("fused_norm", True))
        src = (
            "import torch, torch.nn as nn, torch.nn.functional as F\n"
            "class Model(nn.Module):\n"
            "    def __init__(self):\n"
            "        super().__init__()\n"
            f"        self.n_q_heads, self.n_kv_heads, self.head_dim = {qh_i}, {kvh_i}, {hd_i}\n"
            f"        self.fused = {fused!r}\n"
            f"        h, inter = {h_i}, {inter_i}\n"
            "        self.norm1_w = nn.Parameter(torch.ones(h))\n"
            "        self.norm2_w = nn.Parameter(torch.ones(h))\n"
            "        self.qkv = nn.Linear(h, (self.n_q_heads + 2 * self.n_kv_heads) * self.head_dim, bias=False)\n"
            "        self.o_proj = nn.Linear(self.n_q_heads * self.head_dim, h, bias=False)\n"
            "        self.gate_up = nn.Linear(h, 2 * inter, bias=False)\n"
            "        self.down = nn.Linear(inter, h, bias=False)\n"
            "    def _norm(self, x, w):\n"
            "        if self.fused and hasattr(F, 'rms_norm'):\n"
            "            return F.rms_norm(x, (x.shape[-1],), w, 1e-6)\n"
            "        xf = x.float()\n"
            "        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * w\n"
            "    def forward(self, x):\n"
            "        b, s, _ = x.shape\n"
            "        h = self._norm(x, self.norm1_w)\n"
            "        qkv = self.qkv(h)\n"
            "        qd, kvd = self.n_q_heads * self.head_dim, self.n_kv_heads * self.head_dim\n"
            "        q, k, v = torch.split(qkv, [qd, kvd, kvd], dim=-1)\n"
            "        q = q.view(b, s, self.n_q_heads, self.head_dim).transpose(1, 2)\n"
            "        k = k.view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)\n"
            "        v = v.view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)\n"
            "        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(self.n_q_heads != self.n_kv_heads))\n"
            "        a = a.transpose(1, 2).contiguous().view(b, s, qd)\n"
            "        x = x + self.o_proj(a)\n"
            "        h2 = self._norm(x, self.norm2_w)\n"
            "        g, u = self.gate_up(h2).chunk(2, dim=-1)\n"
            "        return x + self.down(F.silu(g) * u)\n"
            f"def get_inputs(): return [torch.randn({batch_i}, {seq_i}, {h_i}, dtype=torch.bfloat16)]\n"
        )
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "bench_block.py"
            fp.write_text(src)
            rep = dryrun_file(fp, dtype=dt_clean, hw=hw)
            return rep.total_us, rep.ci_low_us, rep.ci_high_us, f"{rep.primary_bottleneck} (FakeTensor)"

    m = int(bm["batch"]) * int(bm["seq"])
    h, inter = int(bm["hidden"]), int(bm["inter"])
    qh, kvh, hd = int(bm["n_q_heads"]), int(bm["n_kv_heads"]), int(bm["head_dim"])
    ops = [
        simulate_gemm(m, (qh + 2 * kvh) * hd, h, "bf16", power_limit_w=plim, node_class=node_class, hw=hw),
        simulate_attention(int(bm["batch"]), int(bm["seq"]), int(bm["seq"]), qh, kvh, hd, "bf16", "bf16", power_limit_w=plim, node_class=node_class, hw=hw),
        simulate_gemm(m, h, qh * hd, "bf16", power_limit_w=plim, node_class=node_class, hw=hw),
        simulate_gemm(m, 2 * inter, h, "bf16", power_limit_w=plim, node_class=node_class, hw=hw),
        simulate_gemm(m, h, inter, "bf16", power_limit_w=plim, node_class=node_class, hw=hw),
    ]
    tot = sum(o.predicted_us for o in ops)
    return tot, tot * 0.9, tot * 1.1, "TENSOR_COMPUTE"


def compare_against_receipt(receipt_path: Path | str, gpu: str | None = None) -> dict[str, Any]:
    """Compare gpudyno predictions against a real bare-metal GPU JSON receipt and attach certification summary."""
    data = json.loads(Path(receipt_path).read_text())
    machine = data.get("machine") or {}
    node_class = data.get("node_class", "normal")
    gpu_state = data.get("gpu_state") or {}
    plim_raw = (gpu_state.get("power_limit_w") or {}).get("median") or machine.get("default_power_limit_w")

    if gpu:
        spec_key = gpu.lower()
        if spec_key not in SPECS:
            raise ValueError(f"Unsupported GPU '{gpu}'. Choose from: {', '.join(SPECS.keys())}")
    else:
        prof_key, prof = detect_gpu_profile(str(machine.get("gpu_name") or data.get("gpu_key") or ""), plim_w=plim_raw)
        spec_key = prof["spec_key"] if prof else "h200"
    hw = SPECS[spec_key]
    plim = float(plim_raw) if plim_raw is not None else hw.tdp_watts

    rows: list[dict[str, Any]] = []
    preds: list[float] = []
    actuals: list[float] = []
    apes: list[float] = []
    in_ci = 0

    for bm in data.get("benchmarks", []):
        op = bm.get("op")
        meas_us = float(bm["median_us"])
        if op == "gemm":
            sim = simulate_gemm(
                m=int(bm["m"]),
                n=int(bm["n"]),
                k=int(bm["k"]),
                dtype=bm.get("dtype", "bf16"),
                use_graph=True,
                cold_l2=True,
                power_limit_w=plim,
                node_class=node_class,
                hw=hw,
            )
            pred_us, ci_lo, ci_hi, bneck = sim.predicted_us, sim.ci_low_us, sim.ci_high_us, sim.bottleneck
        elif op == "elementwise":
            sim = simulate_elementwise(
                bytes_read=int(bm["bytes_read"]),
                bytes_write=int(bm["bytes_write"]),
                is_reduction=bool(bm.get("is_reduction", False)),
                use_graph=True,
                cold_l2=True,
                power_limit_w=plim,
                node_class=node_class,
                hw=hw,
            )
            pred_us, ci_lo, ci_hi, bneck = sim.predicted_us, sim.ci_low_us, sim.ci_high_us, sim.bottleneck
        elif op == "attention":
            sim = simulate_attention(
                batch=int(bm["batch"]),
                q_len=int(bm["q_len"]),
                kv_len=int(bm["kv_len"]),
                n_q_heads=int(bm.get("n_q_heads", 32)),
                n_kv_heads=int(bm.get("n_kv_heads", 8)),
                head_dim=int(bm.get("head_dim", 128)),
                dtype=bm.get("dtype", "bf16"),
                kv_dtype=bm.get("kv_dtype", "bf16"),
                power_limit_w=plim,
                node_class=node_class,
                hw=hw,
            )
            pred_us, ci_lo, ci_hi, bneck = sim.predicted_us, sim.ci_low_us, sim.ci_high_us, sim.bottleneck
        elif op == "transformer_block":
            pred_us, ci_lo, ci_hi, bneck = _simulate_transformer_block_item(bm, plim, node_class, hw=hw)
        else:
            continue

        ape = abs(pred_us - meas_us) / max(meas_us, 1e-6) * 100.0
        signed_err = ((pred_us - meas_us) / max(meas_us, 1e-6)) * 100.0
        covered = ci_lo <= meas_us <= ci_hi
        if covered:
            in_ci += 1
        preds.append(pred_us)
        actuals.append(meas_us)
        apes.append(ape)
        rows.append(
            {
                "id": bm.get("id", op),
                "predicted_us": round(pred_us, 2),
                "measured_us": round(meas_us, 2),
                "signed_err_pct": round(signed_err, 1),
                "ape_pct": round(ape, 1),
                "in_95_ci": covered,
                "bottleneck": bneck,
            }
        )

    tau = kendall_tau_b(preds, actuals) if len(preds) >= 2 else 0.0
    cert = certify_receipt(receipt_path)
    return {
        "gpu_key": spec_key,
        "gpu_name": hw.name,
        "machine": machine,
        "node_class": node_class,
        "node_health_grade": cert["grade"],
        "verdict": cert["verdict"],
        "certificate": cert,
        "probe": data.get("probe") or {},
        "num_cases": len(rows),
        "mape_pct": round(statistics.mean(apes), 2) if apes else 0.0,
        "median_ape_pct": round(statistics.median(apes), 2) if apes else 0.0,
        "kendall_tau": round(tau, 3),
        "ci_coverage_pct": round((in_ci / max(len(rows), 1)) * 100.0, 1),
        "cases": rows,
    }
