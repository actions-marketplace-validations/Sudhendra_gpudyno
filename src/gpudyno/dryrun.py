"""Zero-GPU CPU Dry-Run & A/B Diff Engine for PyTorch, Triton, and CUDA/PTX files.

Allows a developer or coding agent to run:
    gpudyno dryrun my_model.py
    gpudyno dryrun my_model.py --backward
    gpudyno dryrun my_kernel.cu -m 4096 -n 4096 -k 4096
    gpudyno diff v1.py v2.py

For Python/PyTorch files:
- Primary engine: real PyTorch `FakeTensorMode` + `TorchDispatchMode` execution on CPU
  (zero GPU, zero weight RAM; catches real shape/dtype crashes, exact VRAM watermarks,
  and unfused elementwise chains).
- Graceful fallback: AST static scanner only when PyTorch is unavailable or when a snippet
  instantiates layers without calling `forward()`.

For CUDA/PTX files:
- Runs real `nvcc`/`ptxas -v -arch=sm_90a` when installed on the host; otherwise runs a
  comment-stripped static Hopper hazard scan and clearly marks `static_source_only`.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .analytical import (
    SimResult,
    analyze_kernel_source,
    simulate_attention,
    simulate_elementwise,
    simulate_gemm,
)
from .hardware import DEFAULT_HOURLY_RATES, H100_SXM, H200_SXM, H200Spec, default_rate_for, spec_key_for
from .tracer import FusionOpportunity, torch_available, trace_pytorch_file


@dataclass
class DetectedOp:
    label: str
    op_type: str
    sim: SimResult
    vram_mb: float = 0.0


@dataclass
class DryRunReport:
    file_path: str
    file_kind: str  # "python_pytorch", "python_triton", "cuda_ptx"
    status: str  # "OK", "OOM", "CRASH_DETECTED", "STATIC_ESTIMATE"
    trace_mode: str  # "pytorch_faketensor", "ast_fallback", "ptxas_compiled", "static_source_only"
    ops: list[DetectedOp]
    total_us: float
    ci_low_us: float
    ci_high_us: float
    vram_gb: float
    fits_h200: bool
    fits_h100: bool
    primary_bottleneck: str
    steps: int
    est_run_seconds: float
    est_cost_usd: float
    target_gpu: str = "h200"
    fits_target: bool = True
    evidence_level: str = "faketensor"  # "faketensor" | "static_estimate" | "ptxas_compiled"
    coverage: str = "full"  # "full" | "partial" | "none"
    unknown_ops: list[str] = field(default_factory=list)
    entry_used: str = ""
    vram_breakdown_gb: dict[str, float] = field(default_factory=dict)
    fusion_opportunities: list[FusionOpportunity] = field(default_factory=list)
    sm90a_score: float | None = None
    ptxas: dict[str, Any] | None = None
    crash_type: str | None = None
    crash_message: str | None = None
    crash_location: str | None = None
    hazards: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file_path,
            "kind": self.file_kind,
            "status": self.status,
            "trace_mode": self.trace_mode,
            "evidence_level": self.evidence_level,
            "coverage": self.coverage,
            "unknown_ops": self.unknown_ops,
            "target_gpu": self.target_gpu,
            "entry_used": self.entry_used,
            "total_us": round(self.total_us, 2),
            "uncertainty_band_us": [round(self.ci_low_us, 2), round(self.ci_high_us, 2)],
            "ci_95_us": [round(self.ci_low_us, 2), round(self.ci_high_us, 2)],
            "vram_gb": round(self.vram_gb, 3),
            "vram_breakdown_gb": {k: round(v, 3) for k, v in self.vram_breakdown_gb.items()},
            "fits_target": self.fits_target,
            "fits_h200_141gb": self.fits_h200,
            "fits_h100_80gb": self.fits_h100,
            "primary_bottleneck": self.primary_bottleneck,
            "steps": self.steps,
            "est_run_seconds": round(self.est_run_seconds, 3),
            "est_cost_usd": round(self.est_cost_usd, 4),
            "sm90a_score": self.sm90a_score,
            "ptxas": self.ptxas,
            "crash": (
                {
                    "type": self.crash_type,
                    "message": self.crash_message,
                    "location": self.crash_location,
                }
                if self.crash_type
                else None
            ),
            "fusion_opportunities": [f.to_dict() for f in self.fusion_opportunities],
            "hazards": self.hazards,
            "ops": [
                {
                    "label": o.label,
                    "op_type": o.op_type,
                    "predicted_us": round(o.sim.predicted_us, 2),
                    "sol_efficiency_pct": round(o.sim.sol_efficiency * 100.0, 1),
                    "bottleneck": o.sim.bottleneck,
                    "vram_mb": round(o.vram_mb, 2),
                }
                for o in self.ops
            ],
            "notes": self.notes,
        }


def _eval_int_expr(node: ast.AST, env: dict[str, int]) -> int | None:
    """Safely evaluate simple integer expressions from Python AST."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return int(node.value)
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.BinOp):
        left = _eval_int_expr(node.left, env)
        right = _eval_int_expr(node.right, env)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.FloorDiv) and right != 0:
            return left // right
    return None


def _extract_shape(node: ast.AST, env: dict[str, int]) -> tuple[int, ...] | None:
    if isinstance(node, (ast.Tuple, ast.List)):
        dims = [_eval_int_expr(e, env) for e in node.elts]
        if dims and all(d is not None and d > 0 for d in dims):
            return tuple(int(d) for d in dims if d is not None)
    return None


def _call_name(node: ast.Call) -> str:
    fn = node.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        return fn.attr
    return ""


def _dryrun_python_ast_fallback(
    path: Path,
    dtype: str,
    batch_override: int | None,
    seq_override: int | None,
    m_override: int | None,
    n_override: int | None,
    k_override: int | None,
    hw: H200Spec,
) -> tuple[str, list[DetectedOp], float, float | None, list[str], list[str]]:
    text = path.read_text(errors="replace")
    is_triton = "@triton.jit" in text or "import triton" in text
    kind = "python_triton" if is_triton else "python_pytorch"

    tree = ast.parse(text)
    env: dict[str, int] = {}
    tensor_shapes: dict[str, tuple[int, ...]] = {}
    ops: list[DetectedOp] = []
    extra_vram_bytes = 0.0
    notes: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            val = _eval_int_expr(node.value, env)
            if val is not None and val > 0:
                env[node.targets[0].id] = val

    batch = batch_override or env.get("BATCH") or env.get("BATCH_SIZE") or env.get("B") or env.get("batch_size") or 1
    seq = seq_override or env.get("SEQ") or env.get("SEQ_LEN") or env.get("T") or env.get("seq_len") or 1
    eff_m_default = m_override or (batch * seq if (batch * seq) > 1 else env.get("M") or 32)
    dt_bytes = hw.dtype_bytes(dtype)

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            tname = node.targets[0].id
            if isinstance(node.value, ast.Call):
                cname = _call_name(node.value)
                if cname in ("randn", "empty", "zeros", "ones", "rand"):
                    shp = None
                    if node.value.args:
                        shp = _extract_shape(node.value.args[0], env)
                        if shp is None:
                            dims = [_eval_int_expr(a, env) for a in node.value.args]
                            if dims and all(d is not None and d > 0 for d in dims):
                                shp = tuple(int(d) for d in dims if d is not None)
                    if shp:
                        tensor_shapes[tname] = shp
                        elems = 1
                        for d in shp:
                            elems *= d
                        extra_vram_bytes += elems * dt_bytes

        if isinstance(node, ast.Call):
            cname = _call_name(node)
            if cname == "Linear" and len(node.args) >= 2:
                in_f = _eval_int_expr(node.args[0], env)
                out_f = _eval_int_expr(node.args[1], env)
                if in_f and out_f:
                    sim = simulate_gemm(m=eff_m_default, n=out_f, k=in_f, dtype=dtype, hw=hw)
                    w_mb = (in_f * out_f * dt_bytes) / 1e6
                    ops.append(DetectedOp(f"nn.Linear({in_f} -> {out_f}, M={eff_m_default})", "gemm", sim, vram_mb=w_mb))
            elif cname in ("matmul", "mm", "bmm", "linear") and len(node.args) >= 2:
                a_arg, b_arg = node.args[0], node.args[1]
                sa = tensor_shapes.get(a_arg.id) if isinstance(a_arg, ast.Name) else None
                sb = tensor_shapes.get(b_arg.id) if isinstance(b_arg, ast.Name) else None
                if sa and sb and len(sa) >= 2 and len(sb) >= 2:
                    m_dim = sa[-2]
                    k_dim = sa[-1]
                    n_dim = sb[-2] if cname == "linear" else sb[-1]
                    b_dim = sa[0] if len(sa) == 3 else 1
                    sim = simulate_gemm(m=m_dim, n=n_dim, k=k_dim, batch=b_dim, dtype=dtype, hw=hw)
                    ops.append(DetectedOp(f"torch.{cname}({m_dim}x{k_dim} @ {k_dim}x{n_dim})", "gemm", sim))
            elif cname == "scaled_dot_product_attention":
                h_dim = env.get("HEAD_DIM") or env.get("D") or 128
                n_heads = env.get("N_HEADS") or env.get("H") or 32
                kv_l = env.get("KV_LEN") or max(seq, 1024)
                sim = simulate_attention(
                    batch=batch, q_len=seq, kv_len=kv_l,
                    n_q_heads=n_heads, n_kv_heads=max(1, n_heads // 4),
                    head_dim=h_dim, dtype=dtype, hw=hw,
                )
                ops.append(DetectedOp(f"SDPA(B={batch}, Q={seq}, KV={kv_l})", "attention", sim))
            elif cname in ("RMSNorm", "LayerNorm", "layer_norm"):
                h = _eval_int_expr(node.args[0], env) if node.args else (env.get("HIDDEN") or 4096)
                h = h or 4096
                nbytes = int(eff_m_default * h * dt_bytes)
                sim = simulate_elementwise(bytes_read=nbytes, bytes_write=nbytes, is_reduction=True, hw=hw)
                ops.append(DetectedOp(f"{cname}(M={eff_m_default}, H={h})", "elementwise", sim))

        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            sa = tensor_shapes.get(node.left.id) if isinstance(node.left, ast.Name) else None
            sb = tensor_shapes.get(node.right.id) if isinstance(node.right, ast.Name) else None
            if sa and sb and len(sa) >= 2 and len(sb) >= 2:
                m_dim, k_dim, n_dim = sa[-2], sa[-1], sb[-1]
                sim = simulate_gemm(m=m_dim, n=n_dim, k=k_dim, dtype=dtype, hw=hw)
                ops.append(DetectedOp(f"matmul({m_dim}x{k_dim} @ {k_dim}x{n_dim})", "gemm", sim))

    if not ops:
        m_val = m_override or env.get("M")
        n_val = n_override or env.get("N")
        k_val = k_override or env.get("K")
        if m_val and n_val and k_val:
            sim = simulate_gemm(m=m_val, n=n_val, k=k_val, dtype=dtype, hw=hw)
            ops.append(DetectedOp(f"Kernel GEMM ({m_val}x{n_val}x{k_val})", "gemm", sim))
        else:
            notes.append("No explicit matrix/attention shapes detected in AST. Pass -m/-n/-k to simulate a specific shape.")

    static = analyze_kernel_source(path, hw=hw, run_ptxas=False) if is_triton else None
    sm90a_score = static["static_sm90a_score"] if static else None
    hazards = static["hazards"] if static else []
    vram_gb = (extra_vram_bytes + sum(o.vram_mb * 1e6 for o in ops)) / 1e9 + 0.5
    return kind, ops, vram_gb, sm90a_score, hazards, notes


def _dryrun_cuda(
    path: Path,
    dtype: str,
    m_override: int | None,
    n_override: int | None,
    k_override: int | None,
    hw: H200Spec,
) -> dict[str, Any]:
    text = path.read_text(errors="replace")
    static = analyze_kernel_source(path, hw=hw, run_ptxas=True)
    ptxas = static.get("ptxas")
    notes: list[str] = []

    if ptxas and ptxas.get("compiled") is False:
        return {
            "kind": "cuda_ptx",
            "status": "CRASH_DETECTED",
            "trace_mode": "ptxas_compile_error",
            "ops": [],
            "vram_gb": 0.0,
            "sm90a_score": 0.0,
            "ptxas": ptxas,
            "crash_type": "CompileError",
            "crash_message": ptxas.get("error", "nvcc/ptxas compilation failed"),
            "crash_location": path.name,
            "hazards": static["hazards"],
            "notes": ["nvcc/ptxas caught a real compile error on CPU before GPU upload."],
        }

    def _find_dim(name: str) -> int | None:
        m = re.search(rf"(?:#define\s+{name}\s+|constexpr\s+int\s+{name}\s*=\s*|const\s+int\s+{name}\s*=\s*)(\d+)", text)
        return int(m.group(1)) if m else None

    m_val = m_override or _find_dim("M")
    n_val = n_override or _find_dim("N")
    k_val = k_override or _find_dim("K")

    ops: list[DetectedOp] = []
    vram_gb = 0.4
    if m_val and n_val and k_val:
        sim = simulate_gemm(m=m_val, n=n_val, k=k_val, dtype=dtype, hw=hw)
        feats = static["features"]
        penalty_mult = 1.0
        if ptxas and (ptxas.get("spill_bytes") or 0) > 0:
            penalty_mult += min(0.50, 0.15 + 0.004 * int(ptxas["spill_bytes"]))
        elif feats["local_spills"] > 0:
            penalty_mult += min(0.45, 0.12 + 0.04 * feats["local_spills"])
        if feats["gpu_fences"] > 2:
            penalty_mult += min(0.20, 0.03 * feats["gpu_fences"])
        if feats["membars"] > 0:
            penalty_mult += min(0.15, 0.04 * feats["membars"])

        if penalty_mult > 1.0:
            sim.predicted_us *= penalty_mult
            sim.ci_low_us *= penalty_mult
            sim.ci_high_us *= penalty_mult
            sim.sol_efficiency = min(1.0, sim.sol_us / max(sim.predicted_us, 1e-6))
            notes.append(f"Hopper SM90A static traps added +{(penalty_mult - 1) * 100:.0f}% predicted latency penalty.")

        vram_gb = ((m_val * k_val + k_val * n_val + m_val * n_val) * hw.dtype_bytes(dtype)) / 1e9 + 0.4
        ops = [DetectedOp(f"{path.name} ({m_val}x{n_val}x{k_val}, {dtype.upper()})", "cuda_kernel", sim, vram_mb=vram_gb * 1000)]
    else:
        notes.append(
            "No M/N/K problem dimensions found in source; ran static Hopper SM90A scan only "
            "(pass -m/-n/-k for a GEMM roofline estimate)."
        )

    if static["analysis_mode"] == "static_source_only":
        notes.append("nvcc/ptxas not found on host; register & spill counts require running on a CUDA host or via `ogpu run --cpu`.")

    return {
        "kind": "cuda_ptx",
        "status": "OK",
        "trace_mode": static["analysis_mode"],
        "ops": ops,
        "vram_gb": vram_gb,
        "sm90a_score": static["static_sm90a_score"],
        "ptxas": ptxas,
        "crash_type": None,
        "crash_message": None,
        "crash_location": None,
        "hazards": static["hazards"],
        "notes": notes,
    }


def dryrun_file(
    file_path: Path | str,
    dtype: str = "bf16",
    batch: int | None = None,
    seq: int | None = None,
    input_shape: str | None = None,
    m: int | None = None,
    n: int | None = None,
    k: int | None = None,
    steps: int = 1000,
    rate_per_hr: float | None = None,
    backward: bool = False,
    entry: str | None = None,
    ast_only: bool = False,
    hw: H200Spec = H200_SXM,
) -> DryRunReport:
    """Dry-run a .py (PyTorch/Triton) or .cu/.ptx file on CPU and predict H200 behavior."""
    p = Path(file_path)
    gpu_key = spec_key_for(hw)
    rate = rate_per_hr if rate_per_hr is not None else default_rate_for(hw)

    if p.suffix.lower() in (".cu", ".cuh", ".ptx", ".cpp"):
        res = _dryrun_cuda(p, dtype, m, n, k, hw)
        ops = res["ops"]
        total_us = sum(o.sim.predicted_us for o in ops)
        # Combine per-op uncertainty bands in quadrature + 3.5% model-level systematic floor (consistent with Python path)
        quad_var = sum(((o.sim.ci_high_us - o.sim.predicted_us) ** 2) for o in ops)
        half_ci = (quad_var ** 0.5) + 0.035 * total_us
        ci_lo = max(0.1, total_us - half_ci) if ops else 0.0
        ci_hi = (total_us + half_ci) if ops else 0.0
        vram_gb = res["vram_gb"]
        fits_target = vram_gb <= hw.hbm_capacity_gb * 0.94
        fits_h100 = vram_gb <= H100_SXM.hbm_capacity_gb * 0.94
        status = res["status"] if res["status"] != "OK" else ("OK" if fits_target else "OOM")
        bottleneck = max(ops, key=lambda o: o.sim.predicted_us).sim.bottleneck if ops else "STATIC_ONLY"
        est_sec = (total_us * steps) / 1e6
        ev_level = "ptxas_compiled" if res["trace_mode"] == "ptxas_compiled" else "static_estimate"
        return DryRunReport(
            file_path=str(p),
            file_kind=res["kind"],
            status=status,
            trace_mode=res["trace_mode"],
            ops=ops,
            total_us=total_us,
            ci_low_us=ci_lo,
            ci_high_us=ci_hi,
            vram_gb=vram_gb,
            fits_h200=fits_target,
            fits_h100=fits_h100,
            primary_bottleneck=bottleneck,
            steps=steps,
            est_run_seconds=est_sec,
            est_cost_usd=(est_sec / 3600.0) * rate,
            target_gpu=gpu_key,
            fits_target=fits_target,
            evidence_level=ev_level,
            coverage="partial" if not ops else "full",
            sm90a_score=res["sm90a_score"],
            ptxas=res["ptxas"],
            crash_type=res["crash_type"],
            crash_message=res["crash_message"],
            crash_location=res["crash_location"],
            hazards=res["hazards"],
            notes=res["notes"],
        )

    # Python file: prefer real PyTorch FakeTensor tracing when torch is available
    text = p.read_text(errors="replace")
    is_triton = "@triton.jit" in text or "import triton" in text
    use_faketensor = (not ast_only) and (not is_triton) and torch_available()

    if use_faketensor:
        tr = trace_pytorch_file(
            p,
            dtype=dtype,
            batch_override=batch,
            seq_override=seq,
            input_shape=input_shape,
            backward=backward,
            entry=entry,
            hw=hw,
        )
        if tr.status == "CRASH_DETECTED":
            return DryRunReport(
                file_path=str(p),
                file_kind="python_pytorch",
                status="CRASH_DETECTED",
                trace_mode=tr.trace_mode,
                ops=[DetectedOp(o.label, o.op_type, o.sim, o.vram_mb) for o in tr.ops],
                total_us=0.0,
                ci_low_us=0.0,
                ci_high_us=0.0,
                vram_gb=tr.total_vram_gb,
                fits_h200=True,
                fits_h100=True,
                primary_bottleneck="RUNTIME_ERROR",
                steps=steps,
                est_run_seconds=0.0,
                est_cost_usd=0.0,
                target_gpu=gpu_key,
                fits_target=True,
                evidence_level="faketensor",
                coverage="none",
                entry_used=tr.entry_used,
                crash_type=tr.crash_type,
                crash_message=tr.crash_message,
                crash_location=tr.crash_location,
                notes=tr.notes,
            )
        if tr.status == "OK" and tr.ops:
            ops = [DetectedOp(o.label, o.op_type, o.sim, o.vram_mb) for o in tr.ops]
            total_us = sum(o.sim.predicted_us for o in ops)
            # Combine per-op uncertainty bands in quadrature + 3.5% model-level systematic floor
            quad_var = sum(((o.sim.ci_high_us - o.sim.predicted_us) ** 2) for o in ops)
            half_ci = (quad_var ** 0.5) + 0.035 * total_us
            ci_lo = max(0.1, total_us - half_ci)
            ci_hi = total_us + half_ci
            fits_target = tr.total_vram_gb <= hw.hbm_capacity_gb * 0.94
            fits_h100 = tr.total_vram_gb <= H100_SXM.hbm_capacity_gb * 0.94
            bottleneck = max(ops, key=lambda o: o.sim.predicted_us).sim.bottleneck
            est_sec = (total_us * steps) / 1e6
            return DryRunReport(
                file_path=str(p),
                file_kind="python_pytorch",
                status="OK" if fits_target else "OOM",
                trace_mode=tr.trace_mode,
                ops=ops,
                total_us=total_us,
                ci_low_us=ci_lo,
                ci_high_us=ci_hi,
                vram_gb=tr.total_vram_gb,
                fits_h200=fits_target,
                fits_h100=fits_h100,
                primary_bottleneck=bottleneck,
                steps=steps,
                est_run_seconds=est_sec,
                est_cost_usd=(est_sec / 3600.0) * rate,
                target_gpu=gpu_key,
                fits_target=fits_target,
                evidence_level="faketensor",
                coverage=tr.coverage,
                unknown_ops=tr.unknown_ops,
                entry_used=tr.entry_used,
                vram_breakdown_gb={
                    "weights": tr.weights_gb,
                    "inputs": tr.inputs_gb,
                    "activations_peak": tr.activations_peak_gb,
                    "optimizer": tr.optimizer_gb,
                    "overhead": tr.allocator_overhead_gb,
                },
                fusion_opportunities=tr.fusion_opportunities,
                notes=tr.notes,
            )
        # If status == NO_OPS (e.g., file only declares layers without calling forward), fall through to AST
        fallback_reason = tr.notes[0] if tr.notes else "No forward ops executed; fell back to AST scan."
    else:
        fallback_reason = (
            "Explicit --ast-only requested."
            if ast_only
            else "Triton kernel scanned statically (compile via triton on CUDA host for exact PTX)."
            if is_triton
            else "PyTorch not installed in this Python environment; fell back to AST scan."
        )

    kind, ops, vram_gb, score, hazards, notes = _dryrun_python_ast_fallback(p, dtype, batch, seq, m, n, k, hw)
    notes.insert(0, fallback_reason)
    if not is_triton:
        notes.append(
            "Static AST estimate only: PyTorch FakeTensor execution did not run, so runtime shape/dtype "
            "crashes and live activation VRAM were NOT verified. Install CPU PyTorch (`uvx --with torch gpudyno ...`)."
        )
    total_us = sum(o.sim.predicted_us for o in ops)
    ci_lo = sum(o.sim.ci_low_us for o in ops)
    ci_hi = sum(o.sim.ci_high_us for o in ops)
    bottleneck = max(ops, key=lambda o: o.sim.predicted_us).sim.bottleneck if ops else "UNKNOWN"
    fits_target = vram_gb <= hw.hbm_capacity_gb * 0.94
    fits_h100 = vram_gb <= H100_SXM.hbm_capacity_gb * 0.94
    est_sec = (total_us * steps) / 1e6
    # Never issue an "OK" runtime validation verdict for non-Triton AST fallback!
    if not fits_target:
        ast_status = "OOM"
    elif is_triton:
        ast_status = "OK"
    else:
        ast_status = "STATIC_ESTIMATE"
    return DryRunReport(
        file_path=str(p),
        file_kind=kind,
        status=ast_status,
        trace_mode="ast_fallback",
        ops=ops,
        total_us=total_us,
        ci_low_us=ci_lo,
        ci_high_us=ci_hi,
        vram_gb=vram_gb,
        fits_h200=fits_target,
        fits_h100=fits_h100,
        primary_bottleneck=bottleneck,
        steps=steps,
        est_run_seconds=est_sec,
        est_cost_usd=(est_sec / 3600.0) * rate,
        target_gpu=gpu_key,
        fits_target=fits_target,
        evidence_level="static_estimate",
        coverage="partial" if ops else "none",
        sm90a_score=score,
        hazards=hazards,
        notes=notes,
    )
