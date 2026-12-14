"""Speed-of-Light (SOL) Headroom Oracle for AI Coding Agents & Kernel Engineers.

Computes exact hardware Speed-of-Light ceilings, recoverable headroom, and
`stop_optimizing` budget decisions on NVIDIA H200 SXM (and supported GPUs).

Grounded in 2025-2026 kernel-agent optimization economics: unguided coding
agents waste 20-45% of tokens chasing marginal gains on operators already at
85%+ of physical HBM3e or Tensor Core speed-of-light. This module gives both
humans and MCP agents a fast (<50 ms) quantitative budget signal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .dryrun import DetectedOp, DryRunReport, dryrun_file
from .hardware import H200_SXM, H200Spec


@dataclass
class OpSolBreakdown:
    label: str
    op_type: str
    predicted_us: float
    sol_us: float
    sol_efficiency_pct: float
    headroom_us: float
    headroom_pct: float
    share_of_total_pct: float
    bottleneck: str
    wave_efficiency_pct: float
    stop_optimizing: bool
    recommendation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "op_type": self.op_type,
            "predicted_us": round(self.predicted_us, 2),
            "sol_us": round(self.sol_us, 2),
            "sol_efficiency_pct": round(self.sol_efficiency_pct, 1),
            "headroom_us": round(self.headroom_us, 2),
            "headroom_pct": round(self.headroom_pct, 1),
            "share_of_total_pct": round(self.share_of_total_pct, 1),
            "bottleneck": self.bottleneck,
            "wave_efficiency_pct": round(self.wave_efficiency_pct, 1),
            "stop_optimizing": self.stop_optimizing,
            "recommendation": self.recommendation,
        }


@dataclass
class SolHeadroomReport:
    file_path: str
    gpu_name: str
    status: str  # "OK", "OOM", "CRASH_DETECTED", "NO_OPS"
    trace_mode: str
    total_predicted_us: float
    total_sol_us: float
    overall_sol_pct: float
    max_recoverable_us: float
    max_recoverable_pct: float
    fusion_recoverable_us: float
    stop_threshold_pct: float
    stop_optimizing: bool
    optimization_priority: str  # "HIGH", "MEDIUM", "LOW", "STOP"
    primary_bottleneck: str
    agent_guidance: str
    ops: list[OpSolBreakdown] = field(default_factory=list)
    top_targets: list[OpSolBreakdown] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file_path,
            "gpu": self.gpu_name,
            "status": self.status,
            "trace_mode": self.trace_mode,
            "total_predicted_us": round(self.total_predicted_us, 2),
            "total_sol_us": round(self.total_sol_us, 2),
            "overall_sol_pct": round(self.overall_sol_pct, 1),
            "max_recoverable_us": round(self.max_recoverable_us, 2),
            "max_recoverable_pct": round(self.max_recoverable_pct, 1),
            "fusion_recoverable_us": round(self.fusion_recoverable_us, 2),
            "stop_threshold_pct": round(self.stop_threshold_pct, 1),
            "stop_optimizing": self.stop_optimizing,
            "optimization_priority": self.optimization_priority,
            "primary_bottleneck": self.primary_bottleneck,
            "agent_guidance": self.agent_guidance,
            "top_targets": [t.to_dict() for t in self.top_targets],
            "ops": [o.to_dict() for o in self.ops],
            "notes": self.notes,
        }


def _op_recommendation(op: DetectedOp, sol_pct: float, stop_threshold_pct: float) -> str:
    sim = op.sim
    if sol_pct >= stop_threshold_pct:
        return f"Near physical SOL ({sol_pct:.0f}%); stop kernel-level tuning and focus elsewhere."
    if sim.bottleneck == "LAUNCH_LATENCY":
        return "Launch-latency bound; fuse with adjacent ops (torch.compile) or capture in a CUDA Graph."
    if sim.bottleneck == "HBM_BANDWIDTH":
        if op.op_type in ("elementwise", "reduction"):
            return "HBM-bandwidth bound glue op; fuse producer/consumer passes to cut redundant HBM round-trips."
        if sim.wave_efficiency < 0.75:
            return f"HBM-bound with low SM wave efficiency ({sim.wave_efficiency*100:.0f}%); increase Split-K or batch size."
        return "HBM-bandwidth bound; reduce weight/KV precision (FP8/NVFP4) or fuse epilogues."
    if sim.bottleneck == "TENSOR_COMPUTE":
        if sim.wave_efficiency < 0.80:
            return f"Compute-bound with tile wave tail ({sim.wave_efficiency*100:.0f}% eff); tune CTA tile size or Split-K."
        if "bf16" in op.label.lower() or "fp16" in op.label.lower():
            return "Tensor-Core bound in 16-bit; FP8 Tensor Cores (torch._scaled_mm) offer up to ~1.8x throughput."
        return "Tensor-Core bound; check WGMMA pipeline stages, TMA overlap, and register pressure."
    if sim.bottleneck == "COMM_STRAGGLER":
        return "Collective straggler wait dominates; balance expert/rank work or overlap comms with GEMMs."
    return f"Bottlenecked on {sim.bottleneck}; inspect fusion and tile occupancy."


def analyze_sol_headroom(
    report: DryRunReport,
    stop_threshold_pct: float = 85.0,
    hw: H200Spec = H200_SXM,
) -> SolHeadroomReport:
    """Compute per-op and workload-wide Speed-of-Light headroom from a DryRunReport."""
    if report.status == "CRASH_DETECTED":
        return SolHeadroomReport(
            file_path=report.file_path,
            gpu_name=hw.name,
            status="CRASH_DETECTED",
            trace_mode=report.trace_mode,
            total_predicted_us=0.0,
            total_sol_us=0.0,
            overall_sol_pct=0.0,
            max_recoverable_us=0.0,
            max_recoverable_pct=0.0,
            fusion_recoverable_us=0.0,
            stop_threshold_pct=stop_threshold_pct,
            stop_optimizing=True,
            optimization_priority="STOP",
            primary_bottleneck="RUNTIME_ERROR",
            agent_guidance=f"Fix runtime crash first ({report.crash_type}: {report.crash_message}) before optimizing.",
            notes=list(report.notes),
        )

    if not report.ops or report.total_us <= 0.0:
        return SolHeadroomReport(
            file_path=report.file_path,
            gpu_name=hw.name,
            status="NO_OPS",
            trace_mode=report.trace_mode,
            total_predicted_us=0.0,
            total_sol_us=0.0,
            overall_sol_pct=0.0,
            max_recoverable_us=0.0,
            max_recoverable_pct=0.0,
            fusion_recoverable_us=0.0,
            stop_threshold_pct=stop_threshold_pct,
            stop_optimizing=True,
            optimization_priority="STOP",
            primary_bottleneck=report.primary_bottleneck,
            agent_guidance="No GPU ops traced; pass explicit -m/-n/-k or ensure forward() is invoked.",
            notes=list(report.notes),
        )

    total_pred = sum(o.sim.predicted_us for o in report.ops)
    total_sol = sum(min(o.sim.sol_us, o.sim.predicted_us) for o in report.ops)
    overall_sol_pct = min(100.0, (total_sol / max(total_pred, 1e-6)) * 100.0)
    max_rec_us = max(0.0, total_pred - total_sol)
    max_rec_pct = (max_rec_us / max(total_pred, 1e-6)) * 100.0
    fusion_rec_us = sum(f.saved_us for f in report.fusion_opportunities)
    fusion_rec_pct = (fusion_rec_us / max(total_pred, 1e-6)) * 100.0

    op_rows: list[OpSolBreakdown] = []
    for o in report.ops:
        pred = max(o.sim.predicted_us, 1e-6)
        sol = min(o.sim.sol_us, pred)
        sol_pct = min(100.0, (sol / pred) * 100.0)
        head_us = max(0.0, pred - sol)
        head_pct = max(0.0, 100.0 - sol_pct)
        share_pct = (pred / max(total_pred, 1e-6)) * 100.0
        op_stop = sol_pct >= stop_threshold_pct or share_pct < 2.0
        op_rows.append(
            OpSolBreakdown(
                label=o.label,
                op_type=o.op_type,
                predicted_us=pred,
                sol_us=sol,
                sol_efficiency_pct=sol_pct,
                headroom_us=head_us,
                headroom_pct=head_pct,
                share_of_total_pct=share_pct,
                bottleneck=o.sim.bottleneck,
                wave_efficiency_pct=o.sim.wave_efficiency * 100.0,
                stop_optimizing=op_stop,
                recommendation=_op_recommendation(o, sol_pct, stop_threshold_pct),
            )
        )

    # Sort actionable targets by absolute recoverable microseconds descending
    actionable = [r for r in op_rows if not r.stop_optimizing]
    actionable.sort(key=lambda r: r.headroom_us, reverse=True)
    top_targets = actionable[:5]

    # Stop optimizing if overall SOL is above threshold AND no meaningful fusion savings remain
    stop_optimizing = (overall_sol_pct >= stop_threshold_pct) and (fusion_rec_pct < 5.0)
    if stop_optimizing:
        priority = "STOP"
        guidance = (
            f"STOP kernel optimization: workload is already at {overall_sol_pct:.1f}% of {hw.name} SOL "
            f"(only {max_rec_us:.1f} us / {max_rec_pct:.1f}% theoretical headroom left, fusion savings {fusion_rec_us:.1f} us). "
            f"Only algorithmic or precision changes (e.g., FP8/sparsity) can move latency meaningfully."
        )
    elif fusion_rec_pct >= 5.0:
        priority = "HIGH"
        guidance = (
            f"HIGH ROI fusion win: {len(report.fusion_opportunities)} unfused op chain(s) waste ~{fusion_rec_us:.1f} us "
            f"({fusion_rec_pct:.1f}% of step). Fuse via torch.compile or F.rms_norm before writing custom CUDA."
        )
    elif max_rec_pct >= 25.0:
        priority = "HIGH"
        top_lbl = top_targets[0].label if top_targets else report.primary_bottleneck
        guidance = (
            f"HIGH headroom ({overall_sol_pct:.1f}% SOL; up to {max_rec_us:.1f} us recoverable). "
            f"Prioritize {top_lbl} ({top_targets[0].recommendation if top_targets else report.primary_bottleneck})."
        )
    elif max_rec_pct >= 12.0:
        priority = "MEDIUM"
        top_lbl = top_targets[0].label if top_targets else report.primary_bottleneck
        guidance = (
            f"MODERATE headroom ({overall_sol_pct:.1f}% SOL; {max_rec_us:.1f} us recoverable). "
            f"Focus only on {top_lbl}; prune changes showing <6% gain (H200 noise floor)."
        )
    else:
        priority = "LOW"
        guidance = (
            f"LOW headroom ({overall_sol_pct:.1f}% SOL; {max_rec_us:.1f} us recoverable). "
            f"Most single-op tweaks will sit inside the 6% H200 noise floor; stop unless changing precision/algorithm."
        )

    notes = list(report.notes)
    if not report.fits_target:
        notes.insert(
            0,
            f"OOM on {hw.name} ({report.vram_gb:.2f} GB > {hw.hbm_capacity_gb:.0f} GB); resolve VRAM fit before tuning latency.",
        )

    return SolHeadroomReport(
        file_path=report.file_path,
        gpu_name=hw.name,
        status=report.status,
        trace_mode=report.trace_mode,
        total_predicted_us=total_pred,
        total_sol_us=total_sol,
        overall_sol_pct=overall_sol_pct,
        max_recoverable_us=max_rec_us,
        max_recoverable_pct=max_rec_pct,
        fusion_recoverable_us=fusion_rec_us,
        stop_threshold_pct=stop_threshold_pct,
        stop_optimizing=stop_optimizing,
        optimization_priority=priority,
        primary_bottleneck=report.primary_bottleneck,
        agent_guidance=guidance,
        ops=op_rows,
        top_targets=top_targets,
        notes=notes,
    )


def sol_headroom_file(
    file_path: Path | str,
    dtype: str = "bf16",
    batch: int | None = None,
    seq: int | None = None,
    input_shape: str | None = None,
    m: int | None = None,
    n: int | None = None,
    k: int | None = None,
    backward: bool = False,
    entry: str | None = None,
    ast_only: bool = False,
    stop_threshold_pct: float = 85.0,
    hw: H200Spec = H200_SXM,
) -> SolHeadroomReport:
    """Run a zero-GPU dry-run on a file and return its Speed-of-Light headroom analysis."""
    rep = dryrun_file(
        file_path=file_path,
        dtype=dtype,
        batch=batch,
        seq=seq,
        input_shape=input_shape,
        m=m,
        n=n,
        k=k,
        backward=backward,
        entry=entry,
        ast_only=ast_only,
        hw=hw,
    )
    return analyze_sol_headroom(rep, stop_threshold_pct=stop_threshold_pct, hw=hw)
