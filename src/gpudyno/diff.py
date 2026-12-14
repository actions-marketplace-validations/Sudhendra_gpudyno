"""Production Diff Comparator & CI Regression Gate for gpudyno.

Compares two versions of a PyTorch model, Triton script, or CUDA/PTX kernel on CPU
(zero GPU required) and reports:
- Predicted H200 latency delta (us, signed %, speedup) with 6% noise-floor abstention
- Peak VRAM delta (GB, %, H200/H100 fit transitions, OOM regression detection)
- Speed-of-Light (SOL) efficiency delta
- Unfused elementwise chain delta (new fusion regressions caught before merge)
- Fleet cost delta ($/month & $/year at configurable GPU count, $/hr, and duty cycle)
- Configurable CI regression gate verdict & sticky GitHub PR Markdown comment renderer
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .dryrun import DryRunReport, dryrun_file
from .hardware import H200_SXM, H200Spec, default_rate_for, spec_key_for
from .sol import SolHeadroomReport, analyze_sol_headroom

PR_COMMENT_MARKER = "<!-- gpudyno-pr-gate -->"


@dataclass
class GatePolicy:
    """Configurable CI/CD regression gate thresholds."""

    max_latency_regression_pct: float | None = None  # e.g., 6.0 -> fail if after is >6% slower
    max_vram_gb: float | None = None  # e.g., 132.0 -> fail if after VRAM exceeds cap
    max_vram_delta_gb: float | None = None  # e.g., 8.0 -> fail if VRAM grows by >8 GB
    fail_on_oom: bool = False
    fail_on_crash: bool = True
    fail_on_new_fusion_chains: bool = False

    def is_enforced(self) -> bool:
        return any(
            [
                self.max_latency_regression_pct is not None,
                self.max_vram_gb is not None,
                self.max_vram_delta_gb is not None,
                self.fail_on_oom,
                self.fail_on_new_fusion_chains,
            ]
        )


@dataclass
class DiffReport:
    before: DryRunReport
    after: DryRunReport
    before_sol: SolHeadroomReport
    after_sol: SolHeadroomReport
    gpu_name: str
    noise_floor_pct: float

    # Latency deltas (after - before: negative = speedup, positive = regression)
    delta_us: float
    delta_pct: float
    symmetric_diff_pct: float
    speedup: float
    within_noise_floor: bool
    verdict: str  # "PREFER <name>", "ABSTAIN", "OOM_REGRESSION", "CRASH_DETECTED"

    # VRAM deltas
    vram_delta_gb: float
    vram_delta_pct: float
    oom_regression: bool
    oom_fixed: bool

    # SOL & fusion deltas
    sol_delta_pct: float
    fusion_chains_before: int
    fusion_chains_after: int
    fusion_saved_delta_us: float

    # Economics
    fleet_gpus: int
    hourly_rate_usd: float
    duty_cycle: float
    monthly_fleet_delta_usd: float
    annual_fleet_delta_usd: float

    # CI Gate result
    gate_passed: bool = True
    exit_code: int = 0
    failure_reasons: list[str] = field(default_factory=list)
    target_hbm_gb: float = 141.0
    target_gpu_key: str = "h200"
    evidence_level: str = "faketensor"

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpu": self.gpu_name,
            "gpu_key": self.target_gpu_key,
            "evidence_level": self.evidence_level,
            "before": {
                "file": Path(self.before.file_path).name,
                "path": self.before.file_path,
                "status": self.before.status,
                "trace_mode": self.before.trace_mode,
                "us": round(self.before.total_us, 2),
                "uncertainty_band_us": [round(self.before.ci_low_us, 2), round(self.before.ci_high_us, 2)],
                "ci_95_us": [round(self.before.ci_low_us, 2), round(self.before.ci_high_us, 2)],
                "vram_gb": round(self.before.vram_gb, 3),
                "fits_target": self.before.fits_target,
                "fits_h200": self.before.fits_h200,
                "fits_h100": self.before.fits_h100,
                "sol_pct": round(self.before_sol.overall_sol_pct, 1),
                "bottleneck": self.before.primary_bottleneck,
                "fusion_chains": self.fusion_chains_before,
                "crash": (
                    {"type": self.before.crash_type, "message": self.before.crash_message, "location": self.before.crash_location}
                    if self.before.crash_type
                    else None
                ),
            },
            "after": {
                "file": Path(self.after.file_path).name,
                "path": self.after.file_path,
                "status": self.after.status,
                "trace_mode": self.after.trace_mode,
                "us": round(self.after.total_us, 2),
                "uncertainty_band_us": [round(self.after.ci_low_us, 2), round(self.after.ci_high_us, 2)],
                "ci_95_us": [round(self.after.ci_low_us, 2), round(self.after.ci_high_us, 2)],
                "vram_gb": round(self.after.vram_gb, 3),
                "fits_target": self.after.fits_target,
                "fits_h200": self.after.fits_h200,
                "fits_h100": self.after.fits_h100,
                "sol_pct": round(self.after_sol.overall_sol_pct, 1),
                "bottleneck": self.after.primary_bottleneck,
                "fusion_chains": self.fusion_chains_after,
                "crash": (
                    {"type": self.after.crash_type, "message": self.after.crash_message, "location": self.after.crash_location}
                    if self.after.crash_type
                    else None
                ),
            },
            # Legacy top-level keys preserved for backwards compatibility
            "a": {"file": Path(self.before.file_path).name, "status": self.before.status, "trace_mode": self.before.trace_mode, "us": round(self.before.total_us, 2)},
            "b": {"file": Path(self.after.file_path).name, "status": self.after.status, "trace_mode": self.after.trace_mode, "us": round(self.after.total_us, 2)},
            "delta_us": round(self.delta_us, 2),
            "delta_pct": round(self.delta_pct, 2),
            "symmetric_diff_pct": round(self.symmetric_diff_pct, 2),
            "speedup": round(self.speedup, 3),
            "noise_floor_pct": round(self.noise_floor_pct, 1),
            "within_noise_floor": self.within_noise_floor,
            "verdict": self.verdict,
            "vram_delta_gb": round(self.vram_delta_gb, 3),
            "vram_delta_pct": round(self.vram_delta_pct, 2),
            "oom_regression": self.oom_regression,
            "oom_fixed": self.oom_fixed,
            "sol_delta_pct": round(self.sol_delta_pct, 1),
            "fusion_saved_delta_us": round(self.fusion_saved_delta_us, 2),
            "economics": {
                "fleet_gpus": self.fleet_gpus,
                "hourly_rate_usd": self.hourly_rate_usd,
                "duty_cycle": self.duty_cycle,
                "monthly_fleet_delta_usd": round(self.monthly_fleet_delta_usd, 2),
                "annual_fleet_delta_usd": round(self.annual_fleet_delta_usd, 2),
            },
            "gate": {
                "passed": self.gate_passed,
                "exit_code": self.exit_code,
                "failure_reasons": self.failure_reasons,
            },
        }


def diff_files(
    before_path: Path | str,
    after_path: Path | str,
    dtype: str = "bf16",
    batch: int | None = None,
    seq: int | None = None,
    input_shape: str | None = None,
    m: int | None = None,
    n: int | None = None,
    k: int | None = None,
    steps: int = 1000,
    backward: bool = False,
    entry: str | None = None,
    ast_only: bool = False,
    fleet_gpus: int = 8,
    hourly_rate_usd: float | None = None,
    duty_cycle: float = 0.70,
    gate_policy: GatePolicy | None = None,
    hw: H200Spec = H200_SXM,
) -> DiffReport:
    """Compare two candidate files on CPU and evaluate regression gates."""
    gpu_key = spec_key_for(hw)
    rate = hourly_rate_usd if hourly_rate_usd is not None else default_rate_for(hw)
    policy = gate_policy or GatePolicy()

    ra = dryrun_file(
        before_path, dtype=dtype, batch=batch, seq=seq, input_shape=input_shape, m=m, n=n, k=k,
        steps=steps, rate_per_hr=rate, backward=backward, entry=entry, ast_only=ast_only, hw=hw,
    )
    rb = dryrun_file(
        after_path, dtype=dtype, batch=batch, seq=seq, input_shape=input_shape, m=m, n=n, k=k,
        steps=steps, rate_per_hr=rate, backward=backward, entry=entry, ast_only=ast_only, hw=hw,
    )
    sol_a = analyze_sol_headroom(ra, hw=hw)
    sol_b = analyze_sol_headroom(rb, hw=hw)

    noise_pct = hw.abstention_threshold * 100.0
    vram_delta_gb = rb.vram_gb - ra.vram_gb
    vram_delta_pct = (vram_delta_gb / max(ra.vram_gb, 1e-6)) * 100.0 if ra.vram_gb > 0 else 0.0
    oom_reg = ra.fits_target and not rb.fits_target
    oom_fixed = (not ra.fits_target) and rb.fits_target
    f_before = len(ra.fusion_opportunities)
    f_after = len(rb.fusion_opportunities)
    f_saved_delta = sum(f.saved_us for f in rb.fusion_opportunities) - sum(f.saved_us for f in ra.fusion_opportunities)
    ev_level = (
        "static_estimate"
        if (ra.status == "STATIC_ESTIMATE" or rb.status == "STATIC_ESTIMATE")
        else rb.evidence_level
    )

    failure_reasons: list[str] = []

    if ra.status == "CRASH_DETECTED" or rb.status == "CRASH_DETECTED":
        verdict = "CRASH_DETECTED"
        delta_us = 0.0
        delta_pct = 0.0
        sym_pct = 0.0
        speedup = 1.0
        within_noise = False
        monthly_delta = 0.0
        annual_delta = 0.0
        if policy.fail_on_crash:
            if ra.status == "CRASH_DETECTED":
                failure_reasons.append(f"Baseline crashed on CPU ({ra.crash_type}: {ra.crash_message})")
            if rb.status == "CRASH_DETECTED":
                failure_reasons.append(f"Candidate crashed on CPU ({rb.crash_type}: {rb.crash_message})")
        exit_code = 2 if failure_reasons else 0
        return DiffReport(
            before=ra,
            after=rb,
            before_sol=sol_a,
            after_sol=sol_b,
            gpu_name=hw.name,
            noise_floor_pct=noise_pct,
            delta_us=delta_us,
            delta_pct=delta_pct,
            symmetric_diff_pct=sym_pct,
            speedup=speedup,
            within_noise_floor=within_noise,
            verdict=verdict,
            vram_delta_gb=vram_delta_gb,
            vram_delta_pct=vram_delta_pct,
            oom_regression=oom_reg,
            oom_fixed=oom_fixed,
            sol_delta_pct=sol_b.overall_sol_pct - sol_a.overall_sol_pct,
            fusion_chains_before=f_before,
            fusion_chains_after=f_after,
            fusion_saved_delta_us=f_saved_delta,
            fleet_gpus=fleet_gpus,
            hourly_rate_usd=rate,
            duty_cycle=duty_cycle,
            monthly_fleet_delta_usd=monthly_delta,
            annual_fleet_delta_usd=annual_delta,
            gate_passed=len(failure_reasons) == 0,
            exit_code=exit_code,
            failure_reasons=failure_reasons,
            target_hbm_gb=hw.hbm_capacity_gb,
            target_gpu_key=gpu_key,
            evidence_level=ev_level,
        )

    delta_us = rb.total_us - ra.total_us
    base_us = max(ra.total_us, 1e-6)
    delta_pct = (delta_us / base_us) * 100.0 if ra.total_us > 0 else 0.0
    min_us = max(min(ra.total_us, rb.total_us), 1e-6)
    sym_rel = abs(rb.total_us - ra.total_us) / min_us if (ra.total_us > 0 and rb.total_us > 0) else 0.0
    sym_pct = sym_rel * 100.0
    speedup = (ra.total_us / max(rb.total_us, 1e-6)) if rb.total_us > 0 else 1.0
    within_noise = sym_rel < hw.abstention_threshold

    if ev_level == "static_estimate":
        verdict = "STATIC_ESTIMATE_ONLY"
    elif oom_reg:
        verdict = "OOM_REGRESSION"
    elif within_noise:
        verdict = "ABSTAIN"
    else:
        winner = Path(ra.file_path).name if ra.total_us < rb.total_us else Path(rb.file_path).name
        verdict = f"PREFER {winner}"

    # Fleet economics: positive delta_usd means MORE cost (slower), negative means SAVINGS (faster)
    monthly_fleet_base = fleet_gpus * rate * 24.0 * 30.0 * duty_cycle
    annual_fleet_base = fleet_gpus * rate * 24.0 * 365.0 * duty_cycle
    rel_cost_change = delta_us / base_us if ra.total_us > 0 else 0.0
    monthly_delta = monthly_fleet_base * rel_cost_change
    annual_delta = annual_fleet_base * rel_cost_change

    # Evaluate CI gate rules
    if ev_level == "static_estimate" and policy.is_enforced():
        failure_reasons.append(
            "Runtime validation did not execute (AST fallback only; install PyTorch to run FakeTensor gate)."
        )
    if policy.fail_on_oom and not rb.fits_target:
        failure_reasons.append(
            f"Candidate exceeds {hw.name} VRAM cap ({rb.vram_gb:.2f} GB > {hw.hbm_capacity_gb * 0.94:.1f} GB safe limit)."
        )
    if (
        policy.max_latency_regression_pct is not None
        and not within_noise
        and delta_pct > policy.max_latency_regression_pct
    ):
        failure_reasons.append(
            f"Predicted latency regressed by +{delta_pct:.2f}% (threshold: +{policy.max_latency_regression_pct:.1f}%)."
        )
    if policy.max_vram_gb is not None and rb.vram_gb > policy.max_vram_gb:
        failure_reasons.append(
            f"Candidate peak VRAM {rb.vram_gb:.2f} GB exceeds max allowed {policy.max_vram_gb:.2f} GB."
        )
    if policy.max_vram_delta_gb is not None and vram_delta_gb > policy.max_vram_delta_gb:
        failure_reasons.append(
            f"Peak VRAM grew by +{vram_delta_gb:.2f} GB (threshold: +{policy.max_vram_delta_gb:.2f} GB)."
        )
    if policy.fail_on_new_fusion_chains and f_after > f_before:
        failure_reasons.append(
            f"Introduced {f_after - f_before} new unfused elementwise chain(s) (+{max(0.0, f_saved_delta):.1f} us fusion waste)."
        )

    gate_passed = len(failure_reasons) == 0
    exit_code = 0 if gate_passed else 1

    return DiffReport(
        before=ra,
        after=rb,
        before_sol=sol_a,
        after_sol=sol_b,
        gpu_name=hw.name,
        noise_floor_pct=noise_pct,
        delta_us=delta_us,
        delta_pct=delta_pct,
        symmetric_diff_pct=sym_pct,
        speedup=speedup,
        within_noise_floor=within_noise,
        verdict=verdict,
        vram_delta_gb=vram_delta_gb,
        vram_delta_pct=vram_delta_pct,
        oom_regression=oom_reg,
        oom_fixed=oom_fixed,
        sol_delta_pct=sol_b.overall_sol_pct - sol_a.overall_sol_pct,
        fusion_chains_before=f_before,
        fusion_chains_after=f_after,
        fusion_saved_delta_us=f_saved_delta,
        fleet_gpus=fleet_gpus,
        hourly_rate_usd=rate,
        duty_cycle=duty_cycle,
        monthly_fleet_delta_usd=monthly_delta,
        annual_fleet_delta_usd=annual_delta,
        gate_passed=gate_passed,
        exit_code=exit_code,
        failure_reasons=failure_reasons,
        target_hbm_gb=hw.hbm_capacity_gb,
        target_gpu_key=gpu_key,
        evidence_level=ev_level,
    )


def render_pr_markdown(rep: DiffReport, title: str | None = None) -> str:
    """Render a clean, sticky GitHub PR comment summarizing the gpudyno diff & gate verdict."""
    before_name = Path(rep.before.file_path).name
    after_name = Path(rep.after.file_path).name
    gpu_tag = rep.target_gpu_key.upper()

    if rep.verdict == "CRASH_DETECTED":
        status_line = "FAIL (Runtime crash detected on CPU)"
    elif rep.verdict == "STATIC_ESTIMATE_ONLY":
        status_line = "FAIL (Incomplete: AST static scan only; install PyTorch)" if not rep.gate_passed else "WARN (Static AST estimate only; PyTorch not executed)"
    elif not rep.gate_passed:
        status_line = "FAIL (CI regression gate breached)"
    elif rep.oom_regression:
        status_line = f"WARN ({gpu_tag} OOM regression detected)"
    elif rep.within_noise_floor:
        status_line = f"PASS (Within {rep.noise_floor_pct:.0f}% {gpu_tag} noise floor)"
    elif rep.delta_pct < 0:
        status_line = f"PASS (Predicted {abs(rep.delta_pct):.1f}% faster / {rep.speedup:.2f}x speedup)"
    else:
        status_line = f"WARN (Predicted +{rep.delta_pct:.1f}% slower)"

    hdr = title or f"gpudyno Pre-Flight GPU Diff: `{before_name}` -> `{after_name}`"
    lines = [
        PR_COMMENT_MARKER,
        f"### {hdr}",
        "",
        f"**Gate Status:** {status_line} | **Target:** {rep.gpu_name} | **Mode:** `{rep.after.trace_mode}`",
        "",
    ]

    if rep.verdict == "CRASH_DETECTED":
        if rep.after.crash_type:
            lines.append(f"> **Candidate crash:** `{rep.after.crash_type}`: {rep.after.crash_message} (`{rep.after.crash_location}`)")
        if rep.before.crash_type:
            lines.append(f"> **Baseline crash:** `{rep.before.crash_type}`: {rep.before.crash_message} (`{rep.before.crash_location}`)")
        lines.append("")
        return "\n".join(lines)

    fit_a = "FITS" if rep.before.fits_target else "OOM"
    fit_b = "FITS" if rep.after.fits_target else "OOM"
    lines.extend(
        [
            "| Metric | Baseline | Candidate | Delta |",
            "| :--- | ---: | ---: | ---: |",
            f"| **Predicted Step Latency** | {rep.before.total_us:,.1f} us | {rep.after.total_us:,.1f} us | {rep.delta_us:+,.1f} us ({rep.delta_pct:+.1f}%) |",
            f"| **Est. Uncertainty Range** | {rep.before.ci_low_us:,.1f} .. {rep.before.ci_high_us:,.1f} us | {rep.after.ci_low_us:,.1f} .. {rep.after.ci_high_us:,.1f} us | {rep.speedup:.2f}x |",
            f"| **Peak VRAM ({gpu_tag} {rep.target_hbm_gb:.0f} GB)** | {rep.before.vram_gb:.2f} GB ({fit_a}) | {rep.after.vram_gb:.2f} GB ({fit_b}) | {rep.vram_delta_gb:+.2f} GB ({rep.vram_delta_pct:+.1f}%) |",
            f"| **Speed-of-Light (SOL) Eff.** | {rep.before_sol.overall_sol_pct:.1f}% | {rep.after_sol.overall_sol_pct:.1f}% | {rep.sol_delta_pct:+.1f} pp |",
            f"| **Unfused Op Chains** | {rep.fusion_chains_before} | {rep.fusion_chains_after} | {rep.fusion_chains_after - rep.fusion_chains_before:+d} |",
            f"| **Est. {rep.fleet_gpus}x {gpu_tag} Monthly Delta** | base (${rep.hourly_rate_usd:.2f}/hr, {rep.duty_cycle*100:.0f}% duty) | - | {rep.monthly_fleet_delta_usd:+,.0f} USD/mo |",
            "",
        ]
    )

    if rep.failure_reasons:
        lines.append("**Gate Failure Reasons:**")
        for r in rep.failure_reasons:
            lines.append(f"- {r}")
        lines.append("")

    if rep.after.fusion_opportunities:
        lines.append("**Fusion Opportunities in Candidate:**")
        for fopp in rep.after.fusion_opportunities[:3]:
            lines.append(
                f"- {len(fopp.op_labels)} unfused ops ({fopp.unfused_us:.1f} us -> ~{fopp.fused_us:.1f} us fused, "
                f"save ~{fopp.saved_us:.1f} us via `torch.compile`)"
            )
        lines.append("")

    lines.append(f"**SOL Agent Guidance:** {rep.after_sol.agent_guidance}")
    lines.append("")
    lines.append("_Generated on CPU (0 GPU seconds used) by `gpudyno diff`._")
    return "\n".join(lines)
