"""gpudyno: NVIDIA H200 SXM performance, sizing, and calibration CLI.

Designed with a minimal, systems-engineering terminal interface (perf / nvidia-smi style):
no banners, no decorative art, explicit units, honest error bounds, and provenance tags.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Optional

import typer
from rich import box
from rich.console import Console
from rich.table import Table

from . import __version__
from .advise import DEFAULT_ADVISE_GPUS, advise_file
from .advisor import MODEL_CATALOG, evaluate_workload_sizing, export_sizing_markdown
from .calibration_packs import list_calibration_packs
from .analytical import (
    SimResult,
    analyze_kernel_source,
    simulate_allreduce,
    simulate_attention,
    simulate_elementwise,
    simulate_gemm,
    simulate_moe,
)
from .api_server import create_http_server
from .cost_sim import run_cost_simulation
from .database import (
    DEFAULT_DB_PATH,
    DEFAULT_OGPU_LEDGER,
    DEFAULT_OKC_ROOT,
    compute_noise_table,
    connect_db,
    db_stats,
    ingest_all,
)
from .diff import GatePolicy, diff_files, render_pr_markdown
from .dryrun import dryrun_file
from .hardware import H100_SXM, H200_SXM, SPECS
from .ir_features import extract_kernel_ir_features
from .jit import (
    analyze_traffic_jsonl,
    compile_traffic_draft,
    create_jit_proxy_server,
    generate_ed25519_keypair,
    generate_synthetic_domain_trace,
    render_dyno_markdown,
    trigger_proxy_swap,
    verify_jit_endpoints,
    verify_receipt_integrity,
)
from .mcp_server import GpudynoMCPServer, get_client_config_snippets
from .ranker import evaluate_phase5_gate, evaluate_same_shape_ranking, kendall_tau_b, rank_source_files
from .serving_sim import ServingSimConfig, simulate_llm_serving_sla, simulate_serving_8xh200, translate_proxy_to_judge
from .sol import sol_headroom_file
from .wrap import wrap_python_command
from .verifier import certify_receipt, compare_against_receipt, write_verify_script

app = typer.Typer(
    name="gpudyno",
    help="Traffic-Compiled LLM JIT Compiler, GPU pre-flight verifier, and bare-metal calibration suite.",
    no_args_is_help=True,
)
predict_app = typer.Typer(help="Simulate an individual H200 SXM operator (gemm, attention, moe, elementwise, allreduce).")
app.add_typer(predict_app, name="predict")
jit_app = typer.Typer(
    help="LLM JIT Compiler: capture live traffic, compile lossless EAGLE-3 draft heads, and dyno-verify speedup.",
    no_args_is_help=True,
)
app.add_typer(jit_app, name="jit")

console = Console(highlight=False)


def _tbl(title: str | None = None) -> Table:
    return Table(
        title=title,
        title_justify="left",
        title_style="bold",
        box=box.SIMPLE_HEAD,
        header_style="dim",
        pad_edge=False,
        collapse_padding=True,
    )


def _open_db_if_exists(db_path: Path):
    return connect_db(db_path) if db_path.exists() else None


def _print_sim(res: SimResult, hw=H200_SXM, verbose: bool = False) -> None:
    console.print(f"[bold]{res.op_name}[/bold]  [dim]({hw.name} | {res.calibration_source})[/dim]")
    console.print(
        f"  latency      {res.predicted_us:9.2f} us   [dim](95% CI {res.ci_low_us:.2f} .. {res.ci_high_us:.2f} us)[/dim]"
    )
    console.print(
        f"  speed_of_lgt {res.sol_us:9.2f} us   [dim]({res.sol_efficiency*100:.1f}% of physical ceiling)[/dim]"
    )
    console.print(
        f"  throughput   {res.achieved_tflops:9.1f} TF/s [dim](ceil {res.compute_ceiling_tflops:.0f})[/dim]  |  "
        f"{res.achieved_tb_s:5.2f} TB/s [dim](size-matched ceil {res.hbm_ceiling_tb_s:.2f})[/dim]"
    )
    console.print(
        f"  state        bottleneck={res.bottleneck}  wave_eff={res.wave_efficiency*100:.0f}%  "
        f"l2_hit={res.l2_hit_rate*100:.0f}%  sm_clk={res.effective_clock_mhz:.0f}MHz"
    )
    if res.details:
        det = "  ".join(f"{k}={v}" for k, v in res.details.items())
        console.print(f"  config       [dim]{det}[/dim]")
    if verbose and res.breakdown_us:
        parts = "  ".join(f"{k}={v:.2f}us" for k, v in res.breakdown_us.items())
        console.print(f"  breakdown    [dim]{parts}[/dim]")
    for w in res.warnings:
        console.print(f"  [yellow]warn[/yellow]         {w}")


@app.command("size")
def cmd_size(
    model: str = typer.Option("llama-3-70b", "--model", "-m", help=f"Model ({', '.join(MODEL_CATALOG.keys())}) or custom"),
    dtype: Optional[str] = typer.Option(None, "--dtype", help="bf16, fp8, or nvfp4"),
    users: int = typer.Option(8, "--users", "-u", help="Concurrent users"),
    context: int = typer.Option(8192, "--context", "-c", help="Context length (tokens)"),
    hours: float = typer.Option(4.0, "--hours", help="Planned rental duration (hours)"),
    params_b: Optional[float] = typer.Option(None, "--params-b", help="Parameter count in billions (custom model)"),
    export: Optional[Path] = typer.Option(None, "--export", help="Write 1-page Markdown report"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Compare GPU configs (H200, H100, A100, L40S) for VRAM fit, throughput, and cost."""
    rep = evaluate_workload_sizing(
        model_name=model, dtype=dtype, users=users, context_len=context, hours=hours, params_b=params_b,
    )
    if export is not None:
        out = export_sizing_markdown(rep, export)
        if not json_out:
            console.print(f"[dim]wrote report -> {out.resolve()}[/dim]")
    if json_out:
        typer.echo(json.dumps(rep.to_dict(), indent=2))
        return

    console.print(
        f"[bold]{rep.model.name} ({rep.dtype.upper()})[/bold]  "
        f"[dim]users={rep.users}  ctx={rep.context_len:,}  duration={rep.hours:g}h  "
        f"vram_req={rep.required_vram_gb:.1f}GB (weights={rep.weights_gb:.1f} kv={rep.kv_cache_gb:.1f} ovh={rep.overhead_gb:.1f})[/dim]"
    )
    t = _tbl()
    t.add_column("CONFIG")
    t.add_column("1-GPU FIT")
    t.add_column("TOK/S/USER", justify="right")
    t.add_column("TOTAL TOK/S", justify="right")
    t.add_column("TTFT", justify="right")
    t.add_column("$/HR", justify="right")
    t.add_column(f"{rep.hours:g}H COST", justify="right")
    t.add_column("$/1M TOK", justify="right")

    for o in rep.options:
        fit = "[green]FITS[/green]" if o.single_gpu_fits else f"[red]OOM (need {o.gpu_count}x)[/red]"
        mark = "*" if o.gpu_key == rep.recommended.gpu_key else " "
        t.add_row(
            f"{mark} {o.gpu_count}x {o.gpu_key.upper():4s} ({o.total_vram_gb:3.0f}GB)",
            fit,
            f"{o.tok_s_per_user:5.1f}",
            f"{o.total_tok_s:7,.0f}",
            f"{o.ttft_ms:5,.0f} ms",
            f"${o.cost_per_hr:5.2f}",
            f"${o.total_run_cost:6.2f}",
            f"${o.cost_per_1m_tokens:5.3f}",
        )
    console.print(t)
    console.print(f"[bold]recommendation:[/bold] {rep.verdict}")


@app.command("dryrun")
def cmd_dryrun(
    file: Path = typer.Argument(..., exists=True, help="Path to .py (PyTorch/Triton) or .cu/.ptx file"),
    dtype: str = typer.Option("bf16", "--dtype"),
    gpu: str = typer.Option("h200", "--gpu", help="Target GPU SKU (b200, h200, h100, a100, l40s)"),
    batch: Optional[int] = typer.Option(None, "--batch", "-b"),
    seq: Optional[int] = typer.Option(None, "--seq"),
    shape: Optional[str] = typer.Option(None, "--shape", help="Explicit input tensor shape, e.g. '4,512,4096' or '4,512:int64'"),
    m: Optional[int] = typer.Option(None, "-m"),
    n: Optional[int] = typer.Option(None, "-n"),
    k: Optional[int] = typer.Option(None, "-k"),
    steps: int = typer.Option(1000, "--steps"),
    backward: bool = typer.Option(False, "--backward", help="Trace backward pass + AdamW optimizer memory"),
    entry: Optional[str] = typer.Option(None, "--entry", help="Explicit function name to trace"),
    ast_only: bool = typer.Option(False, "--ast-only", help="Skip FakeTensor execution and run AST scan only"),
    fail_on_oom: bool = typer.Option(False, "--fail-on-oom", help="Exit with code 1 if workload OOMs target GPU"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """CPU dry-run of a PyTorch/Triton or CUDA/PTX file (FakeTensor trace, crash/OOM gate, fusion check, GPU latency)."""
    hw = SPECS.get(gpu.lower(), H200_SXM)
    rep = dryrun_file(
        file, dtype=dtype, batch=batch, seq=seq, input_shape=shape, m=m, n=n, k=k,
        steps=steps, backward=backward, entry=entry, ast_only=ast_only, hw=hw,
    )
    if json_out:
        typer.echo(json.dumps(rep.to_dict(), indent=2))
        if rep.status == "CRASH_DETECTED" or (fail_on_oom and not rep.fits_h200):
            raise typer.Exit(1)
        return

    status_color = "green" if rep.status == "OK" else "red"
    entry_sfx = f" | entry={rep.entry_used}" if rep.entry_used else ""
    console.print(
        f"[bold]{Path(rep.file_path).name}[/bold]  "
        f"[{status_color}]{rep.status}[/{status_color}]  "
        f"[dim]({rep.file_kind} | {rep.trace_mode}{entry_sfx})[/dim]"
    )

    if rep.status == "CRASH_DETECTED":
        console.print(f"  [red]crash[/red]        {rep.crash_type}: {rep.crash_message}")
        if rep.crash_location:
            console.print(f"  [dim]location[/dim]     {rep.crash_location}")
        for note in rep.notes:
            console.print(f"  [dim]note[/dim]         {note}")
        raise typer.Exit(1)

    h200_tag = "[green]OK[/green]" if rep.fits_h200 else "[red]OOM[/red]"
    h100_tag = "[green]OK[/green]" if rep.fits_h100 else "[red]OOM[/red]"
    console.print(
        f"  est_step     {rep.total_us:9.1f} us   [dim](95% CI {rep.ci_low_us:.1f} .. {rep.ci_high_us:.1f} us)[/dim]"
    )
    vbrk = ""
    if rep.vram_breakdown_gb:
        vb = rep.vram_breakdown_gb
        parts = [f"w={vb.get('weights', 0):.2f}", f"in={vb.get('inputs', 0):.2f}", f"act={vb.get('activations_peak', 0):.2f}"]
        if vb.get("optimizer", 0) > 0:
            parts.append(f"opt={vb['optimizer']:.2f}")
        parts.append(f"ovh={vb.get('overhead', 0):.2f}")
        vbrk = f"  [dim]({' '.join(parts)} GB)[/dim]"
    console.print(
        f"  est_vram     {rep.vram_gb:9.2f} GB   H200(141GB)={h200_tag}  H100(80GB)={h100_tag}{vbrk}"
    )
    console.print(
        f"  est_cost     ${rep.est_cost_usd:8.4f}      [dim]({rep.steps:,} steps = {rep.est_run_seconds:.2f}s @ $4.54/hr)[/dim]"
    )
    console.print(f"  bottleneck   {rep.primary_bottleneck}")
    if rep.sm90a_score is not None:
        console.print(f"  sm90a_score  {rep.sm90a_score:.1f} / 100")
    if rep.ptxas and rep.ptxas.get("compiled"):
        console.print(
            f"  ptxas        regs={rep.ptxas.get('registers_per_thread')}  "
            f"smem={rep.ptxas.get('smem_bytes', 0)}B  spills={rep.ptxas.get('spill_bytes', 0)}B"
        )

    if rep.ops:
        t = _tbl()
        t.add_column("OP")
        t.add_column("PRED (us)", justify="right")
        t.add_column("SOL %", justify="right")
        t.add_column("BOTTLENECK")
        for o in rep.ops:
            t.add_row(o.label, f"{o.sim.predicted_us:,.1f}", f"{o.sim.sol_efficiency*100:.0f}%", o.sim.bottleneck)
        console.print(t)

    for fopp in rep.fusion_opportunities:
        console.print(
            f"  [cyan]fusion[/cyan]       {len(fopp.op_labels)} unfused ops ({fopp.unfused_us:.1f}us -> ~{fopp.fused_us:.1f}us fused, "
            f"save ~{fopp.saved_us:.1f}us via torch.compile / fused kernel)"
        )
    for h in rep.hazards:
        console.print(f"  [yellow]trap[/yellow]         {h}")
    for note in rep.notes:
        console.print(f"  [dim]note[/dim]         {note}")
    if fail_on_oom and not rep.fits_h200:
        raise typer.Exit(1)


@app.command("sol")
def cmd_sol(
    file: Path = typer.Argument(..., exists=True, help="Path to .py (PyTorch/Triton) or .cu/.ptx file"),
    dtype: str = typer.Option("bf16", "--dtype"),
    gpu: str = typer.Option("h200", "--gpu"),
    batch: Optional[int] = typer.Option(None, "--batch", "-b"),
    seq: Optional[int] = typer.Option(None, "--seq"),
    shape: Optional[str] = typer.Option(None, "--shape", help="Explicit input tensor shape, e.g. '4,512,4096'"),
    m: Optional[int] = typer.Option(None, "-m"),
    n: Optional[int] = typer.Option(None, "-n"),
    k: Optional[int] = typer.Option(None, "-k"),
    backward: bool = typer.Option(False, "--backward"),
    entry: Optional[str] = typer.Option(None, "--entry"),
    ast_only: bool = typer.Option(False, "--ast-only"),
    stop_threshold: float = typer.Option(85.0, "--stop-threshold", help="SOL % threshold above which stop_optimizing=True"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Compute Speed-of-Light (SOL) headroom and stop-optimizing guidance for engineers and AI agents."""
    hw = SPECS.get(gpu.lower(), H200_SXM)
    rep = sol_headroom_file(
        file, dtype=dtype, batch=batch, seq=seq, input_shape=shape, m=m, n=n, k=k,
        backward=backward, entry=entry, ast_only=ast_only,
        stop_threshold_pct=stop_threshold, hw=hw,
    )
    if json_out:
        typer.echo(json.dumps(rep.to_dict(), indent=2))
        if rep.status == "CRASH_DETECTED":
            raise typer.Exit(1)
        return

    prio_color = {"STOP": "green", "LOW": "cyan", "MEDIUM": "yellow", "HIGH": "red"}.get(rep.optimization_priority, "white")
    console.print(
        f"[bold]{Path(rep.file_path).name}[/bold]  [{prio_color}]priority={rep.optimization_priority}[/{prio_color}]  "
        f"[dim]({rep.gpu_name} | {rep.trace_mode})[/dim]"
    )
    if rep.status == "CRASH_DETECTED":
        console.print(f"  [red]crash[/red]        {rep.agent_guidance}")
        raise typer.Exit(1)

    console.print(
        f"  overall_sol  {rep.overall_sol_pct:5.1f}%   "
        f"[dim](pred={rep.total_predicted_us:,.1f} us | sol={rep.total_sol_us:,.1f} us | headroom={rep.max_recoverable_us:,.1f} us)[/dim]"
    )
    console.print(
        f"  stop_tuning  {'YES' if rep.stop_optimizing else 'NO'}      "
        f"[dim](threshold={rep.stop_threshold_pct:.0f}% | fusion_win={rep.fusion_recoverable_us:.1f} us)[/dim]"
    )
    console.print(f"  guidance     {rep.agent_guidance}")

    if rep.top_targets:
        t = _tbl("Top Optimization Targets (by Recoverable Headroom)")
        t.add_column("OP")
        t.add_column("PRED (us)", justify="right")
        t.add_column("SOL %", justify="right")
        t.add_column("HEADROOM", justify="right")
        t.add_column("ACTION")
        for o in rep.top_targets:
            t.add_row(o.label, f"{o.predicted_us:,.1f}", f"{o.sol_efficiency_pct:.0f}%", f"{o.headroom_us:,.1f} us", o.recommendation)
        console.print(t)


@app.command("diff")
def cmd_diff(
    file_a: Path = typer.Argument(..., exists=True, help="Baseline file (.py, .cu, .ptx)"),
    file_b: Path = typer.Argument(..., exists=True, help="Candidate file (.py, .cu, .ptx)"),
    dtype: str = typer.Option("bf16", "--dtype"),
    gpu: str = typer.Option("h200", "--gpu"),
    batch: Optional[int] = typer.Option(None, "--batch", "-b"),
    seq: Optional[int] = typer.Option(None, "--seq"),
    m: Optional[int] = typer.Option(None, "-m"),
    n: Optional[int] = typer.Option(None, "-n"),
    k: Optional[int] = typer.Option(None, "-k"),
    backward: bool = typer.Option(False, "--backward"),
    entry: Optional[str] = typer.Option(None, "--entry"),
    ast_only: bool = typer.Option(False, "--ast-only"),
    fleet_gpus: int = typer.Option(8, "--fleet-gpus", help="Fleet GPU count for monthly $ impact"),
    rate: Optional[float] = typer.Option(None, "--rate", help="Hourly GPU rate in USD"),
    duty_cycle: float = typer.Option(0.70, "--duty-cycle"),
    max_latency_regression: Optional[float] = typer.Option(None, "--max-latency-regression", help="Fail if latency regresses by > X%"),
    max_vram_gb: Optional[float] = typer.Option(None, "--max-vram-gb", help="Fail if candidate VRAM exceeds X GB"),
    max_vram_delta_gb: Optional[float] = typer.Option(None, "--max-vram-delta-gb", help="Fail if VRAM grows by > X GB"),
    fail_on_oom: bool = typer.Option(False, "--fail-on-oom", help="Fail if candidate OOMs target GPU"),
    fail_on_new_fusion_chains: bool = typer.Option(False, "--fail-on-new-fusion-chains", help="Fail if candidate adds unfused op chains"),
    markdown: bool = typer.Option(False, "--markdown", help="Output GitHub PR Markdown report"),
    comment_out: Optional[Path] = typer.Option(None, "--comment-out", help="Write sticky GitHub PR comment Markdown to file"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Compare baseline vs candidate on CPU with 6% H200 noise-floor abstention, VRAM/cost diff, and CI gate checks."""
    hw = SPECS.get(gpu.lower(), H200_SXM)
    policy = GatePolicy(
        max_latency_regression_pct=max_latency_regression,
        max_vram_gb=max_vram_gb,
        max_vram_delta_gb=max_vram_delta_gb,
        fail_on_oom=fail_on_oom,
        fail_on_crash=True,
        fail_on_new_fusion_chains=fail_on_new_fusion_chains,
    )
    rep = diff_files(
        file_a,
        file_b,
        dtype=dtype,
        batch=batch,
        seq=seq,
        m=m,
        n=n,
        k=k,
        backward=backward,
        entry=entry,
        ast_only=ast_only,
        fleet_gpus=fleet_gpus,
        hourly_rate_usd=rate,
        duty_cycle=duty_cycle,
        gate_policy=policy,
        hw=hw,
    )

    md_text = render_pr_markdown(rep) if (markdown or comment_out is not None) else ""
    if comment_out is not None:
        comment_out.parent.mkdir(parents=True, exist_ok=True)
        comment_out.write_text(md_text, encoding="utf-8")

    if json_out:
        typer.echo(json.dumps(rep.to_dict(), indent=2))
        if rep.exit_code != 0:
            raise typer.Exit(rep.exit_code)
        return

    if markdown:
        typer.echo(md_text)
        if rep.exit_code != 0:
            raise typer.Exit(rep.exit_code)
        return

    console.print(
        f"  A  {file_a.name:30s}  {rep.before.total_us:9.2f} us  {rep.before.vram_gb:6.2f} GB  "
        f"[dim]({rep.before.status} | SOL={rep.before_sol.overall_sol_pct:.0f}% | {rep.before.primary_bottleneck})[/dim]"
    )
    console.print(
        f"  B  {file_b.name:30s}  {rep.after.total_us:9.2f} us  {rep.after.vram_gb:6.2f} GB  "
        f"[dim]({rep.after.status} | SOL={rep.after_sol.overall_sol_pct:.0f}% | {rep.after.primary_bottleneck})[/dim]"
    )
    if rep.verdict == "CRASH_DETECTED":
        console.print("  verdict      [red]CRASH_DETECTED[/red] (fix runtime error caught on CPU before comparing).")
        for r in rep.failure_reasons:
            console.print(f"  [red]fail[/red]         {r}")
        raise typer.Exit(rep.exit_code or 1)

    console.print(
        f"  delta        {rep.delta_us:+8.2f} us ({rep.delta_pct:+.2f}%, {rep.speedup:.2f}x)  |  "
        f"vram {rep.vram_delta_gb:+.2f} GB  |  fleet {rep.monthly_fleet_delta_usd:+,.0f} USD/mo ({rep.fleet_gpus}x {gpu.upper()})"
    )
    console.print(
        f"  fusion       chains {rep.fusion_chains_before} -> {rep.fusion_chains_after}  |  "
        f"SOL {rep.before_sol.overall_sol_pct:.1f}% -> {rep.after_sol.overall_sol_pct:.1f}% ({rep.sol_delta_pct:+.1f} pp)"
    )
    if rep.verdict == "ABSTAIN":
        console.print(
            f"  verdict      [yellow]ABSTAIN[/yellow] (delta {rep.symmetric_diff_pct:.1f}% is inside "
            f"{rep.noise_floor_pct:.0f}% {gpu.upper()} hardware noise; run paired A/B on real GPU)."
        )
    elif rep.verdict == "STATIC_ESTIMATE_ONLY":
        console.print(
            "  verdict      [yellow]STATIC_ESTIMATE_ONLY[/yellow] (AST fallback only; runtime execution did not occur)."
        )
    elif rep.verdict == "OOM_REGRESSION":
        console.print(f"  verdict      [red]OOM_REGRESSION[/red] (candidate exceeds {gpu.upper()} VRAM ceiling).")
    else:
        console.print(
            f"  verdict      [green]{rep.verdict}[/green] ({rep.symmetric_diff_pct:.1f}% predicted delta; safe to prune slower candidate offline)."
        )
    for r in rep.failure_reasons:
        console.print(f"  [red]gate_fail[/red]    {r}")
    if rep.exit_code != 0:
        raise typer.Exit(rep.exit_code)


@app.command("audit")
def cmd_audit(
    db_path: Path = typer.Option(DEFAULT_DB_PATH, "--db"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Honest calibration audit against real measured H200 data (cross-shape vs same-shape, gaps, noise floors, waste)."""
    if not db_path.exists():
        console.print("[red]error:[/red] calibration database not found. Run `gpudyno ingest` first.")
        raise typer.Exit(1)

    conn = connect_db(db_path)
    stats = db_stats(db_path)
    noise = compute_noise_table(conn)
    gates = evaluate_phase5_gate(conn)
    same_shape = evaluate_same_shape_ranking(conn)
    cost_rep = run_cost_simulation(conn)

    ub_rows = conn.execute(
        "SELECT m, median_us FROM kernels WHERE source='serving_ubench_moe' AND m IS NOT NULL AND median_us > 0"
    ).fetchall()
    moe_apes: list[float] = []
    moe_preds: list[float] = []
    moe_meas: list[float] = []
    for r in ub_rows:
        sim = simulate_moe(
            num_tokens=int(r["m"]), hidden_dim=8192, inter_dim=1536,
            num_experts=256, top_k=8, ep_size=8, weight_dtype="nvfp4", routing="uniform", db=None,
        )
        meas = float(r["median_us"])
        moe_preds.append(sim.predicted_us)
        moe_meas.append(meas)
        moe_apes.append(abs(sim.predicted_us - meas) / max(meas, 1e-6) * 100.0)
    conn.close()

    moe_med_ape = round(statistics.median(moe_apes), 1) if moe_apes else None
    moe_tau = round(kendall_tau_b(moe_preds, moe_meas), 3) if len(moe_preds) >= 2 else None

    payload = {
        "records": stats,
        "measured_noise_floors": noise,
        "cross_shape_ordering": [vars(g) for g in gates],
        "same_shape_candidate_ranking": [vars(s) for s in same_shape],
        "uncalibrated_moe_ubench": {"n": len(ub_rows), "median_ape_pct": moe_med_ape, "kendall_tau": moe_tau},
        "cloud_waste": {
            "observed_gpu_spend_usd": round(cost_rep.combined_total_usd, 2),
            "avoidable_usd": round(cost_rep.combined_avoidable_usd, 2),
            "avoidable_pct": round(cost_rep.combined_avoidable_pct, 1),
            "serving_boot_share_pct": cost_rep.serving_breakdown["arm_server_boots"]["pct"],
        },
    }
    if json_out:
        typer.echo(json.dumps(payload, indent=2))
        return

    console.print(f"[bold]gpudyno calibration audit[/bold]  [dim](db={db_path.name} | total_records={sum(stats.values()):,})[/dim]")
    console.print(
        f"  corpus       kernels={stats.get('kernels',0):,}  jobs={stats.get('jobs',0):,}  "
        f"serving_rungs={stats.get('serving_rungs',0):,}  billing_rows={stats.get('billing_summary',0):,}"
    )

    console.print("\n[bold]1. Measured H200 Hardware Noise Floors (recomputed from raw runs)[/bold]")
    console.print(f"  same_node_stock_cv       {noise.get('judge_stock_cv_pct')}")
    console.print(f"  dense_gemm_trace_spread  {noise.get('dense_gemm_median_spread_pct')}%  [dim](p90-p10 / median)[/dim]")
    console.print(f"  cross_container_cv       {noise.get('modal_cross_container_median_cv_pct')}%  [dim](slow cloud nodes lag ~10%)[/dim]")

    console.print("\n[bold]2a. Cross-Shape Workload Ordering (different sizes/loads, physics sanity check)[/bold]")
    t = _tbl()
    t.add_column("WORKLOAD FAMILY")
    t.add_column("SHAPES", justify="right")
    t.add_column("TAU", justify="right")
    t.add_column("METRIC")
    t.add_column("STATUS")
    for g in gates:
        st = "[green]PASS[/green]" if g.gate_passed else "[red]FAIL[/red]"
        t.add_row(g.problem, str(g.num_items), f"{g.kendall_tau:.3f}", f"confident_acc={g.pairwise_acc_confident:.1f}% (>=6% delta)", st)
    console.print(t)

    console.print("[bold]2b. Honest Calibration Gaps (Same-Shape Kernel Ranking & Uncalibrated MoE)[/bold]")
    tg = _tbl()
    tg.add_column("BENCHMARK GAP")
    tg.add_column("PAIRS / N", justify="right")
    tg.add_column("PHYSICS TAU", justify="right")
    tg.add_column("WHY IT MISSES (30-DAY H200 TARGET)")
    tg.add_column("STATUS")
    for s in same_shape:
        tg.add_row(
            f"{s.problem} (same-shape)",
            f"{s.total_pairs} pairs ({s.num_cases}x{s.candidates_per_case})",
            f"{s.sol_physics_tau:.3f}",
            f"spread={s.median_spread_pct:.1f}% within same shape; roofline constant -> needs PTX + residual ML",
            "[yellow]GAP[/yellow]",
        )
    if moe_med_ape is not None:
        tg.add_row(
            "uncalibrated_moe_ubench",
            f"n={len(ub_rows)}",
            f"{moe_tau:.3f}",
            f"median_ape={moe_med_ape:.1f}% on unseen MoE microbenchmarks -> needs residual model",
            "[yellow]GAP[/yellow]",
        )
    console.print(tg)

    console.print("[bold]3. Measured Cloud H200 Spend & Waste (Real Session Replay)[/bold]")
    console.print(
        f"  observed_spend   ${cost_rep.combined_total_usd:,.2f}  |  "
        f"server_boots={cost_rep.serving_breakdown['arm_server_boots']['pct']:.1f}%  |  "
        f"avoidable=${cost_rep.combined_avoidable_usd:,.2f} ({cost_rep.combined_avoidable_pct:.1f}%)"
    )


@app.command("whatif")
def cmd_whatif(
    scenario: str = typer.Option("all", "--scenario", "-s", help="all, hw-swap, lemon, fp8, splitk"),
    fleet_gpus: int = typer.Option(8, "--fleet-gpus", help="GPU count for annualized $ impact"),
    rate: float = typer.Option(4.54, "--rate"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Side-by-side hardware and kernel counterfactuals (H100 vs H200, power cap, FP8, Split-K)."""
    pairs: list[tuple[str, str, SimResult, str, SimResult]] = []
    if scenario in ("all", "hw-swap"):
        pairs.append(("decode_gemv_16x4096x8192", "H100", simulate_gemm(16, 4096, 8192, "bf16", hw=H100_SXM), "H200", simulate_gemm(16, 4096, 8192, "bf16", hw=H200_SXM)))
        pairs.append(("prefill_gemm_4096x4096x4096", "H100", simulate_gemm(4096, 4096, 4096, "bf16", hw=H100_SXM), "H200", simulate_gemm(4096, 4096, 4096, "bf16", hw=H200_SXM)))
    if scenario in ("all", "lemon"):
        pairs.append(("cloud_node_700w_vs_620w_slow", "700W_norm", simulate_gemm(4096, 4096, 4096, "bf16", power_limit_w=700, node_class="normal"), "620W_slow", simulate_gemm(4096, 4096, 4096, "bf16", power_limit_w=620, node_class="slow")))
    if scenario in ("all", "fp8"):
        pairs.append(("precision_4096x8192x8192", "BF16", simulate_gemm(4096, 8192, 8192, "bf16"), "FP8", simulate_gemm(4096, 8192, 8192, "fp8")))
    if scenario in ("all", "splitk"):
        pairs.append(("schedule_16x2048x8192", "splitK=1", simulate_gemm(16, 2048, 8192, "bf16", split_k=1), "splitK=4", simulate_gemm(16, 2048, 8192, "bf16", split_k=4)))

    if json_out:
        typer.echo(json.dumps([{"case": c, "base": b.to_dict(), "alt": a.to_dict(), "speedup": round(b.predicted_us / max(a.predicted_us, 1e-6), 3)} for c, _, b, _, a in pairs], indent=2))
        return

    annual_usd = fleet_gpus * rate * 24.0 * 365.0 * 0.70
    t = _tbl(f"Counterfactuals ({fleet_gpus}x GPUs @ ${rate:.2f}/hr, 70% duty)")
    t.add_column("SCENARIO")
    t.add_column("BASE", justify="right")
    t.add_column("ALT", justify="right")
    t.add_column("SPEEDUP", justify="right")
    t.add_column("ANNUAL DELTA", justify="right")
    for case, bl, b, al, a in pairs:
        sp = b.predicted_us / max(a.predicted_us, 1e-6)
        delta_usd = annual_usd * (1.0 - a.predicted_us / max(b.predicted_us, 1e-6))
        col = "green" if sp >= 1.02 else "red" if sp <= 0.98 else "dim"
        t.add_row(
            case,
            f"{bl} {b.predicted_us:7.1f}us",
            f"{al} {a.predicted_us:7.1f}us",
            f"[{col}]{sp:5.2f}x[/{col}]",
            f"[{col}]{delta_usd:+,.0f}/yr[/{col}]",
        )
    console.print(t)


@predict_app.command("gemm")
def cmd_predict_gemm(
    m: int = typer.Option(..., "-m"),
    n: int = typer.Option(..., "-n"),
    k: int = typer.Option(..., "-k"),
    dtype: str = typer.Option("bf16", "--dtype"),
    batch: int = typer.Option(1, "--batch"),
    graph: bool = typer.Option(True, "--graph/--eager"),
    cold_l2: bool = typer.Option(True, "--cold-l2/--warm-l2"),
    power_limit: float = typer.Option(700.0, "--power-limit"),
    node_class: str = typer.Option("normal", "--node-class"),
    gpu: str = typer.Option("h200", "--gpu"),
    split_k: Optional[int] = typer.Option(None, "--split-k"),
    verbose: bool = typer.Option(False, "-v", "--verbose"),
    json_out: bool = typer.Option(False, "--json"),
    db_path: Path = typer.Option(DEFAULT_DB_PATH, "--db", hidden=True),
) -> None:
    """Simulate a GEMM on H200 / H100 / A100 / L40S."""
    hw = SPECS.get(gpu.lower(), H200_SXM)
    db = _open_db_if_exists(db_path) if gpu.lower() == "h200" else None
    res = simulate_gemm(
        m=m, n=n, k=k, dtype=dtype, batch=batch, use_graph=graph, cold_l2=cold_l2,
        power_limit_w=power_limit, node_class=node_class, split_k=split_k, hw=hw, db=db,
    )
    if db:
        db.close()
    if json_out:
        typer.echo(json.dumps(res.to_dict(), indent=2))
    else:
        _print_sim(res, hw=hw, verbose=verbose)


@predict_app.command("attention")
def cmd_predict_attention(
    batch: int = typer.Option(1, "-b", "--batch"),
    q_len: int = typer.Option(1, "-q", "--q-len"),
    kv_len: int = typer.Option(80000, "--kv-len"),
    q_heads: int = typer.Option(32, "--q-heads"),
    kv_heads: int = typer.Option(8, "--kv-heads"),
    head_dim: int = typer.Option(128, "--head-dim"),
    dtype: str = typer.Option("bf16", "--dtype"),
    kv_dtype: str = typer.Option("fp8", "--kv-dtype"),
    window: Optional[int] = typer.Option(None, "--window"),
    power_limit: float = typer.Option(700.0, "--power-limit"),
    node_class: str = typer.Option("normal", "--node-class"),
    verbose: bool = typer.Option(False, "-v", "--verbose"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Simulate Decode, Verify, or Prefill Attention (FA3) on H200 SXM."""
    res = simulate_attention(
        batch=batch, q_len=q_len, kv_len=kv_len, n_q_heads=q_heads, n_kv_heads=kv_heads,
        head_dim=head_dim, dtype=dtype, kv_dtype=kv_dtype, sliding_window=window,
        power_limit_w=power_limit, node_class=node_class,
    )
    if json_out:
        typer.echo(json.dumps(res.to_dict(), indent=2))
    else:
        _print_sim(res, verbose=verbose)


@predict_app.command("moe")
def cmd_predict_moe(
    tokens: int = typer.Option(32, "-t", "--tokens"),
    hidden: int = typer.Option(8192, "--hidden"),
    inter: int = typer.Option(1536, "--inter"),
    experts: int = typer.Option(256, "--experts"),
    top_k: int = typer.Option(8, "--top-k"),
    ep: int = typer.Option(8, "--ep"),
    weight_dtype: str = typer.Option("nvfp4", "--weight-dtype"),
    routing: str = typer.Option("real_skewed", "--routing"),
    power_limit: float = typer.Option(700.0, "--power-limit"),
    node_class: str = typer.Option("normal", "--node-class"),
    verbose: bool = typer.Option(False, "-v", "--verbose"),
    json_out: bool = typer.Option(False, "--json"),
    db_path: Path = typer.Option(DEFAULT_DB_PATH, "--db", hidden=True),
) -> None:
    """Simulate a fused MoE expert layer on H200 SXM."""
    db = _open_db_if_exists(db_path)
    res = simulate_moe(
        num_tokens=tokens, hidden_dim=hidden, inter_dim=inter, num_experts=experts,
        top_k=top_k, ep_size=ep, weight_dtype=weight_dtype, routing=routing,
        power_limit_w=power_limit, node_class=node_class, db=db,
    )
    if db:
        db.close()
    if json_out:
        typer.echo(json.dumps(res.to_dict(), indent=2))
    else:
        _print_sim(res, verbose=verbose)


@predict_app.command("elementwise")
def cmd_predict_elementwise(
    bytes_read: int = typer.Option(67108864, "--bytes-read"),
    bytes_write: int = typer.Option(67108864, "--bytes-write"),
    reduction: bool = typer.Option(False, "--reduction"),
    cold_l2: bool = typer.Option(True, "--cold-l2/--warm-l2"),
    node_class: str = typer.Option("normal", "--node-class"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Simulate memory-bound elementwise or RMSNorm kernels on H200 SXM."""
    res = simulate_elementwise(
        bytes_read=bytes_read, bytes_write=bytes_write, is_reduction=reduction,
        cold_l2=cold_l2, node_class=node_class,
    )
    if json_out:
        typer.echo(json.dumps(res.to_dict(), indent=2))
    else:
        _print_sim(res)


@predict_app.command("allreduce")
def cmd_predict_allreduce(
    msg_kb: float = typer.Option(128.0, "--msg-kb"),
    gpus: int = typer.Option(8, "--gpus"),
    algo: str = typer.Option("2shot_pull", "--algo"),
    straggler_us: float = typer.Option(0.0, "--straggler-us"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Simulate NVLink 4.0 All-Reduce transport floor vs straggler wait."""
    res = simulate_allreduce(
        msg_bytes=int(msg_kb * 1024), num_gpus=gpus, algo=algo, include_straggler_us=straggler_us,
    )
    if json_out:
        typer.echo(json.dumps(res.to_dict(), indent=2))
    else:
        _print_sim(res)


@predict_app.command("kernel")
def cmd_predict_kernel(
    source_file: Path = typer.Argument(..., exists=True),
    ptxas_log: Optional[Path] = typer.Option(None, "--ptxas-log", help="Optional path to saved ptxas -v output"),
    no_ptxas: bool = typer.Option(False, "--no-ptxas", help="Skip live nvcc/ptxas invocation"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Compiler-IR & Hopper SM90A microarchitectural analysis of a .cu/.ptx/Triton .py kernel file."""
    log_txt = ptxas_log.read_text(errors="replace") if ptxas_log and ptxas_log.exists() else None
    feat = extract_kernel_ir_features(source_file, run_ptxas=not no_ptxas, ptxas_log=log_txt)
    if json_out:
        typer.echo(json.dumps(feat.to_dict(), indent=2))
        return
    console.print(
        f"[bold]{source_file.name}[/bold]  ir_score={feat.ir_score:.1f}/100  "
        f"[dim]({feat.kind} | {feat.analysis_mode})[/dim]"
    )
    console.print(
        f"  resources    regs={feat.registers_per_thread}  smem={feat.smem_bytes/1024:.1f}KiB  "
        f"spills={feat.spill_bytes}B  occ={feat.theoretical_occupancy_pct:.0f}% ({feat.max_ctas_per_sm} CTA/SM)"
    )
    console.print(
        f"  instructions wgmma={feat.wgmma_ops}  legacy_mma={feat.legacy_mma_ops}  tma={feat.tma_ops}  "
        f"fences={feat.gpu_fences}  membars={feat.membars}  atomics={feat.atomics}"
    )
    for s in feat.strengths:
        console.print(f"  [green]good[/green]         {s}")
    for h in feat.hazards:
        console.print(f"  [yellow]trap[/yellow]         {h}")


@app.command("roofline")
def cmd_roofline(
    dtype: str = typer.Option("bf16", "--dtype"),
) -> None:
    """Print empirical H200 SXM size-matched HBM3e bandwidth curve and compute ridge points."""
    hw = H200_SXM
    sust_tf = hw.effective_tflops(dtype, sustained=True)
    peak_tf = hw.peak_tflops.get(dtype.lower(), 989.5)
    t = _tbl(f"H200 SXM Empirical Roofline ({dtype.upper()} | sustained={sust_tf:.0f} TF/s @ 700W, peak={peak_tf:.0f} TF/s)")
    t.add_column("TRANSFER SIZE", justify="right")
    t.add_column("MEASURED HBM3e", justify="right")
    t.add_column("% OF 4.8 TB/S", justify="right")
    t.add_column("RIDGE (FLOP/B)", justify="right")
    for b, bw in hw.cold_hbm_curve:
        sz = f"{b/1e9:.0f} GiB" if b >= 1e9 else f"{b/1e6:.0f} MiB"
        t.add_row(sz, f"{bw:.2f} TB/s", f"{bw/hw.hbm_peak_tb_s*100:.1f}%", f"{sust_tf/bw:.0f}")
    console.print(t)


@app.command("cost")
def cmd_cost(
    db_path: Path = typer.Option(DEFAULT_DB_PATH, "--db"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Replay recorded GPU sessions to quantify idle time, cold boots, and counterfactual savings."""
    if not db_path.exists():
        console.print("[red]error:[/red] calibration database not found. Run `gpudyno ingest` first.")
        raise typer.Exit(1)
    conn = connect_db(db_path)
    rep = run_cost_simulation(conn)
    conn.close()
    if json_out:
        typer.echo(json.dumps(rep.to_dict(), indent=2))
        return

    t = _tbl(f"8xH200 Serving Spend Breakdown (H200=${rep.serving_total_h200_usd:,.2f}, CPU/mem=${rep.serving_other_usd:,.2f})")
    t.add_column("CATEGORY")
    t.add_column("8-GPU MIN", justify="right")
    t.add_column("USD", justify="right")
    t.add_column("SHARE", justify="right")
    for k, v in sorted(rep.serving_breakdown.items(), key=lambda x: -x[1]["usd"]):
        t.add_row(k, f"{v['min']:,.0f}", f"${v['usd']:,.2f}", f"{v['pct']:.1f}%")
    console.print(t)

    pt = _tbl("Counterfactual Savings Policies")
    pt.add_column("POLICY")
    pt.add_column("SPEND", justify="right")
    pt.add_column("SAVED", justify="right")
    pt.add_column("SAVED %", justify="right")
    for p in rep.serving_policies:
        pt.add_row(p.name, f"${p.spend_usd:,.2f}", f"${p.saved_usd:,.2f}", f"{p.saved_pct:.1f}%")
    console.print(pt)
    console.print(
        f"[bold]combined avoidable spend:[/bold] ${rep.combined_avoidable_usd:,.2f} / ${rep.combined_total_usd:,.2f} "
        f"({rep.combined_avoidable_pct:.1f}%)"
    )


@app.command("rank")
def cmd_rank(
    files: list[Path] = typer.Argument(None),
    db_path: Path = typer.Option(DEFAULT_DB_PATH, "--db"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Rank candidate kernel files or evaluate Kendall-tau ranking accuracy on ingested H200 profiles."""
    if files:
        ranked = rank_source_files([str(f) for f in files])
        if json_out:
            typer.echo(json.dumps([r.to_dict() for r in ranked], indent=2))
            return
        t = _tbl("Hopper SM90A Compiler-IR Candidate Ranking")
        t.add_column("#", justify="right")
        t.add_column("FILE")
        t.add_column("SCORE", justify="right")
        t.add_column("OCC %", justify="right")
        t.add_column("SPILLS", justify="right")
        t.add_column("DECISION")
        for i, r in enumerate(ranked, 1):
            occ_s = f"{r.occupancy_pct:.0f}%" if r.occupancy_pct is not None else "-"
            t.add_row(str(i), Path(r.name).name, f"{r.predicted_score:.1f}", occ_s, f"{r.spill_bytes}B", r.decision)
        console.print(t)
        return

    if not db_path.exists():
        console.print("[red]error:[/red] calibration database not found. Run `gpudyno ingest` first.")
        raise typer.Exit(1)
    conn = connect_db(db_path)
    gates = evaluate_phase5_gate(conn)
    conn.close()
    if json_out:
        typer.echo(json.dumps([vars(g) for g in gates], indent=2))
        return
    t = _tbl("Ranking Validation (Kendall tau >= 0.50 gate)")
    t.add_column("FAMILY")
    t.add_column("N", justify="right")
    t.add_column("TAU", justify="right")
    t.add_column("CONFIDENT ACC", justify="right")
    t.add_column("GATE")
    for g in gates:
        badge = "[green]PASS[/green]" if g.gate_passed else "[red]FAIL[/red]"
        t.add_row(g.problem, str(g.num_items), f"{g.kendall_tau:.3f}", f"{g.pairwise_acc_confident:.1f}%", badge)
    console.print(t)


@app.command("advise")
def cmd_advise(
    file: Path = typer.Argument(..., exists=True, help="Path to .py (PyTorch/Triton) or .cu/.ptx file"),
    dtype: str = typer.Option("bf16", "--dtype"),
    gpus: str = typer.Option("b200,h200,h100,a100,l40s", "--gpus", help="Comma-separated GPU keys to compare"),
    steps: int = typer.Option(1000, "--steps"),
    backward: bool = typer.Option(False, "--backward"),
    batch: Optional[int] = typer.Option(None, "--batch", "-b"),
    seq: Optional[int] = typer.Option(None, "--seq"),
    shape: Optional[str] = typer.Option(None, "--shape", help="Explicit input tensor shape, e.g. '4,512,4096'"),
    entry: Optional[str] = typer.Option(None, "--entry"),
    ast_only: bool = typer.Option(False, "--ast-only"),
    optimize: str = typer.Option("cost", "--optimize", help="Optimize for 'cost' or 'latency'"),
    max_latency_ms: Optional[float] = typer.Option(None, "--max-latency-ms"),
    max_hourly_usd: Optional[float] = typer.Option(None, "--max-hourly-usd"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Compare a PyTorch/Triton/CUDA workload across B200, H200, H100, A100, and L40S for cost and latency."""
    gpu_list = [g.strip().lower() for g in gpus.split(",") if g.strip()] or list(DEFAULT_ADVISE_GPUS)
    rep = advise_file(
        file,
        dtype=dtype,
        gpus=gpu_list,
        steps=steps,
        backward=backward,
        batch=batch,
        seq=seq,
        input_shape=shape,
        entry=entry,
        ast_only=ast_only,
        optimize=optimize,
        max_latency_ms=max_latency_ms,
        max_hourly_usd=max_hourly_usd,
    )
    if json_out:
        typer.echo(json.dumps(rep.to_dict(), indent=2))
        if rep.status == "CRASH_DETECTED":
            raise typer.Exit(1)
        return

    if rep.status == "CRASH_DETECTED":
        console.print(f"[red]crash:[/red] {rep.verdict}")
        raise typer.Exit(1)

    t = _tbl(f"Cross-GPU Pareto Advisor ({Path(rep.file_path).name} | {dtype.upper()} | vram={rep.vram_gb:.2f} GB)")
    t.add_column("GPU")
    t.add_column("GPUS", justify="right")
    t.add_column("STEP", justify="right")
    t.add_column("SOL %", justify="right")
    t.add_column("$/HR", justify="right")
    t.add_column("$/1M STEPS", justify="right")
    t.add_column("PARETO")
    t.add_column("CALIBRATION")
    for o in rep.options:
        mark = "[green]*[/green]" if o.gpu_key == rep.recommended_gpu else " "
        pareto = "[cyan]YES[/cyan]" if o.pareto_optimal else "[dim]no[/dim]"
        if o.calibration_status == "bare_metal_blind_validated":
            cal = "[green]blind-val[/green]"
        elif o.calibration_status == "bare_metal_calibrated":
            cal = "[cyan]calibrated[/cyan]"
        else:
            cal = "[dim]analytical[/dim]"
        t.add_row(
            f"{mark} {o.gpu_key.upper()}",
            f"{o.min_gpus}x",
            f"{o.step_us:,.1f} us",
            f"{o.overall_sol_pct:.0f}%",
            f"${o.total_hourly_usd:.2f}",
            f"${o.cost_per_1m_steps_usd:.2f}",
            pareto,
            cal,
        )
    console.print(t)
    console.print(f"[bold]verdict:[/bold] {rep.verdict}")
    for note in rep.notes:
        console.print(f"  [dim]{note}[/dim]")


@app.command("packs")
def cmd_packs(
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """List stack-versioned GPU calibration packs and validation metrics."""
    packs = list_calibration_packs()
    if json_out:
        typer.echo(json.dumps({"packs": [p.to_dict() for p in packs]}, indent=2))
        return
    t = _tbl("gpudyno Stack-Versioned Calibration Packs")
    t.add_column("SKU")
    t.add_column("PACK ID")
    t.add_column("STATUS")
    t.add_column("MAPE", justify="right")
    t.add_column("TAU", justify="right")
    t.add_column("STACK")
    for p in packs:
        if p.status == "bare_metal_blind_validated":
            st = "[green]blind-val[/green]"
        elif p.status == "bare_metal_calibrated":
            st = "[cyan]calibrated[/cyan]"
        else:
            st = "[yellow]analytical[/yellow]"
        mape = f"{p.validated_mape_pct:.2f}%" if p.validated_mape_pct is not None else "-"
        tau = f"{p.kendall_tau:.3f}" if p.kendall_tau is not None else "-"
        t.add_row(p.gpu_key.upper(), p.pack_id, st, mape, tau, f"torch {p.pytorch_version} / CUDA {p.cuda_version}")
    console.print(t)


@app.command("wrap", context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def cmd_wrap(
    ctx: typer.Context,
    gpu: str = typer.Option("h200", "--gpu", help="Target GPU SKU (b200, h200, h100, a100, l40s)"),
    max_ops: int = typer.Option(2500, "--max-ops", help="Stop recording after N GPU ops"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Zero-edit drop-in CPU tracer: run `gpudyno wrap -- python train.py` under FakeTensorMode."""
    cmd = list(ctx.args)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        console.print("[red]Usage:[/red] gpudyno wrap [--gpu h200] -- python train.py [args...]")
        raise typer.Exit(2)
    rep = wrap_python_command(cmd, gpu=gpu, max_ops=max_ops)
    if json_out:
        typer.echo(json.dumps(rep, indent=2))
        if rep["status"] in ("CRASH_DETECTED", "OOM"):
            raise typer.Exit(1)
        return
    st_col = "green" if rep["status"] == "OK" else "red"
    console.print(
        f"[bold]gpudyno wrap[/bold]  [{st_col}]{rep['status']}[/{st_col}]  "
        f"[dim]({rep['gpu_name']} | {rep['ops_traced']} ops traced)[/dim]"
    )
    console.print(
        f"  est_step     {rep['total_us']:9.1f} us   [dim](SOL={rep.get('overall_sol_pct', 0):.1f}% | bottleneck={rep['primary_bottleneck']})[/dim]"
    )
    console.print(
        f"  peak_vram    {rep['peak_vram_gb']:9.3f} GB   [dim](of {rep['hbm_capacity_gb']:.0f} GB)[/dim]"
    )
    if rep.get("stderr_tail"):
        console.print(f"[red]{rep['stderr_tail']}[/red]")
    if rep["status"] in ("CRASH_DETECTED", "OOM"):
        raise typer.Exit(1)


@app.command("serve")
def cmd_serve(
    model: Optional[str] = typer.Option(None, "--model", help="LLM model for v2 continuous-batching SLA sweep (e.g. llama-3-70b)"),
    gpu: str = typer.Option("h200", "--gpu", help="Target GPU SKU for --model mode (b200, h200, h100, a100, l40s)"),
    tp: int = typer.Option(1, "--tp", help="Tensor parallel GPU count for --model mode"),
    dtype: Optional[str] = typer.Option(None, "--dtype", help="Weight dtype (nvfp4, fp8, bf16)"),
    kv_dtype: str = typer.Option("fp8", "--kv-dtype", help="KV cache dtype (fp8, bf16)"),
    prompt_len: int = typer.Option(4096, "--prompt-len"),
    output_len: int = typer.Option(512, "--output-len"),
    engine: str = typer.Option("vllm", "--engine", help="Serving engine (vllm or sglang)"),
    max_ttft_ms: Optional[float] = typer.Option(1000.0, "--max-ttft-ms"),
    max_tpot_ms: Optional[float] = typer.Option(50.0, "--max-tpot-ms"),
    preset: str = typer.Option("current", "--preset"),
    placement: bool = typer.Option(False, "--placement"),
    overlap: bool = typer.Option(False, "--overlap"),
    fuse_glue: bool = typer.Option(False, "--fuse-glue"),
    mfs12: bool = typer.Option(False, "--mfs12"),
    node_class: str = typer.Option("normal", "--node-class"),
    translate_proxy: Optional[float] = typer.Option(None, "--translate-proxy"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Simulate continuous-batching vLLM/SGLang serving SLAs (--model) or 8xH200 serving stack."""
    if model is not None:
        sla_rep = simulate_llm_serving_sla(
            model_name=model,
            gpu_key=gpu,
            tp=tp,
            dtype=dtype,
            kv_dtype=kv_dtype,
            prompt_len=prompt_len,
            output_len=output_len,
            engine=engine,
            max_ttft_ms=max_ttft_ms,
            max_tpot_ms=max_tpot_ms,
        )
        if json_out:
            typer.echo(json.dumps(sla_rep.to_dict(), indent=2))
            return
        t = _tbl(
            f"Serving SLA Sweep ({sla_rep.model_name} | {sla_rep.tp}x {sla_rep.gpu_key.upper()} | "
            f"{sla_rep.dtype.upper()} / KV {sla_rep.kv_dtype.upper()} | OOM cliff={sla_rep.max_concurrent_before_oom})"
        )
        t.add_column("CONC", justify="right")
        t.add_column("VRAM", justify="right")
        t.add_column("TTFT", justify="right")
        t.add_column("TPOT", justify="right")
        t.add_column("TOK/S/USR", justify="right")
        t.add_column("$/1M OUT", justify="right")
        t.add_column("SLA")
        for p in sla_rep.sweep:
            sla_tag = "[green]PASS[/green]" if p.sla_met else ("[red]OOM[/red]" if not p.fits_kv_cache else "[yellow]MISS[/yellow]")
            t.add_row(
                str(p.concurrency),
                f"{p.total_vram_gb:.1f} GB",
                f"{p.ttft_ms:,.0f} ms",
                f"{p.tpot_ms:.1f} ms",
                f"{p.tok_s_per_user:.1f}",
                f"${p.cost_per_1m_output_tokens_usd:.3f}",
                sla_tag,
            )
        console.print(t)
        console.print(f"[bold]verdict:[/bold] {sla_rep.verdict}")
        return
    if translate_proxy is not None:
        tr = translate_proxy_to_judge(translate_proxy)
        if json_out:
            typer.echo(json.dumps(tr, indent=2))
        else:
            console.print(
                f"proxy={tr['proxy_gain_pct']:+.2f}%  ->  expected_prod={tr['expected_judge_gain_pct']:+.2f}%  "
                f"[dim](95% CI {tr['judge_ci_95_pct'][0]:+.1f}%..{tr['judge_ci_95_pct'][1]:+.1f}%, divisor={tr['divisor']}x)[/dim]"
            )
        return

    cfg = (
        ServingSimConfig(
            name="optimized_8xh200", expert_hbm_eff=0.85, dense_hbm_eff=0.70,
            routing_placement=True, overlap_collectives=True, fuse_glue=True,
            delayer_mfs12=True, warm_non_forward_ms=15.0, node_class=node_class,
        )
        if preset == "practical"
        else ServingSimConfig(
            name="baseline_8xh200", routing_placement=placement,
            overlap_collectives=overlap, fuse_glue=fuse_glue, delayer_mfs12=mfs12, node_class=node_class,
        )
    )
    rep = simulate_serving_8xh200(cfg)
    if json_out:
        typer.echo(json.dumps(rep.to_dict(), indent=2))
        return
    t = _tbl(f"8xH200 Serving ({rep.config_name} | score={rep.score:.3f}x / {rep.practical_ceiling:.2f}x practical)")
    t.add_column("CONC", justify="right")
    t.add_column("STEP", justify="right")
    t.add_column("16K CHUNK", justify="right")
    t.add_column("TOK/S/GPU", justify="right")
    t.add_column("VS STOCK", justify="right")
    for r in rep.rungs:
        t.add_row(f"c{r.concurrency}", f"{r.decode_step_ms:.2f}ms", f"{r.cold_chunk_ms:.0f}ms", f"{r.tok_s_per_gpu:,.0f}", f"{r.ratio_vs_stock:.2f}x")
    console.print(t)


@app.command("ingest")
def cmd_ingest(
    okc_root: Path = typer.Option(DEFAULT_OKC_ROOT, "--data-root"),
    ledger_path: Path = typer.Option(DEFAULT_OGPU_LEDGER, "--ledger"),
    db_path: Path = typer.Option(DEFAULT_DB_PATH, "--db"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Ingest real H200 measurements & billing traces into the local SQLite calibration store."""
    summary = ingest_all(db_path=db_path, okc_root=okc_root, ledger_path=ledger_path, reset=True)
    if json_out:
        typer.echo(json.dumps(summary, indent=2))
        return
    console.print(f"[bold]ingested -> {db_path}[/bold]")
    for k, v in summary.items():
        if k != "noise_verification":
            console.print(f"  {k:24s} {v:,}")


@app.command("verify-script")
def cmd_verify_script(
    out: Path = typer.Option(Path("scripts/verify_h200.py"), "--out", "-o"),
) -> None:
    """Generate standalone PyTorch + NVML bare-metal H200 verification & node-certification script."""
    p = write_verify_script(out)
    console.print(f"wrote {p.resolve()}")
    console.print(f"  quick probe:  python3 {p} --out h200_measured_receipt.json")
    console.print(f"  full soak:    python3 {p} --soak 60 --out h200_certified_receipt.json")
    console.print("  certify:      gpudyno certify h200_certified_receipt.json")
    console.print("  score error:  gpudyno compare h200_measured_receipt.json")


@app.command("certify")
def cmd_certify(
    receipt: Path = typer.Argument(..., exists=True, help="JSON receipt produced by verify_h200.py"),
    fail_on_lemon: bool = typer.Option(False, "--fail-on-lemon", help="Exit with code 1 if verdict is LEMON"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Issue a tamper-evident PASS / DEGRADED / LEMON cloud GPU hardware certificate from a receipt."""
    cert = certify_receipt(receipt)
    if json_out:
        typer.echo(json.dumps(cert, indent=2))
        if fail_on_lemon and cert["verdict"] == "LEMON":
            raise typer.Exit(1)
        return

    vcol = {"PASS": "green", "DEGRADED": "yellow", "LEMON": "red"}.get(cert["verdict"], "white")
    gpu_name = cert["machine"].get("gpu_name", "Unknown GPU")
    console.print(
        f"[bold]{gpu_name}[/bold]  [{vcol}]{cert['verdict']}[/{vcol}]  [dim]({cert['grade']})[/dim]"
    )
    console.print(
        f"  sha256       {cert['receipt_sha256']}  [dim](signature_valid={cert['signature_valid']})[/dim]"
    )
    t = _tbl("Hardware & Pre-Flight Checks")
    t.add_column("CHECK")
    t.add_column("STATUS")
    t.add_column("VALUE")
    t.add_column("THRESHOLD")
    for ch in cert["checks"]:
        scol = {"PASS": "green", "WARN": "yellow", "FAIL": "red", "INFO": "dim"}.get(ch["status"], "white")
        t.add_row(ch["name"], f"[{scol}]{ch['status']}[/{scol}]", str(ch.get("value", ch.get("detail", ""))), str(ch.get("threshold", "-")))
    console.print(t)
    console.print(f"  summary      {cert['refund_summary']}")
    if fail_on_lemon and cert["verdict"] == "LEMON":
        raise typer.Exit(1)


@app.command("mcp")
def cmd_mcp(
    print_config: bool = typer.Option(False, "--print-config", help="Print MCP client config for Claude Code, Cursor, and Codex"),
) -> None:
    """Start the gpudyno Model Context Protocol (MCP) stdio server for AI coding agents."""
    if print_config:
        typer.echo(json.dumps(get_client_config_snippets(), indent=2))
        return
    server = GpudynoMCPServer()
    server.serve_stdio()


@app.command("api")
def cmd_api(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8787, "--port"),
    no_web: bool = typer.Option(False, "--no-web", help="Disable static Web Playground & Scalar Docs serving"),
) -> None:
    """Start the local gpudyno HTTP REST API, Web Playground (/), and Scalar Docs (/docs/)."""
    srv = create_http_server(host=host, port=port, serve_static=not no_web)
    console.print(f"[bold]gpudyno server[/bold] listening on http://{host}:{port}")
    if not no_web:
        console.print(f"  playground   http://{host}:{port}/")
        console.print(f"  scalar_docs  http://{host}:{port}/docs/")
    console.print(f"  api_health   http://{host}:{port}/health  [dim](CORS enabled)[/dim]")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()


@app.command("compare")
def cmd_compare(
    receipt: Path = typer.Argument(..., exists=True, help="JSON receipt produced by verify_h200.py"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Score simulator predictions against a bare-metal H200 measured JSON receipt."""
    rep = compare_against_receipt(receipt)
    if json_out:
        typer.echo(json.dumps(rep, indent=2))
        return
    t = _tbl(f"Sim vs Bare-Metal H200 ({rep['machine'].get('gpu_name', 'H200')} | grade={rep['node_health_grade']})")
    t.add_column("WORKLOAD")
    t.add_column("PRED (us)", justify="right")
    t.add_column("MEAS (us)", justify="right")
    t.add_column("ERR %", justify="right")
    t.add_column("95% CI")
    t.add_column("BOTTLENECK")
    for c in rep["cases"]:
        ci = "[green]IN[/green]" if c["in_95_ci"] else "[red]OUT[/red]"
        t.add_row(c["id"], f"{c['predicted_us']:,.2f}", f"{c['measured_us']:,.2f}", f"{c['signed_err_pct']:+.1f}%", ci, c["bottleneck"])
    console.print(t)
    console.print(
        f"  summary      mape={rep['mape_pct']:.2f}%  median_ape={rep['median_ape_pct']:.2f}%  "
        f"kendall_tau={rep['kendall_tau']:.3f}  ci_coverage={rep['ci_coverage_pct']:.1f}%"
    )


# ---------------------------------------------------------------------------
# LLM JIT Compiler (`gpudyno jit ...`)
# ---------------------------------------------------------------------------


@jit_app.command("proxy")
def cmd_jit_proxy(
    upstream: str = typer.Option("http://127.0.0.1:30000", "--upstream", "-u", help="Upstream vLLM or SGLang OpenAI base URL"),
    out: Path = typer.Option(Path("traces/traffic.jsonl"), "--out", "-o", help="Output JSONL path for captured live traffic"),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8080, "--port", "-p"),
    redact: bool = typer.Option(False, "--redact", help="Scrub API keys, bearer tokens, emails, and phone numbers before logging"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Target model name for live JIT readiness stats"),
    gpu: str = typer.Option("h200", "--gpu", help="Target GPU SKU for VRAM/breakeven estimation"),
    dtype: str = typer.Option("fp8", "--dtype", help="Target weight dtype (bf16, fp8, nvfp4)"),
) -> None:
    """Start a drop-in OpenAI-compatible traffic capture proxy in front of vLLM or SGLang."""
    srv, _ = create_jit_proxy_server(
        upstream_url=upstream,
        output_jsonl=out,
        host=host,
        port=port,
        redact=redact,
        target_model=model,
        gpu_key=gpu,
        dtype=dtype,
    )
    console.print(f"[bold]gpudyno jit proxy[/bold] listening on http://{host}:{port} -> {upstream}")
    console.print(f"  trace_out    {out.resolve()}  [dim](redact={redact})[/dim]")
    console.print(f"  live_status  http://{host}:{port}/_gpudyno/status")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()


@jit_app.command("analyze")
def cmd_jit_analyze(
    trace: Path = typer.Argument(..., exists=True, help="Captured traffic JSONL file"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Target model override"),
    gpu: str = typer.Option("h200", "--gpu", help="Target GPU SKU (h200, h100, b200, a100, l40s)"),
    dtype: str = typer.Option("fp8", "--dtype", help="Target model dtype (bf16, fp8, nvfp4)"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Analyze captured traffic for measured predictability, decode regime, and deterministic VRAM fit."""
    rep = analyze_traffic_jsonl(trace, target_model=model, gpu_key=gpu, dtype=dtype)
    if json_out:
        typer.echo(json.dumps(rep.to_dict(), indent=2))
        return

    rcol = {"READY": "green", "NEED_MORE_SAMPLES": "yellow", "LOW_GAIN_EXPECTED": "yellow", "VRAM_OOM": "red"}.get(
        rep.jit_readiness, "white"
    )
    console.print(
        f"[bold]{rep.target_model}[/bold] ({rep.dtype.upper()} on {rep.gpu_key.upper()})  "
        f"[{rcol}]{rep.jit_readiness}[/{rcol}]  [dim]({rep.evidence_level})[/dim]"
    )
    console.print(
        f"  traffic      valid={rep.valid_requests}/{rep.total_requests}  "
        f"prompt={rep.mean_prompt_tokens:.0f} tok  output={rep.mean_completion_tokens:.0f} tok (p95={rep.p95_completion_tokens:.0f})  "
        f"regime={rep.regime}"
    )
    console.print(
        f"  structure    trigram_pred={rep.output_trigram_predictability*100:.1f}%  "
        f"code/json={rep.json_or_code_ratio*100:.1f}%  prefix_reuse={rep.prefix_reuse_ratio*100:.1f}%  "
        f"est_conc={rep.estimated_concurrency:.1f}"
    )
    vram_flag = "[green]FITS[/green]" if rep.draft_fits_vram else "[red]OOM[/red]"
    console.print(
        f"  vram         target={rep.target_weights_gb:.1f}GB + eagle3_draft={rep.eagle3_draft_gb:.1f}GB "
        f"/ {rep.gpu_vram_gb:.0f}GB ({vram_flag})"
    )
    for rec in rep.recommendations:
        console.print(f"  [dim]-[/dim] {rec}")


@jit_app.command("compile")
def cmd_jit_compile(
    trace: Path = typer.Argument(..., exists=True, help="Captured traffic JSONL file"),
    target_model: str = typer.Option(..., "--target-model", "-m", help="Target HF model ID (e.g. Qwen/Qwen3-8B)"),
    out_dir: Path = typer.Option(Path("jit_build"), "--out-dir", "-o", help="Output directory for split, scripts, and draft weights"),
    engine: str = typer.Option("sglang", "--engine", help="Serving engine: sglang or vllm"),
    adapt_mode: str = typer.Option("lora", "--adapt-mode", help="Online adaptation mode: lora or full_draft"),
    gpu: str = typer.Option("l40s", "--gpu", help="Target GPU SKU"),
    dtype: str = typer.Option("bf16", "--dtype", help="Target weight dtype"),
    holdout_ratio: float = typer.Option(0.20, "--holdout-ratio", help="Leak-proof holdout fraction (0.05..0.50)"),
    epochs: int = typer.Option(3, "--epochs"),
    lr: float = typer.Option(1e-4, "--lr"),
    steps: int = typer.Option(5, "--spec-steps", help="Number of speculative draft steps K"),
    ttt_steps: int = typer.Option(5, "--ttt-steps", help="Unrolled TTT training steps T"),
    lora_rank: int = typer.Option(32, "--lora-rank", help="LoRA rank when adapt_mode=lora"),
    kl_anchor: float = typer.Option(0.1, "--kl-anchor", help="Base-drafter KL anti-forgetting anchor weight"),
    generic_draft: Optional[str] = typer.Option(None, "--generic-draft", help="Optional generic EAGLE-3 HF checkpoint for 3-way eval"),
    replay_jsonl: Optional[Path] = typer.Option(None, "--replay-jsonl", exists=True, help="Optional general-chat replay JSONL to wire into the emitted adapt command"),
    vocab_remap: bool = typer.Option(True, "--vocab-remap/--no-vocab-remap", help="Enable JIT Draft-Vocab Remapping (default ON)"),
    allow_oom_override: bool = typer.Option(False, "--allow-oom-override", help="Allow multi-GPU builds that exceed 1-GPU VRAM"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Build a leak-proof 80/20 split, scaling-law slices, and native OnlineEAGLE3Adapter workspace."""
    res = compile_traffic_draft(
        traffic_jsonl=trace,
        out_dir=out_dir,
        target_model=target_model,
        engine=engine,
        adapt_mode=adapt_mode,
        gpu_key=gpu,
        dtype=dtype,
        holdout_ratio=holdout_ratio,
        epochs=epochs,
        learning_rate=lr,
        num_speculative_tokens=steps,
        ttt_steps=ttt_steps,
        lora_rank=lora_rank,
        kl_anchor_weight=kl_anchor,
        generic_draft_model=generic_draft,
        replay_jsonl=replay_jsonl,
        enable_vocab_remap=vocab_remap,
        allow_oom_override=allow_oom_override,
    )
    if json_out:
        typer.echo(json.dumps(res.to_dict(), indent=2))
        if res.status in ("VRAM_OOM", "EXECUTED_FAILED"):
            raise typer.Exit(1)
        return

    scol = {"WORKSPACE_READY": "green", "EXECUTED_OK": "green", "VRAM_OOM": "red", "EXECUTED_FAILED": "red"}.get(res.status, "white")
    sm = res.split_manifest
    console.print(f"[bold]gpudyno jit compile[/bold]  [{scol}]{res.status}[/{scol}]  [dim]({res.out_dir})[/dim]")
    console.print(
        f"  target       {res.target_model} ({res.dtype.upper()} on {res.gpu_key.upper()})  "
        f"engine={res.engine}  mode={res.adapt_mode}"
    )
    console.print(
        f"  split        train={sm['train_count']} ({sm['train_groups']} groups)  "
        f"holdout={sm['holdout_count']} ({sm['holdout_groups']} groups)  overlap={sm['group_overlap_count']}  "
        f"holdout_sha256={sm['holdout_sha256'][:16]}..."
    )
    console.print(f"  adapt_cmd    {res.commands['adapt']}")
    console.print(f"  verify_cmd   {res.files['verify_script']}")
    for n in res.notes:
        console.print(f"  [dim]-[/dim] {n}")
    if res.status in ("VRAM_OOM", "EXECUTED_FAILED"):
        raise typer.Exit(1)


@jit_app.command("adapt")
def cmd_jit_adapt(
    target_model: str = typer.Option(..., "--target-model", "-m", help="Frozen target HF model ID or local path"),
    base_draft: str = typer.Option(..., "--base-draft", "-b", help="Base pre-trained EAGLE-3 HF repo ID or local path"),
    train_jsonl: Path = typer.Option(..., "--train-jsonl", "-t", exists=True, help="Leak-proof train.jsonl from `gpudyno jit compile`"),
    out_dir: Path = typer.Option(Path("compiled_draft"), "--out-dir", "-o", help="Output directory for merged native safetensors checkpoint"),
    replay_jsonl: Optional[Path] = typer.Option(None, "--replay-jsonl", exists=True, help="Optional general-chat replay JSONL for anti-forgetting"),
    mode: str = typer.Option("lora", "--mode", help="Adaptation mode: lora or full_draft"),
    lora_rank: int = typer.Option(32, "--lora-rank"),
    lora_alpha: float = typer.Option(64.0, "--lora-alpha"),
    lora_lm_head: bool = typer.Option(False, "--lora-lm-head", help="Also inject LoRA into draft lm_head"),
    ttt_steps: int = typer.Option(5, "--ttt-steps", help="Unrolled TTT training steps T"),
    depth_decay: float = typer.Option(0.8, "--depth-decay", help="Geometric decay weight per TTT depth"),
    kl_anchor: float = typer.Option(0.1, "--kl-anchor", help="Base-drafter KL anti-forgetting anchor weight"),
    epochs: int = typer.Option(3, "--epochs"),
    lr: float = typer.Option(1e-4, "--lr"),
    batch_size: int = typer.Option(2, "--batch-size"),
    grad_accum: int = typer.Option(4, "--grad-accum"),
    max_seq_len: int = typer.Option(2048, "--max-seq-len"),
    max_samples: Optional[int] = typer.Option(None, "--max-samples", help="Optional cap on training samples for fast smoke tests"),
    cache_features: Optional[Path] = typer.Option(None, "--cache-features", help="Directory to cache extracted target hidden states for fast sweeps"),
    disable_thinking: bool = typer.Option(False, "--disable-thinking", help="Pass enable_thinking=False to apply_chat_template (e.g. Qwen3 non-thinking traffic)"),
    vocab_remap: bool = typer.Option(True, "--vocab-remap/--no-vocab-remap", help="JIT Draft-Vocab Remapping (default ON): replace cold unused d2t/t2d slots with hot domain OOV tokens"),
    max_remap_tokens: int = typer.Option(2048, "--max-remap-tokens", help="Max cold draft-vocab slots to remap when --vocab-remap is enabled"),
    min_oov_freq: int = typer.Option(2, "--min-oov-freq", help="Minimum train frequency for an OOV token to be promoted"),
    dtype: str = typer.Option("bfloat16", "--dtype"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Run native PyTorch/CUDA `OnlineEAGLE3Adapter` TTT KL adaptation and export zero-overhead safetensors."""
    from .jit.online_trainer import OnlineAdaptConfig, run_online_eagle3_adaptation

    cfg = OnlineAdaptConfig(
        adapt_mode=mode,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_include_lm_head=lora_lm_head or vocab_remap,
        ttt_steps=ttt_steps,
        depth_decay=depth_decay,
        kl_anchor_weight=kl_anchor,
        epochs=epochs,
        learning_rate=lr,
        batch_size=batch_size,
        grad_accum_steps=grad_accum,
        max_seq_len=max_seq_len,
        cache_features_dir=str(cache_features) if cache_features is not None else None,
        enable_thinking=False if disable_thinking else None,
        enable_vocab_remap=vocab_remap,
        max_remap_tokens=max_remap_tokens,
        min_oov_freq=min_oov_freq,
    )
    rep = run_online_eagle3_adaptation(
        target_model_path=target_model,
        base_draft_path=base_draft,
        train_jsonl=train_jsonl,
        out_dir=out_dir,
        config=cfg,
        replay_jsonl=replay_jsonl,
        max_samples=max_samples,
        dtype=dtype,
    )
    if json_out:
        typer.echo(json.dumps(rep.to_dict(), indent=2))
        return
    vc = rep.vocab_coverage
    last_ep = rep.epoch_metrics[-1] if rep.epoch_metrics else {}
    console.print(f"[bold]gpudyno jit adapt[/bold]  [green]{rep.status}[/green]  [dim]({out_dir.resolve()})[/dim]")
    console.print(
        f"  params       trainable={rep.trainable_params:,} / {rep.total_params:,}  "
        f"mode={rep.adapt_mode}  wall={rep.total_wall_s:.1f}s"
    )
    console.print(
        f"  t2d_vocab    coverage={vc['t2d_token_coverage']*100:.2f}%  "
        f"oov_rate={vc['oov_token_rate']*100:.2f}%  prob_mass={vc['mean_retained_prob_mass']*100:.2f}%"
    )
    if last_ep:
        console.print(
            f"  final_epoch  ttt_kl={last_ep['mean_ttt_kl']:.4f}  anchor_kl={last_ep['mean_anchor_kl']:.4f}  "
            f"depth_acc={[round(a, 3) for a in last_ep['depth_top1_acc']]}  accept_proxy={last_ep['expected_accept_len_proxy']:.2f}"
        )


@jit_app.command("verify")
def cmd_jit_verify(
    holdout: Path = typer.Option(..., "--holdout", exists=True, help="Frozen holdout.jsonl from `gpudyno jit compile`"),
    stock: str = typer.Option(..., "--stock", help="Baseline stock serving OpenAI base URL"),
    compiled: str = typer.Option(..., "--compiled", help="JIT traffic-compiled EAGLE-3 OpenAI base URL"),
    generic: Optional[str] = typer.Option(None, "--generic", help="Optional generic off-the-shelf EAGLE-3 OpenAI base URL"),
    split_manifest: Optional[Path] = typer.Option(None, "--split-manifest", exists=True, help="Frozen split_manifest.json to verify holdout SHA-256"),
    gpu: str = typer.Option("h200", "--gpu", help="GPU SKU for $/1M token cost calculation"),
    rate_per_hr: Optional[float] = typer.Option(None, "--rate-per-hr", help="Override GPU hourly USD rate"),
    model: Optional[str] = typer.Option(None, "--model", help="Override model ID sent to endpoints"),
    max_requests: int = typer.Option(50, "--max-requests", help="Max holdout prompts to evaluate"),
    max_tokens: Optional[int] = typer.Option(None, "--max-tokens", help="Override max_tokens per prompt"),
    logprobs: bool = typer.Option(False, "--logprobs", help="Request top-5 logprobs for symmetric KL parity audit"),
    disable_thinking: bool = typer.Option(False, "--disable-thinking", help="Send chat_template_kwargs={enable_thinking: false} for Qwen3"),
    min_gain_floor: float = typer.Option(0.03, "--min-gain-floor", help="Minimum lower-95%-CI gain to clear noise floor"),
    max_p95_ttft_ms: Optional[float] = typer.Option(None, "--max-p95-ttft-ms", help="Hard p95 TTFT SLA gate (ms)"),
    max_p95_tpot_ms: Optional[float] = typer.Option(None, "--max-p95-tpot-ms", help="Hard p95 TPOT SLA gate (ms)"),
    stock_hw: Optional[Path] = typer.Option(None, "--stock-hw", exists=True, help="Optional hardware cert receipt for stock node"),
    compiled_hw: Optional[Path] = typer.Option(None, "--compiled-hw", exists=True, help="Optional hardware cert receipt for compiled node"),
    sign_key: Optional[Path] = typer.Option(None, "--sign-key", exists=True, help="Optional Ed25519 private key PEM to sign receipt"),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Write signed JSON dyno receipt"),
    md_out: Optional[Path] = typer.Option(None, "--md-out", help="Write shareable Markdown dyno verification card"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Run interleaved lossless parity + hardware-normalized dyno verification on frozen holdout traffic."""
    rep = verify_jit_endpoints(
        holdout_jsonl=holdout,
        stock_url=stock,
        compiled_url=compiled,
        generic_url=generic,
        split_manifest_path=split_manifest,
        gpu_key=gpu,
        hourly_rate_usd=rate_per_hr,
        model_override=model,
        max_requests=max_requests,
        max_tokens_override=max_tokens,
        request_logprobs=logprobs,
        min_gain_floor=min_gain_floor,
        max_p95_ttft_ms=max_p95_ttft_ms,
        max_p95_tpot_ms=max_p95_tpot_ms,
        stock_hw_receipt=stock_hw,
        compiled_hw_receipt=compiled_hw,
        sign_key_path=sign_key,
        chat_template_kwargs={"enable_thinking": False} if disable_thinking else None,
    )
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    if md_out is not None:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(render_dyno_markdown(rep), encoding="utf-8")

    if json_out:
        typer.echo(json.dumps(rep, indent=2))
        if rep["verdict"] in ("HOLDOUT_INTEGRITY_FAILED", "NODE_DRIFT_INVALID", "LOSSLESS_PARITY_FAILED", "SLA_BREACHED"):
            raise typer.Exit(1)
        return

    vcol = {
        "VERIFIED_SPEEDUP": "green",
        "NO_GAIN_ABSTAIN": "yellow",
        "LOSSLESS_PARITY_FAILED": "red",
        "SLA_BREACHED": "red",
        "NODE_DRIFT_INVALID": "red",
        "HOLDOUT_INTEGRITY_FAILED": "red",
    }.get(rep["verdict"], "white")
    console.print(f"[bold]gpudyno jit verify[/bold]  [{vcol}]{rep['verdict']}[/{vcol}]")
    sp = rep["speedup"]["jit_vs_stock"]
    par = rep["lossless_parity"]["jit_compiled_vs_stock"]
    console.print(
        f"  speedup      {sp['median_speedup_x']:.2f}x vs stock  "
        f"[dim](95% bootstrap CI {sp['ci95_low_x']:.2f}x .. {sp['ci95_high_x']:.2f}x, n={sp['n_pairs']})[/dim]"
    )
    console.print(
        f"  parity       greedy={par['exact_greedy_match_rate']*100:.1f}%  "
        f"prefix={par['mean_common_prefix_ratio']*100:.1f}%  len_ratio={par['mean_output_len_ratio']:.3f}  passed={par['passed']}"
    )
    t = _tbl("Paired Holdout Verification")
    t.add_column("ARM")
    t.add_column("TOK/S", justify="right")
    t.add_column("P95 TTFT", justify="right")
    t.add_column("P95 TPOT", justify="right")
    t.add_column("ACCEPT LEN", justify="right")
    t.add_column("$/1M TOK", justify="right")
    for k in ("stock", "generic_eagle3", "jit_compiled"):
        if k not in rep["arms"]:
            continue
        a = rep["arms"][k]
        tau = f"{a['mean_accept_length']:.2f}" if a.get("mean_accept_length") is not None else ("1.00" if k == "stock" else "-")
        cost = f"${a['cost_per_1m_output_tokens_usd']:.3f}" if a.get("cost_per_1m_output_tokens_usd") is not None else "-"
        t.add_row(k, f"{a['mean_tok_s']:.1f}", f"{a['p95_ttft_ms']:.1f} ms", f"{a['p95_tpot_ms']:.2f} ms", tau, cost)
    console.print(t)
    for r in rep["verdict_reasons"]:
        console.print(f"  [dim]-[/dim] {r}")
    if rep["verdict"] in ("HOLDOUT_INTEGRITY_FAILED", "NODE_DRIFT_INVALID", "LOSSLESS_PARITY_FAILED", "SLA_BREACHED"):
        raise typer.Exit(1)


@jit_app.command("swap")
def cmd_jit_swap(
    proxy: str = typer.Option("http://127.0.0.1:8080", "--proxy", help="Running `gpudyno jit proxy` base URL"),
    to: str = typer.Option(..., "--to", help="Green upstream serving URL to hot-swap traffic onto"),
    label: str = typer.Option("jit_compiled", "--label", help="Human-readable label for the new active upstream"),
    health_check: bool = typer.Option(True, "--health-check/--no-health-check", help="Verify `/health` or `/v1/models` on Green before flipping traffic"),
    drain_timeout: float = typer.Option(30.0, "--drain-timeout", help="Max seconds to drain in-flight Blue SSE streams"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Zero-downtime Blue/Green hot-swap of a running `gpudyno jit proxy` onto a compiled upstream."""
    try:
        rcpt = trigger_proxy_swap(
            proxy_url=proxy,
            new_upstream_url=to,
            label=label,
            health_check=health_check,
            drain_timeout_s=drain_timeout,
        )
    except Exception as exc:
        if json_out:
            typer.echo(json.dumps({"status": "swap_failed", "proxy_url": proxy, "to_url": to, "error": str(exc)}, indent=2))
        else:
            console.print(f"[red]gpudyno jit swap failed:[/red] {exc}")
        raise typer.Exit(1)

    if json_out:
        typer.echo(json.dumps(rcpt.to_dict(), indent=2))
        return

    dcol = "green" if rcpt.drained_cleanly else "yellow"
    console.print(
        f"[bold]gpudyno jit swap[/bold]  [green]{rcpt.status.upper()}[/green]  "
        f"[dim](gen={rcpt.generation} | {rcpt.from_url} -> {rcpt.to_url})[/dim]"
    )
    console.print(
        f"  health       {rcpt.health_check}   label={rcpt.to_label}"
    )
    console.print(
        f"  drain        [{dcol}]clean={rcpt.drained_cleanly}[/{dcol}]   "
        f"inflight_at_swap={rcpt.inflight_on_old_at_swap}   remaining={rcpt.remaining_inflight_after_drain}   "
        f"drain_ms={rcpt.drain_ms:.2f}"
    )


@jit_app.command("keygen")
def cmd_jit_keygen(
    out: Path = typer.Option(Path("gpudyno_ed25519.pem"), "--out", "-o", help="Private key PEM output path"),
    pub: Optional[Path] = typer.Option(None, "--pub", help="Optional public key PEM output path"),
) -> None:
    """Generate an Ed25519 keypair for tamper-evident gpudyno receipt signing."""
    priv_p, pub_p = generate_ed25519_keypair(out, pub)
    console.print(f"[green]generated Ed25519 keypair[/green]  private={priv_p.resolve()}  public={pub_p.resolve()}")


@jit_app.command("check-receipt")
def cmd_jit_check_receipt(
    receipt: Path = typer.Argument(..., exists=True, help="JSON dyno receipt to verify"),
    pubkey: Optional[Path] = typer.Option(None, "--pubkey", exists=True, help="Optional expected Ed25519 public key PEM"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Verify canonical SHA-256 integrity and Ed25519 signature on a gpudyno receipt."""
    raw = json.loads(receipt.read_text(encoding="utf-8"))
    pub_pem = pubkey.read_text(encoding="utf-8") if pubkey is not None else None
    res = verify_receipt_integrity(raw, expected_public_key_pem=pub_pem)
    if json_out:
        typer.echo(json.dumps(res, indent=2))
    else:
        console.print(
            f"  digest_valid={res['digest_valid']}  signing_mode={res['signing_mode']}  "
            f"ed25519_valid={res['ed25519_signature_valid']}  trusted_key_match={res['trusted_key_match']}"
        )
    bad = (not res["digest_valid"]) or (res["ed25519_signature_valid"] is False) or (res["trusted_key_match"] is False)
    if bad:
        raise typer.Exit(1)


@jit_app.command("synth-trace")
def cmd_jit_synth_trace(
    out: Path = typer.Option(Path("traces/coding_agent.jsonl"), "--out", "-o"),
    domain: str = typer.Option("coding_agent", "--domain", help="coding_agent, json_tools, or sql_analytics"),
    count: int = typer.Option(120, "--count", "-n"),
    model: str = typer.Option("meta-llama/Llama-3.3-70B-Instruct", "--model", "-m"),
) -> None:
    """Generate a structured domain traffic JSONL trace for offline testing & smoke runs."""
    p = generate_synthetic_domain_trace(out, domain=domain, count=count, model=model)
    console.print(f"[green]wrote {count} {domain} records[/green] -> {p.resolve()}")


if __name__ == "__main__":
    app()
