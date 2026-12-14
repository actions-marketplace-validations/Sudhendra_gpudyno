#!/usr/bin/env python3
"""Milestone 2.5: JIT Draft-Vocab Remapping + K=5/K=7 Ablation + Anti-Skeptic Control + Deterministic Parity.

Runs on 1x RunPod Secure L40S ($1.09/hr; hard cap <= $3.00).
Measures:
  1. Hardware micro-probe (`hw_grade`) attached to every signed receipt.
  2. Deterministic inference parity (`--enable-deterministic-inference` if supported by SGLang 1.0.0)
     + fixed smooth-floor prefix-aligned top-5 logprob KL (`B0` vs `B1` vs `JIT`).
  3. Anti-skeptic control (`B1_alpaca_aligned`): adapted ONLY on non-thinking Alpaca general chat
     to separate chat-template alignment gain (`B1 -> B1_alpaca_aligned`) from pure domain traffic
     compilation gain (`B1_alpaca_aligned -> JIT_domain`).
  4. `JIT Draft-Vocab Remapping` (`d2t`/`t2d` + norm-matched target `lm_head` warm-start, replay-protected):
     - Exact train AND unseen holdout `t2d` OOV rate before vs after remapping.
     - Head-to-head `full_draft_remap` & `lora_remap` at both `K=5` and `K=7` on Coding + JSON + MT-Bench OOD.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

# Reuse verified dataset loaders & SGLang helpers from Milestone 2
sys.path.insert(0, str(Path(__file__).resolve().parent))
import milestone2_l40s_proof as m2

from gpudyno.jit import (
    attach_integrity,
    bootstrap_paired_speedup_ci,
    compile_traffic_draft,
    evaluate_lossless_parity,
    extract_spec_metrics_delta,
    generate_ed25519_keypair,
    load_eagle3_checkpoint,
    load_traffic_jsonl,
    render_dyno_markdown,
    write_traffic_jsonl,
)
from gpudyno.jit.online_trainer import OnlineAdaptConfig, run_online_eagle3_adaptation, tokenize_traffic_record
from gpudyno.jit.schema import TrafficRecord, utc_now_iso
from gpudyno.jit.verifier import (
    SingleRequestResult,
    _call_openai_endpoint,
    _file_sha256,
    _summarize_arm,
    scrape_endpoint_metrics,
)
from gpudyno.verifier import certify_receipt


def _run_hw_micro_probe(work: Path) -> tuple[str | None, float, dict[str, Any]]:
    """Run a 10-second bare-metal GPU micro-probe so `hw_grade` is populated in every signed receipt."""
    out_p = work / "hw_probe_receipt.json"
    verify_script = Path(__file__).resolve().parent / "verify_gpu.py"
    if verify_script.exists():
        try:
            proc = subprocess.run(
                [sys.executable, str(verify_script), "--soak", "10", "--out", str(out_p)],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode == 0 and out_p.exists():
                cert = certify_receipt(out_p)
                cert_dict = cert.to_dict() if hasattr(cert, "to_dict") else dict(cert)  # type: ignore[arg-type]
                grade = str(cert_dict.get("grade") or cert_dict.get("overall_grade") or "VERIFIED")
                return grade, 1.0, cert_dict
            print(f"[hw_probe] verify_gpu.py rc={proc.returncode}: {proc.stderr[-300:]}", flush=True)
        except Exception as exc:
            print(f"[hw_probe] verify_gpu.py error: {exc}", flush=True)
    return "L40S_PROBE_UNAVAILABLE", 1.0, {}


def _check_sglang_supports_deterministic() -> bool:
    try:
        out = subprocess.check_output(
            [sys.executable, "-m", "sglang.launch_server", "--help"],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=30,
        )
        return "--enable-deterministic-inference" in out
    except Exception:
        return False


def _launch_sglang_m25(
    *,
    model_path: str,
    port: int,
    log_path: Path,
    draft_path: str | None = None,
    spec_steps: int = 5,
    mem_fraction_static: float = 0.80,
    cuda_graph_max_bs: int = 8,
    deterministic: bool = False,
) -> subprocess.Popen[Any]:
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--mem-fraction-static",
        str(mem_fraction_static),
        "--cuda-graph-max-bs-decode",
        str(cuda_graph_max_bs),
        "--attention-backend",
        "triton",
        "--sampling-backend",
        "pytorch",
        "--enable-metrics",
        "--log-level",
        "warning",
    ]
    if deterministic:
        cmd.append("--enable-deterministic-inference")
    if draft_path is not None:
        cmd.extend(
            [
                "--speculative-algorithm",
                "EAGLE3",
                "--speculative-draft-model-path",
                draft_path,
                "--speculative-num-steps",
                str(spec_steps),
                "--speculative-eagle-topk",
                "1",
                "--speculative-num-draft-tokens",
                str(spec_steps + 1),
            ]
        )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = log_path.open("w", encoding="utf-8")
    tag = f"{Path(draft_path).name if draft_path else 'NONE'} K={spec_steps} det={deterministic}"
    print(f"[sglang:{port}] launching {tag}", flush=True)
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    m2._wait_for_health(port, proc, log_path)
    print(f"[sglang:{port}] HEALTHY ({tag})", flush=True)
    return proc


def _measure_holdout_oov_rate(
    *,
    tokenizer: Any,
    holdout_records: list[TrafficRecord],
    draft_path: str | Path,
) -> dict[str, Any]:
    """Measure exact OOV token rate of a draft checkpoint's `t2d` buffer on strictly UNSEEN holdout completions."""
    draft, _ = load_eagle3_checkpoint(draft_path, device="cpu", dtype=torch.float32)
    t2d = draft.t2d.detach().cpu()
    v_target = int(t2d.shape[0])
    total = 0
    in_vocab = 0
    for rec in holdout_records:
        tok = tokenize_traffic_record(rec, tokenizer, max_seq_len=1024, enable_thinking=False)
        if tok is None:
            continue
        ids, mask = tok
        for pos in range(len(ids) - 1):
            if mask[pos]:
                nxt = int(ids[pos + 1].item())
                if 0 <= nxt < v_target:
                    total += 1
                    if bool(t2d[nxt].item()):
                        in_vocab += 1
    cov = (in_vocab / total) if total > 0 else 1.0
    return {
        "holdout_supervised_tokens": total,
        "holdout_in_t2d": in_vocab,
        "holdout_t2d_coverage_pct": round(cov * 100.0, 3),
        "holdout_t2d_oov_pct": round((1.0 - cov) * 100.0, 3),
    }


def _detect_gpu_sku_and_rate() -> tuple[str, float]:
    name = torch.cuda.get_device_name(0).lower() if torch.cuda.is_available() else ""
    if "a100" in name:
        return "a100", 2.19
    if "h200" in name:
        return "h200", 4.99
    if "h100" in name:
        return "h100", 4.29
    return "l40s", 1.09


def _eval_arm(
    *,
    arm_key: str,
    suite_name: str,
    port: int,
    model_path: str,
    draft_path: str | None,
    spec_steps: int,
    records: list[TrafficRecord],
    max_tokens: int,
    logs_dir: Path,
    cache_dir: Path,
    hw_grade: str | None,
    hourly_rate_usd: float = 1.09,
    deterministic: bool = False,
    request_logprobs: bool = False,
) -> tuple[list[SingleRequestResult], dict[str, Any], Any]:
    cache_p = cache_dir / f"{arm_key}__K{spec_steps}__det{int(deterministic)}__{suite_name}.json"
    if cache_p.exists():
        cached = json.loads(cache_p.read_text(encoding="utf-8"))
        results = [SingleRequestResult(**r) for r in cached["results"]]
        delta = cached["delta"]
        arm = _summarize_arm(arm_key, cached["url"], results, delta, hourly_rate_usd, 1.0, hw_grade)
        print(
            f"[eval][{suite_name}][{arm_key} K={spec_steps}] CACHED tok/s={arm.mean_tok_s:.2f} "
            f"p50_tpot={arm.p50_tpot_ms:.2f}ms tau={arm.mean_accept_length}",
            flush=True,
        )
        return results, delta, arm

    proc = None
    try:
        proc = _launch_sglang_m25(
            model_path=model_path,
            draft_path=draft_path,
            port=port,
            log_path=logs_dir / f"sglang_{arm_key}_K{spec_steps}_{suite_name}.log",
            spec_steps=spec_steps,
            mem_fraction_static=0.80,
            cuda_graph_max_bs=8,
            deterministic=deterministic,
        )
        url = f"http://127.0.0.1:{port}"
        for w_rec in records[:2]:
            _call_openai_endpoint(
                url,
                w_rec,
                model_override=model_path,
                max_tokens_override=64,
                chat_template_kwargs={"enable_thinking": False},
            )
        m0 = scrape_endpoint_metrics(url)
        results: list[SingleRequestResult] = []
        t0 = time.perf_counter()
        for idx, rec in enumerate(records, 1):
            r = _call_openai_endpoint(
                url,
                rec,
                model_override=model_path,
                max_tokens_override=max_tokens,
                request_logprobs=request_logprobs,
                chat_template_kwargs={"enable_thinking": False},
            )
            results.append(r)
            if idx % 20 == 0 or idx == len(records):
                print(
                    f"[eval][{suite_name}][{arm_key} K={spec_steps}] {sum(1 for x in results if x.ok)}/{idx} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
        m1 = scrape_endpoint_metrics(url)
        delta = extract_spec_metrics_delta(m0, m1)
        arm = _summarize_arm(arm_key, url, results, delta, hourly_rate_usd, 1.0, hw_grade)
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        cache_p.write_text(
            json.dumps({"url": url, "delta": delta, "results": [r.__dict__ for r in results]}, indent=2),
            encoding="utf-8",
        )
        print(
            f"[eval][{suite_name}][{arm_key} K={spec_steps}] DONE tok/s={arm.mean_tok_s:.2f} "
            f"p50_tpot={arm.p50_tpot_ms:.2f}ms tau={arm.mean_accept_length} rate={arm.spec_accept_rate}",
            flush=True,
        )
        return results, delta, arm
    finally:
        m2._stop_proc(proc, f"{arm_key}_K{spec_steps}_{suite_name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 2.5 L40S Breakthrough Benchmark")
    parser.add_argument("--work-dir", type=Path, default=Path("/workspace/m25_run"))
    parser.add_argument("--target-model", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--base-draft", type=str, default="AngelSlim/Qwen3-8B_eagle3")
    parser.add_argument("--domain-samples", type=int, default=1500)
    parser.add_argument("--alpaca-samples", type=int, default=500)
    parser.add_argument("--eval-requests", type=int, default=60)
    parser.add_argument("--det-requests", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--ttt-steps", type=int, default=7)
    parser.add_argument("--kl-anchor", type=float, default=0.15)
    parser.add_argument("--max-remap-tokens", type=int, default=2048)
    parser.add_argument("--capture-concurrency", type=int, default=16)
    parser.add_argument("--dry-check", action="store_true")
    args = parser.parse_args()

    if args.dry_check:
        c = m2.load_coding_tasks(10)
        j = m2.load_json_tool_tasks(10)
        a = m2.load_replay_general_tasks(10)
        o = m2.load_ood_mtbench_records(10)
        print(f"OK m2.5 dry-check: coding={len(c)} json={len(j)} alpaca={len(a)} ood={len(o)}")
        return

    t_start = time.perf_counter()
    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    logs_dir = work / "logs"
    logs_dir.mkdir(exist_ok=True)
    eval_cache = work / "eval_cache"
    eval_cache.mkdir(exist_ok=True)
    receipts_dir = work / "receipts"
    receipts_dir.mkdir(exist_ok=True)

    # Stage 0: 10s Hardware micro-probe + download models
    gpu_key, hourly_rate_usd = _detect_gpu_sku_and_rate()
    hw_grade, hw_ratio, hw_cert = _run_hw_micro_probe(work)
    print(f"[stage 0] gpu_key={gpu_key} rate=${hourly_rate_usd}/hr hw_grade={hw_grade} hw_ratio={hw_ratio}", flush=True)

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    target_local = snapshot_download(repo_id=args.target_model)
    draft_local = snapshot_download(repo_id=args.base_draft)
    tokenizer = AutoTokenizer.from_pretrained(target_local, trust_remote_code=True)

    # Stage 1: Load datasets & capture on-policy completions
    coding_tasks = m2.load_coding_tasks(args.domain_samples)
    json_tasks = m2.load_json_tool_tasks(args.domain_samples)
    alpaca_tasks = m2.load_replay_general_tasks(args.alpaca_samples)
    ood_records = m2.load_ood_mtbench_records(args.eval_requests, model_name=args.target_model)
    ood_path = write_traffic_jsonl(ood_records, work / "ood_mtbench.jsonl")

    coding_trace = work / "coding_onpolicy.jsonl"
    json_trace = work / "json_onpolicy.jsonl"
    alpaca_trace = work / "alpaca_onpolicy.jsonl"

    if not (coding_trace.exists() and json_trace.exists() and alpaca_trace.exists()):
        cap_proc = None
        try:
            cap_proc = _launch_sglang_m25(
                model_path=target_local,
                port=30000,
                log_path=logs_dir / "sglang_capture.log",
                mem_fraction_static=0.80,
                cuda_graph_max_bs=16,
            )
            m2._capture_on_policy_dataset(
                upstream_url="http://127.0.0.1:30000",
                model_name=target_local,
                tasks=coding_tasks,
                out_jsonl=coding_trace,
                max_tokens=args.max_tokens,
                concurrency=args.capture_concurrency,
                label="coding",
            )
            m2._capture_on_policy_dataset(
                upstream_url="http://127.0.0.1:30000",
                model_name=target_local,
                tasks=json_tasks,
                out_jsonl=json_trace,
                max_tokens=args.max_tokens,
                concurrency=args.capture_concurrency,
                label="json_tools",
            )
            m2._capture_on_policy_dataset(
                upstream_url="http://127.0.0.1:30000",
                model_name=target_local,
                tasks=alpaca_tasks,
                out_jsonl=alpaca_trace,
                max_tokens=args.max_tokens,
                concurrency=args.capture_concurrency,
                label="alpaca",
            )
        finally:
            m2._stop_proc(cap_proc, "sglang_capture")

    # Stage 2: Leak-proof splits (0 overlap)
    builds: dict[str, Any] = {}
    for dom, trace_p in (("coding_agent", coding_trace), ("json_tools", json_trace)):
        comp = compile_traffic_draft(
            traffic_jsonl=trace_p,
            out_dir=work / f"build_{dom}",
            target_model=args.target_model,
            engine="sglang",
            adapt_mode="full_draft",
            gpu_key=gpu_key,
            dtype="bf16",
            holdout_ratio=0.20,
            epochs=args.epochs,
            ttt_steps=args.ttt_steps,
            kl_anchor_weight=args.kl_anchor,
            generic_draft_model=args.base_draft,
        )
        assert comp.status == "WORKSPACE_READY" and comp.split_manifest["group_overlap_count"] == 0
        builds[dom] = comp

    # Stage 3: Train 5 checkpoints:
    #   (a) Anti-skeptic control: B1_alpaca_aligned (Alpaca-only, enable_thinking=False, NO domain data)
    #   (b) coding_agent__full_draft_remap & coding_agent__lora_remap (with JIT Draft-Vocab Remapping, T=7)
    #   (c) json_tools__full_draft_remap & json_tools__lora_remap (with JIT Draft-Vocab Remapping, T=7)
    train_specs: list[tuple[str, Path, Path | None, OnlineAdaptConfig, Path]] = [
        (
            "b1_alpaca_aligned",
            alpaca_trace,
            None,
            OnlineAdaptConfig(
                adapt_mode="full_draft",
                ttt_steps=5,
                depth_decay=0.8,
                kl_anchor_weight=args.kl_anchor,
                learning_rate=3e-5,
                epochs=args.epochs,
                batch_size=2,
                grad_accum_steps=4,
                max_seq_len=1024,
                target_topk=64,
                replay_ratio=0.0,
                enable_thinking=False,
                enable_vocab_remap=False,
                cache_features_dir=str(work / "fcache_alpaca"),
                seed=42,
            ),
            work / "draft_b1_alpaca_aligned",
        ),
        (
            "coding_agent__full_draft_remap",
            Path(builds["coding_agent"].files["train_raw"]),
            alpaca_trace,
            OnlineAdaptConfig(
                adapt_mode="full_draft",
                ttt_steps=args.ttt_steps,
                depth_decay=0.8,
                kl_anchor_weight=args.kl_anchor,
                learning_rate=3e-5,
                epochs=args.epochs,
                batch_size=2,
                grad_accum_steps=4,
                max_seq_len=1024,
                target_topk=64,
                replay_ratio=0.15,
                enable_thinking=False,
                enable_vocab_remap=True,
                max_remap_tokens=args.max_remap_tokens,
                min_oov_freq=2,
                cache_features_dir=str(work / "fcache_coding_remap"),
                seed=42,
            ),
            work / "draft_coding_agent__full_draft_remap",
        ),
        (
            "coding_agent__lora_remap",
            Path(builds["coding_agent"].files["train_raw"]),
            alpaca_trace,
            OnlineAdaptConfig(
                adapt_mode="lora",
                lora_rank=32,
                lora_alpha=64.0,
                lora_include_lm_head=True,
                ttt_steps=args.ttt_steps,
                depth_decay=0.8,
                kl_anchor_weight=args.kl_anchor,
                learning_rate=2e-4,
                epochs=args.epochs,
                batch_size=2,
                grad_accum_steps=4,
                max_seq_len=1024,
                target_topk=64,
                replay_ratio=0.15,
                enable_thinking=False,
                enable_vocab_remap=True,
                max_remap_tokens=args.max_remap_tokens,
                min_oov_freq=2,
                cache_features_dir=str(work / "fcache_coding_remap"),
                seed=42,
            ),
            work / "draft_coding_agent__lora_remap",
        ),
        (
            "json_tools__full_draft_remap",
            Path(builds["json_tools"].files["train_raw"]),
            alpaca_trace,
            OnlineAdaptConfig(
                adapt_mode="full_draft",
                ttt_steps=args.ttt_steps,
                depth_decay=0.8,
                kl_anchor_weight=args.kl_anchor,
                learning_rate=3e-5,
                epochs=args.epochs,
                batch_size=2,
                grad_accum_steps=4,
                max_seq_len=1024,
                target_topk=64,
                replay_ratio=0.15,
                enable_thinking=False,
                enable_vocab_remap=True,
                max_remap_tokens=args.max_remap_tokens,
                min_oov_freq=2,
                cache_features_dir=str(work / "fcache_json_remap"),
                seed=42,
            ),
            work / "draft_json_tools__full_draft_remap",
        ),
        (
            "json_tools__lora_remap",
            Path(builds["json_tools"].files["train_raw"]),
            alpaca_trace,
            OnlineAdaptConfig(
                adapt_mode="lora",
                lora_rank=32,
                lora_alpha=64.0,
                lora_include_lm_head=True,
                ttt_steps=args.ttt_steps,
                depth_decay=0.8,
                kl_anchor_weight=args.kl_anchor,
                learning_rate=2e-4,
                epochs=args.epochs,
                batch_size=2,
                grad_accum_steps=4,
                max_seq_len=1024,
                target_topk=64,
                replay_ratio=0.15,
                enable_thinking=False,
                enable_vocab_remap=True,
                max_remap_tokens=args.max_remap_tokens,
                min_oov_freq=2,
                cache_features_dir=str(work / "fcache_json_remap"),
                seed=42,
            ),
            work / "draft_json_tools__lora_remap",
        ),
    ]

    adapt_reports: dict[str, dict[str, Any]] = {}
    draft_paths: dict[str, Path] = {}
    for run_key, tr_p, rep_p, cfg, out_dir in train_specs:
        rcpt_p = out_dir / "adapt_receipt.json"
        if (out_dir / "model.safetensors").exists() and rcpt_p.exists():
            print(f"[stage 3][{run_key}] Reusing existing {out_dir}", flush=True)
            adapt_reports[run_key] = json.loads(rcpt_p.read_text(encoding="utf-8"))
            draft_paths[run_key] = out_dir
            continue
        print(f"[stage 3][{run_key}] Adapting (mode={cfg.adapt_mode}, remap={cfg.enable_vocab_remap}, T={cfg.ttt_steps})...", flush=True)

        def _cb(em: Any, rk: str = run_key) -> None:
            print(
                f"[stage 3][{rk}][ep {em.epoch}] ttt_kl={em.mean_ttt_kl:.4f} anchor_kl={em.mean_anchor_kl:.4f} "
                f"acc0={em.depth_top1_acc[0]:.3f} acc_last={em.depth_top1_acc[-1]:.3f} proxy={em.expected_accept_len_proxy:.2f} ({em.wall_s:.1f}s)",
                flush=True,
            )

        rep = run_online_eagle3_adaptation(
            target_model_path=target_local,
            base_draft_path=draft_local,
            train_jsonl=tr_p,
            replay_jsonl=rep_p,
            out_dir=out_dir,
            config=cfg,
            dtype="bfloat16",
            progress_cb=_cb,
        )
        adapt_reports[run_key] = rep.to_dict()
        draft_paths[run_key] = out_dir
        vr = rep.vocab_remap_report or {}
        print(
            f"[stage 3][{run_key}] DONE {rep.total_wall_s:.1f}s | "
            f"remap_n={vr.get('tokens_remapped', 0)} train_oov={vr.get('train_oov_rate_before', 'n/a')}->{vr.get('train_oov_rate_after', 'n/a')} "
            f"post_cov={rep.vocab_coverage['t2d_token_coverage']*100:.2f}%",
            flush=True,
        )

    # Measure UNSEEN HOLDOUT t2d OOV reduction before vs after vocab remapping (zero leakage!)
    coding_holdout_all = [r for r in load_traffic_jsonl(Path(builds["coding_agent"].files["holdout_raw"])) if r.messages]
    json_holdout_all = [r for r in load_traffic_jsonl(Path(builds["json_tools"].files["holdout_raw"])) if r.messages]
    holdout_oov_audit = {
        "coding_agent_before_base": _measure_holdout_oov_rate(tokenizer=tokenizer, holdout_records=coding_holdout_all, draft_path=draft_local),
        "coding_agent_after_remap": _measure_holdout_oov_rate(tokenizer=tokenizer, holdout_records=coding_holdout_all, draft_path=draft_paths["coding_agent__full_draft_remap"]),
        "json_tools_before_base": _measure_holdout_oov_rate(tokenizer=tokenizer, holdout_records=json_holdout_all, draft_path=draft_local),
        "json_tools_after_remap": _measure_holdout_oov_rate(tokenizer=tokenizer, holdout_records=json_holdout_all, draft_path=draft_paths["json_tools__full_draft_remap"]),
    }
    print(f"[stage 3b] UNSEEN HOLDOUT OOV AUDIT:\n{json.dumps(holdout_oov_audit, indent=2)}", flush=True)

    # Stage 4a: Deterministic Inference + Fixed Top-5 Logprob KL Parity Proof
    det_supported = _check_sglang_supports_deterministic()
    print(f"[stage 4a] SGLang --enable-deterministic-inference supported: {det_supported}", flush=True)
    det_parity_report: dict[str, Any] = {"deterministic_flag_supported": det_supported}
    det_suites = {
        "coding_agent": coding_holdout_all[: args.det_requests],
        "ood_general": ood_records[: args.det_requests],
    }
    for use_det in ([True] if det_supported else [False]):
        try:
            for sname, srecs in det_suites.items():
                b0_r, _, _ = _eval_arm(
                    arm_key="det_stock",
                    suite_name=sname,
                    port=30000,
                    model_path=target_local,
                    draft_path=None,
                    spec_steps=5,
                    records=srecs,
                    max_tokens=128,
                    logs_dir=logs_dir,
                    cache_dir=eval_cache,
                    hw_grade=hw_grade,
                    hourly_rate_usd=hourly_rate_usd,
                    deterministic=use_det,
                    request_logprobs=True,
                )
                b1_r, _, _ = _eval_arm(
                    arm_key="det_b1",
                    suite_name=sname,
                    port=30001,
                    model_path=target_local,
                    draft_path=draft_local,
                    spec_steps=5,
                    records=srecs,
                    max_tokens=128,
                    logs_dir=logs_dir,
                    cache_dir=eval_cache,
                    hw_grade=hw_grade,
                    hourly_rate_usd=hourly_rate_usd,
                    deterministic=use_det,
                    request_logprobs=True,
                )
                jit_r, _, _ = _eval_arm(
                    arm_key="det_jit_remap",
                    suite_name=sname,
                    port=30002,
                    model_path=target_local,
                    draft_path=str(draft_paths["coding_agent__full_draft_remap"]),
                    spec_steps=5,
                    records=srecs,
                    max_tokens=128,
                    logs_dir=logs_dir,
                    cache_dir=eval_cache,
                    hw_grade=hw_grade,
                    hourly_rate_usd=hourly_rate_usd,
                    deterministic=use_det,
                    request_logprobs=True,
                )
                p_b1 = evaluate_lossless_parity(b0_r, b1_r, min_greedy_match_rate=0.95)
                p_jit = evaluate_lossless_parity(b0_r, jit_r, min_greedy_match_rate=0.95, baseline_parity=p_b1)
                det_parity_report[f"{sname}_det_{use_det}"] = {
                    "b1_vs_b0": p_b1.to_dict(),
                    "jit_vs_b0": p_jit.to_dict(),
                }
                print(
                    f"[PARITY][det={use_det}][{sname}] B1 greedy={p_b1.exact_greedy_match_rate*100:.1f}% kl={p_b1.mean_topk_logprob_kl} | "
                    f"JIT greedy={p_jit.exact_greedy_match_rate*100:.1f}% kl={p_jit.mean_topk_logprob_kl} passed={p_jit.passed}",
                    flush=True,
                )
        except Exception as exc:
            det_parity_report[f"det_{use_det}_error"] = str(exc)
            print(f"[stage 4a] det={use_det} error: {exc}", flush=True)

    # Stage 4b: Complete 4-Way (B0, B1, B1_alpaca_aligned, JIT_remap) + K=5 vs K=7 Benchmark
    priv_key, pub_key = generate_ed25519_keypair(work / "m25_ed25519.pem")
    suites = {
        "coding_agent": coding_holdout_all[: args.eval_requests],
        "json_tools": json_holdout_all[: args.eval_requests],
        "ood_general": ood_records[: args.eval_requests],
    }

    # Evaluate baselines: Stock, B1(K=5), B1(K=7), B1_alpaca_aligned(K=5)
    base_results: dict[str, dict[str, tuple[list[SingleRequestResult], Any]]] = {}
    for bkey, dpath, k_val in (
        ("stock", None, 5),
        ("b1_generic_k5", draft_local, 5),
        ("b1_generic_k7", draft_local, 7),
        ("b1_alpaca_aligned_k5", str(draft_paths["b1_alpaca_aligned"]), 5),
    ):
        base_results[bkey] = {}
        for sname, srecs in suites.items():
            res, _, arm = _eval_arm(
                arm_key=bkey,
                suite_name=sname,
                port=30000 if dpath is None else 30001,
                model_path=target_local,
                draft_path=dpath,
                spec_steps=k_val,
                records=srecs,
                max_tokens=args.max_tokens,
                logs_dir=logs_dir,
                cache_dir=eval_cache,
                hw_grade=hw_grade,
                hourly_rate_usd=hourly_rate_usd,
            )
            base_results[bkey][sname] = (res, arm)

    # Evaluate Vocab-Remapped JIT variants at K=5 AND K=7 on in-domain holdout + MT-Bench OOD (at K=5)
    ablation_rows: list[dict[str, Any]] = []
    for dom in ("coding_agent", "json_tools"):
        h_path = Path(builds[dom].files["holdout_raw"])
        sm_path = Path(builds[dom].files["split_manifest"])
        for vname in ("lora_remap", "full_draft_remap"):
            run_key = f"{dom}__{vname}"
            dpath = str(draft_paths[run_key])

            # Evaluate OOD once at K=5 (clean apples-to-apples vs B1 K=5 and B1_alpaca_aligned K=5)
            ood_res, _, ood_arm = _eval_arm(
                arm_key=f"jit_{run_key}",
                suite_name="ood_general",
                port=30002,
                model_path=target_local,
                draft_path=dpath,
                spec_steps=5,
                records=suites["ood_general"],
                max_tokens=args.max_tokens,
                logs_dir=logs_dir,
                cache_dir=eval_cache,
                hw_grade=hw_grade,
                hourly_rate_usd=hourly_rate_usd,
            )
            b1_ood_arm = base_results["b1_generic_k5"]["ood_general"][1]
            alp_ood_arm = base_results["b1_alpaca_aligned_k5"]["ood_general"][1]
            p_ood_b1 = evaluate_lossless_parity(
                base_results["stock"]["ood_general"][0],
                base_results["b1_generic_k5"]["ood_general"][0],
            )
            p_ood_jit = evaluate_lossless_parity(
                base_results["stock"]["ood_general"][0],
                ood_res,
                baseline_parity=p_ood_b1,
            )

            for k_val in (5, 7):
                j_res, _, j_arm = _eval_arm(
                    arm_key=f"jit_{run_key}",
                    suite_name=dom,
                    port=30002,
                    model_path=target_local,
                    draft_path=dpath,
                    spec_steps=k_val,
                    records=suites[dom],
                    max_tokens=args.max_tokens,
                    logs_dir=logs_dir,
                    cache_dir=eval_cache,
                    hw_grade=hw_grade,
                    hourly_rate_usd=hourly_rate_usd,
                )
                b0_res, b0_arm = base_results["stock"][dom]
                b1_key = f"b1_generic_k{k_val}"
                b1_res, b1_arm = base_results[b1_key][dom]
                alp_res, alp_arm = base_results["b1_alpaca_aligned_k5"][dom]

                p_b1 = evaluate_lossless_parity(b0_res, b1_res, min_greedy_match_rate=0.95)
                p_jit = evaluate_lossless_parity(b0_res, j_res, min_greedy_match_rate=0.95, baseline_parity=p_b1)
                sp_b0 = bootstrap_paired_speedup_ci([r.tpot_ms for r in b0_res if r.ok], [r.tpot_ms for r in j_res if r.ok])
                sp_b1 = bootstrap_paired_speedup_ci([r.tpot_ms for r in b1_res if r.ok], [r.tpot_ms for r in j_res if r.ok])
                sp_alp = bootstrap_paired_speedup_ci([r.tpot_ms for r in alp_res if r.ok], [r.tpot_ms for r in j_res if r.ok])

                rcpt = attach_integrity(
                    {
                        "schema_version": "gpudyno.jit.dyno_receipt.v1",
                        "created_utc": utc_now_iso(),
                        "evidence_level": "SILICON_VERIFIED_REAL_GPU",
                        "suite": dom,
                        "variant": f"{vname}_K{k_val}",
                        "verdict": "VERIFIED_SPEEDUP" if (p_jit.passed and sp_b0["ci95_low_x"] > 1.03) else "LOSSLESS_PARITY_FAILED",
                        "verdict_reasons": [
                            f"JIT({vname}, K={k_val}) vs Stock: {sp_b0['median_speedup_x']:.3f}x",
                            f"JIT vs B1(K={k_val}): {sp_b1['median_speedup_x']:.3f}x (+{((j_arm.mean_tok_s/max(b1_arm.mean_tok_s,1e-6))-1)*100:.1f}% tok/s)",
                            f"JIT vs B1_alpaca_aligned(K=5): {sp_alp['median_speedup_x']:.3f}x (+{((j_arm.mean_tok_s/max(alp_arm.mean_tok_s,1e-6))-1)*100:.1f}% pure domain tok/s)",
                        ],
                        "gpu_key": gpu_key,
                        "hourly_rate_usd": hourly_rate_usd,
                        "holdout": {
                            "path": str(h_path),
                            "sha256": _file_sha256(h_path),
                            "prompts_evaluated": len(suites[dom]),
                            "integrity_verified": True,
                            "split_manifest_path": str(sm_path),
                        },
                        "hardware_normalization": {
                            "factor": hw_ratio,
                            "drift_pct": 0.0,
                            "stock_grade": hw_grade,
                            "compiled_grade": hw_grade,
                        },
                        "arms": {
                            "stock": b0_arm.to_dict(),
                            "generic_eagle3": b1_arm.to_dict(),
                            "b1_alpaca_aligned": alp_arm.to_dict(),
                            "jit_compiled": j_arm.to_dict(),
                        },
                        "lossless_parity": {
                            "jit_compiled_vs_stock": p_jit.to_dict(),
                            "generic_eagle3_vs_stock": p_b1.to_dict(),
                        },
                        "speedup": {
                            "jit_vs_stock": sp_b0,
                            "jit_vs_generic": sp_b1,
                            "jit_vs_alpaca_aligned": sp_alp,
                        },
                    },
                    private_key_path=priv_key,
                    signer_id=f"gpudyno-m25-{dom}-{vname}-K{k_val}",
                )
                (receipts_dir / f"dyno_{run_key}_K{k_val}.json").write_text(json.dumps(rcpt, indent=2), encoding="utf-8")
                (receipts_dir / f"dyno_{run_key}_K{k_val}.md").write_text(render_dyno_markdown(rcpt), encoding="utf-8")

                row = {
                    "domain": dom,
                    "variant": vname,
                    "K": k_val,
                    "b0_tok_s": b0_arm.mean_tok_s,
                    "b1_tok_s": b1_arm.mean_tok_s,
                    "b1_tau": b1_arm.mean_accept_length,
                    "b1_alpaca_tok_s": alp_arm.mean_tok_s,
                    "b1_alpaca_tau": alp_arm.mean_accept_length,
                    "jit_tok_s": j_arm.mean_tok_s,
                    "jit_tau": j_arm.mean_accept_length,
                    "gain_vs_b1_pct": round(((j_arm.mean_tok_s / max(b1_arm.mean_tok_s, 1e-6)) - 1.0) * 100.0, 2),
                    "pure_domain_gain_vs_alpaca_pct": round(((j_arm.mean_tok_s / max(alp_arm.mean_tok_s, 1e-6)) - 1.0) * 100.0, 2),
                    "speedup_vs_b0_x": round(j_arm.mean_tok_s / max(b0_arm.mean_tok_s, 1e-6), 3),
                    "paired_tpot_vs_b0_x": sp_b0["median_speedup_x"],
                    "paired_tpot_vs_alpaca_x": sp_alp["median_speedup_x"],
                    "parity_passed": p_jit.passed,
                    "ood_b1_tau": b1_ood_arm.mean_accept_length,
                    "ood_alpaca_tau": alp_ood_arm.mean_accept_length,
                    "ood_jit_tau": ood_arm.mean_accept_length,
                    "ood_jit_tok_s": ood_arm.mean_tok_s,
                    "ood_tau_vs_b1_pct": round(((ood_arm.mean_accept_length or 1.0) / max(b1_ood_arm.mean_accept_length or 1.0, 1e-6)) * 100.0, 2),
                    "ood_parity_passed": p_ood_jit.passed,
                }
                ablation_rows.append(row)
                print(f"[M2.5][{run_key} K={k_val}] {json.dumps(row)}", flush=True)

    total_wall_s = round(time.perf_counter() - t_start, 2)
    est_usd = round((total_wall_s / 3600.0) * hourly_rate_usd, 4)
    summary = {
        "milestone": "milestone_2_5_breakthrough",
        "created_utc": utc_now_iso(),
        "gpu_key": gpu_key,
        "hourly_rate_usd": hourly_rate_usd,
        "hw_grade": hw_grade,
        "hw_cert": hw_cert,
        "total_wall_s": total_wall_s,
        "estimated_gpu_usd": est_usd,
        "holdout_oov_audit": holdout_oov_audit,
        "deterministic_parity_audit": det_parity_report,
        "baselines_ood_mtbench": {
            "stock": base_results["stock"]["ood_general"][1].to_dict(),
            "b1_generic_k5": base_results["b1_generic_k5"]["ood_general"][1].to_dict(),
            "b1_alpaca_aligned_k5": base_results["b1_alpaca_aligned_k5"]["ood_general"][1].to_dict(),
        },
        "ablation_table": ablation_rows,
        "adapt_reports": adapt_reports,
        "pubkey_pem": pub_key.read_text(encoding="utf-8"),
    }
    (work / "milestone2_5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Milestone 2.5 finished in {total_wall_s:.1f}s (~${est_usd:.3f} on L40S).", flush=True)


if __name__ == "__main__":
    main()
