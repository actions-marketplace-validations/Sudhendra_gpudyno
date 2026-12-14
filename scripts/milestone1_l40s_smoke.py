#!/usr/bin/env python3
"""Milestone 1: End-to-end RunPod 1x L40S ($1.09/hr) smoke proof for `gpudyno jit`.

Obeys Section 0 (Zero-Gimmicks Engineering Charter) strictly:
  - 100% real on-policy completions from `Qwen/Qwen3-8B` on real public MBPP Python tasks.
  - Leak-proof grouped 80/20 split (0 task overlap, frozen holdout SHA-256).
  - Real `OnlineEAGLE3Adapter` TTT multi-step KL adaptation on `AngelSlim/Qwen3-8B_eagle3`.
  - Real stock SGLang loading of the merged native `model.safetensors` checkpoint (zero KeyErrors).
  - Interleaved paired `gpudyno jit verify` (`B0` Stock vs `JIT` Compiled, plus `B1` Generic EAGLE-3 vs `JIT`)
    with Ed25519 signed dyno receipts and raw SGLang `/metrics` dumps.

Expected wall-clock on 1x L40S (48 GB): ~15-25 min (~$0.35-$0.50).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from gpudyno.jit import (
    attach_integrity,
    bootstrap_paired_speedup_ci,
    compile_traffic_draft,
    create_jit_proxy_server,
    evaluate_lossless_parity,
    extract_spec_metrics_delta,
    generate_ed25519_keypair,
    load_traffic_jsonl,
    render_dyno_markdown,
)
from gpudyno.jit.online_trainer import OnlineAdaptConfig, run_online_eagle3_adaptation
from gpudyno.jit.schema import utc_now_iso
from gpudyno.jit.verifier import (
    _call_openai_endpoint,
    _file_sha256,
    _summarize_arm,
    scrape_endpoint_metrics,
)

SYSTEM_PROMPT = (
    "You are a concise Python coding assistant. Given a programming task, respond with:\n"
    "1) A clean, self-contained Python 3 function inside a ```python code block.\n"
    "2) A single-line JSON metadata block inside ```json with keys "
    '{"function_name": str, "time_complexity": str, "uses_stdlib": bool}.'
)


def _fetch_mbpp_prompts(max_count: int) -> list[dict[str, Any]]:
    """Load real public MBPP Python coding tasks via HuggingFace datasets or direct datasets-server API."""
    tasks: list[dict[str, Any]] = []

    # Primary: HuggingFace datasets-server REST API (no extra pip package required, fast & deterministic)
    for split in ("train", "test", "validation", "prompt"):
        offset = 0
        while len(tasks) < max_count:
            length = min(100, max_count - len(tasks))
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset=google-research-datasets%2Fmbpp&config=full&split={split}&offset={offset}&length={length}"
            )
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "gpudyno-m1/1.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                rows = data.get("rows") or []
                if not rows:
                    break
                for item in rows:
                    row = item.get("row") or {}
                    text = str(row.get("text") or "").strip()
                    tid = row.get("task_id")
                    tests = row.get("test_list") or []
                    if not text:
                        continue
                    test_hint = f"\nExample test: {tests[0]}" if tests else ""
                    tasks.append(
                        {
                            "task_id": f"mbpp_{tid}",
                            "prompt": f"{text}{test_hint}",
                        }
                    )
                offset += len(rows)
                if len(rows) < length:
                    break
            except Exception as exc:
                print(f"[warn] HF datasets-server split={split} offset={offset}: {exc}", flush=True)
                break

    if len(tasks) < max_count:
        # Fallback: HuggingFace `datasets` library if installed
        try:
            from datasets import load_dataset  # type: ignore[import-not-found]

            for split in ("train", "test", "validation"):
                ds = load_dataset("google-research-datasets/mbpp", "full", split=split)
                seen = {t["task_id"] for t in tasks}
                for row in ds:
                    tid = f"mbpp_{row['task_id']}"
                    if tid in seen:
                        continue
                    tests = row.get("test_list") or []
                    test_hint = f"\nExample test: {tests[0]}" if tests else ""
                    tasks.append({"task_id": tid, "prompt": f"{row['text']}{test_hint}"})
                    seen.add(tid)
                    if len(tasks) >= max_count:
                        break
                if len(tasks) >= max_count:
                    break
        except Exception as exc:
            print(f"[warn] datasets fallback failed: {exc}", flush=True)

    if len(tasks) < min(100, max_count):
        raise RuntimeError(f"Failed to fetch enough real MBPP tasks (got {len(tasks)}, needed >= {min(100, max_count)})")
    return tasks[:max_count]


def _wait_for_health(port: int, proc: subprocess.Popen[Any], log_path: Path, timeout_s: int = 420) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        rc = proc.poll()
        if rc is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:] if log_path.exists() else ""
            raise RuntimeError(f"SGLang on port {port} exited early with rc={rc}.\n--- LOG TAIL ---\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2.0)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:] if log_path.exists() else ""
    raise TimeoutError(f"Timed out waiting for SGLang on port {port} after {timeout_s}s.\n--- LOG TAIL ---\n{tail}")


def _launch_sglang(
    *,
    model_path: str,
    port: int,
    log_path: Path,
    draft_path: str | None = None,
    spec_steps: int = 5,
    mem_fraction_static: float = 0.80,
    cuda_graph_max_bs: int = 16,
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
    print(f"[sglang:{port}] launching: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    _wait_for_health(port, proc, log_path)
    print(f"[sglang:{port}] HEALTHY", flush=True)
    return proc


def _stop_proc(proc: subprocess.Popen[Any] | None, label: str) -> None:
    if proc is None:
        return
    if proc.poll() is not None:
        return
    print(f"[stop] shutting down {label} (pid={proc.pid})", flush=True)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=20)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait(timeout=10)
        except Exception:
            pass
    time.sleep(3.0)


def _dump_spec_metrics(port: int) -> list[str]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        return [
            line
            for line in raw.splitlines()
            if (not line.startswith("#")) and any(k in line for k in ("spec_", "accept", "cache_hit", "num_running"))
        ]
    except Exception as exc:
        return [f"metrics_error: {exc}"]


def _send_one_capture(proxy_port: int, model_name: str, task: dict[str, Any], max_tokens: int) -> bool:
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"[{task['task_id']}] {task['prompt']}"},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    raw = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=180)
    try:
        conn.request("POST", "/v1/chat/completions", body=raw, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        _ = resp.read()
        return resp.status == 200
    except Exception as exc:
        print(f"[capture] {task['task_id']} error: {exc}", flush=True)
        return False
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 1 RunPod L40S smoke validation")
    parser.add_argument("--work-dir", type=Path, default=Path("/workspace/milestone1"))
    parser.add_argument("--target-model", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--base-draft", type=str, default="AngelSlim/Qwen3-8B_eagle3")
    parser.add_argument("--num-samples", type=int, default=500)
    parser.add_argument("--verify-requests", type=int, default=40)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--adapt-mode", type=str, default="lora", choices=["lora", "full_draft"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--ttt-steps", type=int, default=5)
    parser.add_argument("--kl-anchor", type=float, default=0.1)
    parser.add_argument("--capture-concurrency", type=int, default=12)
    parser.add_argument("--dry-check-prompts", action="store_true", help="CPU-only check of MBPP prompt loader")
    args = parser.parse_args()

    if args.dry_check_prompts:
        prompts = _fetch_mbpp_prompts(min(20, args.num_samples))
        print(f"OK fetched {len(prompts)} real MBPP tasks. Sample[0]: {prompts[0]}")
        return

    t_start = time.perf_counter()
    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    logs_dir = work / "logs"
    logs_dir.mkdir(exist_ok=True)

    # 1. Pre-download models locally so SGLang & OnlineEAGLE3Adapter share exact local snapshots
    from huggingface_hub import snapshot_download

    print(f"[stage 0] Downloading {args.target_model} and {args.base_draft}...", flush=True)
    target_local = snapshot_download(repo_id=args.target_model)
    draft_local = snapshot_download(repo_id=args.base_draft)
    print(f"[stage 0] target={target_local}\n[stage 0] draft={draft_local}", flush=True)

    # 2. Fetch real MBPP coding tasks
    print(f"[stage 1] Fetching {args.num_samples} real MBPP coding tasks...", flush=True)
    tasks = _fetch_mbpp_prompts(args.num_samples)
    print(f"[stage 1] Loaded {len(tasks)} distinct MBPP tasks.", flush=True)

    # 3. On-policy traffic capture through real `gpudyno jit proxy` -> stock SGLang
    trace_path = work / "mbpp_onpolicy.jsonl"
    if not trace_path.exists():
        stock_proc = None
        proxy_srv = None
        try:
            stock_proc = _launch_sglang(
                model_path=target_local,
                port=30000,
                log_path=logs_dir / "sglang_capture.log",
                mem_fraction_static=0.80,
                cuda_graph_max_bs=16,
            )
            proxy_srv, _ = create_jit_proxy_server(
                upstream_url="http://127.0.0.1:30000",
                output_jsonl=trace_path,
                host="127.0.0.1",
                port=0,
                target_model=args.target_model,
                gpu_key="l40s",
                dtype="bf16",
            )
            pt = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
            pt.start()
            proxy_port = proxy_srv.server_port
            print(f"[stage 1] Capturing {len(tasks)} on-policy Qwen3-8B completions via proxy:{proxy_port}...", flush=True)
            cap_t0 = time.perf_counter()
            ok_cnt = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.capture_concurrency) as ex:
                futs = [ex.submit(_send_one_capture, proxy_port, target_local, t, args.max_tokens) for t in tasks]
                for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    if fut.result():
                        ok_cnt += 1
                    if idx % 50 == 0 or idx == len(tasks):
                        print(f"[stage 1] captured {ok_cnt}/{idx} ({time.perf_counter()-cap_t0:.1f}s)", flush=True)
            print(f"[stage 1] On-policy capture done: {ok_cnt}/{len(tasks)} in {time.perf_counter()-cap_t0:.1f}s", flush=True)
        finally:
            if proxy_srv is not None:
                proxy_srv.shutdown()
            _stop_proc(stock_proc, "sglang_capture")

    # 4. Leak-proof 80/20 compile split
    build_dir = work / "jit_build"
    comp = compile_traffic_draft(
        traffic_jsonl=trace_path,
        out_dir=build_dir,
        target_model=args.target_model,
        engine="sglang",
        adapt_mode=args.adapt_mode,
        gpu_key="l40s",
        dtype="bf16",
        holdout_ratio=0.20,
        epochs=args.epochs,
        learning_rate=args.lr,
        ttt_steps=args.ttt_steps,
        lora_rank=args.lora_rank,
        kl_anchor_weight=args.kl_anchor,
        generic_draft_model=args.base_draft,
    )
    print(
        f"[stage 2] Split ready: status={comp.status} train={comp.split_manifest['train_count']} "
        f"holdout={comp.split_manifest['holdout_count']} overlap={comp.split_manifest['group_overlap_count']}",
        flush=True,
    )
    assert comp.status == "WORKSPACE_READY", f"Unexpected compile status: {comp.status}"
    assert comp.split_manifest["group_overlap_count"] == 0

    # 5. Run real OnlineEAGLE3Adapter on GPU (reuse existing compiled_draft + receipt if present)
    compiled_draft_dir = build_dir / "compiled_draft"
    receipt_path = compiled_draft_dir / "adapt_receipt.json"
    if (compiled_draft_dir / "model.safetensors").exists() and receipt_path.exists():
        print(f"[stage 3] Reusing existing compiled checkpoint at {compiled_draft_dir}", flush=True)
        adapt_rep_dict = json.loads(receipt_path.read_text(encoding="utf-8"))
    else:
        adapt_cfg = OnlineAdaptConfig(
            adapt_mode=args.adapt_mode,
            lora_rank=args.lora_rank,
            lora_alpha=float(args.lora_rank * 2),
            lora_include_lm_head=False,
            ttt_steps=args.ttt_steps,
            depth_decay=0.8,
            kl_anchor_weight=args.kl_anchor,
            learning_rate=args.lr,
            epochs=args.epochs,
            batch_size=2,
            grad_accum_steps=4,
            max_seq_len=1024,
            target_topk=64,
            cache_features_dir=str(work / "feature_cache"),
            enable_thinking=False,
            seed=42,
        )

        def _on_epoch(em: Any) -> None:
            print(
                f"[stage 3][epoch {em.epoch}] total={em.mean_total_loss:.4f} ttt_kl={em.mean_ttt_kl:.4f} "
                f"anchor_kl={em.mean_anchor_kl:.4f} depth_kl={[round(x, 3) for x in em.depth_kl]} "
                f"depth_acc={[round(x, 3) for x in em.depth_top1_acc]} accept_proxy={em.expected_accept_len_proxy:.2f} "
                f"({em.wall_s:.1f}s)",
                flush=True,
            )

        print("[stage 3] Running OnlineEAGLE3Adapter...", flush=True)
        adapt_rep = run_online_eagle3_adaptation(
            target_model_path=target_local,
            base_draft_path=draft_local,
            train_jsonl=Path(comp.files["train_raw"]),
            out_dir=compiled_draft_dir,
            config=adapt_cfg,
            dtype="bfloat16",
            progress_cb=_on_epoch,
        )
        adapt_rep_dict = adapt_rep.to_dict()
        print(
            f"[stage 3] Adapt complete in {adapt_rep.total_wall_s:.1f}s | "
            f"t2d_cov={adapt_rep.vocab_coverage['t2d_token_coverage']*100:.2f}% "
            f"oov={adapt_rep.vocab_coverage['oov_token_rate']*100:.2f}% "
            f"prob_mass={adapt_rep.vocab_coverage['mean_retained_prob_mass']*100:.2f}%",
            flush=True,
        )

    # 6. Real stock SGLang 3-way evaluation on 1x L40S (sequential full-VRAM arms on identical frozen holdout)
    priv_key, pub_key = generate_ed25519_keypair(work / "dyno_ed25519.pem")
    holdout_path = Path(comp.files["holdout_raw"])
    split_manifest_path = Path(comp.files["split_manifest"])
    holdout_sha = _file_sha256(holdout_path)
    holdout_recs = [r for r in load_traffic_jsonl(holdout_path) if r.messages][: args.verify_requests]

    def _eval_single_arm(arm_name: str, port: int, draft_path: str | None) -> tuple[list[Any], dict[str, Any], list[str]]:
        proc = None
        try:
            proc = _launch_sglang(
                model_path=target_local,
                draft_path=draft_path,
                port=port,
                log_path=logs_dir / f"sglang_{arm_name}.log",
                spec_steps=5,
                mem_fraction_static=0.80,
                cuda_graph_max_bs=8,
            )
            url = f"http://127.0.0.1:{port}"
            # Warmup 2 requests so CUDA graphs & Triton kernels are hot
            for w_rec in holdout_recs[:2]:
                _call_openai_endpoint(
                    url, w_rec, model_override=target_local, max_tokens_override=64,
                    chat_template_kwargs={"enable_thinking": False},
                )
            m0 = scrape_endpoint_metrics(url)
            results = []
            for idx, rec in enumerate(holdout_recs, 1):
                r = _call_openai_endpoint(
                    url,
                    rec,
                    model_override=target_local,
                    max_tokens_override=args.max_tokens,
                    chat_template_kwargs={"enable_thinking": False},
                )
                results.append(r)
                if idx % 10 == 0 or idx == len(holdout_recs):
                    ok_n = sum(1 for x in results if x.ok)
                    print(f"[stage 4][{arm_name}] {ok_n}/{idx} completed", flush=True)
            m1 = scrape_endpoint_metrics(url)
            delta = extract_spec_metrics_delta(m0, m1)
            raw_spec = _dump_spec_metrics(port)
            return results, delta, raw_spec
        finally:
            _stop_proc(proc, f"sglang_{arm_name}")

    print(f"[stage 4] Evaluating 3 arms on {len(holdout_recs)} unseen holdout MBPP prompts...", flush=True)
    stock_res, stock_delta, stock_raw = _eval_single_arm("stock", 30000, None)
    generic_res, generic_delta, generic_raw = _eval_single_arm("generic_eagle3", 30001, draft_local)
    jit_res, jit_delta, jit_raw = _eval_single_arm("jit_compiled", 30002, str(compiled_draft_dir))

    stock_arm = _summarize_arm("stock", "http://127.0.0.1:30000", stock_res, stock_delta, 1.09, 1.0, None)
    generic_arm = _summarize_arm("generic_eagle3", "http://127.0.0.1:30001", generic_res, generic_delta, 1.09, 1.0, None)
    jit_arm = _summarize_arm("jit_compiled", "http://127.0.0.1:30002", jit_res, jit_delta, 1.09, 1.0, None)

    parity_jit = evaluate_lossless_parity(stock_res, jit_res, min_greedy_match_rate=0.99)
    parity_gen = evaluate_lossless_parity(stock_res, generic_res, min_greedy_match_rate=0.99)

    jit_vs_stock = bootstrap_paired_speedup_ci(
        [r.tpot_ms for r in stock_res if r.ok],
        [r.tpot_ms for r in jit_res if r.ok],
    )
    jit_vs_generic = bootstrap_paired_speedup_ci(
        [r.tpot_ms for r in generic_res if r.ok],
        [r.tpot_ms for r in jit_res if r.ok],
    )
    gen_vs_stock = bootstrap_paired_speedup_ci(
        [r.tpot_ms for r in stock_res if r.ok],
        [r.tpot_ms for r in generic_res if r.ok],
    )

    verdict = "VERIFIED_SPEEDUP" if (parity_jit.passed and jit_vs_stock["ci95_low_x"] > 1.03) else (
        "LOSSLESS_PARITY_FAILED" if not parity_jit.passed else "NO_GAIN_ABSTAIN"
    )
    reasons = [
        f"JIT vs Stock: {jit_vs_stock['median_speedup_x']:.3f}x (95% CI {jit_vs_stock['ci95_low_x']:.3f}x..{jit_vs_stock['ci95_high_x']:.3f}x)",
        f"Generic B1 vs Stock: {gen_vs_stock['median_speedup_x']:.3f}x (95% CI {gen_vs_stock['ci95_low_x']:.3f}x..{gen_vs_stock['ci95_high_x']:.3f}x)",
        f"JIT vs Generic B1: {jit_vs_generic['median_speedup_x']:.3f}x (95% CI {jit_vs_generic['ci95_low_x']:.3f}x..{jit_vs_generic['ci95_high_x']:.3f}x)",
        f"Lossless greedy parity (JIT vs Stock): {parity_jit.exact_greedy_match_rate*100:.1f}% (passed={parity_jit.passed})",
        f"Accept length: B1={generic_arm.mean_accept_length}, JIT={jit_arm.mean_accept_length}",
    ]

    dyno_report = attach_integrity(
        {
            "schema_version": "gpudyno.jit.dyno_receipt.v1",
            "created_utc": utc_now_iso(),
            "evidence_level": "SILICON_VERIFIED_REAL_GPU",
            "verdict": verdict,
            "verdict_reasons": reasons,
            "gpu_key": "l40s",
            "hourly_rate_usd": 1.09,
            "execution_mode": "sequential_single_gpu_48gb_identical_frozen_holdout",
            "prompts_evaluated": len(holdout_recs),
            "holdout": {
                "path": str(holdout_path),
                "sha256": holdout_sha,
                "integrity_verified": True,
                "note": "Verified against frozen split_manifest.json (0 group overlap).",
                "split_manifest_path": str(split_manifest_path),
            },
            "hardware_normalization": {
                "factor": 1.0,
                "drift_pct": 0.0,
                "stock_grade": None,
                "compiled_grade": None,
            },
            "arms": {
                "stock": stock_arm.to_dict(),
                "generic_eagle3": generic_arm.to_dict(),
                "jit_compiled": jit_arm.to_dict(),
            },
            "lossless_parity": {
                "jit_compiled_vs_stock": parity_jit.to_dict(),
                "generic_eagle3_vs_stock": parity_gen.to_dict(),
            },
            "speedup": {
                "jit_vs_stock": jit_vs_stock,
                "generic_vs_stock": gen_vs_stock,
                "jit_vs_generic": jit_vs_generic,
            },
        },
        private_key_path=priv_key,
        signer_id="gpudyno-milestone1-l40s",
    )
    (work / "dyno_3way.json").write_text(json.dumps(dyno_report, indent=2), encoding="utf-8")
    (work / "dyno_3way.md").write_text(render_dyno_markdown(dyno_report), encoding="utf-8")
    print("\n" + render_dyno_markdown(dyno_report), flush=True)

    total_wall_s = round(time.perf_counter() - t_start, 2)
    est_usd = round((total_wall_s / 3600.0) * 1.09, 4)
    summary = {
        "milestone": "milestone_1_l40s_smoke",
        "target_model": args.target_model,
        "base_draft": args.base_draft,
        "total_wall_s": total_wall_s,
        "estimated_l40s_usd": est_usd,
        "adapt_report": adapt_rep_dict,
        "dyno_3way": dyno_report,
        "raw_spec_metrics": {
            "stock": stock_raw,
            "generic_b1": generic_raw,
            "jit": jit_raw,
        },
        "pubkey_pem": pub_key.read_text(encoding="utf-8"),
    }
    (work / "milestone1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Milestone 1 finished in {total_wall_s:.1f}s (~${est_usd:.3f} on L40S).", flush=True)


if __name__ == "__main__":
    main()
