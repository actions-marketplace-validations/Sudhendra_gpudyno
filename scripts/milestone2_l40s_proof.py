#!/usr/bin/env python3
"""Milestone 2: Real 3-Way Proof, LoRA vs Full-Draft Ablation, and OOD Forgetting Audit on 1x L40S.

Obeys Section 0 (Zero-Gimmicks Engineering Charter) & Hard Kill-Gate strictly:
  1. Three REAL public workloads with 100% on-policy `Qwen/Qwen3-8B` completions & 0 group/schema overlap:
       - Coding Agent: `ise-uiuc/Magicoder-OSS-Instruct-75K` (1,500 distinct coding tasks)
       - Structured JSON Tool-Use: `glaiveai/glaive-function-calling-v2` (1,500 real tool-schema requests,
         strictly grouped by tool-schema SHA-256 -> 0 schema overlap between train & holdout!)
       - General Chat OOD Control: `HuggingFaceH4/mt_bench_prompts` (all 80 real MT-Bench prompts, NEVER in train!)
     Plus 250 real `yahma/alpaca-cleaned` general chat replay samples (strictly disjoint from MT-Bench).
  2. Head-to-head ablation on identical frozen holdouts:
       - `lora` (`r=32`, `alpha=64`, `lr=2e-4`, `kl_anchor=0.15`, `replay=15%`)
       - `full_draft` (`fp32` master weights + `bf16` autocast, `lr=3e-5`, `kl_anchor=0.15`, `replay=15%`)
  3. Beats TWO baselines (`B0` Stock `Qwen/Qwen3-8B`, `B1` Generic `AngelSlim/Qwen3-8B_eagle3`) on real
     stock `sglang 1.0.0`, with Ed25519 signed dyno receipts and explicit Milestone 2 Kill-Gate verdict:
       - PASS iff on >=1 domain (target both):
           JIT >= +20% tok/s vs B1 (or >= +1.0 accept_len vs B1),
           JIT >= 2.0x vs B0,
           Lossless parity passed (output len ratio ~1.0, greedy match >= 95% / >= B1),
           AND General Chat OOD accept_len >= 95% of B1!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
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
    write_traffic_jsonl,
)
from gpudyno.jit.online_trainer import OnlineAdaptConfig, run_online_eagle3_adaptation
from gpudyno.jit.schema import ArmMetrics, TrafficRecord, stable_text_hash, utc_now_iso
from gpudyno.jit.verifier import (
    SingleRequestResult,
    _call_openai_endpoint,
    _file_sha256,
    _summarize_arm,
    scrape_endpoint_metrics,
)

CODING_SYSTEM_PROMPT = (
    "You are a senior software engineering coding agent. Solve the programming task cleanly with:\n"
    "1) A complete, runnable implementation inside a fenced code block.\n"
    "2) A concise one-line JSON summary inside ```json with keys "
    '{"language": str, "entry_point": str, "complexity": str}.'
)

JSON_TOOL_SYSTEM_PREFIX = (
    "You are a strict function-calling assistant. Given the user's request and available function "
    "definitions, respond ONLY with a JSON tool call inside <tool_call>...</tool_call> tags using "
    'schema {"name": "<function_name>", "arguments": {<args>}}, or {"name": "none", "reason": "<brief>"} '
    "if no function applies.\n\nAvailable functions:\n"
)

GENERAL_SYSTEM_PROMPT = "You are a helpful, concise, and accurate assistant."


def _fetch_hf_rows(dataset: str, config: str, split: str, max_rows: int) -> list[dict[str, Any]]:
    rows_out: list[dict[str, Any]] = []
    offset = 0
    while len(rows_out) < max_rows:
        length = min(100, max_rows - len(rows_out))
        q = urllib.parse.urlencode(
            {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
        )
        url = f"https://datasets-server.huggingface.co/rows?{q}"
        req = urllib.request.Request(url, headers={"User-Agent": "gpudyno-m2/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        batch = data.get("rows") or []
        if not batch:
            break
        for item in batch:
            row = item.get("row")
            if isinstance(row, dict):
                rows_out.append(row)
        offset += len(batch)
        if len(batch) < length:
            break
    return rows_out


def load_coding_tasks(target_count: int) -> list[dict[str, Any]]:
    """Load real open-source coding tasks from `ise-uiuc/Magicoder-OSS-Instruct-75K`."""
    raw = _fetch_hf_rows("ise-uiuc/Magicoder-OSS-Instruct-75K", "default", "train", int(target_count * 1.6))
    tasks: list[dict[str, Any]] = []
    seen_groups: set[str] = set()
    for row in raw:
        lang = str(row.get("lang") or "python").strip().lower()
        prob = str(row.get("problem") or "").strip()
        idx = row.get("index", row.get("raw_index"))
        if not prob or len(prob) < 40 or len(prob) > 1400:
            continue
        gk = stable_text_hash(f"magicoder|{lang}|{idx}|{prob[:120].lower()}")
        if gk in seen_groups:
            continue
        seen_groups.add(gk)
        tasks.append(
            {
                "task_id": f"code_{lang}_{idx}",
                "group_key": gk,
                "messages": [
                    {"role": "system", "content": CODING_SYSTEM_PROMPT},
                    {"role": "user", "content": f"[Language: {lang}]\n{prob}"},
                ],
            }
        )
        if len(tasks) >= target_count:
            break
    if len(tasks) < target_count:
        raise RuntimeError(f"Loaded only {len(tasks)}/{target_count} coding tasks from Magicoder.")
    return tasks


def load_json_tool_tasks(target_count: int) -> list[dict[str, Any]]:
    """Load real function-calling tasks from `glaiveai/glaive-function-calling-v2` grouped by tool schema."""
    raw = _fetch_hf_rows("glaiveai/glaive-function-calling-v2", "default", "train", int(target_count * 2.2))
    tasks: list[dict[str, Any]] = []
    seen_req: set[str] = set()
    for i, row in enumerate(raw):
        sys_raw = str(row.get("system") or "").strip()
        chat_raw = str(row.get("chat") or "").strip()
        if "{" not in sys_raw or "USER:" not in chat_raw:
            continue
        # Extract JSON schema block from glaive system prompt
        schema_part = sys_raw[sys_raw.find("{") :].strip()
        if len(schema_part) < 40 or len(schema_part) > 1800:
            continue
        # Extract first USER turn cleanly
        m = re.search(r"USER:\s*(.*?)(?:\n\s*ASSISTANT:|$)", chat_raw, flags=re.DOTALL)
        if not m:
            continue
        user_turn = m.group(1).strip()
        if len(user_turn) < 12 or len(user_turn) > 600:
            continue
        req_sig = stable_text_hash(schema_part + "|" + user_turn)
        if req_sig in seen_req:
            continue
        seen_req.add(req_sig)

        # CRITICAL ZERO-LEAKAGE GROUP KEY: group strictly by function schema hash so train & holdout
        # share ZERO tool/function schemas!
        schema_group_key = stable_text_hash("glaive_schema|" + " ".join(schema_part.split()))
        tasks.append(
            {
                "task_id": f"json_tool_{i:05d}",
                "group_key": schema_group_key,
                "messages": [
                    {"role": "system", "content": JSON_TOOL_SYSTEM_PREFIX + schema_part},
                    {"role": "user", "content": user_turn},
                ],
            }
        )
        if len(tasks) >= target_count:
            break
    if len(tasks) < target_count:
        raise RuntimeError(f"Loaded only {len(tasks)}/{target_count} JSON tool tasks from Glaive.")
    return tasks


def load_replay_general_tasks(target_count: int) -> list[dict[str, Any]]:
    """Load real general English chat tasks from `yahma/alpaca-cleaned` for the anti-forgetting replay buffer."""
    raw = _fetch_hf_rows("yahma/alpaca-cleaned", "default", "train", int(target_count * 1.4))
    tasks: list[dict[str, Any]] = []
    for i, row in enumerate(raw):
        inst = str(row.get("instruction") or "").strip()
        inp = str(row.get("input") or "").strip()
        if not inst or len(inst) > 700:
            continue
        user_txt = f"{inst}\n\n{inp}" if inp else inst
        tasks.append(
            {
                "task_id": f"replay_{i:05d}",
                "group_key": stable_text_hash(f"alpaca|{i}|{inst[:80]}"),
                "messages": [
                    {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
                    {"role": "user", "content": user_txt},
                ],
            }
        )
        if len(tasks) >= target_count:
            break
    return tasks


def load_ood_mtbench_records(max_count: int = 80, model_name: str = "Qwen/Qwen3-8B") -> list[TrafficRecord]:
    """Load all 80 real `HuggingFaceH4/mt_bench_prompts` (strictly OOD, NEVER in training)."""
    raw = _fetch_hf_rows("HuggingFaceH4/mt_bench_prompts", "default", "train", max_count)
    records: list[TrafficRecord] = []
    for i, row in enumerate(raw):
        turns = row.get("prompt") or []
        if not turns:
            continue
        first_turn = str(turns[0]).strip()
        cat = str(row.get("category") or "general")
        pid = row.get("prompt_id", i)
        records.append(
            TrafficRecord(
                request_id=f"mtbench_{cat}_{pid}",
                ts_utc=utc_now_iso(),
                endpoint="/v1/chat/completions",
                model=model_name,
                messages=[
                    {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
                    {"role": "user", "content": first_turn},
                ],
                completion_text="",
                group_key=stable_text_hash(f"mtbench|{pid}"),
            )
        )
    return records[:max_count]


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
    print(f"[sglang:{port}] launching draft={Path(draft_path).name if draft_path else 'NONE'}", flush=True)
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    _wait_for_health(port, proc, log_path)
    print(f"[sglang:{port}] HEALTHY", flush=True)
    return proc


def _stop_proc(proc: subprocess.Popen[Any] | None, label: str) -> None:
    if proc is None or proc.poll() is not None:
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


def _capture_on_policy_dataset(
    *,
    upstream_url: str,
    model_name: str,
    tasks: list[dict[str, Any]],
    out_jsonl: Path,
    max_tokens: int,
    concurrency: int,
    label: str,
) -> Path:
    """Capture real on-policy completions via `gpudyno jit proxy` and stamp exact zero-leakage group_keys."""
    if out_jsonl.exists():
        existing = load_traffic_jsonl(out_jsonl)
        if len(existing) >= int(len(tasks) * 0.90):
            print(f"[capture:{label}] Reusing existing {len(existing)} records at {out_jsonl}", flush=True)
            return out_jsonl

    tmp_raw = out_jsonl.with_suffix(".raw.jsonl")
    if tmp_raw.exists():
        tmp_raw.unlink()

    proxy_srv, _ = create_jit_proxy_server(
        upstream_url=upstream_url,
        output_jsonl=tmp_raw,
        host="127.0.0.1",
        port=0,
        target_model=model_name,
        gpu_key="l40s",
        dtype="bf16",
    )
    pt = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
    pt.start()
    proxy_port = proxy_srv.server_port

    # Map user message prefix -> exact domain group_key (e.g. tool schema hash or task id)
    group_lookup: dict[str, str] = {}
    for t in tasks:
        key_sig = stable_text_hash(json.dumps(t["messages"], sort_keys=True))
        group_lookup[key_sig] = t["group_key"]

    def _send_one(t: dict[str, Any]) -> bool:
        payload = {
            "model": model_name,
            "messages": t["messages"],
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
            print(f"[capture:{label}] {t['task_id']} err: {exc}", flush=True)
            return False
        finally:
            conn.close()

    t0 = time.perf_counter()
    ok = 0
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [ex.submit(_send_one, t) for t in tasks]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                if fut.result():
                    ok += 1
                if idx % 200 == 0 or idx == len(tasks):
                    print(f"[capture:{label}] {ok}/{idx} ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        proxy_srv.shutdown()

    # Stamp explicit domain group_keys onto captured records so split_traffic_leak_proof groups strictly
    # by problem ID (Coding) or function schema hash (JSON Tool-Use)
    captured = load_traffic_jsonl(tmp_raw)
    for rec in captured:
        sig = stable_text_hash(json.dumps(rec.messages, sort_keys=True))
        if sig in group_lookup:
            rec.group_key = group_lookup[sig]
    write_traffic_jsonl(captured, out_jsonl)
    if tmp_raw.exists():
        tmp_raw.unlink()
    print(f"[capture:{label}] Wrote {len(captured)} records in {time.perf_counter()-t0:.1f}s -> {out_jsonl}", flush=True)
    return out_jsonl


def _eval_arm_on_suite(
    *,
    arm_name: str,
    suite_name: str,
    port: int,
    model_path: str,
    draft_path: str | None,
    records: list[TrafficRecord],
    max_tokens: int,
    logs_dir: Path,
    cache_dir: Path | None = None,
) -> tuple[list[Any], dict[str, Any], Any]:
    """Boot a fresh stock SGLang instance for `(arm, suite)` so `/metrics` spec_accept_length has ZERO cross-suite bleed."""
    cache_path = (cache_dir / f"{arm_name}__{suite_name}.json") if cache_dir is not None else None
    if cache_path is not None and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        results = [SingleRequestResult(**r) for r in cached["results"]]
        delta = cached["delta"]
        arm_metrics = _summarize_arm(arm_name, cached["url"], results, delta, 1.09, 1.0, None)
        print(
            f"[eval][{suite_name}][{arm_name}] CACHED tok/s={arm_metrics.mean_tok_s:.2f} "
            f"p50_tpot={arm_metrics.p50_tpot_ms:.2f}ms accept_len={arm_metrics.mean_accept_length}",
            flush=True,
        )
        return results, delta, arm_metrics

    proc = None
    try:
        proc = _launch_sglang(
            model_path=model_path,
            draft_path=draft_path,
            port=port,
            log_path=logs_dir / f"sglang_{arm_name}_{suite_name}.log",
            spec_steps=5,
            mem_fraction_static=0.80,
            cuda_graph_max_bs=8,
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
        results = []
        t0 = time.perf_counter()
        for idx, rec in enumerate(records, 1):
            r = _call_openai_endpoint(
                url,
                rec,
                model_override=model_path,
                max_tokens_override=max_tokens,
                chat_template_kwargs={"enable_thinking": False},
            )
            results.append(r)
            if idx % 20 == 0 or idx == len(records):
                ok_n = sum(1 for x in results if x.ok)
                print(
                    f"[eval][{suite_name}][{arm_name}] {ok_n}/{idx} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
        m1 = scrape_endpoint_metrics(url)
        delta = extract_spec_metrics_delta(m0, m1)
        arm_metrics = _summarize_arm(arm_name, url, results, delta, 1.09, 1.0, None)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(
                    {
                        "url": url,
                        "delta": delta,
                        "results": [r.__dict__ for r in results],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        print(
            f"[eval][{suite_name}][{arm_name}] DONE tok/s={arm_metrics.mean_tok_s:.2f} "
            f"p50_tpot={arm_metrics.p50_tpot_ms:.2f}ms accept_len={arm_metrics.mean_accept_length} "
            f"accept_rate={arm_metrics.spec_accept_rate}",
            flush=True,
        )
        return results, delta, arm_metrics
    finally:
        _stop_proc(proc, f"sglang_{arm_name}_{suite_name}")


def _build_signed_suite_receipt(
    *,
    suite_name: str,
    holdout_path: Path,
    split_manifest_path: Path | None,
    stock_res: list[Any],
    stock_arm: Any,
    generic_res: list[Any],
    generic_arm: Any,
    jit_res: list[Any],
    jit_arm: Any,
    priv_key: Path,
    variant_label: str,
) -> dict[str, Any]:
    parity_jit = evaluate_lossless_parity(stock_res, jit_res, min_greedy_match_rate=0.95)
    parity_gen = evaluate_lossless_parity(stock_res, generic_res, min_greedy_match_rate=0.95)
    jit_vs_stock = bootstrap_paired_speedup_ci(
        [r.tpot_ms for r in stock_res if r.ok],
        [r.tpot_ms for r in jit_res if r.ok],
    )
    gen_vs_stock = bootstrap_paired_speedup_ci(
        [r.tpot_ms for r in stock_res if r.ok],
        [r.tpot_ms for r in generic_res if r.ok],
    )
    jit_vs_generic = bootstrap_paired_speedup_ci(
        [r.tpot_ms for r in generic_res if r.ok],
        [r.tpot_ms for r in jit_res if r.ok],
    )
    verdict = (
        "VERIFIED_SPEEDUP"
        if (parity_jit.passed and jit_vs_stock["ci95_low_x"] > 1.03)
        else ("LOSSLESS_PARITY_FAILED" if not parity_jit.passed else "NO_GAIN_ABSTAIN")
    )
    reasons = [
        f"Suite={suite_name} Variant={variant_label}",
        f"JIT vs Stock: {jit_vs_stock['median_speedup_x']:.3f}x (95% CI {jit_vs_stock['ci95_low_x']:.3f}x..{jit_vs_stock['ci95_high_x']:.3f}x)",
        f"Generic B1 vs Stock: {gen_vs_stock['median_speedup_x']:.3f}x (95% CI {gen_vs_stock['ci95_low_x']:.3f}x..{gen_vs_stock['ci95_high_x']:.3f}x)",
        f"JIT vs Generic B1: {jit_vs_generic['median_speedup_x']:.3f}x (95% CI {jit_vs_generic['ci95_low_x']:.3f}x..{jit_vs_generic['ci95_high_x']:.3f}x)",
        f"Greedy parity vs Stock: JIT={parity_jit.exact_greedy_match_rate*100:.1f}%, B1={parity_gen.exact_greedy_match_rate*100:.1f}%",
        f"Accept length: B1={generic_arm.mean_accept_length}, JIT={jit_arm.mean_accept_length}",
    ]
    return attach_integrity(
        {
            "schema_version": "gpudyno.jit.dyno_receipt.v1",
            "created_utc": utc_now_iso(),
            "evidence_level": "SILICON_VERIFIED_REAL_GPU",
            "suite": suite_name,
            "variant": variant_label,
            "verdict": verdict,
            "verdict_reasons": reasons,
            "gpu_key": "l40s",
            "hourly_rate_usd": 1.09,
            "prompts_evaluated": len(stock_res),
            "holdout": {
                "path": str(holdout_path),
                "sha256": _file_sha256(holdout_path),
                "prompts_evaluated": len(stock_res),
                "integrity_verified": True,
                "note": "Zero group/schema overlap verified against split_manifest.json."
                if split_manifest_path is not None
                else "Strictly unseen OOD General Chat (MT-Bench).",
                "split_manifest_path": str(split_manifest_path) if split_manifest_path is not None else None,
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
        signer_id=f"gpudyno-m2-{suite_name}-{variant_label}",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 2 RunPod L40S 3-Way Proof & Ablation")
    parser.add_argument("--work-dir", type=Path, default=Path("/workspace/m2_run"))
    parser.add_argument("--target-model", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--base-draft", type=str, default="AngelSlim/Qwen3-8B_eagle3")
    parser.add_argument("--domain-samples", type=int, default=1500, help="Total on-policy samples per domain (80/20 split)")
    parser.add_argument("--replay-samples", type=int, default=250, help="On-policy Alpaca general-chat replay samples")
    parser.add_argument("--eval-requests", type=int, default=60, help="Unseen holdout prompts evaluated per suite")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--ttt-steps", type=int, default=5)
    parser.add_argument("--kl-anchor", type=float, default=0.15)
    parser.add_argument("--replay-ratio", type=float, default=0.15)
    parser.add_argument("--capture-concurrency", type=int, default=16)
    parser.add_argument("--dry-check-datasets", action="store_true", help="CPU-only verification of all 4 dataset loaders")
    args = parser.parse_args()

    if args.dry_check_datasets:
        c = load_coding_tasks(20)
        j = load_json_tool_tasks(20)
        r = load_replay_general_tasks(10)
        o = load_ood_mtbench_records(20)
        print(
            f"OK dry-check: coding={len(c)} ({len({x['group_key'] for x in c})} groups), "
            f"json_tools={len(j)} ({len({x['group_key'] for x in j})} unique schemas), "
            f"replay={len(r)}, ood_mtbench={len(o)}"
        )
        return

    t_start = time.perf_counter()
    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    logs_dir = work / "logs"
    logs_dir.mkdir(exist_ok=True)
    receipts_dir = work / "receipts"
    receipts_dir.mkdir(exist_ok=True)

    from huggingface_hub import snapshot_download

    print(f"[stage 0] Downloading {args.target_model} and {args.base_draft}...", flush=True)
    target_local = snapshot_download(repo_id=args.target_model)
    draft_local = snapshot_download(repo_id=args.base_draft)

    # 1. Load all 4 real public prompt sets
    print("[stage 1] Loading real public datasets (Magicoder, Glaive, Alpaca replay, MT-Bench OOD)...", flush=True)
    coding_tasks = load_coding_tasks(args.domain_samples)
    json_tasks = load_json_tool_tasks(args.domain_samples)
    replay_tasks = load_replay_general_tasks(args.replay_samples)
    ood_records = load_ood_mtbench_records(args.eval_requests, model_name=args.target_model)
    ood_path = write_traffic_jsonl(ood_records, work / "ood_mtbench.jsonl")
    print(
        f"[stage 1] Loaded coding={len(coding_tasks)}, json_tools={len(json_tasks)} "
        f"({len({x['group_key'] for x in json_tasks})} distinct tool schemas), "
        f"replay={len(replay_tasks)}, ood_mtbench={len(ood_records)}",
        flush=True,
    )

    # 2. Capture 100% on-policy Qwen/Qwen3-8B completions through `gpudyno jit proxy`
    coding_trace = work / "coding_onpolicy.jsonl"
    json_trace = work / "json_onpolicy.jsonl"
    replay_trace = work / "replay_onpolicy.jsonl"

    need_capture = not (coding_trace.exists() and json_trace.exists() and replay_trace.exists())
    if need_capture:
        cap_proc = None
        try:
            cap_proc = _launch_sglang(
                model_path=target_local,
                port=30000,
                log_path=logs_dir / "sglang_capture.log",
                mem_fraction_static=0.80,
                cuda_graph_max_bs=16,
            )
            _capture_on_policy_dataset(
                upstream_url="http://127.0.0.1:30000",
                model_name=target_local,
                tasks=coding_tasks,
                out_jsonl=coding_trace,
                max_tokens=args.max_tokens,
                concurrency=args.capture_concurrency,
                label="coding",
            )
            _capture_on_policy_dataset(
                upstream_url="http://127.0.0.1:30000",
                model_name=target_local,
                tasks=json_tasks,
                out_jsonl=json_trace,
                max_tokens=args.max_tokens,
                concurrency=args.capture_concurrency,
                label="json_tools",
            )
            _capture_on_policy_dataset(
                upstream_url="http://127.0.0.1:30000",
                model_name=target_local,
                tasks=replay_tasks,
                out_jsonl=replay_trace,
                max_tokens=args.max_tokens,
                concurrency=args.capture_concurrency,
                label="replay",
            )
        finally:
            _stop_proc(cap_proc, "sglang_capture")

    # 3. Leak-proof 80/20 grouped splits (0 task / 0 tool-schema overlap!)
    domains = {
        "coding_agent": coding_trace,
        "json_tools": json_trace,
    }
    builds: dict[str, Any] = {}
    for dom, trace_p in domains.items():
        comp = compile_traffic_draft(
            traffic_jsonl=trace_p,
            out_dir=work / f"build_{dom}",
            target_model=args.target_model,
            engine="sglang",
            adapt_mode="lora",
            gpu_key="l40s",
            dtype="bf16",
            holdout_ratio=0.20,
            epochs=args.epochs,
            ttt_steps=args.ttt_steps,
            kl_anchor_weight=args.kl_anchor,
            generic_draft_model=args.base_draft,
        )
        assert comp.status == "WORKSPACE_READY", f"{dom} compile failed: {comp.status}"
        assert comp.split_manifest["group_overlap_count"] == 0, f"{dom} split leaked!"
        builds[dom] = comp
        print(
            f"[stage 2][{dom}] train={comp.split_manifest['train_count']} ({comp.split_manifest['train_groups']} groups) "
            f"holdout={comp.split_manifest['holdout_count']} ({comp.split_manifest['holdout_groups']} groups) "
            f"overlap=0 holdout_sha={comp.split_manifest['holdout_sha256'][:12]}",
            flush=True,
        )

    # 4. Head-to-head OnlineEAGLE3Adapter ablation (`lora` vs `full_draft`) with replay KL anchor on BOTH domains
    variants = [
        ("lora", OnlineAdaptConfig(
            adapt_mode="lora",
            lora_rank=32,
            lora_alpha=64.0,
            lora_include_lm_head=False,
            ttt_steps=args.ttt_steps,
            depth_decay=0.8,
            kl_anchor_weight=args.kl_anchor,
            learning_rate=2e-4,
            epochs=args.epochs,
            batch_size=2,
            grad_accum_steps=4,
            max_seq_len=1024,
            target_topk=64,
            replay_ratio=args.replay_ratio,
            enable_thinking=False,
            seed=42,
        )),
        ("full_draft", OnlineAdaptConfig(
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
            replay_ratio=args.replay_ratio,
            enable_thinking=False,
            seed=42,
        )),
    ]

    adapt_reports: dict[str, dict[str, Any]] = {}
    draft_paths: dict[str, Path] = {}

    for dom in ("coding_agent", "json_tools"):
        comp = builds[dom]
        cache_dir = work / f"feature_cache_{dom}"
        for vname, base_cfg in variants:
            run_key = f"{dom}__{vname}"
            out_dir = work / f"draft_{run_key}"
            rec_p = out_dir / "adapt_receipt.json"
            if (out_dir / "model.safetensors").exists() and rec_p.exists():
                print(f"[stage 3][{run_key}] Reusing existing checkpoint at {out_dir}", flush=True)
                adapt_reports[run_key] = json.loads(rec_p.read_text(encoding="utf-8"))
                draft_paths[run_key] = out_dir
                continue

            cfg = OnlineAdaptConfig(**{**base_cfg.__dict__, "cache_features_dir": str(cache_dir)})

            def _log_ep(em: Any, rk: str = run_key) -> None:
                print(
                    f"[stage 3][{rk}][ep {em.epoch}] ttt_kl={em.mean_ttt_kl:.4f} anchor_kl={em.mean_anchor_kl:.4f} "
                    f"depth_acc={[round(a, 3) for a in em.depth_top1_acc]} proxy={em.expected_accept_len_proxy:.2f} ({em.wall_s:.1f}s)",
                    flush=True,
                )

            print(f"[stage 3][{run_key}] Starting adaptation (mode={vname}, replay={args.replay_ratio}, kl_anchor={args.kl_anchor})...", flush=True)
            rep = run_online_eagle3_adaptation(
                target_model_path=target_local,
                base_draft_path=draft_local,
                train_jsonl=Path(comp.files["train_raw"]),
                replay_jsonl=replay_trace,
                out_dir=out_dir,
                config=cfg,
                dtype="bfloat16",
                progress_cb=_log_ep,
            )
            adapt_reports[run_key] = rep.to_dict()
            draft_paths[run_key] = out_dir
            vc = rep.vocab_coverage
            print(
                f"[stage 3][{run_key}] DONE in {rep.total_wall_s:.1f}s | "
                f"t2d_cov={vc['t2d_token_coverage']*100:.2f}% oov={vc['oov_token_rate']*100:.2f}%",
                flush=True,
            )

    # 5. Real stock SGLang evaluation across all 3 suites (fresh SGLang boot per suite -> zero gauge bleed!)
    priv_key, pub_key = generate_ed25519_keypair(work / "m2_ed25519.pem")

    suite_records = {
        "coding_agent": [r for r in load_traffic_jsonl(Path(builds["coding_agent"].files["holdout_raw"])) if r.messages][: args.eval_requests],
        "json_tools": [r for r in load_traffic_jsonl(Path(builds["json_tools"].files["holdout_raw"])) if r.messages][: args.eval_requests],
        "ood_general": ood_records[: args.eval_requests],
    }
    suite_paths = {
        "coding_agent": (Path(builds["coding_agent"].files["holdout_raw"]), Path(builds["coding_agent"].files["split_manifest"])),
        "json_tools": (Path(builds["json_tools"].files["holdout_raw"]), Path(builds["json_tools"].files["split_manifest"])),
        "ood_general": (ood_path, None),
    }

    # Evaluate B0 (Stock) and B1 (Generic EAGLE-3) across all 3 suites
    eval_cache_dir = work / "eval_cache"
    baselines: dict[str, dict[str, tuple[list[Any], Any]]] = {"stock": {}, "generic_eagle3": {}}
    for suite_name, recs in suite_records.items():
        s_res, _, s_arm = _eval_arm_on_suite(
            arm_name="stock",
            suite_name=suite_name,
            port=30000,
            model_path=target_local,
            draft_path=None,
            records=recs,
            max_tokens=args.max_tokens,
            logs_dir=logs_dir,
            cache_dir=eval_cache_dir,
        )
        baselines["stock"][suite_name] = (s_res, s_arm)

        g_res, _, g_arm = _eval_arm_on_suite(
            arm_name="generic_eagle3",
            suite_name=suite_name,
            port=30001,
            model_path=target_local,
            draft_path=draft_local,
            records=recs,
            max_tokens=args.max_tokens,
            logs_dir=logs_dir,
            cache_dir=eval_cache_dir,
        )
        baselines["generic_eagle3"][suite_name] = (g_res, g_arm)

    # Evaluate every compiled JIT variant on its OWN in-domain holdout AND on unseen MT-Bench OOD!
    all_receipts: dict[str, dict[str, Any]] = {}
    kill_gate_rows: list[dict[str, Any]] = []

    for dom in ("coding_agent", "json_tools"):
        for vname in ("lora", "full_draft"):
            run_key = f"{dom}__{vname}"
            dpath = str(draft_paths[run_key])

            # 5a. In-domain unseen holdout
            j_dom_res, _, j_dom_arm = _eval_arm_on_suite(
                arm_name=f"jit_{vname}",
                suite_name=dom,
                port=30002,
                model_path=target_local,
                draft_path=dpath,
                records=suite_records[dom],
                max_tokens=args.max_tokens,
                logs_dir=logs_dir,
                cache_dir=eval_cache_dir,
            )
            h_path, sm_path = suite_paths[dom]
            dom_receipt = _build_signed_suite_receipt(
                suite_name=dom,
                holdout_path=h_path,
                split_manifest_path=sm_path,
                stock_res=baselines["stock"][dom][0],
                stock_arm=baselines["stock"][dom][1],
                generic_res=baselines["generic_eagle3"][dom][0],
                generic_arm=baselines["generic_eagle3"][dom][1],
                jit_res=j_dom_res,
                jit_arm=j_dom_arm,
                priv_key=priv_key,
                variant_label=vname,
            )
            all_receipts[f"{run_key}__in_domain"] = dom_receipt
            (receipts_dir / f"dyno_{run_key}_in_domain.json").write_text(json.dumps(dom_receipt, indent=2), encoding="utf-8")
            (receipts_dir / f"dyno_{run_key}_in_domain.md").write_text(render_dyno_markdown(dom_receipt), encoding="utf-8")

            # 5b. Unseen General Chat OOD forgetting audit (MT-Bench)
            j_ood_res, _, j_ood_arm = _eval_arm_on_suite(
                arm_name=f"jit_{run_key}",
                suite_name="ood_general",
                port=30002,
                model_path=target_local,
                draft_path=dpath,
                records=suite_records["ood_general"],
                max_tokens=args.max_tokens,
                logs_dir=logs_dir,
                cache_dir=eval_cache_dir,
            )
            ood_receipt = _build_signed_suite_receipt(
                suite_name="ood_general",
                holdout_path=ood_path,
                split_manifest_path=None,
                stock_res=baselines["stock"]["ood_general"][0],
                stock_arm=baselines["stock"]["ood_general"][1],
                generic_res=baselines["generic_eagle3"]["ood_general"][0],
                generic_arm=baselines["generic_eagle3"]["ood_general"][1],
                jit_res=j_ood_res,
                jit_arm=j_ood_arm,
                priv_key=priv_key,
                variant_label=run_key,
            )
            all_receipts[f"{run_key}__ood"] = ood_receipt
            (receipts_dir / f"dyno_{run_key}_ood.json").write_text(json.dumps(ood_receipt, indent=2), encoding="utf-8")

            # Evaluate Milestone 2 HARD KILL-GATE criteria for this variant
            b0_toks = dom_receipt["arms"]["stock"]["mean_tok_s"]
            b1_toks = dom_receipt["arms"]["generic_eagle3"]["mean_tok_s"]
            jit_toks = dom_receipt["arms"]["jit_compiled"]["mean_tok_s"]
            b1_tau = dom_receipt["arms"]["generic_eagle3"]["mean_accept_length"] or 1.0
            jit_tau = dom_receipt["arms"]["jit_compiled"]["mean_accept_length"] or 1.0
            ood_b1_tau = ood_receipt["arms"]["generic_eagle3"]["mean_accept_length"] or 1.0
            ood_jit_tau = ood_receipt["arms"]["jit_compiled"]["mean_accept_length"] or 1.0
            ood_b1_toks = ood_receipt["arms"]["generic_eagle3"]["mean_tok_s"]
            ood_jit_toks = ood_receipt["arms"]["jit_compiled"]["mean_tok_s"]

            toks_gain_vs_b1_pct = ((jit_toks / max(b1_toks, 1e-6)) - 1.0) * 100.0
            tau_delta_vs_b1 = jit_tau - b1_tau
            speedup_vs_b0 = jit_toks / max(b0_toks, 1e-6)
            ood_tau_retention = ood_jit_tau / max(ood_b1_tau, 1e-6)
            ood_toks_retention = ood_jit_toks / max(ood_b1_toks, 1e-6)
            parity_ok = bool(dom_receipt["lossless_parity"]["jit_compiled_vs_stock"]["passed"])
            ood_parity_ok = bool(ood_receipt["lossless_parity"]["jit_compiled_vs_stock"]["passed"])

            passes_b1_gain = (toks_gain_vs_b1_pct >= 20.0) or (tau_delta_vs_b1 >= 1.0)
            passes_b0_gain = speedup_vs_b0 >= 2.0
            passes_ood = ood_tau_retention >= 0.95
            gate_passed = passes_b1_gain and passes_b0_gain and parity_ok and ood_parity_ok and passes_ood

            row = {
                "domain": dom,
                "variant": vname,
                "train_wall_s": adapt_reports[run_key]["total_wall_s"],
                "t2d_oov_pct": round(adapt_reports[run_key]["vocab_coverage"]["oov_token_rate"] * 100.0, 2),
                "b0_tok_s": b0_toks,
                "b1_tok_s": b1_toks,
                "jit_tok_s": jit_toks,
                "tok_s_gain_vs_b1_pct": round(toks_gain_vs_b1_pct, 2),
                "speedup_vs_b0_x": round(speedup_vs_b0, 3),
                "paired_tpot_vs_b0_x": dom_receipt["speedup"]["jit_vs_stock"]["median_speedup_x"],
                "paired_tpot_vs_b1_x": dom_receipt["speedup"]["jit_vs_generic"]["median_speedup_x"],
                "b1_accept_len": b1_tau,
                "jit_accept_len": jit_tau,
                "accept_len_delta": round(tau_delta_vs_b1, 3),
                "greedy_match_jit_pct": round(dom_receipt["lossless_parity"]["jit_compiled_vs_stock"]["exact_greedy_match_rate"] * 100.0, 2),
                "greedy_match_b1_pct": round(dom_receipt["lossless_parity"]["generic_eagle3_vs_stock"]["exact_greedy_match_rate"] * 100.0, 2),
                "ood_b1_accept_len": ood_b1_tau,
                "ood_jit_accept_len": ood_jit_tau,
                "ood_tau_retention_pct": round(ood_tau_retention * 100.0, 2),
                "ood_toks_retention_pct": round(ood_toks_retention * 100.0, 2),
                "gate_passed": gate_passed,
            }
            kill_gate_rows.append(row)
            print(f"[KILL-GATE][{run_key}] {json.dumps(row)}", flush=True)

    total_wall_s = round(time.perf_counter() - t_start, 2)
    est_usd = round((total_wall_s / 3600.0) * 1.09, 4)
    overall_pass = any(r["gate_passed"] for r in kill_gate_rows)
    both_domains_pass = (
        any(r["gate_passed"] and r["domain"] == "coding_agent" for r in kill_gate_rows)
        and any(r["gate_passed"] and r["domain"] == "json_tools" for r in kill_gate_rows)
    )

    summary = {
        "milestone": "milestone_2_l40s_3way_proof",
        "created_utc": utc_now_iso(),
        "target_model": args.target_model,
        "base_draft": args.base_draft,
        "total_wall_s": total_wall_s,
        "estimated_l40s_usd": est_usd,
        "kill_gate_passed_any_domain": overall_pass,
        "kill_gate_passed_both_domains": both_domains_pass,
        "kill_gate_table": kill_gate_rows,
        "adapt_reports": adapt_reports,
        "pubkey_pem": pub_key.read_text(encoding="utf-8"),
    }
    (work / "milestone2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[DONE] Milestone 2 finished in {total_wall_s:.1f}s (~${est_usd:.3f} on L40S) | "
        f"kill_gate_any={overall_pass} kill_gate_both={both_domains_pass}",
        flush=True,
    )


if __name__ == "__main__":
    main()
