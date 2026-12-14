"""End-to-end tests for the gpudyno LLM JIT Compiler (`gpudyno jit`).

Covers:
  - Canonical SHA-256 + Ed25519 detached signing and tamper detection
  - PII/secret redaction and traffic readiness analysis
  - Leak-proof prefix/session-grouped 80/20 splits + scaling-law slices + SpecForge/Speculators export
  - Pre-flight VRAM OOM gate
  - SGLang & vLLM Prometheus `/metrics` acceptance-length scraping
  - Gate 1 (Null A/A abstention) and Gate 2 (anti-cheat truncation, greedy mismatch, logprob KL, holdout tamper, SLA breach)
  - Live loopback `gpudyno jit proxy` (streaming SSE + non-streaming) -> `compile` -> 3-way `verify`
"""

from __future__ import annotations

import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from gpudyno.jit import (
    analyze_traffic_jsonl,
    attach_integrity,
    bootstrap_paired_speedup_ci,
    compile_traffic_draft,
    create_jit_proxy_server,
    evaluate_lossless_parity,
    extract_spec_metrics_delta,
    generate_ed25519_keypair,
    generate_synthetic_domain_trace,
    load_traffic_jsonl,
    redact_text,
    render_dyno_markdown,
    split_traffic_leak_proof,
    verify_jit_endpoints,
    verify_receipt_integrity,
)
from gpudyno.jit.verifier import SingleRequestResult, _parse_prometheus_metrics


def test_ed25519_signing_and_tamper_detection(tmp_path: Path):
    priv_p, pub_p = generate_ed25519_keypair(tmp_path / "key.pem")
    assert priv_p.exists() and pub_p.exists()

    receipt = {"verdict": "VERIFIED_SPEEDUP", "median_speedup_x": 3.12, "gpu": "h200"}
    signed = attach_integrity(receipt, private_key_path=priv_p, signer_id="dyno-test-signer")
    assert signed["integrity"]["signing_mode"] == "ed25519"

    pub_pem = pub_p.read_text(encoding="utf-8")
    ok = verify_receipt_integrity(signed, expected_public_key_pem=pub_pem)
    assert ok["digest_valid"] is True
    assert ok["ed25519_signature_valid"] is True
    assert ok["trusted_key_match"] is True

    # Tampering a single field must invalidate BOTH digest and Ed25519 signature
    tampered = json.loads(json.dumps(signed))
    tampered["median_speedup_x"] = 9.99
    bad = verify_receipt_integrity(tampered, expected_public_key_pem=pub_pem)
    assert bad["digest_valid"] is False
    assert bad["ed25519_signature_valid"] is False

    # Wrong expected public key must fail verification
    _, other_pub_p = generate_ed25519_keypair(tmp_path / "other.pem")
    wrong_key = verify_receipt_integrity(signed, expected_public_key_pem=other_pub_p.read_text(encoding="utf-8"))
    assert wrong_key["ed25519_signature_valid"] is False
    assert wrong_key["trusted_key_match"] is False


def test_redaction_and_traffic_analysis(tmp_path: Path):
    raw = "Contact alice@corp.io or 555-123-4567 with Bearer eyJhbGciOiJIUzI1NiJ9.abcdef123456 and sk-proj_1234567890abcdef1234"
    red = redact_text(raw)
    assert "alice@corp.io" not in red
    assert "555-123-4567" not in red
    assert "sk-proj_" not in red
    assert "eyJhbGci" not in red

    trace_path = generate_synthetic_domain_trace(tmp_path / "coding.jsonl", domain="coding_agent", count=100)
    analysis = analyze_traffic_jsonl(trace_path, target_model="llama-3.3-70b", gpu_key="h200", dtype="fp8")
    assert analysis.valid_requests == 100
    assert analysis.draft_fits_vram is True
    assert analysis.regime == "HBM_DECODE_SWEET_SPOT"
    assert analysis.output_trigram_predictability > 0.50
    assert analysis.json_or_code_ratio > 0.90
    assert analysis.jit_readiness == "READY"
    assert analysis.evidence_level == "MEASURED_TRAFFIC_STATS_ONLY"
    # Zero-Gimmicks Charter: no fabricated projected speedup fields may exist
    an_dict = analysis.to_dict()
    assert "projected_generic_accept_len" not in an_dict
    assert "projected_compiled_accept_len" not in an_dict
    assert "projected_lossless_speedup_range" not in an_dict


def test_leak_proof_split_compile_workspace_and_vram_gate(tmp_path: Path):
    trace_path = generate_synthetic_domain_trace(tmp_path / "json_tools.jsonl", domain="json_tools", count=120)
    recs = load_traffic_jsonl(trace_path)
    train_r, hold_r, sm = split_traffic_leak_proof(recs, holdout_ratio=0.20, seed=42)

    assert sm.group_overlap_count == 0
    assert len(train_r) + len(hold_r) == 120
    assert set(r.group_key for r in train_r).isdisjoint(set(r.group_key for r in hold_r))

    # Full compile workspace on H200 FP8 -> READY
    build_dir = tmp_path / "jit_build"
    res = compile_traffic_draft(
        traffic_jsonl=trace_path,
        out_dir=build_dir,
        target_model="meta-llama/Llama-3.3-70B-Instruct",
        engine="sglang",
        adapt_mode="lora",
        gpu_key="h200",
        dtype="fp8",
    )
    assert res.status == "WORKSPACE_READY"
    assert res.split_manifest["group_overlap_count"] == 0
    assert len(res.split_manifest["holdout_sha256"]) == 64
    assert (build_dir / "train.jsonl").exists()
    assert (build_dir / "holdout.jsonl").exists()
    assert (build_dir / "serve_stock.sh").exists()
    assert (build_dir / "serve_generic_eagle3.sh").exists()
    assert (build_dir / "serve_jit_compiled.sh").exists()
    assert (build_dir / "verify_3way.sh").exists()
    assert "gpudyno jit adapt" in res.commands["adapt"]
    # Zero-Gimmicks Charter: no unverified SpecForge / Speculators bash wrappers
    assert not (build_dir / "train_specforge.sh").exists()
    assert not (build_dir / "train_speculators.sh").exists()
    assert not (build_dir / "train_specforge.jsonl").exists()
    assert not (build_dir / "train_speculators.jsonl").exists()

    # Pre-flight VRAM gate must block 671B BF16 on 1x H200 unless overridden
    oom_res = compile_traffic_draft(
        traffic_jsonl=trace_path,
        out_dir=tmp_path / "oom_build",
        target_model="deepseek-r1",
        gpu_key="h200",
        dtype="bf16",
    )
    assert oom_res.status == "VRAM_OOM"


def test_prometheus_metrics_scraper_vllm_and_sglang():
    vllm_before = _parse_prometheus_metrics(
        """
        # HELP vllm:spec_decode_num_accepted_tokens_total Accepted tokens
        vllm:spec_decode_num_accepted_tokens_total{model="llama"} 100
        vllm:spec_decode_num_draft_tokens_total{model="llama"} 200
        vllm:spec_decode_num_drafts_total{model="llama"} 40
        vllm:num_preemptions_total{model="llama"} 0
        """
    )
    vllm_after = _parse_prometheus_metrics(
        """
        vllm:spec_decode_num_accepted_tokens_total{model="llama"} 600
        vllm:spec_decode_num_draft_tokens_total{model="llama"} 700
        vllm:spec_decode_num_drafts_total{model="llama"} 140
        vllm:prefix_cache_hit_rate{model="llama"} 0.84
        vllm:num_preemptions_total{model="llama"} 2
        """
    )
    delta = extract_spec_metrics_delta(vllm_before, vllm_after)
    # delta accepted = 500, delta drafts = 100 -> mean accept len = 1 + 5.0 = 6.0
    assert delta["mean_accept_length"] == 6.0
    assert delta["spec_accept_rate"] == 1.0
    assert delta["prefix_cache_hit_rate"] == 0.84
    assert delta["preemptions_delta"] == 2.0

    sg_after = _parse_prometheus_metrics(
        """
        sglang:spec_accept_length{tp="0"} 6.42
        sglang:spec_accept_rate{tp="0"} 0.89
        sglang:cache_hit_rate{tp="0"} 0.91
        """
    )
    sg_delta = extract_spec_metrics_delta({}, sg_after)
    assert sg_delta["mean_accept_length"] == 6.42
    assert sg_delta["spec_accept_rate"] == 0.89
    assert sg_delta["prefix_cache_hit_rate"] == 0.91


def test_anti_cheat_gates_unit():
    # Gate 1: Null A/A bootstrap CI stays around 1.0x
    aa = bootstrap_paired_speedup_ci([20.0, 20.5, 19.8, 20.1, 20.3], [20.1, 20.4, 19.9, 20.0, 20.2])
    assert 0.97 <= aa["median_speedup_x"] <= 1.03
    assert aa["ci95_low_x"] < 1.03

    # Gate 2a: Exact lossless match passes
    s_ok = [
        SingleRequestResult(f"r{i}", True, '{"ok":true,"id":' + str(i) + "}", "stop", 20, 10.0, 15.0, 310.0)
        for i in range(6)
    ]
    c_ok = [
        SingleRequestResult(f"r{i}", True, '{"ok":true,"id":' + str(i) + "}", "stop", 20, 9.5, 5.0, 110.0)
        for i in range(6)
    ]
    par_ok = evaluate_lossless_parity(s_ok, c_ok)
    assert par_ok.passed is True
    assert par_ok.exact_greedy_match_rate == 1.0

    # Gate 2b: Early-EOS truncation cheat must FAIL parity
    c_trunc = [
        SingleRequestResult(f"r{i}", True, '{"ok":tr', "length", 8, 9.5, 5.0, 50.0)
        for i in range(6)
    ]
    par_trunc = evaluate_lossless_parity(s_ok, c_trunc)
    assert par_trunc.passed is False
    assert any("Output length ratio" in r for r in par_trunc.failure_reasons)

    # Gate 2c: Logprob KL drift must FAIL parity
    s_lp = [SingleRequestResult("r0", True, "hello world", "stop", 4, 10.0, 15.0, 70.0, topk_logprobs=[{"hello": -0.05, "bye": -3.2}])]
    c_lp = [SingleRequestResult("r0", True, "hello world", "stop", 4, 10.0, 5.0, 30.0, topk_logprobs=[{"hello": -2.5, "bye": -0.1}])]
    par_lp = evaluate_lossless_parity(s_lp, c_lp)
    assert par_lp.passed is False
    assert par_lp.mean_topk_logprob_kl is not None and par_lp.mean_topk_logprob_kl > 0.05


def _start_mock_openai_server(
    per_chunk_sleep_s: float,
    accept_len: float | None = None,
    truncate: bool = False,
) -> tuple[ThreadingHTTPServer, str]:
    """Spin up a lightweight OpenAI-compatible SSE + `/metrics` mock server on an ephemeral loopback port."""

    class MockHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path == "/metrics":
                lines = ['sglang:cache_hit_rate{tp="0"} 0.85']
                if accept_len is not None:
                    lines.append(f'sglang:spec_accept_length{{tp="0"}} {accept_len}')
                    lines.append('sglang:spec_accept_rate{tp="0"} 0.88')
                raw = ("\n".join(lines) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b"ok")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            msgs = req.get("messages") or []
            user_txt = str(msgs[-1].get("content", "")) if msgs else ""
            # Deterministic completion derived strictly from prompt so honest arms match 100%
            tokens = ["```diff\n", "+++ fix\n", "def ", "retry(", "x):\n", "    return ", f"ok_{len(user_txt)}\n", "```"]
            if truncate:
                tokens = tokens[:3]

            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for idx, tok in enumerate(tokens):
                    if idx > 0 and per_chunk_sleep_s > 0:
                        time.sleep(per_chunk_sleep_s)
                    evt = {
                        "id": "chatcmpl-mock",
                        "model": req.get("model", "mock-70b"),
                        "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                done_evt = {
                    "id": "chatcmpl-mock",
                    "model": req.get("model", "mock-70b"),
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "length" if truncate else "stop"}],
                    "usage": {"prompt_tokens": 42, "completion_tokens": len(tokens)},
                }
                self.wfile.write(f"data: {json.dumps(done_evt)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            if per_chunk_sleep_s > 0:
                time.sleep(per_chunk_sleep_s * len(tokens))
            body = json.dumps(
                {
                    "id": "chatcmpl-mock",
                    "model": req.get("model", "mock-70b"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "".join(tokens)},
                            "finish_reason": "length" if truncate else "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 42, "completion_tokens": len(tokens)},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    srv.daemon_threads = True
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


def test_live_loopback_proxy_compile_and_3way_dyno_verify(tmp_path: Path):
    # Spin up 4 mock endpoints: Stock (slow), Generic EAGLE-3 (mid), JIT Compiled (fast), and Cheater (truncates)
    stock_srv, stock_url = _start_mock_openai_server(per_chunk_sleep_s=0.008, accept_len=None)
    generic_srv, generic_url = _start_mock_openai_server(per_chunk_sleep_s=0.0045, accept_len=2.85)
    compiled_srv, compiled_url = _start_mock_openai_server(per_chunk_sleep_s=0.002, accept_len=6.40)
    cheater_srv, cheater_url = _start_mock_openai_server(per_chunk_sleep_s=0.001, accept_len=7.00, truncate=True)

    trace_path = tmp_path / "captured.jsonl"
    proxy_srv, _ = create_jit_proxy_server(
        upstream_url=stock_url,
        output_jsonl=trace_path,
        host="127.0.0.1",
        port=0,
        redact=True,
        target_model="llama-3.3-70b",
    )
    pt = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
    pt.start()

    try:
        # 1. Send both SSE streaming and non-streaming requests through `gpudyno jit proxy`
        for i in range(10):
            conn = http.client.HTTPConnection("127.0.0.1", proxy_srv.server_port, timeout=10)
            payload = {
                "model": "llama-3.3-70b",
                "stream": (i % 2 == 0),
                "messages": [
                    {"role": "system", "content": "Emit a diff patch."},
                    {"role": "user", "content": f"Task #{i} for dev{i}@example.com with sk-secret1234567890abcdef"},
                ],
            }
            conn.request("POST", "/v1/chat/completions", body=json.dumps(payload), headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            assert resp.status == 200
            _ = resp.read()
            conn.close()

        # Verify live `/_gpudyno/status` works & secrets were redacted
        conn = http.client.HTTPConnection("127.0.0.1", proxy_srv.server_port, timeout=10)
        conn.request("GET", "/_gpudyno/status")
        st_resp = conn.getresponse()
        assert st_resp.status == 200
        st_json = json.loads(st_resp.read().decode("utf-8"))
        assert st_json["analysis"]["valid_requests"] == 10
        conn.close()

        captured_raw = trace_path.read_text(encoding="utf-8")
        assert "dev0@example.com" not in captured_raw
        assert "sk-secret1234567890abcdef" not in captured_raw

        # 2. Compile leak-proof split workspace
        build_dir = tmp_path / "jit_out"
        comp = compile_traffic_draft(
            traffic_jsonl=trace_path,
            out_dir=build_dir,
            target_model="meta-llama/Llama-3.3-70B-Instruct",
            gpu_key="h200",
            dtype="fp8",
            holdout_ratio=0.40,
        )
        assert comp.status == "WORKSPACE_READY"

        # 3. 3-way lossless dyno verification with real Ed25519 signing
        priv_p, pub_p = generate_ed25519_keypair(tmp_path / "dyno.pem")
        rep = verify_jit_endpoints(
            holdout_jsonl=Path(comp.files["holdout_raw"]),
            stock_url=stock_url,
            generic_url=generic_url,
            compiled_url=compiled_url,
            split_manifest_path=Path(comp.files["split_manifest"]),
            gpu_key="h200",
            sign_key_path=priv_p,
        )
        assert rep["verdict"] == "VERIFIED_SPEEDUP"
        assert rep["lossless_parity"]["jit_compiled_vs_stock"]["passed"] is True
        assert rep["lossless_parity"]["jit_compiled_vs_stock"]["exact_greedy_match_rate"] == 1.0
        assert rep["speedup"]["jit_vs_stock"]["median_speedup_x"] > 2.0
        assert rep["speedup"]["jit_vs_generic"]["median_speedup_x"] > 1.3
        assert rep["arms"]["generic_eagle3"]["mean_accept_length"] == 2.85
        assert rep["arms"]["jit_compiled"]["mean_accept_length"] == 6.40

        sig_check = verify_receipt_integrity(rep, expected_public_key_pem=pub_p.read_text(encoding="utf-8"))
        assert sig_check["digest_valid"] is True
        assert sig_check["ed25519_signature_valid"] is True

        md = render_dyno_markdown(rep)
        assert "VERIFIED_SPEEDUP" in md
        assert "`generic_eagle3`" in md and "`jit_compiled`" in md

        # 4. Gate 1: A/A null check (Stock vs Stock) must abstain
        aa_rep = verify_jit_endpoints(
            holdout_jsonl=Path(comp.files["holdout_raw"]),
            stock_url=stock_url,
            compiled_url=stock_url,
            split_manifest_path=Path(comp.files["split_manifest"]),
            min_gain_floor=0.10,
        )
        assert aa_rep["verdict"] == "NO_GAIN_ABSTAIN"

        # 5. Gate 2: Truncating cheater server must FAIL lossless parity
        cheat_rep = verify_jit_endpoints(
            holdout_jsonl=Path(comp.files["holdout_raw"]),
            stock_url=stock_url,
            compiled_url=cheater_url,
            split_manifest_path=Path(comp.files["split_manifest"]),
        )
        assert cheat_rep["verdict"] == "LOSSLESS_PARITY_FAILED"

        # 6. Gate 2: Impossible SLA must trigger SLA_BREACHED
        sla_rep = verify_jit_endpoints(
            holdout_jsonl=Path(comp.files["holdout_raw"]),
            stock_url=stock_url,
            compiled_url=compiled_url,
            split_manifest_path=Path(comp.files["split_manifest"]),
            max_p95_tpot_ms=0.01,
        )
        assert sla_rep["verdict"] == "SLA_BREACHED"

        # 7. Gate 2: Tampered holdout file must trigger HOLDOUT_INTEGRITY_FAILED
        tampered_holdout = tmp_path / "tampered_holdout.jsonl"
        tampered_holdout.write_text(
            Path(comp.files["holdout_raw"]).read_text(encoding="utf-8") + "\n",
            encoding="utf-8",
        )
        tamper_rep = verify_jit_endpoints(
            holdout_jsonl=tampered_holdout,
            stock_url=stock_url,
            compiled_url=compiled_url,
            split_manifest_path=Path(comp.files["split_manifest"]),
        )
        assert tamper_rep["verdict"] == "HOLDOUT_INTEGRITY_FAILED"
    finally:
        proxy_srv.shutdown()
        stock_srv.shutdown()
        generic_srv.shutdown()
        compiled_srv.shutdown()
        cheater_srv.shutdown()


def test_jit_cli_commands_smoke(tmp_path: Path):
    from typer.testing import CliRunner

    from gpudyno.cli import app

    runner = CliRunner()
    trace_p = tmp_path / "code.jsonl"
    r1 = runner.invoke(app, ["jit", "synth-trace", "--out", str(trace_p), "--domain", "coding_agent", "--count", "60"])
    assert r1.exit_code == 0, r1.output

    r2 = runner.invoke(app, ["jit", "analyze", str(trace_p), "--model", "meta-llama/Llama-3.3-70B-Instruct", "--json"])
    assert r2.exit_code == 0, r2.output
    an = json.loads(r2.output)
    assert an["jit_readiness"] == "READY"

    build_dir = tmp_path / "build"
    r3 = runner.invoke(
        app,
        [
            "jit",
            "compile",
            str(trace_p),
            "--target-model",
            "meta-llama/Llama-3.3-70B-Instruct",
            "--gpu",
            "h200",
            "--dtype",
            "fp8",
            "--out-dir",
            str(build_dir),
            "--json",
        ],
    )
    assert r3.exit_code == 0, r3.output
    cm = json.loads(r3.output)
    assert cm["status"] == "WORKSPACE_READY"

    key_p = tmp_path / "signer.pem"
    r4 = runner.invoke(app, ["jit", "keygen", "--out", str(key_p)])
    assert r4.exit_code == 0, r4.output
    assert key_p.exists() and key_p.with_suffix(".pub.pem").exists()

    rec_p = tmp_path / "sample_receipt.json"
    rec = attach_integrity({"verdict": "VERIFIED_SPEEDUP", "x": 3.1}, private_key_path=key_p)
    rec_p.write_text(json.dumps(rec), encoding="utf-8")

    r5 = runner.invoke(app, ["jit", "check-receipt", str(rec_p), "--pubkey", str(key_p.with_suffix(".pub.pem")), "--json"])
    assert r5.exit_code == 0, r5.output
    chk = json.loads(r5.output)
    assert chk["digest_valid"] is True and chk["ed25519_signature_valid"] is True and chk["trusted_key_match"] is True

