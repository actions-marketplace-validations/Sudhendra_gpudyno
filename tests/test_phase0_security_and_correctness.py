"""Phase 0 regression tests for hosted security containment, VRAM liveness, evidence integrity, and certifier fail-closed."""

from __future__ import annotations

import json
from pathlib import Path

from gpudyno.advisor import evaluate_workload_sizing
from gpudyno.api_server import dispatch_http_request, dispatch_mcp_http
from gpudyno.diff import GatePolicy, diff_files, render_pr_markdown
from gpudyno.dryrun import dryrun_file
from gpudyno.execution_policy import MAX_MCP_BATCH, SlidingWindowRateLimiter, validate_mcp_origin
from gpudyno.hardware import L40S_PCIE
from gpudyno.mcp_server import GpudynoMCPServer
from gpudyno.tracer import torch_available
from gpudyno.verifier import certify_receipt, compare_against_receipt


def test_hosted_rce_containment_http_and_mcp():
    evil = "import os\nraise RuntimeError(os.environ.get('PATH', 'pwned'))\n"

    # 1. Public HTTP API (allow_local_paths=False) must reject untrusted Python code with 403
    for route in ("/v1/dryrun", "/v1/sol", "/v1/advise"):
        st, body = dispatch_http_request("POST", route, {"code": evil}, allow_local_paths=False)
        assert st == 403 and body["error"] == "RemoteCodeExecutionDisabled"

    st_diff, body_diff = dispatch_http_request(
        "POST", "/v1/diff", {"before_code": evil, "after_code": evil}, allow_local_paths=False
    )
    assert st_diff == 403 and body_diff["error"] == "RemoteCodeExecutionDisabled"

    # 2. Pure AST static mode remains permitted safely on public API
    st_ast, body_ast = dispatch_http_request(
        "POST", "/v1/dryrun", {"code": "import torch.nn as nn\nfc = nn.Linear(1024, 1024)\n", "ast_only": True}, allow_local_paths=False
    )
    assert st_ast == 200 and body_ast["status"] == "STATIC_ESTIMATE"

    # 3. Curated bundled example preset still runs cleanly on public API
    curated = Path("examples/sample_transformer_block.py").read_text(encoding="utf-8")
    st_ok, body_ok = dispatch_http_request("POST", "/v1/dryrun", {"code": curated}, allow_local_paths=False)
    assert st_ok == 200 and body_ok["status"] == "OK"

    # 4. Remote MCP blocks untrusted Python code
    srv = GpudynoMCPServer(remote=True)
    res = srv.handle_message({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "dryrun_script", "arguments": {"code": evil}},
    })
    assert res is not None and res["result"]["isError"] is True
    assert "RemoteCodeExecutionDisabled" in res["result"]["content"][0]["text"]

    # 5. JSON-RPC batch cap enforced
    big_batch = [{"jsonrpc": "2.0", "id": i, "method": "ping"} for i in range(MAX_MCP_BATCH + 2)]
    st_b, err_b, _ = dispatch_mcp_http(big_batch)
    assert st_b == 400 and "exceeds maximum" in err_b["error"]["message"]

    # 6. Origin validation & rate limiter
    assert validate_mcp_origin(None) is True
    assert validate_mcp_origin("https://gpudyno.dev") is True
    assert validate_mcp_origin("https://gpudyno.com") is True
    assert validate_mcp_origin("http://127.0.0.1:8787") is True
    assert validate_mcp_origin("https://evil.example") is False

    rl = SlidingWindowRateLimiter(max_requests=2, window_seconds=60.0)
    assert rl.allow("203.0.113.10") is True
    assert rl.allow("203.0.113.10") is True
    assert rl.allow("203.0.113.10") is False
    assert rl.allow("127.0.0.1") is True  # loopback exempt


def test_vram_liveness_48_sequential_relus_does_not_oom(tmp_path: Path):
    if not torch_available():
        return
    script = tmp_path / "seq_relus.py"
    script.write_text(
        "import torch, torch.nn as nn\n"
        "class Model(nn.Module):\n"
        "    def forward(self, x):\n"
        "        for _ in range(48):\n"
        "            x = torch.relu(x)\n"
        "        return x\n"
        "def get_inputs():\n"
        "    return [torch.randn(512, 1024, 1024, dtype=torch.bfloat16)]\n",
        encoding="utf-8",
    )
    rep = dryrun_file(script, dtype="bf16", hw=L40S_PCIE)
    assert rep.status == "OK"
    assert rep.fits_target is True
    # 1 GiB input + <= ~2.2 GiB live activation buffers + overhead << 10 GB (previously leaked 57+ GB!)
    assert rep.vram_gb < 10.0, f"Peak VRAM leaked monotonically: {rep.vram_gb:.2f} GB"


def test_ast_fallback_never_recommends_broken_code():
    rep_bug = dryrun_file("examples/sample_buggy_block.py", ast_only=True)
    assert rep_bug.trace_mode == "ast_fallback"
    assert rep_bug.status == "STATIC_ESTIMATE"
    assert rep_bug.evidence_level == "static_estimate"

    d = diff_files(
        "examples/sample_transformer_block.py",
        "examples/sample_buggy_block.py",
        ast_only=True,
        gate_policy=GatePolicy(fail_on_oom=True),
    )
    assert d.verdict == "STATIC_ESTIMATE_ONLY"
    assert not d.verdict.startswith("PREFER")
    assert d.gate_passed is False


def test_conv_and_causal_vs_noncausal_sdpa(tmp_path: Path):
    if not torch_available():
        return
    conv_py = tmp_path / "conv_net.py"
    conv_py.write_text(
        "import torch, torch.nn as nn\n"
        "class Model(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.conv = nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False)\n"
        "    def forward(self, x):\n"
        "        return self.conv(x)\n"
        "def get_inputs():\n"
        "    return [torch.randn(4, 64, 64, 64, dtype=torch.bfloat16)]\n",
        encoding="utf-8",
    )
    rep_conv = dryrun_file(conv_py, dtype="bf16")
    assert any(o.op_type == "conv" for o in rep_conv.ops)

    causal_py = tmp_path / "causal.py"
    noncausal_py = tmp_path / "noncausal.py"
    tpl = (
        "import torch, torch.nn as nn, torch.nn.functional as F\n"
        "class Model(nn.Module):\n"
        "    def forward(self, q, k, v):\n"
        "        return F.scaled_dot_product_attention(q, k, v, is_causal={causal})\n"
        "def get_inputs():\n"
        "    return [torch.randn(2, 16, 2048, 128, dtype=torch.bfloat16) for _ in range(3)]\n"
    )
    causal_py.write_text(tpl.format(causal=True), encoding="utf-8")
    noncausal_py.write_text(tpl.format(causal=False), encoding="utf-8")
    r_c = dryrun_file(causal_py, dtype="bf16")
    r_nc = dryrun_file(noncausal_py, dtype="bf16")
    assert r_nc.total_us > r_c.total_us * 1.25


def test_diff_target_gpu_labels_rates_and_abstain_contract():
    if not torch_available():
        return
    d = diff_files(
        "examples/sample_transformer_block.py",
        "examples/sample_transformer_block.py",
        hw=L40S_PCIE,
        gate_policy=GatePolicy(max_latency_regression_pct=1.0),
    )
    assert d.target_gpu_key == "l40s"
    assert d.hourly_rate_usd == 1.10
    assert d.verdict == "ABSTAIN"
    assert d.gate_passed is True
    md = render_pr_markdown(d)
    assert "L40S 48 GB" in md
    assert "Est. Uncertainty Range" in md
    assert "95% Confidence Interval" not in md


def test_advisor_rejects_infeasible_bf16_deepseek_v3():
    rep = evaluate_workload_sizing(model_name="deepseek-v3", dtype="bf16", users=8, context_len=8192)
    assert "NO SINGLE-NODE FIT" in rep.verdict
    assert not rep.verdict.startswith("RENT")


def test_certifier_fails_closed_on_empty_receipt_and_blocks_json_injection(tmp_path: Path):
    empty = tmp_path / "empty.json"
    empty.write_text("{}", encoding="utf-8")
    cert = certify_receipt(empty)
    assert cert["verdict"] == "INSUFFICIENT_EVIDENCE"
    assert cert["digest_valid"] is None

    # Malicious receipt benchmark field must raise ValueError on int() coercion, never execute code
    bad = tmp_path / "inject.json"
    bad.write_text(
        json.dumps(
            {
                "machine": {"gpu_name": "NVIDIA H200 SXM"},
                "benchmarks": [
                    {
                        "id": "evil",
                        "op": "transformer_block",
                        "median_us": 100.0,
                        "batch": 1,
                        "seq": 16,
                        "hidden": 64,
                        "inter": 128,
                        "n_q_heads": "__import__('os').system('echo pwned')",
                        "n_kv_heads": 1,
                        "head_dim": 64,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    try:
        compare_against_receipt(bad)
        assert False, "Expected ValueError on injected non-int n_q_heads"
    except ValueError:
        pass
