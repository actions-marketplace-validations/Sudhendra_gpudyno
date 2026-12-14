"""Comprehensive test suite for gpudyno."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from gpudyno.analytical import (
    analyze_kernel_source,
    simulate_allreduce,
    simulate_attention,
    simulate_elementwise,
    simulate_gemm,
    simulate_moe,
)
from gpudyno.cli import app
from gpudyno.hardware import H200_SXM
from gpudyno.ranker import kendall_tau_b, score_candidate_static
from gpudyno.serving_sim import ServingSimConfig, simulate_serving_8xh200, translate_proxy_to_judge
from gpudyno.verifier import compare_against_receipt, write_verify_script

runner = CliRunner()


def test_h200_cold_hbm_curve_monotonic_and_calibrated():
    bw_66m = H200_SXM.cold_hbm_bw_tb_s(66 * 1024 * 1024)
    bw_512m = H200_SXM.cold_hbm_bw_tb_s(512 * 1024 * 1024)
    bw_2g = H200_SXM.cold_hbm_bw_tb_s(2048 * 1024 * 1024)
    assert 3.60 <= bw_66m <= 3.85
    assert 4.45 <= bw_512m <= 4.58
    assert 4.58 <= bw_2g <= 4.62
    assert bw_66m < bw_512m < bw_2g


def test_gemm_regimes_and_node_classes():
    # Small-M decode GEMV should be HBM-bound
    small = simulate_gemm(m=8, n=2304, k=8192, dtype="bf16")
    assert small.bottleneck in ("HBM_BANDWIDTH", "LAUNCH_LATENCY")
    assert small.sol_us <= small.predicted_us

    # Large 4096^3 BF16 GEMM should be Tensor Compute bound (~180-230 us on H200 @ ~755 TFLOP/s)
    large = simulate_gemm(m=4096, n=4096, k=4096, dtype="bf16")
    assert large.bottleneck == "TENSOR_COMPUTE"
    assert 140.0 <= large.predicted_us <= 260.0
    assert large.ci_low_us < large.predicted_us < large.ci_high_us

    # FP8 4096^3 should be significantly faster than BF16 4096^3
    fp8 = simulate_gemm(m=4096, n=4096, k=4096, dtype="fp8")
    assert fp8.predicted_us < large.predicted_us * 0.72

    # Slow bimodal Modal node should be ~10% slower
    slow = simulate_gemm(m=4096, n=4096, k=4096, dtype="bf16", node_class="slow")
    assert 1.07 <= (slow.predicted_us / large.predicted_us) <= 1.15

    # Power-capped at 400W should be slower than 700W
    capped = simulate_gemm(m=4096, n=4096, k=4096, dtype="bf16", power_limit_w=400.0)
    assert capped.predicted_us > large.predicted_us * 1.15


def test_attention_decode_vs_prefill():
    dec = simulate_attention(batch=1, q_len=1, kv_len=80000, n_q_heads=32, n_kv_heads=8, head_dim=128)
    assert dec.bottleneck in ("HBM_BANDWIDTH", "LAUNCH_LATENCY")
    assert dec.predicted_us > 10.0

    pref = simulate_attention(batch=1, q_len=4096, kv_len=4096, n_q_heads=32, n_kv_heads=8, head_dim=128)
    assert pref.predicted_us > dec.predicted_us


def test_moe_real_skewed_vs_uniform_routing():
    real = simulate_moe(num_tokens=32, routing="real_skewed")
    unif = simulate_moe(num_tokens=32, routing="uniform")
    assert real.details["distinct_experts_per_rank"] < unif.details["distinct_experts_per_rank"]
    assert real.predicted_us < unif.predicted_us


def test_elementwise_and_allreduce():
    el = simulate_elementwise(bytes_read=67108864, bytes_write=67108864, is_reduction=True)
    assert el.bottleneck == "HBM_BANDWIDTH"
    assert el.predicted_us > el.sol_us

    ar_clean = simulate_allreduce(msg_bytes=128 * 1024, num_gpus=8, include_straggler_us=0.0)
    ar_strag = simulate_allreduce(msg_bytes=128 * 1024, num_gpus=8, include_straggler_us=40.0)
    assert ar_clean.bottleneck == "NVLINK_TRANSPORT"
    assert ar_strag.bottleneck == "COMM_STRAGGLER"
    assert ar_strag.predicted_us > ar_clean.predicted_us + 35.0


def test_kendall_tau_and_static_scorer():
    assert kendall_tau_b([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]) == 1.0
    assert kendall_tau_b([1.0, 2.0, 3.0, 4.0], [40.0, 30.0, 20.0, 10.0]) == -1.0

    clean_s, _ = score_candidate_static(regs=128, smem_bytes=96 * 1024, spills_bytes=0, grid_ctas=132)
    spill_s, notes = score_candidate_static(regs=240, smem_bytes=210 * 1024, spills_bytes=64, grid_ctas=140, fences=4)
    assert clean_s > spill_s
    assert len(notes) >= 2


def test_serving_sim_and_proxy_translator():
    cur = simulate_serving_8xh200(ServingSimConfig(name="current"))
    prac = simulate_serving_8xh200(
        ServingSimConfig(
            name="practical",
            expert_hbm_eff=0.85,
            dense_hbm_eff=0.70,
            routing_placement=True,
            overlap_collectives=True,
            fuse_glue=True,
            delayer_mfs12=True,
            warm_non_forward_ms=15.0,
        )
    )
    assert 2.0 <= cur.score <= 2.7
    assert prac.score > cur.score * 1.5

    tr = translate_proxy_to_judge(17.0)
    assert 8.0 <= tr["expected_judge_gain_pct"] <= 11.5
    assert tr["trustworthy"] is True
    tr_small = translate_proxy_to_judge(2.0)
    assert tr_small["trustworthy"] is False


def test_verify_script_and_compare_roundtrip(tmp_path: Path):
    script = write_verify_script(tmp_path / "verify_h200.py")
    assert script.exists()
    assert "NVMLSampler" in script.read_text()

    # Build a synthetic receipt using simulator predictions + 3% perturbation
    sim1 = simulate_gemm(m=4096, n=4096, k=4096, dtype="bf16")
    sim2 = simulate_gemm(m=32, n=2304, k=8192, dtype="bf16")
    receipt = {
        "machine": {"gpu_name": "NVIDIA H200 SXM"},
        "node_class": "normal",
        "gpu_state": {"power_limit_w": {"median": 700.0}},
        "benchmarks": [
            {"id": "gemm_4096", "op": "gemm", "m": 4096, "n": 4096, "k": 4096, "dtype": "bf16", "median_us": sim1.predicted_us * 1.02},
            {"id": "gemm_m32", "op": "gemm", "m": 32, "n": 2304, "k": 8192, "dtype": "bf16", "median_us": sim2.predicted_us * 0.98},
        ],
    }
    rpath = tmp_path / "receipt.json"
    rpath.write_text(json.dumps(receipt))
    rep = compare_against_receipt(rpath)
    assert rep["mape_pct"] < 3.0
    assert rep["kendall_tau"] == 1.0
    assert rep["ci_coverage_pct"] == 100.0


def test_static_kernel_source_analysis(tmp_path: Path):
    cu = tmp_path / "test_kernel.cu"
    cu.write_text(
        "// __threadfence();  <-- commented out, must NOT count!\n"
        "__global__ void k() {\n"
        "  asm volatile(\"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 ...\");\n"
        "  __threadfence(); __threadfence(); __threadfence();\n"
        "}\n"
    )
    info = analyze_kernel_source(cu, run_ptxas=False)
    assert info["features"]["wgmma_ops"] == 1
    assert info["features"]["gpu_fences"] == 3  # Commented fence ignored!
    assert len(info["hazards"]) >= 1


def test_cli_smoke():
    r1 = runner.invoke(app, ["roofline"])
    assert r1.exit_code == 0
    assert "Roofline" in r1.stdout
    r2 = runner.invoke(app, ["predict", "gemm", "-m", "4096", "-n", "4096", "-k", "4096", "--json"])
    assert r2.exit_code == 0
    parsed = json.loads(r2.stdout)
    assert parsed["bottleneck"] == "TENSOR_COMPUTE"
    r3 = runner.invoke(app, ["serve", "--translate-proxy", "10.0", "--json"])
    assert r3.exit_code == 0
    r5 = runner.invoke(app, ["whatif", "--scenario", "hw-swap", "--json"])
    assert r5.exit_code == 0
    swaps = json.loads(r5.stdout)
    # Decode GEMV (memory-bound) gets major H100->H200 speedup (~1.3-1.5x); 4096^3 prefill barely moves
    assert swaps[0]["speedup"] > 1.25
    assert 0.95 <= swaps[1]["speedup"] <= 1.10


def test_size_advisor_and_export(tmp_path: Path):
    md_out = tmp_path / "preflight.md"
    r = runner.invoke(app, ["size", "--model", "llama-3-70b", "--dtype", "fp8", "--users", "8", "--export", str(md_out), "--json"])
    assert r.exit_code == 0
    data = json.loads(r.stdout)
    assert data["memory_gb"]["total_required"] > 70.0
    h200 = next(o for o in data["options"] if o["gpu_key"] == "h200")
    h100 = next(o for o in data["options"] if o["gpu_key"] == "h100")
    assert h200["single_gpu_fits"] is True
    assert h100["single_gpu_fits"] is False
    assert md_out.exists()
    assert "Pre-Flight Sizing Report" in md_out.read_text()


def test_dryrun_python_and_cuda_and_diff(tmp_path: Path):
    py_a = tmp_path / "model_a.py"
    py_a.write_text(
        "import torch, torch.nn as nn\n"
        "BATCH = 16\nSEQ = 128\n"
        "fc1 = nn.Linear(4096, 14336)\n"
        "fc2 = nn.Linear(14336, 4096)\n"
        "norm = nn.RMSNorm(4096)\n"
    )
    py_b = tmp_path / "model_b.py"
    py_b.write_text(
        "import torch, torch.nn as nn\n"
        "BATCH = 16\nSEQ = 128\n"
        "fc1 = nn.Linear(4096, 8192)\n"
        "fc2 = nn.Linear(8192, 4096)\n"
    )
    cu = tmp_path / "gemm.cu"
    cu.write_text("#define M 4096\n#define N 4096\n#define K 4096\n__global__ void k() { __threadfence(); __threadfence(); __threadfence(); }\n")

    ra = runner.invoke(app, ["dryrun", str(py_a), "--json"])
    assert ra.exit_code == 0
    da = json.loads(ra.stdout)
    assert len(da["ops"]) == 3
    assert da["fits_h200_141gb"] is True
    assert da["total_us"] > 50.0

    rcu = runner.invoke(app, ["dryrun", str(cu), "--json"])
    assert rcu.exit_code == 0
    dcu = json.loads(rcu.stdout)
    assert dcu["kind"] == "cuda_ptx"
    assert len(dcu["hazards"]) >= 1

    rdiff = runner.invoke(app, ["diff", str(py_a), str(py_b)])
    assert rdiff.exit_code == 0
    assert "STATIC_ESTIMATE_ONLY" in rdiff.stdout


def test_faketensor_dryrun_crash_fusion_and_backward():
    from gpudyno.tracer import torch_available

    if not torch_available():
        return

    # 1. Valid Llama Transformer Block traced via real PyTorch FakeTensorMode
    r_ok = runner.invoke(app, ["dryrun", "examples/sample_transformer_block.py", "--json"])
    assert r_ok.exit_code == 0
    d_ok = json.loads(r_ok.stdout)
    assert d_ok["status"] == "OK"
    assert d_ok["trace_mode"] == "pytorch_faketensor"
    assert d_ok["vram_breakdown_gb"]["weights"] > 0.3
    assert len(d_ok["ops"]) >= 8

    # 2. Unfused eager RMSNorm variant must be slower AND detect fusion opportunities
    r_unf = runner.invoke(app, ["dryrun", "examples/sample_unfused_block.py", "--json"])
    assert r_unf.exit_code == 0
    d_unf = json.loads(r_unf.stdout)
    assert d_unf["status"] == "OK"
    assert d_unf["total_us"] > d_ok["total_us"]
    assert len(d_unf["fusion_opportunities"]) >= 1

    # 3. Buggy shape-mismatch model must be CAUGHT ON CPU with exit_code=1
    r_bug = runner.invoke(app, ["dryrun", "examples/sample_buggy_block.py", "--json"])
    assert r_bug.exit_code == 1
    d_bug = json.loads(r_bug.stdout)
    assert d_bug["status"] == "CRASH_DETECTED"
    assert d_bug["crash"]["type"] == "RuntimeError"

    # 4. Backward pass increases predicted time & adds AdamW optimizer memory
    r_bwd = runner.invoke(app, ["dryrun", "examples/sample_transformer_block.py", "--backward", "--json"])
    assert r_bwd.exit_code == 0
    d_bwd = json.loads(r_bwd.stdout)
    assert d_bwd["total_us"] > d_ok["total_us"] * 1.8
    assert d_bwd["vram_breakdown_gb"]["optimizer"] > 2.0


def test_faketensor_module_conversion_and_tied_weights(tmp_path: Path):
    """Regression test for PyTorch 2.15+ FakeTensor Module._apply swap_tensors weakref error."""
    from gpudyno.dryrun import dryrun_file
    from gpudyno.tracer import torch_available

    if not torch_available():
        return

    script = tmp_path / "tied_cast.py"
    script.write_text(
        "import torch, torch.nn as nn\n"
        "class Model(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.emb = nn.Linear(1024, 1024, bias=False)\n"
        "        self.head = nn.Linear(1024, 1024, bias=False)\n"
        "        self.head.weight = self.emb.weight\n"
        "    def forward(self, x):\n"
        "        assert self.head.weight is self.emb.weight\n"
        "        return self.head(self.emb(x))\n"
        "def get_inputs():\n"
        "    return [torch.randn(4, 128, 1024, dtype=torch.bfloat16, device='cuda')]\n"
    )
    rep = dryrun_file(script, dtype="bf16")
    assert rep.status == "OK", f"Unexpected status: {rep.status} ({rep.crash_message})"
    assert rep.trace_mode == "pytorch_faketensor"
    assert len(rep.ops) >= 2


def test_honest_same_shape_audit():
    db = Path("data/gpudyno.db")
    if not db.exists():
        return
    r = runner.invoke(app, ["audit", "--json"])
    assert r.exit_code == 0
    data = json.loads(r.stdout)
    assert len(data["same_shape_candidate_ranking"]) >= 1
    # Pure roofline physics cannot distinguish same-shape implementations (tau == 0.0)
    assert data["same_shape_candidate_ranking"][0]["sol_physics_tau"] == 0.0



