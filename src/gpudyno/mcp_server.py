"""Production Model Context Protocol (MCP) Server for gpudyno.

Implements the official MCP JSON-RPC 2.0 stdio transport (protocol 2024-11-05 and
2025-03-26) with zero external SDK fragility:
- Strict stdout isolation: user Python scripts traced under FakeTensorMode have stdout
  redirected to a buffer so stray `print()` calls NEVER corrupt the JSON-RPC stream.
- All diagnostic logging goes strictly to stderr.
- Supports BOTH file paths (`file_path`) AND inline source snippets (`code` + `filename`)
  so AI coding agents (Claude Code, Cursor, Codex, RL kernel loops) can evaluate
  candidate optimizations in <50 ms without cluttering the repo.
- Exposes 10 tools and 3 read-only resources with full JSON Schema validation.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, TextIO

from . import __version__
from .advise import DEFAULT_ADVISE_GPUS, advise_file
from .advisor import MODEL_CATALOG, evaluate_workload_sizing
from .calibration_packs import list_calibration_packs
from .analytical import (
    simulate_allreduce,
    simulate_attention,
    simulate_elementwise,
    simulate_gemm,
    simulate_moe,
)
from .diff import GatePolicy, diff_files, render_pr_markdown
from .dryrun import dryrun_file
from .execution_policy import REMOTE_DISALLOWED_PATH_KEYS, validate_remote_code_execution
from .hardware import DEFAULT_HOURLY_RATES, H200_SXM, SPECS
from .ir_features import extract_kernel_ir_features
from .ranker import rank_source_files
from .serving_sim import simulate_llm_serving_sla
from .sol import sol_headroom_file
from .tracer import TRACE_LOCK
from .verifier import certify_receipt, compare_against_receipt

SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2025-03-26"

JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603


@contextlib.contextmanager
def _materialize_source(
    file_path: str | None = None,
    code: str | None = None,
    filename: str = "candidate.py",
):
    """Resolve either an existing file path or materialize inline `code` into a temp file."""
    if file_path:
        p = Path(file_path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        yield p
        return
    if code is not None:
        safe_name = Path(filename or "candidate.py").name
        if not safe_name or safe_name in (".", ".."):
            safe_name = "candidate.py"
        with tempfile.TemporaryDirectory(prefix="gpudyno_mcp_") as td:
            p = Path(td) / safe_name
            p.write_text(code, encoding="utf-8")
            yield p
            return
    raise ValueError("Must provide either 'file_path' or 'code'.")


def _get_hw(gpu: str | None = None):
    if not gpu:
        return H200_SXM
    key = gpu.lower()
    if key not in SPECS:
        raise ValueError(f"Unsupported GPU '{gpu}'. Choose from: {', '.join(SPECS.keys())}")
    return SPECS[key]


def _tool_dryrun_script(args: dict[str, Any]) -> dict[str, Any]:
    hw = _get_hw(args.get("gpu"))
    with _materialize_source(args.get("file_path"), args.get("code"), args.get("filename", "model.py")) as p:
        rep = dryrun_file(
            p,
            dtype=str(args.get("dtype", "bf16")),
            batch=args.get("batch"),
            seq=args.get("seq"),
            input_shape=args.get("shape"),
            m=args.get("m"),
            n=args.get("n"),
            k=args.get("k"),
            steps=int(args.get("steps", 1000)),
            backward=bool(args.get("backward", False)),
            entry=args.get("entry"),
            ast_only=bool(args.get("ast_only", False)),
            hw=hw,
        )
    return rep.to_dict()


def _tool_sol_headroom(args: dict[str, Any]) -> dict[str, Any]:
    hw = _get_hw(args.get("gpu"))
    with _materialize_source(args.get("file_path"), args.get("code"), args.get("filename", "model.py")) as p:
        rep = sol_headroom_file(
            p,
            dtype=str(args.get("dtype", "bf16")),
            batch=args.get("batch"),
            seq=args.get("seq"),
            input_shape=args.get("shape"),
            m=args.get("m"),
            n=args.get("n"),
            k=args.get("k"),
            backward=bool(args.get("backward", False)),
            entry=args.get("entry"),
            ast_only=bool(args.get("ast_only", False)),
            stop_threshold_pct=float(args.get("stop_threshold_pct", 85.0)),
            hw=hw,
        )
    return rep.to_dict()


def _tool_diff_variants(args: dict[str, Any]) -> dict[str, Any]:
    hw = _get_hw(args.get("gpu"))
    policy = GatePolicy(
        max_latency_regression_pct=args.get("max_latency_regression_pct"),
        max_vram_gb=args.get("max_vram_gb"),
        max_vram_delta_gb=args.get("max_vram_delta_gb"),
        fail_on_oom=bool(args.get("fail_on_oom", False)),
        fail_on_crash=True,
        fail_on_new_fusion_chains=bool(args.get("fail_on_new_fusion_chains", False)),
    )
    with _materialize_source(
        args.get("before_path"), args.get("before_code"), args.get("before_filename", "before.py")
    ) as pa, _materialize_source(
        args.get("after_path"), args.get("after_code"), args.get("after_filename", "after.py")
    ) as pb:
        rep = diff_files(
            pa,
            pb,
            dtype=str(args.get("dtype", "bf16")),
            batch=args.get("batch"),
            seq=args.get("seq"),
            input_shape=args.get("shape"),
            m=args.get("m"),
            n=args.get("n"),
            k=args.get("k"),
            backward=bool(args.get("backward", False)),
            entry=args.get("entry"),
            ast_only=bool(args.get("ast_only", False)),
            fleet_gpus=int(args.get("fleet_gpus", 8)),
            hourly_rate_usd=args.get("hourly_rate_usd"),
            gate_policy=policy,
            hw=hw,
        )
    out = rep.to_dict()
    if args.get("include_markdown"):
        out["markdown"] = render_pr_markdown(rep)
    return out


def _tool_rank_kernels(args: dict[str, Any]) -> dict[str, Any]:
    hw = _get_hw(args.get("gpu"))
    file_paths = args.get("file_paths") or []
    inline_candidates = args.get("candidates") or []
    ptxas_logs = args.get("ptxas_logs") or {}

    if not file_paths and not inline_candidates:
        raise ValueError("Provide either 'file_paths' (list of paths) or 'candidates' (list of {name, code}).")

    with tempfile.TemporaryDirectory(prefix="gpudyno_rank_") as td:
        paths: list[str] = []
        mapped_logs: dict[str, str] = {}
        name_map: dict[str, str] = {}

        for fp in file_paths:
            p = Path(fp).expanduser().resolve()
            if not p.exists():
                raise FileNotFoundError(f"Kernel file not found: {fp}")
            paths.append(str(p))
            name_map[str(p)] = fp
            if fp in ptxas_logs:
                mapped_logs[str(p)] = ptxas_logs[fp]

        for idx, cand in enumerate(inline_candidates):
            cname = Path(cand.get("name") or f"cand_{idx}.cu").name
            p = Path(td) / f"{idx}_{cname}"
            p.write_text(str(cand.get("code", "")), encoding="utf-8")
            paths.append(str(p))
            name_map[str(p)] = cand.get("name") or cname
            if cand.get("ptxas_log"):
                mapped_logs[str(p)] = str(cand["ptxas_log"])

        ranked = rank_source_files(paths, hw=hw, ptxas_logs=mapped_logs or None)
        out_items = []
        for r in ranked:
            d = r.to_dict()
            d["name"] = name_map.get(r.name, Path(r.name).name)
            out_items.append(d)

    return {
        "gpu": hw.name,
        "noise_floor_pct": hw.abstention_threshold * 100.0,
        "ranked": out_items,
    }


def _tool_analyze_kernel(args: dict[str, Any]) -> dict[str, Any]:
    hw = _get_hw(args.get("gpu"))
    with _materialize_source(args.get("file_path"), args.get("code"), args.get("filename", "kernel.cu")) as p:
        feat = extract_kernel_ir_features(
            p,
            hw=hw,
            run_ptxas=bool(args.get("run_ptxas", True)),
            ptxas_log=args.get("ptxas_log"),
        )
    return feat.to_dict()


def _tool_predict_op(args: dict[str, Any]) -> dict[str, Any]:
    op = str(args.get("op", "")).lower()
    hw = _get_hw(args.get("gpu"))
    if op == "gemm":
        for req in ("m", "n", "k"):
            if req not in args or args[req] is None:
                raise ValueError(f"gemm requires integer parameter '{req}'.")
        res = simulate_gemm(
            m=int(args["m"]),
            n=int(args["n"]),
            k=int(args["k"]),
            dtype=str(args.get("dtype", "bf16")),
            batch=int(args.get("batch", 1)),
            use_graph=bool(args.get("use_graph", True)),
            cold_l2=bool(args.get("cold_l2", True)),
            power_limit_w=float(args.get("power_limit_w", hw.tdp_watts)),
            node_class=str(args.get("node_class", "normal")),
            split_k=args.get("split_k"),
            hw=hw,
        )
    elif op == "attention":
        res = simulate_attention(
            batch=int(args.get("batch", 1)),
            q_len=int(args.get("q_len", 1)),
            kv_len=int(args.get("kv_len", 8192)),
            n_q_heads=int(args.get("n_q_heads", 32)),
            n_kv_heads=int(args.get("n_kv_heads", 8)),
            head_dim=int(args.get("head_dim", 128)),
            dtype=str(args.get("dtype", "bf16")),
            kv_dtype=str(args.get("kv_dtype", "fp8")),
            sliding_window=args.get("sliding_window"),
            power_limit_w=float(args.get("power_limit_w", hw.tdp_watts)),
            node_class=str(args.get("node_class", "normal")),
            hw=hw,
        )
    elif op == "moe":
        res = simulate_moe(
            num_tokens=int(args.get("num_tokens", 32)),
            hidden_dim=int(args.get("hidden_dim", 8192)),
            inter_dim=int(args.get("inter_dim", 1536)),
            num_experts=int(args.get("num_experts", 256)),
            top_k=int(args.get("top_k", 8)),
            ep_size=int(args.get("ep_size", 8)),
            weight_dtype=str(args.get("weight_dtype", "nvfp4")),
            routing=str(args.get("routing", "real_skewed")),
            power_limit_w=float(args.get("power_limit_w", hw.tdp_watts)),
            node_class=str(args.get("node_class", "normal")),
            hw=hw,
        )
    elif op == "elementwise":
        res = simulate_elementwise(
            bytes_read=int(args.get("bytes_read", 67108864)),
            bytes_write=int(args.get("bytes_write", 67108864)),
            is_reduction=bool(args.get("is_reduction", False)),
            cold_l2=bool(args.get("cold_l2", True)),
            node_class=str(args.get("node_class", "normal")),
            hw=hw,
        )
    elif op == "allreduce":
        res = simulate_allreduce(
            msg_bytes=int(args.get("msg_bytes", 131072)),
            num_gpus=int(args.get("num_gpus", 8)),
            algo=str(args.get("algo", "2shot_pull")),
            include_straggler_us=float(args.get("straggler_us", 0.0)),
            hw=hw,
        )
    else:
        raise ValueError(f"Unsupported op '{op}'. Choose from: gemm, attention, moe, elementwise, allreduce.")
    return res.to_dict()


def _tool_size_workload(args: dict[str, Any]) -> dict[str, Any]:
    rep = evaluate_workload_sizing(
        model_name=str(args.get("model", "llama-3-70b")),
        dtype=args.get("dtype"),
        users=int(args.get("users", 8)),
        context_len=int(args.get("context_len", 8192)),
        hours=float(args.get("hours", 4.0)),
        params_b=args.get("params_b"),
    )
    return rep.to_dict()


def _tool_advise_workload(args: dict[str, Any]) -> dict[str, Any]:
    gpus_raw = args.get("gpus")
    gpus = tuple(gpus_raw) if isinstance(gpus_raw, list) and gpus_raw else DEFAULT_ADVISE_GPUS
    with _materialize_source(args.get("file_path"), args.get("code"), args.get("filename", "model.py")) as p:
        rep = advise_file(
            p,
            dtype=str(args.get("dtype", "bf16")),
            gpus=gpus,
            steps=int(args.get("steps", 1000)),
            backward=bool(args.get("backward", False)),
            batch=args.get("batch"),
            seq=args.get("seq"),
            input_shape=args.get("shape"),
            entry=args.get("entry"),
            ast_only=bool(args.get("ast_only", False)),
            optimize=str(args.get("optimize", "cost")),
            max_latency_ms=args.get("max_latency_ms"),
            max_hourly_usd=args.get("max_hourly_usd"),
            hourly_rates=args.get("hourly_rates"),
        )
    return rep.to_dict()


def _tool_serve_sla(args: dict[str, Any]) -> dict[str, Any]:
    conc = args.get("concurrencies")
    rep = simulate_llm_serving_sla(
        model_name=str(args.get("model", "llama-3-70b")),
        gpu_key=str(args.get("gpu", "h200")),
        tp=int(args.get("tp", 1)),
        dtype=args.get("dtype"),
        kv_dtype=str(args.get("kv_dtype", "fp8")),
        prompt_len=int(args.get("prompt_len", 4096)),
        output_len=int(args.get("output_len", 512)),
        engine=str(args.get("engine", "vllm")),
        concurrencies=tuple(int(x) for x in conc) if isinstance(conc, list) and conc else (1, 4, 8, 16, 32, 64, 128),
        max_ttft_ms=args.get("max_ttft_ms", 1000.0),
        max_tpot_ms=args.get("max_tpot_ms", 50.0),
        params_b=args.get("params_b"),
    )
    return rep.to_dict()


def _tool_certify_receipt(args: dict[str, Any]) -> dict[str, Any]:
    inline_receipt = args.get("receipt")
    if inline_receipt is not None:
        if isinstance(inline_receipt, str):
            raw_text = inline_receipt
        elif isinstance(inline_receipt, dict):
            raw_text = json.dumps(inline_receipt)
        else:
            raise ValueError("Parameter 'receipt' must be a JSON object or JSON string.")
        with tempfile.TemporaryDirectory(prefix="gpudyno_receipt_") as td:
            p = Path(td) / "receipt.json"
            p.write_text(raw_text, encoding="utf-8")
            if args.get("include_sim_comparison", True):
                return compare_against_receipt(p)
            return certify_receipt(p)

    rp = args.get("receipt_path")
    if not rp:
        raise ValueError("Must provide either 'receipt_path' or inline 'receipt' JSON.")
    p = Path(rp).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Receipt file not found: {rp}")
    if args.get("include_sim_comparison", True):
        return compare_against_receipt(p)
    return certify_receipt(p)


def _ro_annotations(title: str) -> dict[str, Any]:
    return {
        "title": title,
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    }


def _trace_annotations(title: str) -> dict[str, Any]:
    """Annotations for FakeTensorMode tracing tools (executes supplied trusted Python code unless ast_only=True)."""
    return {
        "title": title,
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    }


def _hf_annotations(title: str) -> dict[str, Any]:
    """Annotations for read-only sizing/serving tools that can fetch ~2 KB HuggingFace config.json over HTTPS."""
    return {
        "title": title,
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    }


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "dryrun_script",
        "title": "Zero-GPU Dry-Run",
        "description": (
            "Zero-GPU CPU dry-run of a PyTorch/Triton/CUDA file or inline snippet across calibrated "
            "B200, H200, H100, A100, and L40S curves. Catches shape/dtype crashes, computes VRAM/OOM risk, "
            "step latency with 95% CIs, and unfused elementwise chains. Executes trusted Python under FakeTensorMode (set ast_only=true for static parsing)."
        ),
        "annotations": _trace_annotations("Zero-GPU PyTorch/Triton/CUDA Dry-Run"),
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Path to .py, .cu, or .ptx file."},
                "code": {"type": "string", "description": "Inline Python/CUDA/PTX code snippet (alternative to file_path)."},
                "filename": {"type": "string", "description": "Filename extension hint for inline code (default: model.py)."},
                "dtype": {"type": "string", "enum": ["bf16", "fp16", "fp8", "fp32"], "default": "bf16"},
                "gpu": {"type": "string", "enum": ["b200", "h200", "h100", "a100", "l40s"], "default": "h200"},
                "shape": {"type": "string", "description": "Input tensor shape spec (e.g. '4,512,4096' or '4,512:int64') for plain nn.Module files without get_inputs()."},
                "batch": {"type": "integer"},
                "seq": {"type": "integer"},
                "m": {"type": "integer"},
                "n": {"type": "integer"},
                "k": {"type": "integer"},
                "steps": {"type": "integer", "default": 1000},
                "backward": {"type": "boolean", "default": False},
                "entry": {"type": "string"},
                "ast_only": {"type": "boolean", "default": False},
            },
        },
        "outputSchema": {
            "type": "object",
            "required": ["status", "trace_mode", "total_us", "vram_gb", "fits_h200_141gb", "primary_bottleneck"],
            "properties": {
                "status": {"type": "string", "enum": ["OK", "OOM", "CRASH_DETECTED"]},
                "trace_mode": {"type": "string"},
                "total_us": {"type": "number"},
                "ci_95_us": {"type": "array", "items": {"type": "number"}},
                "vram_gb": {"type": "number"},
                "fits_h200_141gb": {"type": "boolean"},
                "fits_h100_80gb": {"type": "boolean"},
                "primary_bottleneck": {"type": "string"},
                "fusion_opportunities": {"type": "array", "items": {"type": "object"}},
            },
        },
    },
    {
        "name": "sol_headroom",
        "title": "Speed-of-Light Headroom Oracle",
        "description": (
            "Compute Speed-of-Light (SOL) hardware headroom and a stop_optimizing budget decision across "
            "B200, H200, H100, A100, or L40S. Tells agents whether kernel tuning has real headroom or is near physical limits. "
            "Executes trusted Python under FakeTensorMode (set ast_only=true for static parsing)."
        ),
        "annotations": _trace_annotations("Speed-of-Light (SOL) Optimization Budget"),
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "code": {"type": "string"},
                "filename": {"type": "string", "default": "model.py"},
                "dtype": {"type": "string", "default": "bf16"},
                "gpu": {"type": "string", "enum": ["b200", "h200", "h100", "a100", "l40s"], "default": "h200"},
                "shape": {"type": "string", "description": "Input tensor shape spec (e.g. '4,512,4096' or '4,512:int64')."},
                "batch": {"type": "integer"},
                "seq": {"type": "integer"},
                "m": {"type": "integer"},
                "n": {"type": "integer"},
                "k": {"type": "integer"},
                "backward": {"type": "boolean", "default": False},
                "entry": {"type": "string"},
                "ast_only": {"type": "boolean", "default": False},
                "stop_threshold_pct": {"type": "number", "default": 85.0},
            },
        },
        "outputSchema": {
            "type": "object",
            "required": ["status", "overall_sol_pct", "stop_optimizing", "optimization_priority", "agent_guidance"],
            "properties": {
                "status": {"type": "string"},
                "overall_sol_pct": {"type": "number"},
                "max_recoverable_us": {"type": "number"},
                "fusion_recoverable_us": {"type": "number"},
                "stop_optimizing": {"type": "boolean"},
                "optimization_priority": {"type": "string", "enum": ["HIGH", "MEDIUM", "LOW", "STOP"]},
                "agent_guidance": {"type": "string"},
            },
        },
    },
    {
        "name": "diff_variants",
        "title": "Noise-Aware Variant Diff",
        "description": (
            "Compare baseline vs candidate implementations (files or inline code) on CPU with a 6% hardware "
            "noise-floor abstention, peak VRAM/OOM diff, fusion chain diff, fleet $/month impact, and optional CI gate checks. "
            "Executes trusted Python under FakeTensorMode (set ast_only=true for static parsing)."
        ),
        "annotations": _trace_annotations("Baseline vs Candidate GPU Diff"),
        "inputSchema": {
            "type": "object",
            "properties": {
                "before_path": {"type": "string"},
                "after_path": {"type": "string"},
                "before_code": {"type": "string"},
                "after_code": {"type": "string"},
                "before_filename": {"type": "string", "default": "before.py"},
                "after_filename": {"type": "string", "default": "after.py"},
                "dtype": {"type": "string", "default": "bf16"},
                "gpu": {"type": "string", "enum": ["b200", "h200", "h100", "a100", "l40s"], "default": "h200"},
                "shape": {"type": "string", "description": "Input tensor shape spec (e.g. '4,512,4096')."},
                "batch": {"type": "integer"},
                "seq": {"type": "integer"},
                "backward": {"type": "boolean", "default": False},
                "entry": {"type": "string"},
                "ast_only": {"type": "boolean", "default": False},
                "fleet_gpus": {"type": "integer", "default": 8},
                "max_latency_regression_pct": {"type": "number"},
                "max_vram_gb": {"type": "number"},
                "fail_on_oom": {"type": "boolean", "default": False},
                "include_markdown": {"type": "boolean", "default": False},
            },
        },
        "outputSchema": {
            "type": "object",
            "required": ["verdict", "delta_pct", "speedup", "within_noise_floor", "vram_delta_gb", "gate"],
            "properties": {
                "verdict": {"type": "string"},
                "delta_us": {"type": "number"},
                "delta_pct": {"type": "number"},
                "speedup": {"type": "number"},
                "within_noise_floor": {"type": "boolean"},
                "vram_delta_gb": {"type": "number"},
                "oom_regression": {"type": "boolean"},
                "gate": {"type": "object"},
            },
        },
    },
    {
        "name": "rank_kernels",
        "title": "Hopper SM90A Kernel Ranker",
        "description": (
            "Rank 2+ CUDA, PTX, or Triton kernel candidates for the same shape using Hopper SM90A compiler-IR "
            "features (ptxas registers/spills/SMEM, occupancy, WGMMA/TMA, Triton tile configs) with honest abstention."
        ),
        "annotations": _ro_annotations("Compiler-IR Same-Shape Kernel Ranker"),
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_paths": {"type": "array", "items": {"type": "string"}},
                "candidates": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "code": {"type": "string"},
                            "ptxas_log": {"type": "string"},
                        },
                        "required": ["name", "code"],
                    },
                },
                "ptxas_logs": {"type": "object", "additionalProperties": {"type": "string"}},
                "gpu": {"type": "string", "enum": ["b200", "h200", "h100", "a100", "l40s"], "default": "h200"},
            },
        },
        "outputSchema": {
            "type": "object",
            "required": ["gpu", "noise_floor_pct", "ranked"],
            "properties": {
                "gpu": {"type": "string"},
                "noise_floor_pct": {"type": "number"},
                "ranked": {"type": "array", "items": {"type": "object"}},
            },
        },
    },
    {
        "name": "analyze_kernel",
        "title": "Kernel Compiler-IR Analyzer",
        "description": (
            "Extract Hopper SM90A compiler-IR & microarchitectural features (ptxas registers/spills/SMEM, "
            "occupancy, WGMMA vs legacy MMA, TMA, Triton autotune tile configs, hazards) for a single kernel."
        ),
        "annotations": _ro_annotations("Hopper SM90A Kernel IR Analyzer"),
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "code": {"type": "string"},
                "filename": {"type": "string", "default": "kernel.cu"},
                "ptxas_log": {"type": "string"},
                "run_ptxas": {"type": "boolean", "default": True},
                "gpu": {"type": "string", "enum": ["b200", "h200", "h100", "a100", "l40s"], "default": "h200"},
            },
        },
        "outputSchema": {
            "type": "object",
            "required": ["kind", "analysis_mode", "ir_score", "resources", "instructions"],
            "properties": {
                "kind": {"type": "string"},
                "analysis_mode": {"type": "string"},
                "ir_score": {"type": "number"},
                "resources": {"type": "object"},
                "instructions": {"type": "object"},
                "hazards": {"type": "array", "items": {"type": "string"}},
            },
        },
    },
    {
        "name": "predict_op",
        "title": "GPU Operator Predictor",
        "description": (
            "Simulate a single GPU operator (gemm, attention, moe, elementwise, allreduce) on bare-metal "
            "calibrated B200/H200/H100/A100/L40S physics models with 95% CIs and bottleneck breakdown."
        ),
        "annotations": _ro_annotations("Calibrated GPU Operator Simulator"),
        "inputSchema": {
            "type": "object",
            "required": ["op"],
            "properties": {
                "op": {"type": "string", "enum": ["gemm", "attention", "moe", "elementwise", "allreduce"]},
                "gpu": {"type": "string", "enum": ["b200", "h200", "h100", "a100", "l40s"], "default": "h200"},
                "dtype": {"type": "string", "default": "bf16"},
                "m": {"type": "integer"},
                "n": {"type": "integer"},
                "k": {"type": "integer"},
                "batch": {"type": "integer"},
                "q_len": {"type": "integer"},
                "kv_len": {"type": "integer"},
                "n_q_heads": {"type": "integer"},
                "n_kv_heads": {"type": "integer"},
                "head_dim": {"type": "integer"},
                "kv_dtype": {"type": "string"},
                "num_tokens": {"type": "integer"},
                "hidden_dim": {"type": "integer"},
                "inter_dim": {"type": "integer"},
                "num_experts": {"type": "integer"},
                "top_k": {"type": "integer"},
                "ep_size": {"type": "integer"},
                "weight_dtype": {"type": "string"},
                "routing": {"type": "string"},
                "bytes_read": {"type": "integer"},
                "bytes_write": {"type": "integer"},
                "is_reduction": {"type": "boolean"},
                "msg_bytes": {"type": "integer"},
                "num_gpus": {"type": "integer"},
                "straggler_us": {"type": "number"},
                "power_limit_w": {"type": "number"},
                "node_class": {"type": "string", "enum": ["normal", "slow"]},
            },
        },
        "outputSchema": {
            "type": "object",
            "required": ["op_name", "predicted_us", "sol_us", "bottleneck"],
            "properties": {
                "op_name": {"type": "string"},
                "predicted_us": {"type": "number"},
                "ci_95_us": {"type": "array", "items": {"type": "number"}},
                "sol_us": {"type": "number"},
                "bottleneck": {"type": "string"},
            },
        },
    },
    {
        "name": "size_workload",
        "title": "Multi-GPU LLM Sizer",
        "description": (
            "Compare B200, H200, H100, A100, and L40S configurations for any built-in LLM alias or live "
            "HuggingFace org/model (fetches ~2 KB config.json only, zero weights): VRAM fit, KV budget, TTFT, tok/s/user, and $/1M tokens."
        ),
        "annotations": _hf_annotations("Multi-GPU LLM Workload Sizing"),
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string", "default": "llama-3-70b", "description": "Built-in alias (e.g. llama-3-70b) or public HuggingFace repo ID (e.g. Qwen/Qwen2.5-72B-Instruct, deepseek-ai/DeepSeek-V3)."},
                "dtype": {"type": "string"},
                "users": {"type": "integer", "default": 8},
                "context_len": {"type": "integer", "default": 8192},
                "hours": {"type": "number", "default": 4.0},
                "params_b": {"type": "number"},
            },
        },
        "outputSchema": {
            "type": "object",
            "required": ["memory_gb", "options", "recommended", "verdict"],
            "properties": {
                "memory_gb": {"type": "object"},
                "options": {"type": "array", "items": {"type": "object"}},
                "recommended": {"type": "string"},
                "verdict": {"type": "string"},
            },
        },
    },
    {
        "name": "certify_receipt",
        "title": "Cloud GPU Hardware Certifier",
        "description": (
            "Verify a bare-metal verify_gpu.py JSON receipt (B200/H200/H100/A100/L40S): checks SHA-256 integrity, "
            "cold-L2 memory bandwidth, 60s thermal soak droop, ECC deltas, PCIe/Disk I/O, and simulator accuracy (MAPE/tau)."
        ),
        "annotations": _ro_annotations("Bare-Metal GPU Receipt Certifier"),
        "inputSchema": {
            "type": "object",
            "properties": {
                "receipt_path": {"type": "string", "description": "Path to local verify_gpu.py JSON receipt (stdio mode)."},
                "receipt": {"type": "object", "description": "Inline verify_gpu.py JSON receipt object (remote HTTP mode)."},
                "include_sim_comparison": {"type": "boolean", "default": True},
            },
        },
        "outputSchema": {
            "type": "object",
            "required": ["verdict", "node_class"],
            "properties": {
                "verdict": {"type": "string", "enum": ["PASS", "DEGRADED", "LEMON"]},
                "node_class": {"type": "string"},
                "mape_pct": {"type": "number"},
                "kendall_tau": {"type": "number"},
            },
        },
    },
    {
        "name": "advise_workload",
        "title": "Cross-GPU Pareto Advisor",
        "description": (
            "Evaluate a PyTorch/Triton/CUDA script across bare-metal calibrated B200, H200, H100, A100, and L40S on CPU "
            "to rank VRAM fit, latency, Pareto frontier, and lowest $/1M steps. Executes trusted Python under FakeTensorMode (set ast_only=true for static parsing)."
        ),
        "annotations": _trace_annotations("Cross-GPU Cost/Latency Advisor"),
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "code": {"type": "string"},
                "filename": {"type": "string", "default": "model.py"},
                "dtype": {"type": "string", "default": "bf16"},
                "gpus": {"type": "array", "items": {"type": "string", "enum": ["b200", "h200", "h100", "a100", "l40s"]}},
                "shape": {"type": "string", "description": "Input tensor shape spec (e.g. '4,512,4096')."},
                "batch": {"type": "integer"},
                "seq": {"type": "integer"},
                "steps": {"type": "integer", "default": 1000},
                "backward": {"type": "boolean", "default": False},
                "entry": {"type": "string"},
                "ast_only": {"type": "boolean", "default": False},
                "optimize": {"type": "string", "enum": ["cost", "latency"], "default": "cost"},
                "max_latency_ms": {"type": "number"},
                "max_hourly_usd": {"type": "number"},
                "hourly_rates": {"type": "object", "additionalProperties": {"type": "number"}},
            },
        },
        "outputSchema": {
            "type": "object",
            "required": ["status", "options", "verdict"],
            "properties": {
                "status": {"type": "string"},
                "recommended_gpu": {"type": ["string", "null"]},
                "pareto_gpus": {"type": "array", "items": {"type": "string"}},
                "verdict": {"type": "string"},
                "options": {"type": "array", "items": {"type": "object"}},
            },
        },
    },
    {
        "name": "serve_sla",
        "title": "LLM Serving SLA Simulator",
        "description": (
            "Simulate continuous-batching vLLM/SGLang serving (KV-cache OOM cliff, TTFT, TPOT, tok/s/user, and $/1M output tokens) "
            "for any built-in LLM alias or live HuggingFace org/model (fetches ~2 KB config.json only, zero weights)."
        ),
        "annotations": _hf_annotations("Continuous-Batching LLM Serving Simulator"),
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string", "default": "llama-3-70b", "description": "Built-in alias or public HuggingFace repo ID (e.g. Qwen/Qwen2.5-72B-Instruct, Qwen/Qwen3-235B-A22B)."},
                "gpu": {"type": "string", "enum": ["b200", "h200", "h100", "a100", "l40s"], "default": "h200"},
                "tp": {"type": "integer", "default": 1},
                "dtype": {"type": "string"},
                "kv_dtype": {"type": "string", "default": "fp8"},
                "prompt_len": {"type": "integer", "default": 4096},
                "output_len": {"type": "integer", "default": 512},
                "engine": {"type": "string", "enum": ["vllm", "sglang"], "default": "vllm"},
                "concurrencies": {"type": "array", "items": {"type": "integer"}},
                "max_ttft_ms": {"type": "number", "default": 1000.0},
                "max_tpot_ms": {"type": "number", "default": 50.0},
                "params_b": {"type": "number"},
            },
        },
        "outputSchema": {
            "type": "object",
            "required": ["model", "max_concurrent_before_oom", "max_sla_concurrency", "sweep", "verdict"],
            "properties": {
                "model": {"type": "string"},
                "max_concurrent_before_oom": {"type": "integer"},
                "max_sla_concurrency": {"type": "integer"},
                "verdict": {"type": "string"},
                "sweep": {"type": "array", "items": {"type": "object"}},
            },
        },
    },
]

TOOL_HANDLERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "dryrun_script": _tool_dryrun_script,
    "sol_headroom": _tool_sol_headroom,
    "diff_variants": _tool_diff_variants,
    "rank_kernels": _tool_rank_kernels,
    "analyze_kernel": _tool_analyze_kernel,
    "predict_op": _tool_predict_op,
    "size_workload": _tool_size_workload,
    "certify_receipt": _tool_certify_receipt,
    "advise_workload": _tool_advise_workload,
    "serve_sla": _tool_serve_sla,
}

RESOURCE_DEFINITIONS: list[dict[str, Any]] = [
    {
        "uri": "gpudyno://hardware/specs",
        "name": "Calibrated GPU Hardware Specs",
        "description": "Empirical B200, H200 SXM, H100 SXM5, A100 80GB, and L40S specs, HBM curves, and noise floors.",
        "mimeType": "application/json",
    },
    {
        "uri": "gpudyno://models/catalog",
        "name": "LLM Sizing Model Catalog",
        "description": "Pre-configured open-weight LLM architectures supported by size_workload and serve_sla.",
        "mimeType": "application/json",
    },
    {
        "uri": "gpudyno://calibration/packs",
        "name": "Stack-Versioned Calibration Packs",
        "description": "Bare-metal validation status (B200, H200, H100, A100, L40S), MAPE, Kendall tau, and stack versions per GPU SKU.",
        "mimeType": "application/json",
    },
]


def _read_resource(uri: str) -> dict[str, Any]:
    if uri == "gpudyno://hardware/specs":
        specs_payload = {
            key: {
                "name": spec.name,
                "arch": spec.arch,
                "sm_count": spec.sm_count,
                "hbm_capacity_gb": spec.hbm_capacity_gb,
                "hbm_peak_tb_s": spec.hbm_peak_tb_s,
                "l2_cache_mib": round(spec.l2_cache_bytes / (1024 * 1024), 1),
                "sustained_tflops": spec.sustained_tflops,
                "abstention_threshold_pct": spec.abstention_threshold * 100.0,
                "default_hourly_usd": DEFAULT_HOURLY_RATES.get(key),
            }
            for key, spec in SPECS.items()
        }
        return {"uri": uri, "mimeType": "application/json", "text": json.dumps(specs_payload, indent=2)}
    if uri == "gpudyno://models/catalog":
        cat_payload = {k: asdict(v) for k, v in MODEL_CATALOG.items()}
        return {"uri": uri, "mimeType": "application/json", "text": json.dumps(cat_payload, indent=2)}
    if uri == "gpudyno://calibration/packs":
        packs_payload = [p.to_dict() for p in list_calibration_packs()]
        return {"uri": uri, "mimeType": "application/json", "text": json.dumps(packs_payload, indent=2)}
    raise KeyError(f"Unknown resource URI: {uri}")


_REMOTE_DISALLOWED_PATH_KEYS = REMOTE_DISALLOWED_PATH_KEYS


class GpudynoMCPServer:
    """JSON-RPC 2.0 MCP server supporting local stdio and remote Streamable HTTP."""

    def __init__(self, *, remote: bool = False, allow_untrusted_code: bool | None = None) -> None:
        self.initialized = False
        self.protocol_version = DEFAULT_PROTOCOL_VERSION
        self.remote = remote
        self.allow_untrusted_code = (not remote) if allow_untrusted_code is None else allow_untrusted_code

    def handle_message(self, msg: Any) -> dict[str, Any] | None:
        """Process a single parsed JSON-RPC 2.0 message. Returns a response dict or None for notifications."""
        if not isinstance(msg, dict):
            return self._error(None, JSONRPC_INVALID_REQUEST, "JSON-RPC message must be an object.")

        req_id = msg.get("id")
        is_notification = "id" not in msg
        method = msg.get("method")
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

        if msg.get("jsonrpc") != "2.0" or not isinstance(method, str):
            return None if is_notification else self._error(req_id, JSONRPC_INVALID_REQUEST, "Invalid JSON-RPC 2.0 request.")

        # Notifications do not receive responses per JSON-RPC 2.0
        if method == "notifications/initialized":
            self.initialized = True
            return None
        if method.startswith("notifications/"):
            return None

        if method == "initialize":
            client_ver = str(params.get("protocolVersion") or DEFAULT_PROTOCOL_VERSION)
            self.protocol_version = client_ver if client_ver in SUPPORTED_PROTOCOL_VERSIONS else SUPPORTED_PROTOCOL_VERSIONS[0]
            return self._result(
                req_id,
                {
                    "protocolVersion": self.protocol_version,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                    },
                    "serverInfo": {
                        "name": "gpudyno",
                        "version": __version__,
                    },
                },
            )

        if method == "ping":
            return self._result(req_id, {})

        if method == "tools/list":
            return self._result(req_id, {"tools": TOOL_DEFINITIONS})

        if method == "tools/call":
            tool_name = params.get("name")
            tool_args = params.get("arguments")
            if not isinstance(tool_name, str) or tool_name not in TOOL_HANDLERS:
                return self._error(req_id, JSONRPC_INVALID_PARAMS, f"Unknown tool: {tool_name}")
            if tool_args is None:
                tool_args = {}
            if not isinstance(tool_args, dict):
                return self._error(req_id, JSONRPC_INVALID_PARAMS, "Tool 'arguments' must be a JSON object.")

            if self.remote:
                bad_keys = [k for k in _REMOTE_DISALLOWED_PATH_KEYS if tool_args.get(k)]
                if tool_name == "rank_kernels" and isinstance(tool_args.get("candidates"), list):
                    if any(isinstance(c, dict) and c.get("file_path") for c in tool_args["candidates"]):
                        bad_keys.append("candidates[].file_path")
                if tool_name in ("size_workload", "serve_sla"):
                    m_val = str(tool_args.get("model") or "").strip()
                    if m_val.startswith(("/", ".")) or m_val.endswith(".json"):
                        bad_keys.append("model (local path)")
                if bad_keys:
                    err_payload = {
                        "error": "RemotePathNotAllowed",
                        "message": (
                            f"Remote HTTP MCP does not read server filesystem paths ({', '.join(bad_keys)}). "
                            "Pass inline 'code', 'before_code'/'after_code', 'candidates', or 'receipt' instead."
                        ),
                    }
                    return self._result(
                        req_id,
                        {
                            "content": [{"type": "text", "text": json.dumps(err_payload, indent=2)}],
                            "isError": True,
                        },
                    )

                allowed, reason = validate_remote_code_execution(
                    tool_name, tool_args, allow_untrusted_code=self.allow_untrusted_code
                )
                if not allowed:
                    err_payload = {
                        "error": "RemoteCodeExecutionDisabled",
                        "message": reason,
                    }
                    return self._result(
                        req_id,
                        {
                            "content": [{"type": "text", "text": json.dumps(err_payload, indent=2)}],
                            "isError": True,
                        },
                    )
                if not self.allow_untrusted_code and tool_name == "analyze_kernel":
                    tool_args = {**tool_args, "run_ptxas": False}

            # Isolate stdout under TRACE_LOCK so concurrent HTTP/MCP tool calls never cross-talk stdout
            captured_stdout = io.StringIO()
            try:
                with TRACE_LOCK, contextlib.redirect_stdout(captured_stdout):
                    payload = TOOL_HANDLERS[tool_name](tool_args)
                return self._result(
                    req_id,
                    {
                        "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                        "structuredContent": payload,
                        "isError": False,
                    },
                )
            except Exception as exc:
                err_payload = {
                    "error": type(exc).__name__,
                    "message": str(exc),
                }
                return self._result(
                    req_id,
                    {
                        "content": [{"type": "text", "text": json.dumps(err_payload, indent=2)}],
                        "isError": True,
                    },
                )

        if method == "prompts/list":
            return self._result(req_id, {"prompts": []})

        if method == "resources/list":
            return self._result(req_id, {"resources": RESOURCE_DEFINITIONS})

        if method == "resources/read":
            uri = params.get("uri")
            if not isinstance(uri, str):
                return self._error(req_id, JSONRPC_INVALID_PARAMS, "Missing required 'uri' parameter.")
            try:
                res = _read_resource(uri)
                return self._result(req_id, {"contents": [res]})
            except KeyError as exc:
                return self._error(req_id, JSONRPC_INVALID_PARAMS, str(exc))

        return None if is_notification else self._error(req_id, JSONRPC_METHOD_NOT_FOUND, f"Method not found: {method}")

    @staticmethod
    def _result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    def serve_stdio(self, stdin: TextIO | None = None, stdout: TextIO | None = None, stderr: TextIO | None = None) -> None:
        """Run the newline-delimited JSON-RPC 2.0 MCP stdio loop until EOF."""
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout
        err_stream = stderr or sys.stderr

        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                resp = self._error(None, JSONRPC_PARSE_ERROR, f"Invalid JSON: {exc}")
                out_stream.write(json.dumps(resp) + "\n")
                out_stream.flush()
                continue

            try:
                resp = self.handle_message(msg)
            except Exception as exc:  # pragma: no cover - safety net
                err_stream.write(f"[gpudyno-mcp] unhandled error: {traceback.format_exc()}\n")
                err_stream.flush()
                req_id = msg.get("id") if isinstance(msg, dict) else None
                resp = self._error(req_id, JSONRPC_INTERNAL_ERROR, str(exc)) if req_id is not None else None

            if resp is not None:
                out_stream.write(json.dumps(resp) + "\n")
                out_stream.flush()


def get_client_config_snippets() -> dict[str, Any]:
    """Return ready-to-paste MCP client configuration snippets (remote Streamable HTTP + local stdio)."""
    return {
        "claude_code_remote_http": "claude mcp add --transport http gpudyno https://gpudyno.dev/mcp",
        "claude_code_local_stdio": "claude mcp add gpudyno -- uvx gpudyno mcp",
        "remote_streamable_http_json": {
            "mcpServers": {
                "gpudyno": {
                    "type": "http",
                    "url": "https://gpudyno.dev/mcp",
                }
            }
        },
        "claude_desktop_or_cursor_mcp_json": {
            "mcpServers": {
                "gpudyno": {
                    "command": "uvx",
                    "args": ["gpudyno", "mcp"],
                }
            }
        },
        "codex_toml": '[mcp_servers.gpudyno]\nurl = "https://gpudyno.dev/mcp"',
    }
