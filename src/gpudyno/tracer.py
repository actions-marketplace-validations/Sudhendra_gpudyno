"""Zero-GPU PyTorch FakeTensor CPU Tracer for H200 SXM Dry-Run Simulation.

Executes real PyTorch `.py` models and scripts on CPU using `FakeTensorMode` +
nested `TorchFunctionMode` / `TorchDispatchMode`:
- Zero GPU required, zero real weight RAM allocated (even 70B models trace in <1s).
- Shims `torch.cuda` calls so unmodified CUDA scripts run dry on a laptop.
- Catches real runtime crashes (shape mismatches, rank errors, dtype errors) on CPU.
- Intercepts high-level fused CUDA primitives (`F.scaled_dot_product_attention`,
  `F.rms_norm`, `F.layer_norm`, `F.softmax`, `torch._scaled_mm`) alongside lowered
  ATen GEMM and elementwise/reduction ops.
- Tracks real peak VRAM (weights + inputs + live activation watermark + optional
  backward/AdamW states + CUDA caching-allocator overhead).
- Detects consecutive unfused elementwise/reduction chains (`torch.compile` fusion wins).
"""

from __future__ import annotations

import contextlib
import importlib.util
import inspect
import math
import sys
import threading
import traceback
import warnings
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .analytical import (
    SimResult,
    simulate_attention,
    simulate_elementwise,
    simulate_gemm,
)
from .hardware import H100_SXM, H200_SXM, H200Spec


@dataclass
class TracedOp:
    label: str
    op_type: str  # "gemm", "attention", "elementwise", "reduction", "conv", "other"
    sim: SimResult
    bytes_read: int = 0
    bytes_write: int = 0
    vram_mb: float = 0.0
    fusible: bool = False


@dataclass
class FusionOpportunity:
    start_idx: int
    end_idx: int
    op_labels: list[str]
    unfused_us: float
    fused_us: float
    saved_us: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "ops": self.op_labels,
            "count": len(self.op_labels),
            "unfused_us": round(self.unfused_us, 2),
            "fused_us": round(self.fused_us, 2),
            "saved_us": round(self.saved_us, 2),
        }


@dataclass
class TraceResult:
    status: str  # "OK", "CRASH_DETECTED", "NO_OPS"
    trace_mode: str  # "pytorch_faketensor"
    ops: list[TracedOp] = field(default_factory=list)
    weights_gb: float = 0.0
    inputs_gb: float = 0.0
    activations_peak_gb: float = 0.0
    optimizer_gb: float = 0.0
    allocator_overhead_gb: float = 0.5
    total_vram_gb: float = 0.5
    fusion_opportunities: list[FusionOpportunity] = field(default_factory=list)
    crash_type: str | None = None
    crash_message: str | None = None
    crash_location: str | None = None
    entry_used: str = ""
    unknown_ops: list[str] = field(default_factory=list)
    coverage: str = "full"  # "full" | "partial"
    notes: list[str] = field(default_factory=list)


def torch_available() -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import torch  # noqa: F401
        return True
    except Exception:
        return False


# Global lock protecting torch monkeypatches, sys.path, and stdout capture during concurrent HTTP/MCP tracing
TRACE_LOCK = threading.RLock()


def _dtype_str_from_torch(dt: Any) -> str:
    s = str(dt).replace("torch.", "").lower()
    mapping = {
        "bfloat16": "bf16",
        "float16": "fp16",
        "float32": "fp32",
        "float64": "fp64",
        "float8_e4m3fn": "fp8",
        "float8_e5m2": "fp8",
        "int8": "int8",
        "uint8": "int8",
    }
    return mapping.get(s, "bf16")


def _torch_dtype_from_str(torch: Any, dt: str) -> Any:
    mapping = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
        "fp64": torch.float64,
        "fp8": getattr(torch, "float8_e4m3fn", torch.bfloat16),
    }
    return mapping.get(dt.lower(), torch.bfloat16)


def _tensor_nbytes(t: Any) -> int:
    try:
        return int(t.numel()) * int(t.element_size())
    except Exception:
        return 0


def _collect_tensors(obj: Any, out: list[Any], torch: Any) -> None:
    if isinstance(obj, torch.Tensor):
        out.append(obj)
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            _collect_tensors(item, out, torch)
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_tensors(v, out, torch)


# Zero-cost metadata / view / shape ops in CUDA (launch no GPU kernel)
_FREE_OP_PREFIXES = (
    "aten.view",
    "aten._unsafe_view",
    "aten.reshape",
    "aten.transpose",
    "aten.t.",
    "aten.permute",
    "aten.slice",
    "aten.select",
    "aten.expand",
    "aten.unsqueeze",
    "aten.squeeze",
    "aten.detach",
    "aten.alias",
    "aten.as_strided",
    "aten.split",
    "aten.chunk",
    "aten.unbind",
    "aten.narrow",
    "aten.flatten",
    "aten.unflatten",
    "aten.movedim",
    "aten.swapaxes",
    "aten.broadcast_to",
    "aten.conj",
    "aten.is_same_size",
    "aten._local_scalar_dense",
    "prim.",
)

# Tensor creation ops (tracked for VRAM, not counted as compute latency during setup)
_CREATION_OP_PREFIXES = (
    "aten.empty",
    "aten.randn",
    "aten.rand.",
    "aten.zeros",
    "aten.ones",
    "aten.full",
    "aten.arange",
    "aten.linspace",
    "aten.new_empty",
    "aten.new_zeros",
    "aten.new_ones",
    "aten.scalar_tensor",
    "aten.lift_fresh",
    "aten.normal_",
    "aten.uniform_",
    "aten.kaiming_",
    "aten.fill_",
    "aten.zero_",
    "aten.bernoulli",
)

_REDUCTION_OPS = {
    "mean",
    "sum",
    "amax",
    "amin",
    "max",
    "min",
    "prod",
    "var",
    "std",
    "norm",
    "linalg_vector_norm",
    "argmax",
    "argmin",
    "cumsum",
    "logsumexp",
    "_softmax",
    "softmax",
    "native_layer_norm",
    "rms_norm",
}

_ELEMENTWISE_OPS = {
    "add",
    "add_",
    "sub",
    "sub_",
    "mul",
    "mul_",
    "div",
    "div_",
    "pow",
    "rsqrt",
    "sqrt",
    "exp",
    "log",
    "silu",
    "gelu",
    "relu",
    "relu_",
    "sigmoid",
    "tanh",
    "neg",
    "abs",
    "clamp",
    "where",
    "masked_fill",
    "masked_fill_",
    "copy_",
    "_to_copy",
    "clone",
    "contiguous",
    "cat",
    "stack",
    "embedding",
    "index_select",
    "gather",
    "scatter",
    "dropout",
    "native_dropout",
    "cos",
    "sin",
    "reciprocal",
    "gt",
    "lt",
    "ge",
    "le",
    "eq",
    "ne",
    "bitwise_and",
    "bitwise_or",
    "triu",
    "tril",
    "pad",
    "constant_pad_nd",
    "repeat",
}


class _DummyCudaEvent:
    def __init__(self, enable_timing: bool = False):
        self.enable_timing = enable_timing

    def record(self, stream: Any = None) -> None:
        pass

    def synchronize(self) -> None:
        pass

    def elapsed_time(self, end_event: Any) -> float:
        return 0.0


def _is_cuda_device(val: Any) -> bool:
    if isinstance(val, str):
        return val.lower().startswith("cuda")
    if hasattr(val, "type"):
        return str(val.type).lower() == "cuda"
    return False


def _rewrite_cuda_args(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Redirect `device='cuda'` / `to('cuda')` to `'cpu'` inside FakeTensorMode so
    unmodified CUDA scripts dry-run cleanly even on macOS / CPU-only PyTorch builds."""
    new_kwargs = dict(kwargs)
    if "device" in new_kwargs and _is_cuda_device(new_kwargs["device"]):
        new_kwargs["device"] = "cpu"
    new_args = tuple("cpu" if _is_cuda_device(a) else a for a in args)
    return new_args, new_kwargs


@contextlib.contextmanager
def _shim_cuda_for_cpu_dryrun(torch: Any):
    """Temporarily shim torch.cuda queries and `.cuda()` so unmodified CUDA scripts run on CPU."""
    saved: list[tuple[Any, str, Any]] = []

    def _patch(obj: Any, attr: str, val: Any) -> None:
        if hasattr(obj, attr):
            saved.append((obj, attr, getattr(obj, attr)))
            setattr(obj, attr, val)

    orig_tensor_cuda = torch.Tensor.cuda
    orig_module_cuda = torch.nn.Module.cuda
    orig_module_to = torch.nn.Module.to

    def _fake_module_to(self, *args, **kwargs):
        a2, kw2 = _rewrite_cuda_args(args, kwargs)
        return orig_module_to(self, *a2, **kw2)

    def _safe_fake_module_apply(self, fn, recurse=True):
        """Convert module parameters/buffers under FakeTensorMode without swap_tensors.

        PyTorch 2.15+ routes FakeTensor parameters in Module._apply() through
        torch.utils.swap_tensors(), which fails when FakeTensor carries internal weakrefs.
        """
        memo: dict[int, Any] = {}

        def _apply_rec(mod: Any, do_recurse: bool) -> Any:
            if do_recurse:
                for child in mod.children():
                    if type(child)._apply is _safe_fake_module_apply:
                        _apply_rec(child, True)
                    else:
                        child._apply(fn)
            for key, param in list(mod._parameters.items()):
                if param is None:
                    continue
                pid = id(param)
                if pid in memo:
                    mod._parameters[key] = memo[pid]
                    continue
                with torch.no_grad():
                    param_applied = fn(param)
                if param_applied is param:
                    memo[pid] = param
                    continue
                out_param = (
                    param_applied
                    if isinstance(param_applied, torch.nn.Parameter)
                    else torch.nn.Parameter(param_applied, requires_grad=param.requires_grad)
                )
                if param.grad is not None:
                    with torch.no_grad():
                        grad_applied = fn(param.grad)
                    out_param.grad = grad_applied.requires_grad_(param.grad.requires_grad)
                memo[pid] = out_param
                mod._parameters[key] = out_param
            for key, buf in list(mod._buffers.items()):
                if buf is not None:
                    mod._buffers[key] = fn(buf)
            return mod

        return _apply_rec(self, recurse)

    _patch(torch.cuda, "is_available", lambda: True)
    _patch(torch.cuda, "device_count", lambda: 1)
    _patch(torch.cuda, "current_device", lambda: 0)
    _patch(torch.cuda, "synchronize", lambda device=None: None)
    _patch(torch.cuda, "empty_cache", lambda: None)
    _patch(torch.cuda, "manual_seed", lambda seed: None)
    _patch(torch.cuda, "manual_seed_all", lambda seed: None)
    _patch(torch.cuda, "Event", _DummyCudaEvent)
    _patch(torch.Tensor, "cuda", lambda self, device=None, non_blocking=False, memory_format=torch.preserve_format: self)
    _patch(torch.nn.Module, "cuda", lambda self, device=None: self)
    _patch(torch.nn.Module, "to", _fake_module_to)
    _patch(torch.nn.Module, "_apply", _safe_fake_module_apply)
    try:
        yield
    finally:
        for obj, attr, val in reversed(saved):
            setattr(obj, attr, val)


def _detect_fusion_chains(ops: list[TracedOp], hw: H200Spec) -> list[FusionOpportunity]:
    """Find consecutive unfused elementwise/reduction ops that torch.compile would fuse."""
    chains: list[FusionOpportunity] = []
    i = 0
    n = len(ops)
    while i < n:
        if not ops[i].fusible:
            i += 1
            continue
        j = i
        while j < n and ops[j].fusible:
            j += 1
        length = j - i
        if length >= 3:
            sub = ops[i:j]
            unfused_us = sum(o.sim.predicted_us for o in sub)
            # Fused kernel reads the chain's first input and writes the final output once
            fused_read = max(sub[0].bytes_read, 1)
            fused_write = max(sub[-1].bytes_write, 1)
            has_red = any(o.op_type == "reduction" for o in sub)
            fused_sim = simulate_elementwise(
                bytes_read=fused_read,
                bytes_write=fused_write,
                is_reduction=has_red,
                use_graph=True,
                cold_l2=False,
                hw=hw,
            )
            saved = unfused_us - fused_sim.predicted_us
            if saved > 1.5:
                chains.append(
                    FusionOpportunity(
                        start_idx=i,
                        end_idx=j - 1,
                        op_labels=[o.label for o in sub],
                        unfused_us=unfused_us,
                        fused_us=fused_sim.predicted_us,
                        saved_us=saved,
                    )
                )
        i = j
    return chains


def _extract_crash_location(exc: BaseException, target_path: Path) -> str:
    tb = traceback.extract_tb(exc.__traceback__)
    target_resolved = str(target_path.resolve())
    for frame in reversed(tb):
        if frame.filename == str(target_path) or frame.filename == target_resolved or Path(frame.filename).name == target_path.name:
            return f"{target_path.name}:{frame.lineno} in {frame.name} ({frame.line})"
    if tb:
        last = tb[-1]
        return f"{Path(last.filename).name}:{last.lineno} in {last.name}"
    return target_path.name


def _infer_module_input_shape(
    mod_cls: type,
    mod_instance: Any,
    ns: dict[str, Any],
    batch_override: int | None,
    seq_override: int | None,
) -> tuple[int, ...]:
    """Infer a sensible (B, S, H) or (B, H) input tensor shape for an nn.Module."""
    batch = batch_override or ns.get("BATCH") or ns.get("BATCH_SIZE") or ns.get("B") or ns.get("batch_size") or 8
    seq = seq_override or ns.get("SEQ") or ns.get("SEQ_LEN") or ns.get("T") or ns.get("seq_len")
    hidden = ns.get("HIDDEN") or ns.get("D_MODEL") or ns.get("EMBED_DIM") or ns.get("hidden_size")

    # Inspect first layer of the module if hidden wasn't explicit
    if hidden is None:
        for sub in mod_instance.modules():
            if sub is mod_instance:
                continue
            if hasattr(sub, "normalized_shape") and sub.normalized_shape:
                hidden = int(sub.normalized_shape[0])
                break
            if hasattr(sub, "in_features"):
                hidden = int(sub.in_features)
                break
    hidden = int(hidden or 4096)

    if seq is not None:
        return (int(batch), int(seq), hidden)
    # If module contains attention/norm, default to 3D sequence input
    src = ""
    try:
        src = inspect.getsource(mod_cls)
    except Exception:
        pass
    if "attention" in src.lower() or "seq" in src.lower() or "norm" in src.lower():
        return (int(batch), 512, hidden)
    return (int(batch), hidden)


def parse_input_shapes(shape_spec: str, torch_mod: Any, default_dtype: Any, requires_grad: bool = False) -> list[Any]:
    """Parse `--shape` string like '4,512,4096' or '4,512:int64;4,512,4096' into FakeTensors."""
    tensors: list[Any] = []
    for part in [s.strip() for s in shape_spec.split(";") if s.strip()]:
        dtype_tag: str | None = None
        if ":" in part:
            part, dtype_tag = part.split(":", 1)
            dtype_tag = dtype_tag.strip().lower()
        dims_raw = part.replace("x", ",").replace("X", ",").strip("()[] ")
        dims = tuple(int(d.strip()) for d in dims_raw.split(",") if d.strip())
        if not dims or any(d <= 0 for d in dims):
            raise ValueError(f"Invalid --shape dimension spec '{part}'. Example: '4,512,4096' or '4,512:int64'.")
        if dtype_tag in ("int", "int64", "long", "int32", "i64", "i32"):
            dt = torch_mod.int32 if dtype_tag in ("int32", "i32") else torch_mod.long
            tensors.append(torch_mod.randint(0, 1024, dims, device="cpu", dtype=dt))
        else:
            dt = _torch_dtype_from_str(torch_mod, dtype_tag) if dtype_tag else default_dtype
            tensors.append(torch_mod.randn(*dims, device="cpu", dtype=dt, requires_grad=requires_grad))
    if not tensors:
        raise ValueError(f"Empty --shape spec '{shape_spec}'.")
    return tensors


def trace_pytorch_file(
    file_path: Path | str,
    dtype: str = "bf16",
    batch_override: int | None = None,
    seq_override: int | None = None,
    input_shape: str | None = None,
    backward: bool = False,
    entry: str | None = None,
    use_graph: bool = True,
    hw: H200Spec = H200_SXM,
) -> TraceResult:
    """Dry-run a real PyTorch `.py` file on CPU using FakeTensorMode.

    Returns traced ops, peak VRAM breakdown, fusion opportunities, or exact crash details.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import logging
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.overrides import TorchFunctionMode
        from torch.utils._python_dispatch import TorchDispatchMode

        logging.getLogger("torch._subclasses.fake_tensor").setLevel(logging.CRITICAL)

    p = Path(file_path).resolve()
    target_dtype = _torch_dtype_from_str(torch, dtype)
    ops: list[TracedOp] = []
    notes: list[str] = []

    # Shared state between high-level TorchFunctionMode and low-level TorchDispatchMode
    state: dict[str, Any] = {
        "recording": False,
        "high_level_depth": 0,
        "last_output_bytes": 0,
        "live_act_bytes": 0,
        "peak_act_bytes": 0,
        "live_storages": {},  # storage_key -> nbytes (decremented via weakref.finalize on free)
        "persistent_storages": set(),  # weights/buffers/inputs already accounted for separately
        "unknown_ops": [],
    }

    def _storage_key_and_obj(t: Any) -> tuple[int, Any, int]:
        try:
            st = t.untyped_storage()
            skey = int(getattr(st, "_cdata", id(st)))
            sbytes = int(st.nbytes()) if hasattr(st, "nbytes") else 0
            return skey, st, (sbytes if sbytes > 0 else _tensor_nbytes(t))
        except Exception:
            return id(t), t, _tensor_nbytes(t)

    def _mark_persistent(tensors: list[Any]) -> None:
        for t in tensors:
            if isinstance(t, torch.Tensor):
                skey, _, _ = _storage_key_and_obj(t)
                state["persistent_storages"].add(skey)

    def _reset_act_tracker() -> None:
        state["peak_act_bytes"] = 0
        state["live_act_bytes"] = 0
        state["live_storages"].clear()

    def _account_vram(tensors: list[Any], is_recording: bool) -> None:
        if not is_recording:
            return
        live_map: dict[int, int] = state["live_storages"]
        persistent: set[int] = state["persistent_storages"]
        for t in tensors:
            skey, st, nb = _storage_key_and_obj(t)
            if nb <= 0 or skey in persistent or skey in live_map:
                continue
            live_map[skey] = nb
            state["live_act_bytes"] += nb
            if state["live_act_bytes"] > state["peak_act_bytes"]:
                state["peak_act_bytes"] = state["live_act_bytes"]

            def _on_free(k: int = skey, n: int = nb, lm: dict[int, int] = live_map, st_dict: dict[str, Any] = state) -> None:
                if lm.pop(k, None) is not None:
                    st_dict["live_act_bytes"] = max(0, st_dict["live_act_bytes"] - n)

            try:
                weakref.finalize(st, _on_free)
            except TypeError:
                pass

    def _is_l2_warm(read_bytes: int) -> bool:
        # Inter-op activation reuse: if previous op's output was small enough to stay resident in H200 L2 (60 MiB)
        prev = state["last_output_bytes"]
        return prev > 0 and read_bytes <= hw.l2_cache_bytes * 0.65 and prev <= hw.l2_cache_bytes * 0.65

    class HighLevelFusedMode(TorchFunctionMode):
        """Intercept fused CUDA primitives (SDPA, RMSNorm, LayerNorm, Softmax, _scaled_mm)
        before FakeTensor decomposes them into CPU-style unfused ops."""

        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            args, kwargs = _rewrite_cuda_args(args, kwargs)
            if not state["recording"] or state["high_level_depth"] > 0:
                return func(*args, **kwargs)

            fname = getattr(func, "__name__", "")
            is_sdpa = func is F.scaled_dot_product_attention or fname == "scaled_dot_product_attention"
            is_rms = (hasattr(F, "rms_norm") and func is F.rms_norm) or fname == "rms_norm"
            is_ln = func is F.layer_norm or fname == "layer_norm"
            is_sm = func is F.softmax or fname == "softmax"
            is_scaled_mm = hasattr(torch, "_scaled_mm") and func is torch._scaled_mm

            if not (is_sdpa or is_rms or is_ln or is_sm or is_scaled_mm):
                return func(*args, **kwargs)

            state["high_level_depth"] += 1
            try:
                out = func(*args, **kwargs)
            finally:
                state["high_level_depth"] -= 1

            out_tensors: list[Any] = []
            _collect_tensors(out, out_tensors, torch)
            _account_vram(out_tensors, True)
            out_bytes = sum(_tensor_nbytes(t) for t in out_tensors)

            if is_sdpa and len(args) >= 3 and all(isinstance(args[i], torch.Tensor) for i in range(3)):
                q, k_t, v_t = args[0], args[1], args[2]
                if q.ndim == 4:
                    b_sz, qh, ql, hd = q.shape
                    kvh = k_t.shape[1]
                    kvl = k_t.shape[2]
                elif q.ndim == 3:
                    b_sz, ql, hd = q.shape
                    qh = kvh = 1
                    kvl = k_t.shape[1]
                else:
                    b_sz, qh, kvh, ql, kvl, hd = 1, 1, 1, q.shape[-2], k_t.shape[-2], q.shape[-1]
                dt_q = _dtype_str_from_torch(q.dtype)
                dt_kv = _dtype_str_from_torch(k_t.dtype)
                is_causal_arg = kwargs.get("is_causal")
                if is_causal_arg is None and len(args) >= 6:
                    is_causal_arg = bool(args[5])
                elif is_causal_arg is not None:
                    is_causal_arg = bool(is_causal_arg)
                else:
                    is_causal_arg = False
                sim = simulate_attention(
                    batch=int(b_sz),
                    q_len=int(ql),
                    kv_len=int(kvl),
                    n_q_heads=int(qh),
                    n_kv_heads=int(kvh),
                    head_dim=int(hd),
                    dtype=dt_q,
                    kv_dtype=dt_kv,
                    is_causal=is_causal_arg,
                    use_graph=use_graph,
                    hw=hw,
                )
                ops.append(
                    TracedOp(
                        label=f"F.sdpa(B={b_sz}, H={qh}/{kvh}, Q={ql}, KV={kvl}, D={hd})",
                        op_type="attention",
                        sim=sim,
                        bytes_read=_tensor_nbytes(q) + _tensor_nbytes(k_t) + _tensor_nbytes(v_t),
                        bytes_write=out_bytes,
                        vram_mb=out_bytes / 1e6,
                        fusible=False,
                    )
                )
            elif (is_rms or is_ln or is_sm) and args and isinstance(args[0], torch.Tensor):
                x = args[0]
                in_bytes = _tensor_nbytes(x)
                w_bytes = _tensor_nbytes(args[2]) if len(args) >= 3 and isinstance(args[2], torch.Tensor) else 0
                warm = _is_l2_warm(in_bytes)
                sim = simulate_elementwise(
                    bytes_read=in_bytes + w_bytes,
                    bytes_write=out_bytes or in_bytes,
                    is_reduction=True,
                    use_graph=use_graph,
                    cold_l2=not warm,
                    hw=hw,
                )
                tag = "F.rms_norm" if is_rms else "F.layer_norm" if is_ln else "F.softmax"
                ops.append(
                    TracedOp(
                        label=f"{tag}({tuple(x.shape)}, {_dtype_str_from_torch(x.dtype)})",
                        op_type="reduction",
                        sim=sim,
                        bytes_read=in_bytes + w_bytes,
                        bytes_write=out_bytes or in_bytes,
                        vram_mb=(out_bytes or in_bytes) / 1e6,
                        fusible=False,  # already a fused kernel
                    )
                )
            elif is_scaled_mm and len(args) >= 2 and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
                a, b = args[0], args[1]
                m_dim, k_dim = int(a.shape[-2]), int(a.shape[-1])
                n_dim = int(b.shape[-1])
                sim = simulate_gemm(m=m_dim, n=n_dim, k=k_dim, dtype="fp8", use_graph=use_graph, cold_l2=True, hw=hw)
                ops.append(
                    TracedOp(
                        label=f"scaled_mm({m_dim}x{k_dim} @ {k_dim}x{n_dim}, fp8)",
                        op_type="gemm",
                        sim=sim,
                        bytes_read=_tensor_nbytes(a) + _tensor_nbytes(b),
                        bytes_write=out_bytes,
                        vram_mb=out_bytes / 1e6,
                        fusible=False,
                    )
                )

            state["last_output_bytes"] = out_bytes
            return out

    class LowLevelAtenMode(TorchDispatchMode):
        """Capture every real lowered ATen op executed under FakeTensorMode."""

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            if not state["recording"] or state["high_level_depth"] > 0:
                return out

            op_str = str(func)
            if any(op_str.startswith(pfx) for pfx in _FREE_OP_PREFIXES):
                return out
            if any(op_str.startswith(pfx) for pfx in _CREATION_OP_PREFIXES):
                out_t: list[Any] = []
                _collect_tensors(out, out_t, torch)
                _account_vram(out_t, True)
                return out

            in_tensors: list[Any] = []
            _collect_tensors(args, in_tensors, torch)
            _collect_tensors(kwargs, in_tensors, torch)
            out_tensors: list[Any] = []
            _collect_tensors(out, out_tensors, torch)
            _account_vram(out_tensors, True)

            in_bytes = sum(_tensor_nbytes(t) for t in in_tensors)
            out_bytes = sum(_tensor_nbytes(t) for t in out_tensors)

            short = op_str.split(".")[1] if "." in op_str else op_str

            # 1. Dense GEMMs: mm, addmm, bmm
            if short == "mm" and len(args) >= 2 and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
                a, b = args[0], args[1]
                m_dim, k_dim = int(a.shape[0]), int(a.shape[1])
                n_dim = int(b.shape[1])
                dt = _dtype_str_from_torch(a.dtype)
                sim = simulate_gemm(m=m_dim, n=n_dim, k=k_dim, dtype=dt, use_graph=use_graph, cold_l2=True, hw=hw)
                ops.append(
                    TracedOp(
                        label=f"gemm({m_dim}x{k_dim} @ {k_dim}x{n_dim}, {dt})",
                        op_type="gemm",
                        sim=sim,
                        bytes_read=in_bytes,
                        bytes_write=out_bytes,
                        vram_mb=out_bytes / 1e6,
                        fusible=False,
                    )
                )
            elif short == "addmm" and len(args) >= 3 and isinstance(args[1], torch.Tensor) and isinstance(args[2], torch.Tensor):
                a, b = args[1], args[2]
                m_dim, k_dim = int(a.shape[0]), int(a.shape[1])
                n_dim = int(b.shape[1])
                dt = _dtype_str_from_torch(a.dtype)
                sim = simulate_gemm(m=m_dim, n=n_dim, k=k_dim, dtype=dt, use_graph=use_graph, cold_l2=True, hw=hw)
                ops.append(
                    TracedOp(
                        label=f"addmm({m_dim}x{k_dim} @ {k_dim}x{n_dim}, {dt})",
                        op_type="gemm",
                        sim=sim,
                        bytes_read=in_bytes,
                        bytes_write=out_bytes,
                        vram_mb=out_bytes / 1e6,
                        fusible=False,
                    )
                )
            elif short == "bmm" and len(args) >= 2 and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
                a, b = args[0], args[1]
                b_dim, m_dim, k_dim = int(a.shape[0]), int(a.shape[1]), int(a.shape[2])
                n_dim = int(b.shape[2])
                dt = _dtype_str_from_torch(a.dtype)
                sim = simulate_gemm(m=m_dim, n=n_dim, k=k_dim, batch=b_dim, dtype=dt, use_graph=use_graph, cold_l2=True, hw=hw)
                ops.append(
                    TracedOp(
                        label=f"bmm({b_dim}x{m_dim}x{k_dim} @ {k_dim}x{n_dim}, {dt})",
                        op_type="gemm",
                        sim=sim,
                        bytes_read=in_bytes,
                        bytes_write=out_bytes,
                        vram_mb=out_bytes / 1e6,
                        fusible=False,
                    )
                )
            elif short in _REDUCTION_OPS:
                warm = _is_l2_warm(in_bytes)
                sim = simulate_elementwise(
                    bytes_read=max(in_bytes, 1),
                    bytes_write=max(out_bytes, 1),
                    is_reduction=True,
                    use_graph=use_graph,
                    cold_l2=not warm,
                    hw=hw,
                )
                shp = tuple(in_tensors[0].shape) if in_tensors else ()
                ops.append(
                    TracedOp(
                        label=f"aten.{short}({shp})",
                        op_type="reduction",
                        sim=sim,
                        bytes_read=in_bytes,
                        bytes_write=out_bytes,
                        vram_mb=out_bytes / 1e6,
                        fusible=True,
                    )
                )
            elif short in ("convolution", "_convolution", "mkldnn_convolution") and len(args) >= 2 and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
                # Model N-D convolution as implicit GEMM (M = B * prod(out_spatial), N = C_out, K = (C_in/groups) * prod(kernel_spatial))
                x_t, w_t = args[0], args[1]
                out_t0 = out_tensors[0] if out_tensors else x_t
                groups = int(args[8]) if len(args) >= 9 and isinstance(args[8], int) and args[8] > 0 else 1
                b_dim = int(out_t0.shape[0]) if out_t0.ndim >= 2 else 1
                c_out = int(w_t.shape[0])
                c_in_per_g = max(1, int(w_t.shape[1]))
                k_spatial = math.prod(int(d) for d in w_t.shape[2:]) if w_t.ndim > 2 else 1
                out_spatial = math.prod(int(d) for d in out_t0.shape[2:]) if out_t0.ndim > 2 else 1
                m_dim = max(1, b_dim * out_spatial)
                n_dim = max(1, c_out // max(1, groups))
                k_dim = max(1, c_in_per_g * k_spatial)
                dt = _dtype_str_from_torch(x_t.dtype)
                sim = simulate_gemm(m=m_dim, n=n_dim, k=k_dim, batch=groups, dtype=dt, use_graph=use_graph, cold_l2=True, hw=hw)
                ops.append(
                    TracedOp(
                        label=f"conv({tuple(x_t.shape)} * {tuple(w_t.shape)}, {dt})",
                        op_type="conv",
                        sim=sim,
                        bytes_read=in_bytes,
                        bytes_write=out_bytes,
                        vram_mb=out_bytes / 1e6,
                        fusible=False,
                    )
                )
            elif short in _ELEMENTWISE_OPS:
                warm = _is_l2_warm(in_bytes)
                sim = simulate_elementwise(
                    bytes_read=max(in_bytes, 1),
                    bytes_write=max(out_bytes, 1),
                    is_reduction=False,
                    use_graph=use_graph,
                    cold_l2=not warm,
                    hw=hw,
                )
                shp = tuple(out_tensors[0].shape) if out_tensors else (tuple(in_tensors[0].shape) if in_tensors else ())
                ops.append(
                    TracedOp(
                        label=f"aten.{short}({shp})",
                        op_type="elementwise",
                        sim=sim,
                        bytes_read=in_bytes,
                        bytes_write=out_bytes,
                        vram_mb=out_bytes / 1e6,
                        fusible=True,
                    )
                )
            elif (in_bytes + out_bytes) > 0:
                # Unrecognized op: do NOT misclassify as fusible elementwise; mark partial coverage transparently
                state["unknown_ops"].append(f"aten.{short}")
                warm = _is_l2_warm(in_bytes)
                sim = simulate_elementwise(
                    bytes_read=max(in_bytes, 1),
                    bytes_write=max(out_bytes, 1),
                    is_reduction=False,
                    use_graph=use_graph,
                    cold_l2=not warm,
                    hw=hw,
                )
                shp = tuple(out_tensors[0].shape) if out_tensors else (tuple(in_tensors[0].shape) if in_tensors else ())
                ops.append(
                    TracedOp(
                        label=f"aten.{short}({shp}) [unmodeled]",
                        op_type="unknown",
                        sim=sim,
                        bytes_read=in_bytes,
                        bytes_write=out_bytes,
                        vram_mb=out_bytes / 1e6,
                        fusible=False,
                    )
                )

            state["last_output_bytes"] = out_bytes
            return out

    weights_bytes = 0
    inputs_bytes = 0
    optimizer_bytes = 0
    entry_used = ""

    try:
        with TRACE_LOCK, _shim_cuda_for_cpu_dryrun(torch):
            with FakeTensorMode(allow_non_fake_inputs=True):
                with HighLevelFusedMode(), LowLevelAtenMode():
                    # 1. Load & execute module top-level under FakeTensorMode (recording ON to catch script-style ops)
                    state["recording"] = True
                    spec = importlib.util.spec_from_file_location("_gpudyno_user_target", str(p))
                    if spec is None or spec.loader is None:
                        return TraceResult(
                            status="CRASH_DETECTED",
                            trace_mode="pytorch_faketensor",
                            crash_type="ImportError",
                            crash_message=f"Could not load Python module from {p}",
                            crash_location=p.name,
                        )
                    mod = importlib.util.module_from_spec(spec)
                    sys.path.insert(0, str(p.parent))
                    try:
                        spec.loader.exec_module(mod)
                    finally:
                        if sys.path and sys.path[0] == str(p.parent):
                            sys.path.pop(0)

                    ns = vars(mod)

                    # 2. If explicit --entry requested, run it cleanly
                    if entry and callable(ns.get(entry)):
                        ops.clear()
                        _reset_act_tracker()
                        state["recording"] = True
                        entry_used = f"{entry}()"
                        ns[entry]()
                    elif not ops:
                        # 3. Look for nn.Module subclass (KernelBench style or standalone Module)
                        mod_classes = [
                            v
                            for k, v in ns.items()
                            if inspect.isclass(v)
                            and issubclass(v, nn.Module)
                            and v is not nn.Module
                            and getattr(v, "__module__", "") == mod.__name__
                        ]
                        # Also check top-level instantiated nn.Module objects
                        mod_instances = [
                            (k, v)
                            for k, v in ns.items()
                            if isinstance(v, nn.Module) and not k.startswith("_")
                        ]

                        if mod_classes:
                            # Prefer class named Model if present, else last defined nn.Module
                            target_cls = next((c for c in mod_classes if c.__name__ == "Model"), mod_classes[-1])
                            state["recording"] = False
                            init_args = ns["get_init_inputs"]() if callable(ns.get("get_init_inputs")) else []
                            if isinstance(init_args, dict):
                                model = target_cls(**init_args)
                            else:
                                model = target_cls(*init_args)
                            model = model.to(device="cpu", dtype=target_dtype)
                            model_params = list(model.parameters()) + list(model.buffers())
                            _mark_persistent(model_params)
                            weights_bytes = sum(_tensor_nbytes(t) for t in model_params)

                            if input_shape:
                                inputs = parse_input_shapes(input_shape, torch, target_dtype, requires_grad=backward)
                                shp_desc = ", ".join(str(tuple(t.shape)) for t in inputs)
                                entry_used = f"{target_cls.__name__}.forward(--shape {shp_desc})"
                                notes.append(f"Using explicit --shape {input_shape} ({dtype}).")
                            elif callable(ns.get("get_inputs")):
                                raw_in = ns["get_inputs"]()
                                inputs = raw_in if isinstance(raw_in, (tuple, list)) else [raw_in]
                                moved_inputs = []
                                for inp in inputs:
                                    if isinstance(inp, torch.Tensor):
                                        if inp.is_floating_point():
                                            inp = inp.to(device="cpu", dtype=target_dtype)
                                        else:
                                            inp = inp.to(device="cpu")
                                    moved_inputs.append(inp)
                                inputs = moved_inputs
                                entry_used = f"{target_cls.__name__}.forward(*get_inputs())"
                                if batch_override is not None or seq_override is not None:
                                    notes.append(
                                        "Note: get_inputs() defined in script took precedence over --batch/--seq; "
                                        "pass --shape to override input tensor dimensions explicitly."
                                    )
                            else:
                                # Detect if first submodule is an Embedding (expects integer token IDs!)
                                first_emb = next((m for m in model.modules() if isinstance(m, nn.Embedding)), None)
                                first_lin = next((m for m in model.modules() if isinstance(m, nn.Linear)), None)
                                is_emb_first = first_emb is not None and (
                                    first_lin is None
                                    or list(model.modules()).index(first_emb) < list(model.modules()).index(first_lin)
                                )
                                if is_emb_first and first_emb is not None:
                                    b_in = int(batch_override or ns.get("BATCH") or ns.get("BATCH_SIZE") or 4)
                                    s_in = int(seq_override or ns.get("SEQ") or ns.get("SEQ_LEN") or 512)
                                    vocab_hi = max(2, min(int(first_emb.num_embeddings), 1024))
                                    inputs = [torch.randint(0, vocab_hi, (b_in, s_in), device="cpu", dtype=torch.long)]
                                    entry_used = f"{target_cls.__name__}.forward(randint({b_in}, {s_in}))"
                                    notes.append(f"Detected nn.Embedding entry; synthesized int64 token IDs ({b_in}, {s_in}). Pass --shape to override.")
                                else:
                                    shp = _infer_module_input_shape(target_cls, model, ns, batch_override, seq_override)
                                    inputs = [torch.randn(*shp, device="cpu", dtype=target_dtype, requires_grad=backward)]
                                    entry_used = f"{target_cls.__name__}.forward(randn{shp})"
                                    notes.append(f"Synthesized fake input {shp} ({dtype}); pass --shape or define get_inputs() for exact inputs.")

                            if backward:
                                for inp in inputs:
                                    if isinstance(inp, torch.Tensor) and inp.is_floating_point():
                                        inp.requires_grad_(True)

                            _mark_persistent(inputs)
                            inputs_bytes = sum(_tensor_nbytes(t) for t in inputs if isinstance(t, torch.Tensor))
                            _reset_act_tracker()
                            state["recording"] = True
                            ctx = contextlib.nullcontext() if backward else torch.no_grad()
                            with ctx:
                                out = model(*inputs)
                                if backward:
                                    out_t: list[Any] = []
                                    _collect_tensors(out, out_t, torch)
                                    if out_t and out_t[0].is_floating_point():
                                        out_t[0].sum().backward()
                                        # AdamW FP32 master + m + v + grads = ~16 bytes/param (or 12 bytes/param + 2B bf16 grad)
                                        param_count = sum(p_.numel() for p_ in model.parameters() if p_.requires_grad)
                                        optimizer_bytes = int(param_count * 14)
                                        notes.append("Included backward pass + AdamW optimizer state memory (14 B/param).")
                        elif callable(ns.get("main")) or callable(ns.get("run")) or callable(ns.get("benchmark")):
                            fn_name = next(fn for fn in ("benchmark", "run", "main") if callable(ns.get(fn)))
                            entry_used = f"{fn_name}()"
                            state["recording"] = True
                            ns[fn_name]()
                        elif mod_instances:
                            # File only instantiated bare layers (e.g. fc1 = nn.Linear(...)) without calling forward()
                            weights_bytes = sum(
                                _tensor_nbytes(t)
                                for _, m_inst in mod_instances
                                for t in m_inst.parameters()
                            )
                            return TraceResult(
                                status="NO_OPS",
                                trace_mode="pytorch_faketensor",
                                weights_gb=weights_bytes / 1e9,
                                notes=[
                                    "Module instantiated nn.Module layers at top level but did not execute forward(); falling back to AST."
                                ],
                            )
                    else:
                        entry_used = "top-level script"
                        # Account for any top-level tensors/modules created in namespace
                        for v in ns.values():
                            if isinstance(v, nn.Module):
                                weights_bytes += sum(_tensor_nbytes(t) for t in v.parameters())
                            elif isinstance(v, torch.Tensor):
                                inputs_bytes += _tensor_nbytes(v)

    except Exception as exc:
        return TraceResult(
            status="CRASH_DETECTED",
            trace_mode="pytorch_faketensor",
            ops=ops,
            weights_gb=weights_bytes / 1e9,
            inputs_gb=inputs_bytes / 1e9,
            crash_type=type(exc).__name__,
            crash_message=str(exc),
            crash_location=_extract_crash_location(exc, p),
            entry_used=entry_used or p.name,
            notes=[
                "Caught real PyTorch execution error on CPU via FakeTensorMode (zero GPU dollars spent)."
            ],
        )

    if not ops:
        return TraceResult(
            status="NO_OPS",
            trace_mode="pytorch_faketensor",
            weights_gb=weights_bytes / 1e9,
            inputs_gb=inputs_bytes / 1e9,
            entry_used=entry_used,
            notes=["No PyTorch compute ops were dispatched during execution."],
        )

    fusion_opps = _detect_fusion_chains(ops, hw=hw)
    if fusion_opps:
        tot_save = sum(f.saved_us for f in fusion_opps)
        notes.append(
            f"Detected {len(fusion_opps)} unfused elementwise/reduction chain(s): "
            f"fusing with torch.compile / F.rms_norm could save ~{tot_save:.1f} us/step."
        )

    w_gb = weights_bytes / 1e9
    in_gb = inputs_bytes / 1e9
    act_gb = state["peak_act_bytes"] / 1e9
    opt_gb = optimizer_bytes / 1e9
    # CUDA context (~0.5 GB) + ~8% PyTorch caching allocator fragmentation overhead
    ovh_gb = 0.5 + 0.08 * (w_gb + in_gb + act_gb + opt_gb)
    total_vram_gb = w_gb + in_gb + act_gb + opt_gb + ovh_gb

    uniq_unknown = sorted(set(state["unknown_ops"]))
    cov = "partial" if uniq_unknown else "full"
    if uniq_unknown:
        notes.append(
            f"Partial operator coverage: {len(uniq_unknown)} unmodeled ATen op(s) "
            f"({', '.join(uniq_unknown[:5])}) used bandwidth-only fallback and were excluded from fusion detection."
        )

    return TraceResult(
        status="OK",
        trace_mode="pytorch_faketensor",
        ops=ops,
        weights_gb=w_gb,
        inputs_gb=in_gb,
        activations_peak_gb=act_gb,
        optimizer_gb=opt_gb,
        allocator_overhead_gb=ovh_gb,
        total_vram_gb=total_vram_gb,
        fusion_opportunities=fusion_opps,
        entry_used=entry_used,
        unknown_ops=uniq_unknown,
        coverage=cov,
        notes=notes,
    )
