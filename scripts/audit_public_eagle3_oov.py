#!/usr/bin/env python3
"""100% Reproducible CPU-Only OOV Audit of Major Public EAGLE-3 Draft Models on HuggingFace.

Discovers top public EAGLE-3 draft checkpoints across RedHatAI, lmsys (SpecForge / SGLang),
yuhuili, AngelSlim, nvidia, and Sudhendra (gpudyno JIT remapped checkpoints), extracts ONLY
the `t2d` / `d2t` draft vocabulary mapping via HTTP Range requests (<200 KB per safetensors
model; zip-range or temp download fallback for legacy `pytorch_model.bin`, cleaned on exit),
and evaluates every drafter using its OWN matched target model tokenizer across 4 public
production formats:

  1. `bfcl_native_json`  : 400 BFCL v3 simple answers as untagged JSON `{"name":...,"arguments":...}`
  2. `bfcl_xml_tool_call`: Same 400 BFCL v3 answers wrapped in `<tool_call>{...}</tool_call>`
  3. `mcp_jsonrpc`       : Same 400 BFCL v3 calls wrapped in MCP JSON-RPC 2.0 `tools/call`
  4. `coding_diffs`      : 200 real Python coding completions from `ise-uiuc/Magicoder-OSS-Instruct-75K`

Outputs:
  - `data/public_eagle3_oov_audit.json`
  - `data/public_eagle3_oov_audit.md` (zero em dashes)
"""

from __future__ import annotations

import io
import json
import os
import pickle
import shutil
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from transformers import AutoTokenizer

TMP_CACHE_DIR = Path("/tmp/eagle3_oov_cache")

# Explicit high-signal seeds (guaranteed inclusion alongside dynamic HF Hub discovery)
EXPLICIT_SEEDS: list[str] = [
    "yuhuili/EAGLE3-LLaMA3.3-Instruct-70B",
    "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
    "yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B",
    "AngelSlim/Qwen3-8B_eagle3",
    "AngelSlim/Qwen3-32B_eagle3",
    "RedHatAI/Qwen3-8B-speculator.eagle3",
    "RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3",
    "RedHatAI/Qwen3-32B-speculator.eagle3",
    "RedHatAI/gpt-oss-120b-speculator.eagle3",
    "lmsys/sglang-EAGLE3-LLaMA3.1-Instruct-8B",
    "lmsys/SGLang-EAGLE3-Qwen3-Coder-30B-A3B-Instruct-SpecForge",
    "lmsys/SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex",
    "lmsys/EAGLE3-gpt-oss-120b-bf16",
    "nvidia/Llama-3.3-70B-Instruct-Eagle3",
    "Sudhendra/Llama-3.3-70B-EAGLE3-JSON-JIT",
    "Sudhendra/Llama-3.3-70B-EAGLE3-Coding-JIT",
]

DISCOVERY_ORGS: tuple[str, ...] = ("RedHatAI", "lmsys", "yuhuili", "AngelSlim")

# Non-gated exact tokenizer mirrors so this audit runs 100% reproducibly with zero HF login required
NON_GATED_TOKENIZER_MIRRORS: dict[str, str] = {
    "meta-llama/llama-3.3-70b-instruct": "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic",
    "meta-llama/llama-3.1-8b-instruct": "unsloth/Meta-Llama-3.1-8B-Instruct",
    "meta-llama/meta-llama-3.1-8b-instruct": "unsloth/Meta-Llama-3.1-8B-Instruct",
    "meta-llama/llama-4-scout-17b-16e-instruct": "unsloth/Llama-4-Scout-17B-16E-Instruct",
}

LOCAL_EXPORT_FALLBACKS: dict[str, Path] = {
    "Sudhendra/Llama-3.3-70B-EAGLE3-JSON-JIT": Path("exports/Llama-3.3-70B-EAGLE3-JSON-JIT"),
    "Sudhendra/Llama-3.3-70B-EAGLE3-Coding-JIT": Path("exports/Llama-3.3-70B-EAGLE3-Coding-JIT"),
}


def _http_get_bytes(url: str, headers: dict[str, str] | None = None, timeout: int = 25) -> bytes:
    hdrs = {"User-Agent": "gpudyno-oov-audit/0.5.0"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token and "huggingface.co" in url:
        hdrs["Authorization"] = f"Bearer {token}"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _http_get_json(url: str, timeout: int = 25) -> Any:
    return json.loads(_http_get_bytes(url, timeout=timeout).decode("utf-8"))


def _http_head_content_length(url: str, timeout: int = 20) -> int:
    hdrs = {"User-Agent": "gpudyno-oov-audit/0.5.0"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token and "huggingface.co" in url:
        hdrs["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=hdrs, method="HEAD")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return int(resp.headers["Content-Length"])


def discover_public_eagle3_repos(max_total: int = 18) -> list[str]:
    """Combine explicit seeds with dynamically discovered top-downloaded public EAGLE-3 repos."""
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(repo_id: str) -> None:
        if repo_id not in seen:
            seen.add(repo_id)
            ordered.append(repo_id)

    for seed in EXPLICIT_SEEDS:
        _add(seed)

    discovered: list[tuple[int, str]] = []
    for org in DISCOVERY_ORGS:
        try:
            url = f"https://huggingface.co/api/models?author={org}&search=eagle&sort=downloads&direction=-1&limit=15"
            items = _http_get_json(url, timeout=20)
            for item in items:
                rid = str(item.get("id") or "")
                low = rid.lower()
                if item.get("gated"):
                    continue
                if "eagle3" in low or "eagle-3" in low:
                    # Skip vision-language / audio / multimodal or tiny duplicates if we already have plenty
                    if any(skip in low for skip in ("-vl-", "gemma-4", "kimi")):
                        continue
                    discovered.append((int(item.get("downloads") or 0), rid))
        except Exception as exc:
            print(f"[discover] warning for org={org}: {exc}", flush=True)

    discovered.sort(key=lambda x: -x[0])
    for _dl, rid in discovered:
        if len(ordered) >= max_total:
            break
        _add(rid)
    return ordered[:max_total]


def infer_target_tokenizer_id(repo_id: str, cfg: dict[str, Any], repo_files: set[str]) -> str | None:
    """Resolve a non-gated HF tokenizer repo matching the drafter's target model."""
    # 1. Explicit speculators_config.verifier.name_or_path (RedHatAI format)
    spec_cfg = cfg.get("speculators_config") or {}
    verifier = spec_cfg.get("verifier") or {}
    v_name = verifier.get("name_or_path")
    if isinstance(v_name, str) and v_name.strip():
        low = v_name.strip().lower()
        return NON_GATED_TOKENIZER_MIRRORS.get(low, v_name.strip())

    # 2. If the drafter repo itself bundles tokenizer.json / tokenizer_config.json
    if "tokenizer.json" in repo_files or "tokenizer_config.json" in repo_files:
        return repo_id

    # 3. Deterministic family matching from repo name
    low = repo_id.lower()
    if "deepseek-r1-distill-llama-8b" in low:
        return "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
    if "llama3.3" in low or "llama-3.3-70b" in low:
        return "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic"
    if "llama3.1" in low or "llama-3.1-8b" in low:
        return "unsloth/Meta-Llama-3.1-8B-Instruct"
    if "llama-4-scout" in low:
        return "unsloth/Llama-4-Scout-17B-16E-Instruct"
    if "qwen3-coder-30b" in low:
        return "Qwen/Qwen3-Coder-30B-A3B-Instruct"
    if "qwen3-30b-a3b" in low or "qwen3-a3b" in low:
        return "Qwen/Qwen3-30B-A3B"
    if "qwen3-235b" in low:
        return "Qwen/Qwen3-235B-A22B"
    if "qwen3-32b" in low:
        return "Qwen/Qwen3-32B"
    if "qwen3-14b" in low:
        return "Qwen/Qwen3-14B"
    if "qwen3-8b" in low:
        return "Qwen/Qwen3-8B"
    if "qwen3-4b" in low:
        return "Qwen/Qwen3-4B"
    if "qwen3-1.7b" in low:
        return "Qwen/Qwen3-1.7B"
    if "qwen3-next-80b" in low:
        return "Qwen/Qwen3-8B"  # Shares exact 151,936 Qwen3 tokenizer
    if "gpt-oss-120b" in low:
        return "openai/gpt-oss-120b"
    if "gpt-oss-20b" in low:
        return "openai/gpt-oss-20b"
    return None


def _decode_safetensors_buffer(raw: bytes, dtype_str: str) -> np.ndarray:
    dt = dtype_str.upper()
    if dt == "BOOL":
        return np.frombuffer(raw, dtype=np.bool_).copy()
    if dt == "I64":
        return np.frombuffer(raw, dtype=np.int64).copy()
    if dt == "I32":
        return np.frombuffer(raw, dtype=np.int32).copy()
    if dt == "U8":
        return np.frombuffer(raw, dtype=np.uint8).copy()
    raise ValueError(f"Unsupported safetensors t2d/d2t dtype: {dtype_str}")


def _extract_t2d_from_safetensors_url(
    url: str,
    target_vocab_size: int | None,
) -> tuple[np.ndarray | None, int | None, int | None, str]:
    """Fetch ONLY the safetensors JSON header + exact byte range of `t2d` (or `d2t`) via HTTP Range (<200 KB)."""
    hdr_len_bytes = _http_get_bytes(url, headers={"Range": "bytes=0-7"})
    header_len = struct.unpack("<Q", hdr_len_bytes)[0]
    header_bytes = _http_get_bytes(url, headers={"Range": f"bytes=8-{8 + header_len - 1}"})
    header = json.loads(header_bytes.decode("utf-8"))
    data_base = 8 + header_len

    def _find_key(suffixes: tuple[str, ...]) -> str | None:
        for k in header:
            if k == "__metadata__":
                continue
            if k in suffixes or any(k.endswith(f".{s}") for s in suffixes):
                return k
        return None

    t2d_key = _find_key(("t2d",))
    d2t_key = _find_key(("d2t",))
    lm_key = _find_key(("lm_head.weight",))
    lm_rows = int(header[lm_key]["shape"][0]) if (lm_key and header[lm_key].get("shape")) else None

    if t2d_key is not None:
        meta = header[t2d_key]
        start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        raw = _http_get_bytes(url, headers={"Range": f"bytes={data_base + start}-{data_base + end - 1}"})
        t2d = _decode_safetensors_buffer(raw, meta["dtype"]).astype(np.bool_)
        v_target = int(t2d.shape[0])
        v_draft = int(t2d.sum())
        return t2d, v_target, v_draft, f"safetensors_range({t2d_key}, {end - start}B)"

    if d2t_key is not None:
        meta = header[d2t_key]
        start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        raw = _http_get_bytes(url, headers={"Range": f"bytes={data_base + start}-{data_base + end - 1}"})
        d2t = _decode_safetensors_buffer(raw, meta["dtype"]).astype(np.int64)
        hot_ids = d2t + np.arange(d2t.shape[0], dtype=np.int64)
        v_target = int(target_vocab_size or (int(hot_ids.max()) + 1))
        t2d = np.zeros(v_target, dtype=np.bool_)
        valid = (hot_ids >= 0) & (hot_ids < v_target)
        t2d[hot_ids[valid]] = True
        return t2d, v_target, int(d2t.shape[0]), f"safetensors_range({d2t_key}, {end - start}B)"

    return None, target_vocab_size, lm_rows, "safetensors_no_t2d_full_vocab"


def _extract_t2d_from_local_safetensors(
    local_dir: Path,
    target_vocab_size: int | None,
) -> tuple[np.ndarray | None, int | None, int | None, str]:
    from safetensors import safe_open

    st_path = local_dir / "model.safetensors"
    with safe_open(str(st_path), framework="numpy", device="cpu") as f:
        keys = set(f.keys())
        if "t2d" in keys:
            t2d = f.get_tensor("t2d").astype(np.bool_)
            return t2d, int(t2d.shape[0]), int(t2d.sum()), "local_safetensors(t2d)"
        if "d2t" in keys:
            d2t = f.get_tensor("d2t").astype(np.int64)
            hot_ids = d2t + np.arange(d2t.shape[0], dtype=np.int64)
            v_target = int(target_vocab_size or (int(hot_ids.max()) + 1))
            t2d = np.zeros(v_target, dtype=np.bool_)
            valid = (hot_ids >= 0) & (hot_ids < v_target)
            t2d[hot_ids[valid]] = True
            return t2d, v_target, int(d2t.shape[0]), "local_safetensors(d2t)"
    return None, target_vocab_size, target_vocab_size, "local_safetensors_full_vocab"


def _extract_t2d_from_pytorch_bin_zip_range(
    url: str,
    target_vocab_size: int | None,
) -> tuple[np.ndarray | None, int | None, int | None, str]:
    """Fast HTTP Range extraction of `t2d`/`d2t` from an uncompressed PyTorch ZIP `.bin` (<200 KB)."""
    size = _http_head_content_length(url)
    tail_len = min(size, 65536)
    tail = _http_get_bytes(url, headers={"Range": f"bytes={size - tail_len}-{size - 1}"})
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise ValueError("Not a standard ZIP archive")
    cd_size, cd_offset = struct.unpack_from("<II", tail, eocd + 12)
    if cd_offset == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
        raise ValueError("ZIP64 archive; use fallback download")
    cd = _http_get_bytes(url, headers={"Range": f"bytes={cd_offset}-{cd_offset + cd_size - 1}"})

    entries: dict[str, tuple[int, int, int]] = {}
    pos = 0
    while pos + 46 <= len(cd) and cd[pos : pos + 4] == b"PK\x01\x02":
        comp_method, _, _, _, comp_sz, _uncomp_sz, fn_len, ex_len, cm_len = struct.unpack_from("<HHHIIIHHH", cd, pos + 10)
        lh_off = struct.unpack_from("<I", cd, pos + 42)[0]
        fn = cd[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="replace")
        entries[fn] = (lh_off, comp_sz, comp_method)
        pos += 46 + fn_len + ex_len + cm_len

    pkl_name = next((k for k in entries if k.endswith("data.pkl")), None)
    if pkl_name is None:
        raise ValueError("No data.pkl in zip")
    lh_off, comp_sz, comp_method = entries[pkl_name]
    if comp_method != 0:
        raise ValueError("Compressed data.pkl; use fallback download")

    blob = _http_get_bytes(url, headers={"Range": f"bytes={lh_off}-{lh_off + 64 + comp_sz + 256}"})
    l_fn_len, l_ex_len = struct.unpack_from("<HH", blob, 26)
    pkl_bytes = blob[30 + l_fn_len + l_ex_len : 30 + l_fn_len + l_ex_len + comp_sz]

    class _TensorMeta:
        def __init__(self, storage_key: str, storage_type: str, offset: int, shape: tuple[int, ...]) -> None:
            self.storage_key = storage_key
            self.storage_type = storage_type
            self.offset = offset
            self.shape = shape

    class _Unpickler(pickle.Unpickler):
        def persistent_load(self, pid: Any) -> Any:
            # ('storage', StorageClass, key, location, size)
            st_cls = pid[1]
            return (str(pid[2]), getattr(st_cls, "__name__", str(st_cls)))

        def find_class(self, module: str, name: str) -> Any:
            if name == "_rebuild_tensor_v2":
                return lambda storage, offset, shape, stride, req_grad, bk: _TensorMeta(
                    storage[0], storage[1], int(offset), tuple(int(s) for s in shape)
                )
            if module == "collections" and name == "OrderedDict":
                return dict
            return type(name, (), {})

    sd = _Unpickler(io.BytesIO(pkl_bytes)).load()
    if not isinstance(sd, dict):
        raise ValueError("Unexpected pickle root object")

    prefix = pkl_name[: -len("data.pkl")]

    def _read_member(storage_key: str) -> bytes:
        mname = f"{prefix}data/{storage_key}"
        if mname not in entries:
            mname = next((k for k in entries if k.endswith(f"/{storage_key}")), "")
        if not mname or mname not in entries:
            raise ValueError(f"Storage member {storage_key} not found in zip")
        off, csz, cmethod = entries[mname]
        if cmethod != 0:
            raise ValueError("Compressed tensor member; use fallback")
        # Fetch header + payload
        hdr_blob = _http_get_bytes(url, headers={"Range": f"bytes={off}-{off + 128}"})
        fn_l, ex_l = struct.unpack_from("<HH", hdr_blob, 26)
        payload_start = off + 30 + fn_l + ex_l
        return _http_get_bytes(url, headers={"Range": f"bytes={payload_start}-{payload_start + csz - 1}"})

    t2d_k = next((k for k in sd if k == "t2d" or k.endswith(".t2d")), None)
    d2t_k = next((k for k in sd if k == "d2t" or k.endswith(".d2t")), None)
    lm_k = next((k for k in sd if k == "lm_head.weight" or k.endswith(".lm_head.weight")), None)
    lm_rows = int(sd[lm_k].shape[0]) if (lm_k and isinstance(sd[lm_k], _TensorMeta) and sd[lm_k].shape) else None

    if t2d_k is not None and isinstance(sd[t2d_k], _TensorMeta):
        tm = sd[t2d_k]
        raw = _read_member(tm.storage_key)
        t2d = np.frombuffer(raw, dtype=np.bool_)[tm.offset : tm.offset + tm.shape[0]].copy()
        return t2d, int(t2d.shape[0]), int(t2d.sum()), f"pytorch_bin_zip_range({t2d_k}, {len(raw)}B)"

    if d2t_k is not None and isinstance(sd[d2t_k], _TensorMeta):
        tm = sd[d2t_k]
        raw = _read_member(tm.storage_key)
        dt = np.int64 if "Long" in tm.storage_type else np.int32
        d2t = np.frombuffer(raw, dtype=dt)[tm.offset : tm.offset + tm.shape[0]].astype(np.int64).copy()
        hot_ids = d2t + np.arange(d2t.shape[0], dtype=np.int64)
        v_target = int(target_vocab_size or (int(hot_ids.max()) + 1))
        t2d = np.zeros(v_target, dtype=np.bool_)
        valid = (hot_ids >= 0) & (hot_ids < v_target)
        t2d[hot_ids[valid]] = True
        return t2d, v_target, int(d2t.shape[0]), f"pytorch_bin_zip_range({d2t_k}, {len(raw)}B)"

    return None, target_vocab_size, lm_rows, "pytorch_bin_no_t2d_full_vocab"


def extract_t2d_for_repo(
    repo_id: str,
    repo_files: set[str],
    cfg: dict[str, Any],
    target_vocab_size: int | None,
) -> tuple[np.ndarray | None, int | None, int | None, str]:
    """Extract boolean `t2d` vector with minimal bytes transferred (<200 KB when possible)."""
    # 1. Single safetensors
    if "model.safetensors" in repo_files:
        url = f"https://huggingface.co/{repo_id}/resolve/main/model.safetensors"
        return _extract_t2d_from_safetensors_url(url, target_vocab_size)

    # 2. Sharded safetensors via index.json
    if "model.safetensors.index.json" in repo_files:
        idx = _http_get_json(f"https://huggingface.co/{repo_id}/raw/main/model.safetensors.index.json")
        wm: dict[str, str] = idx.get("weight_map") or {}
        target_shard = None
        for k, shard in wm.items():
            if k in ("t2d", "d2t") or k.endswith((".t2d", ".d2t")):
                target_shard = shard
                break
        if target_shard is not None:
            url = f"https://huggingface.co/{repo_id}/resolve/main/{target_shard}"
            return _extract_t2d_from_safetensors_url(url, target_vocab_size)
        # No t2d/d2t key in weight_map -> check lm_head shard for full-vocab confirmation
        lm_shard = next((sh for k, sh in wm.items() if k == "lm_head.weight" or k.endswith(".lm_head.weight")), None)
        if lm_shard:
            url = f"https://huggingface.co/{repo_id}/resolve/main/{lm_shard}"
            return _extract_t2d_from_safetensors_url(url, target_vocab_size)
        return None, target_vocab_size, target_vocab_size, "sharded_safetensors_no_t2d"

    # 3. Any other single *.safetensors file
    other_st = sorted(f for f in repo_files if f.endswith(".safetensors"))
    if other_st:
        url = f"https://huggingface.co/{repo_id}/resolve/main/{other_st[0]}"
        return _extract_t2d_from_safetensors_url(url, target_vocab_size)

    # 4. Legacy pytorch_model.bin -> try HTTP ZIP Range first (<200 KB!), fallback to hf_hub_download into TMP_CACHE_DIR
    if "pytorch_model.bin" in repo_files:
        url = f"https://huggingface.co/{repo_id}/resolve/main/pytorch_model.bin"
        try:
            return _extract_t2d_from_pytorch_bin_zip_range(url, target_vocab_size)
        except Exception as exc:
            print(f"  [fallback] zip-range failed for {repo_id} ({exc}); downloading pytorch_model.bin to {TMP_CACHE_DIR}", flush=True)
            import torch
            from huggingface_hub import hf_hub_download

            TMP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            bin_p = hf_hub_download(repo_id=repo_id, filename="pytorch_model.bin", local_dir=str(TMP_CACHE_DIR / repo_id.replace("/", "__")))
            sd = torch.load(bin_p, map_location="cpu", weights_only=True)
            t2d_k = next((k for k in sd if k == "t2d" or k.endswith(".t2d")), None)
            d2t_k = next((k for k in sd if k == "d2t" or k.endswith(".d2t")), None)
            if t2d_k is not None:
                t2d = sd[t2d_k].detach().cpu().numpy().astype(np.bool_)
                return t2d, int(t2d.shape[0]), int(t2d.sum()), f"pytorch_bin_download({t2d_k})"
            if d2t_k is not None:
                d2t = sd[d2t_k].detach().cpu().numpy().astype(np.int64)
                hot_ids = d2t + np.arange(d2t.shape[0], dtype=np.int64)
                v_target = int(target_vocab_size or (int(hot_ids.max()) + 1))
                t2d = np.zeros(v_target, dtype=np.bool_)
                valid = (hot_ids >= 0) & (hot_ids < v_target)
                t2d[hot_ids[valid]] = True
                return t2d, v_target, int(d2t.shape[0]), f"pytorch_bin_download({d2t_k})"
            return None, target_vocab_size, target_vocab_size, "pytorch_bin_download_full_vocab"

    raise ValueError(f"No safetensors or pytorch_model.bin weights found in {repo_id}")


def load_bfcl_v3_simple_calls(limit: int = 400) -> list[dict[str, Any]]:
    """Load 400 official BFCL v3 simple function-calling reference answers from HuggingFace."""
    url = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/raw/main/possible_answer/BFCL_v3_simple.json"
    raw_lines = _http_get_bytes(url, timeout=30).decode("utf-8").splitlines()
    calls: list[dict[str, Any]] = []
    for ln in raw_lines:
        ln = ln.strip()
        if not ln:
            continue
        row = json.loads(ln)
        gt_list = row.get("ground_truth") or []
        if not gt_list or not isinstance(gt_list[0], dict):
            continue
        fn_name, raw_args = next(iter(gt_list[0].items()))
        args: dict[str, Any] = {}
        if isinstance(raw_args, dict):
            for k, candidates in raw_args.items():
                if isinstance(candidates, list) and candidates:
                    # Pick first non-empty canonical answer value (or first candidate if all empty)
                    chosen = next((c for c in candidates if c != ""), candidates[0])
                    if chosen != "":
                        args[k] = chosen
                else:
                    args[k] = candidates
        calls.append({"name": fn_name, "arguments": args})
        if len(calls) >= limit:
            break
    if len(calls) < limit:
        raise RuntimeError(f"Expected {limit} BFCL v3 simple answers, got {len(calls)}")
    return calls


def load_magicoder_python_solutions(limit: int = 200) -> list[str]:
    """Load 200 real Python coding completions from `ise-uiuc/Magicoder-OSS-Instruct-75K`."""
    texts: list[str] = []
    offset = 0
    while len(texts) < limit and offset < 1500:
        url = (
            "https://datasets-server.huggingface.co/rows?"
            f"dataset=ise-uiuc%2FMagicoder-OSS-Instruct-75K&config=default&split=train&offset={offset}&length=100"
        )
        data = _http_get_json(url, timeout=30)
        rows = data.get("rows") or []
        if not rows:
            break
        for r in rows:
            rec = r.get("row") or {}
            lang = str(rec.get("lang") or "").strip().lower()
            sol = str(rec.get("solution") or "").strip()
            if lang == "python" and len(sol) >= 120:
                texts.append(sol[:2400])
                if len(texts) >= limit:
                    break
        offset += 100
    if len(texts) < limit:
        raise RuntimeError(f"Expected {limit} Python completions from Magicoder, got {len(texts)}")
    return texts


def build_four_evaluation_corpora() -> dict[str, list[str]]:
    bfcl_calls = load_bfcl_v3_simple_calls(400)
    bfcl_native_json = [json.dumps(c, ensure_ascii=False) for c in bfcl_calls]
    bfcl_xml_tool_call = [f"<tool_call>{json.dumps(c, ensure_ascii=False)}</tool_call>" for c in bfcl_calls]
    mcp_jsonrpc = [
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": idx + 1,
                "method": "tools/call",
                "params": {"name": c["name"], "arguments": c["arguments"]},
            },
            ensure_ascii=False,
        )
        for idx, c in enumerate(bfcl_calls)
    ]
    coding_diffs = load_magicoder_python_solutions(200)
    return {
        "bfcl_native_json": bfcl_native_json,
        "bfcl_xml_tool_call": bfcl_xml_tool_call,
        "mcp_jsonrpc": mcp_jsonrpc,
        "coding_diffs": coding_diffs,
    }


def simulate_oracle_tau_cap_k5(token_seqs: list[list[int]], t2d: np.ndarray | None, k: int = 5) -> float:
    """Exact empirical upper bound on mean accepted tokens/step (`K=5`) for a 100%-accurate oracle drafter.

    At each verification step from cursor `pos`:
      - The oracle drafter predicts every in-vocab token perfectly, stopping at the first OOV token
        (where `P_draft = 0`), yielding `0 <= acc <= min(k, remaining)` accepted draft tokens.
      - The target verifier always emits 1 bonus token (either the rejected OOV token or the post-K token).
      - Cursor advances by `min(acc + 1, remaining)` tokens in 1 step.
    """
    total_emitted = 0
    total_steps = 0
    v_len = int(t2d.shape[0]) if t2d is not None else 0

    for seq in token_seqs:
        n = len(seq)
        if n == 0:
            continue
        pos = 0
        while pos < n:
            rem = n - pos
            max_draft = k if k < rem else rem
            if t2d is None:
                acc = max_draft
            else:
                acc = 0
                while acc < max_draft:
                    tid = seq[pos + acc]
                    if 0 <= tid < v_len and bool(t2d[tid]):
                        acc += 1
                    else:
                        break
            step_emitted = acc + 1
            if step_emitted > rem:
                step_emitted = rem
            total_emitted += step_emitted
            total_steps += 1
            pos += step_emitted

    return round(total_emitted / max(total_steps, 1), 3)


def evaluate_t2d_on_tokenized_corpus(
    tokenizer: Any,
    token_seqs: list[list[int]],
    t2d: np.ndarray | None,
) -> dict[str, Any]:
    total_tokens = 0
    oov_tokens = 0
    oov_counts: Counter[int] = Counter()
    v_len = int(t2d.shape[0]) if t2d is not None else 0

    for seq in token_seqs:
        for tid in seq:
            total_tokens += 1
            if t2d is not None:
                if tid < 0 or tid >= v_len or not bool(t2d[tid]):
                    oov_tokens += 1
                    oov_counts[tid] += 1

    oov_pct = round((100.0 * oov_tokens / total_tokens), 3) if total_tokens > 0 else 0.0
    oracle_cap = simulate_oracle_tau_cap_k5(token_seqs, t2d, k=5)

    top_dropped: list[dict[str, Any]] = []
    for tid, cnt in oov_counts.most_common(8):
        try:
            decoded = tokenizer.decode([tid])
        except Exception:
            decoded = f"<id:{tid}>"
        top_dropped.append(
            {
                "id": int(tid),
                "text": repr(decoded),
                "count": int(cnt),
                "share_of_oov_pct": round(100.0 * cnt / max(oov_tokens, 1), 2),
            }
        )

    top256_recovered = sum(cnt for _tid, cnt in oov_counts.most_common(256))
    rem_oov = max(0, oov_tokens - top256_recovered)
    oov_after_top256_pct = round((100.0 * rem_oov / total_tokens), 3) if total_tokens > 0 else 0.0

    return {
        "total_tokens": total_tokens,
        "oov_tokens": oov_tokens,
        "unique_oov_tokens": len(oov_counts),
        "oov_pct": oov_pct,
        "oracle_tau_cap_k5": oracle_cap,
        "oov_after_top256_remap_pct": oov_after_top256_pct,
        "top_dropped_tokens": top_dropped,
    }


def render_markdown_report(audit_data: dict[str, Any]) -> str:
    """Render clean, publication-ready Markdown summary with ZERO em dashes (\\u2014)."""
    models = list(audit_data["models"])
    # Rank by worst OOV% across all 4 formats descending
    models.sort(
        key=lambda m: (
            -max(m["formats"][f]["oov_pct"] for f in ("bfcl_native_json", "bfcl_xml_tool_call", "mcp_jsonrpc", "coding_diffs")),
            m["repo_id"],
        )
    )

    lines: list[str] = [
        "# Public EAGLE-3 Draft Vocabulary OOV Audit",
        "",
        f"Generated UTC: `{audit_data['created_utc']}` | Models audited: `{len(models)}` | CPU-only (`$0` GPU spend)",
        "",
        "Every public EAGLE-3 draft checkpoint below was audited using its own matched target tokenizer across 4 real public corpora:",
        "- `bfcl_native_json`: 400 BFCL v3 simple reference answers as untagged JSON (`{\"name\":..., \"arguments\":...}`).",
        "- `bfcl_xml_tool_call`: Same 400 BFCL v3 answers wrapped in `<tool_call>{...}</tool_call>`.",
        "- `mcp_jsonrpc`: Same 400 BFCL v3 calls wrapped in MCP JSON-RPC 2.0 (`tools/call`).",
        "- `coding_diffs`: 200 real Python coding completions from `ise-uiuc/Magicoder-OSS-Instruct-75K`.",
        "",
        "## Summary Table (Ranked by Worst OOV% Across All 4 Formats)",
        "",
        "| Drafter Repo (`sha`) | Draft / Target Vocab | Native JSON OOV (Cap) | `<tool_call>` XML OOV (Cap) | MCP JSON-RPC OOV (Cap) | Coding OOV (Cap) | Worst OOV -> Top-256 Remap |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for m in models:
        fmts = m["formats"]
        worst_k = max(fmts, key=lambda k: fmts[k]["oov_pct"])
        worst_oov = fmts[worst_k]["oov_pct"]
        worst_remap = fmts[worst_k]["oov_after_top256_remap_pct"]
        tag = f"`{m['repo_id']}` (`{m['hf_sha'][:7]}`)"
        vocab_s = f"{m['draft_vocab_size']:,} / {m['target_vocab_size']:,}" + (" (full)" if not m["pruned"] else "")

        def _cell(k: str) -> str:
            d = fmts[k]
            return f"`{d['oov_pct']:.2f}%` (`{d['oracle_tau_cap_k5']:.2f}`)"

        remap_s = f"`{worst_oov:.2f}% -> {worst_remap:.2f}%`" if m["pruned"] else "`0.00%` (unpruned)"
        lines.append(
            f"| {tag} | {vocab_s} | {_cell('bfcl_native_json')} | {_cell('bfcl_xml_tool_call')} | "
            f"{_cell('mcp_jsonrpc')} | {_cell('coding_diffs')} | {remap_s} |"
        )

    lines.extend(
        [
            "",
            "*`Cap` = `oracle_tau_cap_k5`: empirical upper bound on accepted tokens per verify step (`K=5`, max `6.00`) for a hypothetical 100%-accurate oracle drafter restricted to the checkpoint's static `t2d` vocabulary.*",
            "",
            "## Top Dropped OOV Tokens by Model Family",
            "",
        ]
    )

    seen_families: set[str] = set()
    for m in models:
        if not m["pruned"]:
            continue
        fam_key = f"{m['repo_id'].split('/')[0]}|{m['tokenizer_id']}"
        if fam_key in seen_families:
            continue
        seen_families.add(fam_key)
        lines.append(f"### `{m['repo_id']}` (Tokenizer: `{m['tokenizer_id']}`)")
        for fk, flabel in (
            ("bfcl_xml_tool_call", "`<tool_call>` XML"),
            ("mcp_jsonrpc", "MCP JSON-RPC 2.0"),
            ("bfcl_native_json", "Native JSON"),
            ("coding_diffs", "Python Coding"),
        ):
            d = m["formats"][fk]
            toks = ", ".join(
                f"{t['text']} (`{t['id']}`, {t['share_of_oov_pct']:.1f}%)"
                for t in d["top_dropped_tokens"][:5]
            )
            lines.append(
                f"- **{flabel}** (`{d['oov_pct']:.2f}%` OOV, oracle cap `{d['oracle_tau_cap_k5']:.2f}`, "
                f"after top-256 remap `{d['oov_after_top256_remap_pct']:.2f}%`): {toks or 'none'}"
            )
        lines.append("")

    if audit_data.get("skipped_repos"):
        lines.extend(["## Skipped Repositories", ""])
        for sk in audit_data["skipped_repos"]:
            lines.append(f"- `{sk['repo_id']}`: {sk['reason']}")
        lines.append("")

    md = "\n".join(lines).rstrip() + "\n"
    assert "\u2014" not in md, "Em dash detected in generated Markdown!"
    return md


def main() -> None:
    t0 = time.perf_counter()
    print("[audit] Loading 4 public evaluation corpora (BFCL v3 x3 + Magicoder Python)...", flush=True)
    corpora = build_four_evaluation_corpora()
    print(
        f"[audit] Loaded corpora: " + ", ".join(f"{k}={len(v)}" for k, v in corpora.items()),
        flush=True,
    )

    candidate_repos = discover_public_eagle3_repos(max_total=18)
    print(f"[audit] Auditing {len(candidate_repos)} candidate EAGLE-3 drafters...", flush=True)

    tokenizer_cache: dict[str, Any] = {}
    tokenized_cache: dict[str, dict[str, list[list[int]]]] = {}

    def _get_tok_and_seqs(tok_id: str) -> tuple[Any, dict[str, list[list[int]]]]:
        if tok_id not in tokenizer_cache:
            tok = AutoTokenizer.from_pretrained(tok_id, trust_remote_code=True)
            tokenizer_cache[tok_id] = tok
            tokenized_cache[tok_id] = {
                fk: [tok.encode(txt, add_special_tokens=False) for txt in texts]
                for fk, texts in corpora.items()
            }
        return tokenizer_cache[tok_id], tokenized_cache[tok_id]

    results: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    try:
        for idx, repo_id in enumerate(candidate_repos, 1):
            print(f"[{idx:02d}/{len(candidate_repos)}] {repo_id} ...", flush=True)
            local_fallback = LOCAL_EXPORT_FALLBACKS.get(repo_id)
            try:
                hf_sha = "local"
                downloads = 0
                cfg: dict[str, Any]
                repo_files: set[str]
                source_mode = "hf"
                try:
                    meta = _http_get_json(f"https://huggingface.co/api/models/{repo_id}", timeout=20)
                    if meta.get("gated"):
                        skipped.append({"repo_id": repo_id, "reason": "gated_hf_repo"})
                        print(f"  -> SKIP (gated)", flush=True)
                        continue
                    hf_sha = str(meta.get("sha") or "unknown")
                    downloads = int(meta.get("downloads") or 0)
                    repo_files = {str(s["rfilename"]) for s in (meta.get("siblings") or [])}
                    if "config.json" not in repo_files:
                        skipped.append({"repo_id": repo_id, "reason": "missing_config_json"})
                        print(f"  -> SKIP (missing config.json)", flush=True)
                        continue
                    cfg = _http_get_json(f"https://huggingface.co/{repo_id}/raw/main/config.json", timeout=20)
                except Exception as hf_exc:
                    if local_fallback and (local_fallback / "config.json").exists() and (local_fallback / "model.safetensors").exists():
                        source_mode = "local_export_fallback"
                        cfg = json.loads((local_fallback / "config.json").read_text(encoding="utf-8"))
                        repo_files = {"config.json", "model.safetensors"}
                        hf_sha = f"local:{local_fallback.name}"
                    else:
                        skipped.append({"repo_id": repo_id, "reason": f"hf_metadata_error: {hf_exc}"})
                        print(f"  -> SKIP ({hf_exc})", flush=True)
                        continue

                tok_id = infer_target_tokenizer_id(repo_id, cfg, repo_files)
                if not tok_id:
                    skipped.append({"repo_id": repo_id, "reason": "unresolvable_target_tokenizer"})
                    print(f"  -> SKIP (unresolvable target tokenizer)", flush=True)
                    continue

                try:
                    tok, tok_seqs = _get_tok_and_seqs(tok_id)
                except Exception as tok_exc:
                    skipped.append({"repo_id": repo_id, "reason": f"tokenizer_load_failed({tok_id}): {tok_exc}"})
                    print(f"  -> SKIP (tokenizer {tok_id} failed: {tok_exc})", flush=True)
                    continue

                cfg_vocab = cfg.get("vocab_size")
                cfg_draft_vocab = cfg.get("draft_vocab_size")
                target_vocab_hint = int(cfg_vocab) if cfg_vocab else int(len(tok))

                if source_mode == "local_export_fallback" and local_fallback is not None:
                    t2d, v_target, v_draft, extract_method = _extract_t2d_from_local_safetensors(
                        local_fallback, target_vocab_hint
                    )
                else:
                    t2d, v_target, v_draft, extract_method = extract_t2d_for_repo(
                        repo_id, repo_files, cfg, target_vocab_hint
                    )

                final_target_vocab = int(v_target or target_vocab_hint)
                final_draft_vocab = int(v_draft or cfg_draft_vocab or final_target_vocab)
                pruned = (t2d is not None) and (final_draft_vocab < final_target_vocab)
                if not pruned:
                    t2d = None

                fmt_metrics = {
                    fk: evaluate_t2d_on_tokenized_corpus(tok, tok_seqs[fk], t2d)
                    for fk in ("bfcl_native_json", "bfcl_xml_tool_call", "mcp_jsonrpc", "coding_diffs")
                }
                entry = {
                    "repo_id": repo_id,
                    "hf_sha": hf_sha,
                    "downloads_30d": downloads,
                    "tokenizer_id": tok_id,
                    "target_vocab_size": final_target_vocab,
                    "draft_vocab_size": final_draft_vocab,
                    "pruned": pruned,
                    "extract_method": extract_method,
                    "formats": fmt_metrics,
                }
                results.append(entry)
                print(
                    f"  -> OK ({extract_method}) | vocab={final_draft_vocab}/{final_target_vocab} "
                    f"| native={fmt_metrics['bfcl_native_json']['oov_pct']:.2f}% "
                    f"xml={fmt_metrics['bfcl_xml_tool_call']['oov_pct']:.2f}% "
                    f"mcp={fmt_metrics['mcp_jsonrpc']['oov_pct']:.2f}% "
                    f"code={fmt_metrics['coding_diffs']['oov_pct']:.2f}%",
                    flush=True,
                )
            except Exception as exc:
                skipped.append({"repo_id": repo_id, "reason": str(exc)})
                print(f"  -> SKIP (error: {exc})", flush=True)
    finally:
        if TMP_CACHE_DIR.exists():
            shutil.rmtree(TMP_CACHE_DIR, ignore_errors=True)
            print(f"[audit] Cleaned temporary cache {TMP_CACHE_DIR}", flush=True)

    wall_s = round(time.perf_counter() - t0, 2)
    audit_payload = {
        "schema_version": "gpudyno.public_eagle3_oov_audit.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "wall_s": wall_s,
        "corpora": {
            "bfcl_native_json": {"source": "gorilla-llm/Berkeley-Function-Calling-Leaderboard (possible_answer/BFCL_v3_simple.json)", "samples": len(corpora["bfcl_native_json"])},
            "bfcl_xml_tool_call": {"source": "BFCL_v3_simple wrapped in <tool_call>{...}</tool_call>", "samples": len(corpora["bfcl_xml_tool_call"])},
            "mcp_jsonrpc": {"source": "BFCL_v3_simple wrapped in MCP JSON-RPC 2.0 tools/call", "samples": len(corpora["mcp_jsonrpc"])},
            "coding_diffs": {"source": "ise-uiuc/Magicoder-OSS-Instruct-75K (Python solutions)", "samples": len(corpora["coding_diffs"])},
        },
        "models_audited": len(results),
        "models_skipped": len(skipped),
        "models": results,
        "skipped_repos": skipped,
    }

    out_json = Path("data/public_eagle3_oov_audit.json")
    out_md = Path("data/public_eagle3_oov_audit.md")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(audit_payload, indent=2) + "\n", encoding="utf-8")
    md_text = render_markdown_report(audit_payload)
    out_md.write_text(md_text, encoding="utf-8")
    print(f"\n[DONE] Audited {len(results)} models ({len(skipped)} skipped) in {wall_s:.1f}s.", flush=True)
    print(f"  Saved {out_json} and {out_md}", flush=True)


if __name__ == "__main__":
    main()
