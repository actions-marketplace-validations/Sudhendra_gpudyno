"""Hosted execution containment, curated preset verification, Origin validation, and rate limiting.

Prevents untrusted arbitrary Python execution (`exec_module`) on public HTTP / remote MCP endpoints.
Local CLI and local stdio MCP retain full PyTorch FakeTensor tracing on the user's own machine.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

MAX_MCP_BATCH = 4
REMOTE_DISALLOWED_PATH_KEYS = ("file_path", "before_path", "after_path", "receipt_path", "file_paths")
CODE_EXEC_ROUTES = {"/v1/dryrun", "/v1/sol", "/v1/diff", "/v1/advise"}
CODE_EXEC_MCP_TOOLS = {"dryrun_script", "sol_headroom", "diff_variants", "advise_workload"}
STATIC_ONLY_REMOTE_TOOLS = {"analyze_kernel", "rank_kernels"}

ALLOWED_MCP_ORIGINS = {
    "https://gpudyno.dev",
    "https://www.gpudyno.dev",
    "https://gpudyno.com",
    "https://www.gpudyno.com",
}


def _normalize_code(code: str) -> str:
    return "\n".join(line.rstrip() for line in code.replace("\r\n", "\n").strip().splitlines())


def code_sha256(code: str) -> str:
    return hashlib.sha256(_normalize_code(code).encode("utf-8")).hexdigest()


def _extract_web_presets(repo_root: Path) -> list[str]:
    """Extract bundled preset code strings from web/app.js so curated playground presets stay allowed."""
    app_js = repo_root / "web" / "app.js"
    if not app_js.is_file():
        return []
    text = app_js.read_text(encoding="utf-8", errors="replace")
    return re.findall(r"code:\s*`([^`]*)`", text, flags=re.DOTALL)


def _build_curated_hashes() -> frozenset[str]:
    hashes: set[str] = set()
    here = Path(__file__).resolve()
    roots = [here.parents[2], Path.cwd()]
    for root in roots:
        ex_dir = root / "examples"
        if ex_dir.is_dir():
            for fp in ex_dir.glob("*.py"):
                try:
                    hashes.add(code_sha256(fp.read_text(encoding="utf-8", errors="replace")))
                except OSError:
                    pass
        for snippet in _extract_web_presets(root):
            if snippet.strip():
                hashes.add(code_sha256(snippet))
    return frozenset(hashes)


CURATED_PRESET_HASHES: frozenset[str] = _build_curated_hashes()


def is_curated_preset(code: str | None) -> bool:
    if not isinstance(code, str) or not code.strip():
        return False
    return code_sha256(code) in CURATED_PRESET_HASHES


def is_static_only_snippet(code: str | None, filename: str | None = None) -> bool:
    """Return True if the snippet is CUDA/PTX/Triton that never executes Python via exec_module."""
    fname = (filename or "").lower()
    if fname.endswith((".cu", ".cuh", ".ptx", ".cpp")):
        return True
    if isinstance(code, str) and ("@triton.jit" in code or "import triton" in code):
        return True
    return False


def validate_remote_code_execution(
    route_or_tool: str,
    payload: dict[str, Any],
    *,
    allow_untrusted_code: bool,
) -> tuple[bool, str | None]:
    """Check whether a remote/hosted request is permitted to execute inline Python code.

    Returns `(allowed, error_message)`.
    """
    if allow_untrusted_code:
        return True, None
    if route_or_tool not in CODE_EXEC_ROUTES and route_or_tool not in CODE_EXEC_MCP_TOOLS:
        return True, None
    if bool(payload.get("ast_only", False)):
        return True, None

    if route_or_tool in ("/v1/diff", "diff_variants"):
        pairs = [
            (payload.get("before_code"), payload.get("before_filename", "before.py")),
            (payload.get("after_code"), payload.get("after_filename", "after.py")),
        ]
    else:
        pairs = [(payload.get("code"), payload.get("filename", "model.py"))]

    for snippet, fname in pairs:
        if snippet is None:
            continue
        if is_static_only_snippet(snippet, fname):
            continue
        if is_curated_preset(snippet):
            continue
        return (
            False,
            "Hosted API/MCP does not execute arbitrary untrusted Python code for security isolation. "
            "Use a curated preset, pass 'ast_only': true for static analysis, or run locally with full "
            "FakeTensor tracing via `uvx --with torch gpudyno dryrun model.py` or local stdio MCP (`gpudyno mcp`).",
        )
    return True, None


def validate_mcp_origin(origin: str | None) -> bool:
    """Validate HTTP Origin header per MCP Streamable HTTP transport security requirements."""
    if not origin:
        return True
    norm = origin.strip().rstrip("/")
    if norm in ALLOWED_MCP_ORIGINS:
        return True
    extra = os.environ.get("GPUDYNO_ALLOWED_ORIGINS", "")
    if extra:
        allowed_extra = {o.strip().rstrip("/") for o in extra.split(",") if o.strip()}
        if norm in allowed_extra:
            return True
    parsed = urlparse(norm)
    if parsed.scheme in ("http", "https") and parsed.hostname in ("127.0.0.1", "localhost", "::1"):
        return True
    return False


class SlidingWindowRateLimiter:
    """Thread-safe per-IP sliding window rate limiter for public HTTP endpoints."""

    def __init__(self, max_requests: int = 60, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if key in ("127.0.0.1", "::1", "localhost"):
            return True
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                return False
            q.append(now)
            if len(self._hits) > 4096:
                stale = [k for k, v in self._hits.items() if not v or v[-1] < cutoff]
                for k in stale:
                    del self._hits[k]
            return True
