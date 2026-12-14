"""Zero-dependency HTTP REST API + Static Web Playground & Scalar Docs server for gpudyno.

Start locally (serves Web Playground at `/`, Scalar Docs at `/docs/`, and API at `/v1/*`):
    gpudyno api --host 127.0.0.1 --port 8787

Every `/v1/*` endpoint maps 1:1 to `docs/openapi.yaml` and includes CORS headers so developers
can execute live H200 simulations directly inside Scalar Docs or the browser playground.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import mimetypes
import sys
import time
import traceback
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import __version__
from .advisor import MODEL_CATALOG
from .calibration_packs import list_calibration_packs
from .execution_policy import (
    MAX_MCP_BATCH,
    SlidingWindowRateLimiter,
    validate_mcp_origin,
    validate_remote_code_execution,
)
from .hardware import DEFAULT_HOURLY_RATES, SPECS
from .tracer import TRACE_LOCK
from .mcp_server import (
    DEFAULT_PROTOCOL_VERSION,
    JSONRPC_PARSE_ERROR,
    GpudynoMCPServer,
    _tool_advise_workload,
    _tool_analyze_kernel,
    _tool_certify_receipt,
    _tool_diff_variants,
    _tool_dryrun_script,
    _tool_predict_op,
    _tool_rank_kernels,
    _tool_serve_sla,
    _tool_size_workload,
    _tool_sol_headroom,
)

MAX_POST_BYTES = 256 * 1024  # 256 KiB safety cap for public playground hosting

POST_ROUTES = {
    "/v1/dryrun": _tool_dryrun_script,
    "/v1/sol": _tool_sol_headroom,
    "/v1/diff": _tool_diff_variants,
    "/v1/advise": _tool_advise_workload,
    "/v1/serve": _tool_serve_sla,
    "/v1/rank": _tool_rank_kernels,
    "/v1/kernel/analyze": _tool_analyze_kernel,
    "/v1/predict": _tool_predict_op,
    "/v1/size": _tool_size_workload,
    "/v1/certify": _tool_certify_receipt,
}

# Routes that invoke PyTorch FakeTensorMode monkeypatching and require TRACE_LOCK
TRACE_ROUTES = {"/v1/dryrun", "/v1/sol", "/v1/diff", "/v1/advise"}


def _repo_root() -> Path:
    # src/gpudyno/api_server.py -> repo root is 2 parents up from src/
    here = Path(__file__).resolve()
    for parent in (here.parents[2], Path.cwd()):
        if (parent / "web").is_dir() or (parent / "docs").is_dir():
            return parent
    return Path.cwd()


def resolve_static_asset(url_path: str, root_dir: Path | None = None) -> tuple[Path, str] | None:
    """Safely resolve a static file under `web/` or `docs/` with strict path-traversal checks."""
    base = (root_dir or _repo_root()).resolve()
    clean = urlparse(url_path).path

    if clean in ("/AGENTS.md", "/agents.md"):
        candidate = (base / "AGENTS.md").resolve()
        if candidate.is_relative_to(base) and candidate.is_file():
            return candidate, "text/markdown; charset=utf-8"
        return None
    if clean in ("/SKILL.md", "/skill.md"):
        candidate = (base / "SKILL.md").resolve()
        if candidate.is_relative_to(base) and candidate.is_file():
            return candidate, "text/markdown; charset=utf-8"
        return None
    if clean == "/docs" or clean == "/docs/":
        target_dir = (base / "docs").resolve()
        candidate = (target_dir / "index.html").resolve()
    elif clean.startswith("/docs/"):
        target_dir = (base / "docs").resolve()
        rel = clean[len("/docs/"):].lstrip("/")
        candidate = (target_dir / rel).resolve()
    else:
        target_dir = (base / "web").resolve()
        rel = "index.html" if clean in ("", "/") else clean.lstrip("/")
        candidate = (target_dir / rel).resolve()
        if candidate.is_dir():
            candidate = (candidate / "index.html").resolve()

    if not candidate.is_relative_to(target_dir) or not candidate.is_file():
        return None

    ctype, _ = mimetypes.guess_type(str(candidate))
    if candidate.suffix in (".yaml", ".yml"):
        ctype = "application/yaml; charset=utf-8"
    elif candidate.suffix == ".md":
        ctype = "text/markdown; charset=utf-8"
    elif ctype and ctype.startswith("text/"):
        ctype = f"{ctype}; charset=utf-8"
    return candidate, (ctype or "application/octet-stream")


def dispatch_mcp_http(
    body: Any,
    *,
    allow_untrusted_code: bool = False,
) -> tuple[int, dict[str, Any] | list[dict[str, Any]] | None, str]:
    """Stateless MCP Streamable HTTP dispatcher supporting single and bounded batch JSON-RPC 2.0 payloads."""
    server = GpudynoMCPServer(remote=True, allow_untrusted_code=allow_untrusted_code)
    if isinstance(body, list):
        if not body:
            return (
                HTTPStatus.BAD_REQUEST,
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Empty JSON-RPC batch."}},
                server.protocol_version,
            )
        if len(body) > MAX_MCP_BATCH:
            return (
                HTTPStatus.BAD_REQUEST,
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {
                        "code": -32600,
                        "message": f"JSON-RPC batch exceeds maximum allowed size ({MAX_MCP_BATCH}).",
                    },
                },
                server.protocol_version,
            )
        responses = []
        for item in body:
            resp = server.handle_message(item)
            if resp is not None:
                responses.append(resp)
        if not responses:
            return HTTPStatus.ACCEPTED, None, server.protocol_version
        return HTTPStatus.OK, responses, server.protocol_version

    resp = server.handle_message(body)
    if resp is None:
        return HTTPStatus.ACCEPTED, None, server.protocol_version
    return HTTPStatus.OK, resp, server.protocol_version


def _emit_telemetry(event: dict[str, Any]) -> None:
    """Write a single-line JSON telemetry event to stderr (captured by Fly.io logs)."""
    payload = {"event": "gpudyno_http", "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **event}
    try:
        sys.stderr.write(json.dumps(payload, ensure_ascii=False) + "\n")
        sys.stderr.flush()
    except Exception:
        pass


def dispatch_http_request(
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    allow_local_paths: bool = True,
    allow_untrusted_code: bool | None = None,
) -> tuple[int, dict[str, Any]]:
    """Pure HTTP JSON router testable without opening a socket."""
    clean_path = urlparse(path).path.rstrip("/") or "/"
    method_up = method.upper()
    exec_allowed = allow_local_paths if allow_untrusted_code is None else allow_untrusted_code

    if method_up == "GET":
        if clean_path == "/health":
            return HTTPStatus.OK, {"status": "ok", "service": "gpudyno", "version": __version__}
        if clean_path == "/v1/hardware":
            return HTTPStatus.OK, {
                "gpus": {
                    k: {
                        "name": s.name,
                        "arch": s.arch,
                        "calibration_status": s.calibration_status,
                        "sm_count": s.sm_count,
                        "hbm_capacity_gb": s.hbm_capacity_gb,
                        "hbm_peak_tb_s": s.hbm_peak_tb_s,
                        "l2_cache_mib": round(s.l2_cache_bytes / (1024 * 1024), 1),
                        "sustained_tflops": s.sustained_tflops,
                        "abstention_threshold_pct": s.abstention_threshold * 100.0,
                        "hourly_rate_usd": DEFAULT_HOURLY_RATES.get(k),
                    }
                    for k, s in SPECS.items()
                }
            }
        if clean_path == "/v1/models":
            from dataclasses import asdict

            return HTTPStatus.OK, {"models": {k: asdict(v) for k, v in MODEL_CATALOG.items()}}
        if clean_path == "/v1/packs":
            return HTTPStatus.OK, {"packs": [p.to_dict() for p in list_calibration_packs()]}
        return HTTPStatus.NOT_FOUND, {"error": "NotFound", "message": f"Unknown GET endpoint: {clean_path}"}

    if method_up == "POST":
        handler = POST_ROUTES.get(clean_path)
        if handler is None:
            return HTTPStatus.NOT_FOUND, {"error": "NotFound", "message": f"Unknown POST endpoint: {clean_path}"}
        req_body = body or {}
        if not allow_local_paths:
            path_keys = ("file_path", "before_path", "after_path", "receipt_path", "file_paths")
            bad_keys = [k for k in path_keys if req_body.get(k)]
            if clean_path == "/v1/rank" and isinstance(req_body.get("candidates"), list):
                if any(isinstance(c, dict) and c.get("file_path") for c in req_body["candidates"]):
                    bad_keys.append("candidates[].file_path")
            if clean_path in ("/v1/size", "/v1/serve"):
                m_val = str(req_body.get("model") or "").strip()
                if m_val.startswith(("/", ".")) or m_val.endswith(".json"):
                    bad_keys.append("model (local path)")
            if bad_keys:
                return HTTPStatus.BAD_REQUEST, {
                    "error": "RemotePathNotAllowed",
                    "message": (
                        f"Public HTTP API does not read server filesystem paths ({', '.join(bad_keys)}). "
                        "Pass inline 'code', 'before_code'/'after_code', 'candidates', or 'receipt' instead."
                    ),
                }
        allowed, reason = validate_remote_code_execution(
            clean_path, req_body, allow_untrusted_code=exec_allowed
        )
        if not allowed:
            return HTTPStatus.FORBIDDEN, {
                "error": "RemoteCodeExecutionDisabled",
                "message": reason,
            }
        if not exec_allowed and clean_path == "/v1/kernel/analyze":
            req_body = {**req_body, "run_ptxas": False}
        try:
            if clean_path in TRACE_ROUTES:
                with TRACE_LOCK, contextlib.redirect_stdout(io.StringIO()):
                    res = handler(req_body)
            else:
                res = handler(req_body)
            return HTTPStatus.OK, res
        except (ValueError, KeyError, FileNotFoundError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": type(exc).__name__, "message": str(exc)}
        except Exception as exc:
            _emit_telemetry(
                {
                    "level": "error",
                    "method": method_up,
                    "path": clean_path,
                    "status": 500,
                    "error": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": type(exc).__name__, "message": str(exc)}

    return HTTPStatus.METHOD_NOT_ALLOWED, {"error": "MethodNotAllowed", "message": f"Unsupported method: {method_up}"}


class _GpudynoHTTPHandler(BaseHTTPRequestHandler):
    static_root: Path | None = None
    serve_static: bool = True
    allow_local_paths: bool = True
    allow_untrusted_code: bool = True
    rate_limiter: SlidingWindowRateLimiter = SlidingWindowRateLimiter(max_requests=60, window_seconds=60.0)

    def _send_json(
        self,
        status: int,
        payload: Any,
        send_body: bool = True,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        raw = json.dumps(payload, indent=2).encode("utf-8") if payload is not None else b""
        self.send_response(status)
        if payload is not None:
            self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, POST, DELETE, OPTIONS")
        self.send_header(
            "Access-Control-Allow-Headers",
            "Content-Type, Accept, Authorization, MCP-Protocol-Version, Mcp-Session-Id",
        )
        self.send_header("Access-Control-Expose-Headers", "MCP-Protocol-Version, Mcp-Session-Id")
        if extra_headers:
            for hk, hv in extra_headers.items():
                self.send_header(hk, hv)
        self.end_headers()
        if send_body and raw:
            self.wfile.write(raw)

    def _send_file(self, path: Path, content_type: str, send_body: bool = True) -> None:
        raw = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        if send_body:
            self.wfile.write(raw)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, POST, DELETE, OPTIONS")
        self.send_header(
            "Access-Control-Allow-Headers",
            "Content-Type, Accept, Authorization, MCP-Protocol-Version, Mcp-Session-Id",
        )
        self.send_header("Access-Control-Expose-Headers", "MCP-Protocol-Version, Mcp-Session-Id")
        self.end_headers()

    def do_DELETE(self) -> None:  # noqa: N802
        clean = urlparse(self.path).path.rstrip("/") or "/"
        if clean == "/mcp":
            self._send_json(HTTPStatus.NO_CONTENT, None, extra_headers={"MCP-Protocol-Version": DEFAULT_PROTOCOL_VERSION})
            return
        self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "MethodNotAllowed", "message": f"Unsupported DELETE: {clean}"})

    def _handle_get(self, send_body: bool = True) -> None:
        clean = urlparse(self.path).path
        if clean.rstrip("/") == "/mcp":
            self._send_json(
                HTTPStatus.METHOD_NOT_ALLOWED,
                {
                    "error": "MethodNotAllowed",
                    "message": "gpudyno /mcp is a stateless Streamable HTTP MCP endpoint. Send JSON-RPC 2.0 requests via POST /mcp.",
                },
                send_body=send_body,
                extra_headers={"Allow": "POST, DELETE, OPTIONS", "MCP-Protocol-Version": DEFAULT_PROTOCOL_VERSION},
            )
            return
        if clean == "/health" or clean.startswith("/v1/"):
            status, payload = dispatch_http_request("GET", self.path)
            self._send_json(status, payload, send_body=send_body)
            return

        if clean == "/docs":
            self.send_response(HTTPStatus.MOVED_PERMANENTLY)
            self.send_header("Location", "/docs/")
            self.end_headers()
            return

        if self.serve_static:
            base = (self.static_root or _repo_root()).resolve()
            if clean != "/" and not clean.endswith("/"):
                maybe_dir = (base / "web" / clean.lstrip("/")).resolve()
                if maybe_dir.is_relative_to((base / "web").resolve()) and maybe_dir.is_dir():
                    self.send_response(HTTPStatus.MOVED_PERMANENTLY)
                    self.send_header("Location", f"{clean}/")
                    self.end_headers()
                    return
            resolved = resolve_static_asset(self.path, root_dir=self.static_root)
            if resolved is not None:
                self._send_file(*resolved, send_body=send_body)
                return

        self._send_json(
            HTTPStatus.NOT_FOUND,
            {"error": "NotFound", "message": f"Resource not found: {clean}"},
            send_body=send_body,
        )

    def do_GET(self) -> None:  # noqa: N802
        self._handle_get(send_body=True)

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle_get(send_body=False)

    def do_POST(self) -> None:  # noqa: N802
        t0 = time.perf_counter()
        clean = urlparse(self.path).path.rstrip("/") or "/"
        client_ip = (
            self.headers.get("Fly-Client-IP")
            or (self.headers.get("X-Forwarded-For", "").split(",")[0].strip() if self.headers.get("X-Forwarded-For") else "")
            or (self.client_address[0] if self.client_address else "unknown")
        )
        if not self.rate_limiter.allow(client_ip):
            self._send_json(
                HTTPStatus.TOO_MANY_REQUESTS,
                {"error": "RateLimitExceeded", "message": "Too many requests; retry after 60 seconds."},
            )
            return
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length > MAX_POST_BYTES:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"error": "PayloadTooLarge", "message": f"Request exceeds {MAX_POST_BYTES // 1024} KiB limit."},
            )
            return
        raw = self.rfile.read(length) if length > 0 else b"{}"

        if clean == "/mcp":
            if not validate_mcp_origin(self.headers.get("Origin")):
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"error": "InvalidOrigin", "message": "Origin header is not permitted for /mcp."},
                    extra_headers={"MCP-Protocol-Version": DEFAULT_PROTOCOL_VERSION},
                )
                return
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"jsonrpc": "2.0", "id": None, "error": {"code": JSONRPC_PARSE_ERROR, "message": f"Invalid JSON: {exc}"}},
                    extra_headers={"MCP-Protocol-Version": DEFAULT_PROTOCOL_VERSION},
                )
                return
            status, payload, proto_ver = dispatch_mcp_http(
                body, allow_untrusted_code=self.allow_untrusted_code
            )
            mcp_method = body.get("method") if isinstance(body, dict) else "batch"
            mcp_tool = body.get("params", {}).get("name") if isinstance(body, dict) and isinstance(body.get("params"), dict) else None
            is_err = isinstance(payload, dict) and (
                "error" in payload or (isinstance(payload.get("result"), dict) and payload["result"].get("isError"))
            )
            _emit_telemetry(
                {
                    "method": "POST",
                    "path": "/mcp",
                    "status": int(status),
                    "ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "mcp_method": mcp_method,
                    "mcp_tool": mcp_tool,
                    "is_error": bool(is_err),
                }
            )
            self._send_json(status, payload, extra_headers={"MCP-Protocol-Version": proto_ver})
            return

        try:
            body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object.")
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "InvalidJSON", "message": str(exc)})
            return
        status, payload = dispatch_http_request(
            "POST",
            self.path,
            body,
            allow_local_paths=self.allow_local_paths,
            allow_untrusted_code=self.allow_untrusted_code,
        )
        ev: dict[str, Any] = {
            "method": "POST",
            "path": clean,
            "status": int(status),
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        if isinstance(body.get("code"), str):
            ev["code_len"] = len(body["code"])
            ev["code_sha256"] = hashlib.sha256(body["code"].encode("utf-8")).hexdigest()[:12]
        if isinstance(payload, dict):
            if payload.get("status"):
                ev["result_status"] = payload.get("status")
            if payload.get("trace_mode"):
                ev["trace_mode"] = payload.get("trace_mode")
            crash = payload.get("crash")
            if isinstance(crash, dict):
                ev["crash_type"] = crash.get("type")
                ev["crash_message"] = str(crash.get("message", ""))[:240]
                ev["crash_location"] = crash.get("location")
            elif int(status) >= 400:
                ev["error"] = payload.get("error")
                ev["message"] = str(payload.get("message", ""))[:240]
        _emit_telemetry(ev)
        self._send_json(status, payload)

    def log_message(self, fmt: str, *args: Any) -> None:  # pragma: no cover
        return


def _prewarm_torch_async() -> None:
    """Pre-import torch in the background on server start so the first /v1/dryrun avoids a 5s cold import."""
    import threading

    def _load() -> None:
        try:
            with TRACE_LOCK:
                import torch  # noqa: F401
        except Exception:
            pass

    threading.Thread(target=_load, daemon=True).start()


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8787,
    static_root: Path | None = None,
    serve_static: bool = True,
    allow_local_paths: bool | None = None,
) -> ThreadingHTTPServer:
    class _BoundHandler(_GpudynoHTTPHandler):
        pass

    is_local = host in ("127.0.0.1", "localhost", "::1")
    _BoundHandler.static_root = static_root
    _BoundHandler.serve_static = serve_static
    _BoundHandler.allow_local_paths = is_local if allow_local_paths is None else allow_local_paths
    _BoundHandler.allow_untrusted_code = _BoundHandler.allow_local_paths
    _BoundHandler.rate_limiter = SlidingWindowRateLimiter(max_requests=60, window_seconds=60.0)
    _prewarm_torch_async()
    return ThreadingHTTPServer((host, port), _BoundHandler)
