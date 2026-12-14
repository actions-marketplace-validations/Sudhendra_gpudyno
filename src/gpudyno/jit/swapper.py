"""Zero-downtime Blue/Green upstream swapper for `gpudyno jit proxy`.

Provides both in-process (`JITProxyState.swap_upstream`) and HTTP control-plane
(`POST /_gpudyno/swap`) hot-swapping so a newly compiled & dyno-verified EAGLE-3
serving instance ("Green") replaces Stock or Generic ("Blue") mid-stream with:
  1. Pre-swap health verification on Green (`/health` or `/v1/models`).
  2. Atomic routing pointer flip for all newly arriving requests.
  3. Clean draining of every in-flight SSE/non-streaming request on Blue before
     signaling that Blue can be safely torn down (0 dropped SSE streams).
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any

from .proxy import JITProxyState, probe_upstream_health


@dataclass
class BlueGreenSwapReceipt:
    """Structured proof receipt emitted after a live blue/green swap."""

    status: str
    proxy_url: str
    from_url: str
    to_url: str
    from_label: str
    to_label: str
    generation: int
    health_check: str
    inflight_on_old_at_swap: int
    remaining_inflight_after_drain: int
    drained_cleanly: bool
    drain_ms: float
    ts_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def trigger_proxy_swap(
    proxy_url: str,
    new_upstream_url: str,
    *,
    label: str = "jit_compiled",
    health_check: bool = True,
    health_timeout_s: float = 5.0,
    drain_timeout_s: float = 30.0,
    http_timeout_s: float = 45.0,
) -> BlueGreenSwapReceipt:
    """Trigger an atomic blue/green upstream swap via `POST /_gpudyno/swap`."""
    endpoint = f"{proxy_url.rstrip('/')}/_gpudyno/swap"
    payload = json.dumps(
        {
            "upstream_url": new_upstream_url,
            "label": label,
            "health_check": health_check,
            "health_timeout_s": health_timeout_s,
            "drain_timeout_s": drain_timeout_s,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=max(http_timeout_s, drain_timeout_s + 10.0)) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if data.get("status") != "swapped" or "event" not in data:
        raise RuntimeError(f"Swap failed on {endpoint}: {data}")
    ev = data["event"]
    return BlueGreenSwapReceipt(
        status="swapped",
        proxy_url=proxy_url.rstrip("/"),
        from_url=str(ev["from_url"]),
        to_url=str(ev["to_url"]),
        from_label=str(ev["from_label"]),
        to_label=str(ev["to_label"]),
        generation=int(ev["generation"]),
        health_check=str(ev["health_check"]),
        inflight_on_old_at_swap=int(ev["inflight_on_old_at_swap"]),
        remaining_inflight_after_drain=int(ev["remaining_inflight_after_drain"]),
        drained_cleanly=bool(ev["drained_cleanly"]),
        drain_ms=float(ev["drain_ms"]),
        ts_utc=str(ev["ts_utc"]),
    )


def swap_state_direct(
    state: JITProxyState,
    new_upstream_url: str,
    *,
    label: str = "jit_compiled",
    health_check: bool = True,
    health_timeout_s: float = 5.0,
    drain_timeout_s: float = 30.0,
    proxy_url: str = "in-process",
) -> BlueGreenSwapReceipt:
    """Trigger an atomic blue/green swap directly on an in-process `JITProxyState`."""
    ev = state.swap_upstream(
        new_upstream_url,
        label=label,
        health_check=health_check,
        health_timeout_s=health_timeout_s,
        drain_timeout_s=drain_timeout_s,
    )
    return BlueGreenSwapReceipt(
        status="swapped",
        proxy_url=proxy_url,
        from_url=str(ev["from_url"]),
        to_url=str(ev["to_url"]),
        from_label=str(ev["from_label"]),
        to_label=str(ev["to_label"]),
        generation=int(ev["generation"]),
        health_check=str(ev["health_check"]),
        inflight_on_old_at_swap=int(ev["inflight_on_old_at_swap"]),
        remaining_inflight_after_drain=int(ev["remaining_inflight_after_drain"]),
        drained_cleanly=bool(ev["drained_cleanly"]),
        drain_ms=float(ev["drain_ms"]),
        ts_utc=str(ev["ts_utc"]),
    )


__all__ = [
    "BlueGreenSwapReceipt",
    "probe_upstream_health",
    "swap_state_direct",
    "trigger_proxy_swap",
]
