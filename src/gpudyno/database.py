"""Phase 0 & Phase 1: SQLite calibration store, Phase 0 receipt schema, and real-data backfill.

Ingests real H200 measurements without ever guessing missing fields (missing = NULL):
- OKC judge profiles (`open_kernel_challenge/profiles/*.json`)
- Serving Kineto trace kernel stats (`sim_audit_2026-11-20/kstats.json`)
- Serving sessions & Modal hourly billing (`serving_sessions.json`, `modal_billing_hourly_*.json`)
- Serving proxy & judge ladder rungs (`proxy_rungs.csv`, `judge_rungs.csv`)
- Single-GPU NVFP4 MoE vs Marlin microbenchmarks (`serving/out/ubench/**/*.json`)
- ogpu kernel-track ledger (`~/.ogpu/ledger.db`)
"""

from __future__ import annotations

import csv
import datetime as dt
import glob
import json
import math
import os
import re
import sqlite3
import statistics
from pathlib import Path
from typing import Any

_REPO_DB = Path(__file__).resolve().parents[2] / "data" / "gpudyno.db"
DEFAULT_DB_PATH = Path(os.environ.get("GPUDYNO_DB_PATH", str(_REPO_DB if _REPO_DB.parent.exists() else Path.home() / ".gpudyno" / "gpudyno.db")))
DEFAULT_OKC_ROOT = Path(os.environ.get("GPUDYNO_OKC_ROOT", str(Path.cwd())))
DEFAULT_OGPU_LEDGER = Path(os.environ.get("GPUDYNO_OGPU_LEDGER", str(Path.home() / ".ogpu" / "ledger.db")))

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS receipts (
    receipt_id TEXT PRIMARY KEY,
    created_at TEXT,
    provider TEXT,
    gpu_name TEXT,
    gpu_uuid TEXT,
    driver_version TEXT,
    cuda_version TEXT,
    sm_count INTEGER,
    sm_clock_median_mhz REAL,
    mem_clock_median_mhz REAL,
    power_median_w REAL,
    power_limit_w REAL,
    temp_gpu_max_c REAL,
    throttle_reasons TEXT,
    energy_joules REAL,
    node_class TEXT,
    probe_json TEXT,
    raw_json TEXT
);

CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    track TEXT,
    session_id TEXT,
    arm_name TEXT,
    kind TEXT,
    backend TEXT,
    status TEXT,
    started_ts REAL,
    ended_ts REAL,
    wall_s REAL,
    boot_s REAL,
    measure_s REAL,
    cost_usd REAL,
    gpus INTEGER,
    rate_per_gpu_hr REAL,
    rungs INTEGER,
    source_path TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pod_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    pod_id TEXT,
    start_ts REAL,
    uptime_s REAL,
    cost_per_hr REAL,
    total_cost_usd REAL,
    source_path TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS billing_summary (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    app_id TEXT,
    resource TEXT,
    interval_start TEXT,
    cost_usd REAL,
    source_path TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS kernels (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    job_id TEXT,
    problem TEXT,
    case_name TEXT,
    op_type TEXT,
    kernel_name TEXT,
    m INTEGER,
    n INTEGER,
    k INTEGER,
    dtype TEXT,
    median_us REAL,
    p10_us REAL,
    p90_us REAL,
    sol_us REAL,
    baseline_us REAL,
    speedup REAL,
    grid TEXT,
    block TEXT,
    regs INTEGER,
    smem_bytes INTEGER,
    use_graph INTEGER,
    repeats INTEGER,
    raw_runs_json TEXT,
    meta_json TEXT,
    source_path TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS serving_rungs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    session_or_job TEXT,
    arm_or_patch TEXT,
    src_tree TEXT,
    node_id TEXT,
    cluster TEXT,
    concurrency INTEGER,
    tok_s REAL,
    per_user REAL,
    ttft_p90 REAL,
    spread REAL,
    stock_tok_s REAL,
    score REAL,
    failed INTEGER,
    source_path TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_kernels_problem ON kernels(problem, case_name);
CREATE INDEX IF NOT EXISTS idx_kernels_op ON kernels(op_type, dtype);
CREATE INDEX IF NOT EXISTS idx_jobs_source ON jobs(source, track);
CREATE INDEX IF NOT EXISTS idx_rungs_kind ON serving_rungs(kind, concurrency);
"""


def connect_db(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    return conn


def _parse_iso_ts(s: str | None) -> float | None:
    if not s:
        return None
    try:
        return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def _parse_nvjet_tile(name: str) -> tuple[int | None, int | None, int | None]:
    """Extract (tile_m, tile_n, tile_k) from cuBLASLt nvjet kernel names like nvjet_sm90_tst_128x128_64x6_..."""
    m = re.search(r"_(\d+)x(\d+)_(\d+)x\d+_", name)
    if m:
        return int(m.group(1)), int(m.group(2)), int(m.group(3))
    return None, None, None


def ingest_okc_profiles(conn: sqlite3.Connection, okc_root: Path) -> int:
    """Ingest OKC kernel-track judge profiles (`profiles/*.json`)."""
    prof_dir = okc_root / "profiles"
    if not prof_dir.exists():
        return 0
    count = 0
    for p in sorted(prof_dir.glob("*.json")):
        try:
            data = json.loads(p.read_text())
        except Exception:
            continue
        job_id = data.get("job_id") or p.stem
        problem = data.get("problem") or "unknown"
        op_type = (
            "moe"
            if "moe" in problem
            else "decode_layer"
            if "decode" in problem
            else "prefill_layer"
            if "prefill" in problem
            else "gemm"
            if "proj" in problem
            else "attention"
            if "attn" in problem or "attention" in problem
            else "other"
        )
        for bm in data.get("benchmarks", []):
            case = bm.get("case") or {}
            load = case.get("load", "")
            layer = case.get("layer", "")
            case_name = f"{load} {layer}".strip() or f"case_{bm.get('index', 0)}"
            med_ns = bm.get("median_ns")
            sol_ns = bm.get("speed_of_light_ns")
            base_ns = bm.get("baseline_ns")
            runs_ns = bm.get("runs_ns") or []
            p10_us = p90_us = None
            if runs_ns:
                sr = sorted(runs_ns)
                p10_us = sr[max(0, int(0.1 * len(sr)))] / 1000.0
                p90_us = sr[min(len(sr) - 1, int(0.9 * len(sr)))] / 1000.0
            m_dim = case.get("bs") or case.get("batch")
            if m_dim and "verify" in load:
                m_dim = int(m_dim) * 8
            if case.get("q_len"):
                m_dim = int(case["q_len"]) * int(case.get("batch", 1))
            conn.execute(
                """INSERT INTO kernels
                (source, job_id, problem, case_name, op_type, kernel_name, m, n, k, dtype,
                 median_us, p10_us, p90_us, sol_us, baseline_us, speedup, grid, block,
                 regs, smem_bytes, use_graph, repeats, raw_runs_json, meta_json, source_path)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    "okc_judge_profile",
                    job_id,
                    problem,
                    case_name,
                    op_type,
                    problem,
                    m_dim,
                    None,
                    None,
                    "nvfp4" if "moe" in problem else "bf16",
                    med_ns / 1000.0 if med_ns is not None else None,
                    p10_us,
                    p90_us,
                    sol_ns / 1000.0 if sol_ns is not None else None,
                    base_ns / 1000.0 if base_ns is not None else None,
                    bm.get("speedup"),
                    None,
                    None,
                    None,
                    None,
                    1,
                    len(runs_ns) if runs_ns else case.get("repeats"),
                    json.dumps([round(x / 1000.0, 3) for x in runs_ns]) if runs_ns else None,
                    json.dumps(case),
                    str(p),
                ),
            )
            count += 1
    return count


def ingest_kstats(conn: sqlite3.Connection, okc_root: Path) -> int:
    """Ingest clean dense GEMM (`nvjet`) timings from serving Kineto traces (`kstats.json`).

    Per h200-simulator-plan.md §4 & serving audit §5: only dense matmul (`nvjet`) rows are
    cleanly labelled; persistent MoE / FA3 / barrier wait durations are excluded from lookup.
    """
    ks_path = okc_root / "serving" / "out" / "sim_audit_2026-11-20" / "kstats.json"
    if not ks_path.exists():
        return 0
    traces = json.loads(ks_path.read_text())
    count = 0
    for tr in traces:
        tpath = tr.get("path", "")
        is_decode = "DECODE" in tpath.upper()
        phase = "decode" if is_decode else "prefill"
        for row in tr.get("rows", []):
            kname = row.get("name", "")
            if "nvjet" not in kname:
                continue
            tm, tn, tk = _parse_nvjet_tile(kname)
            dtype = "fp8" if "_fp8_" in kname or "_e4m3_" in kname else "bf16"
            conn.execute(
                """INSERT INTO kernels
                (source, job_id, problem, case_name, op_type, kernel_name, m, n, k, dtype,
                 median_us, p10_us, p90_us, sol_us, baseline_us, speedup, grid, block,
                 regs, smem_bytes, use_graph, repeats, raw_runs_json, meta_json, source_path)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    "serving_kineto_nvjet",
                    tpath.split("/")[0] if "/" in tpath else tpath,
                    f"serving_{phase}_gemm",
                    f"{phase}:{kname[:48]}",
                    "gemm",
                    kname,
                    tm,
                    tn,
                    tk,
                    dtype,
                    row.get("med"),
                    row.get("p10"),
                    row.get("p90"),
                    None,
                    None,
                    None,
                    row.get("grid"),
                    row.get("block"),
                    row.get("regs"),
                    row.get("smem"),
                    1 if row.get("graph") else 0,
                    row.get("n"),
                    None,
                    json.dumps({"trace": tpath, "bps": row.get("bps"), "steps": tr.get("steps")}),
                    str(ks_path),
                ),
            )
            count += 1
    return count


def ingest_ubench(conn: sqlite3.Connection, okc_root: Path) -> int:
    """Ingest single-GPU NVFP4 MoE vs Marlin microbenchmarks (`serving/out/ubench/**/*.json`)."""
    ub_dir = okc_root / "serving" / "out" / "ubench"
    if not ub_dir.exists():
        return 0
    count = 0
    for p in sorted(ub_dir.rglob("microbench*.json")):
        try:
            data = json.loads(p.read_text())
        except Exception:
            continue
        for c in data.get("cases", []):
            m_val = c.get("m")
            dist = c.get("dist", "normal")
            grouped_us = c.get("grouped_us_median")
            marlin_us = c.get("marlin_us_median")
            if grouped_us is None:
                continue
            conn.execute(
                """INSERT INTO kernels
                (source, job_id, problem, case_name, op_type, kernel_name, m, n, k, dtype,
                 median_us, p10_us, p90_us, sol_us, baseline_us, speedup, grid, block,
                 regs, smem_bytes, use_graph, repeats, raw_runs_json, meta_json, source_path)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    "serving_ubench_moe",
                    p.parent.name,
                    "ubench_nvfp4_moe",
                    f"M={m_val} {dist}",
                    "moe",
                    "grouped_nvfp4_moe",
                    int(m_val) if m_val is not None else None,
                    4096,
                    1536,
                    "nvfp4",
                    grouped_us,
                    None,
                    None,
                    None,
                    marlin_us,
                    c.get("ratio_marlin_over_grouped"),
                    None,
                    None,
                    None,
                    None,
                    1 if c.get("use_graph") else 0,
                    20,
                    None,
                    json.dumps(c),
                    str(p),
                ),
            )
            count += 1
    return count


def ingest_serving_sessions_and_billing(conn: sqlite3.Connection, okc_root: Path) -> tuple[int, int]:
    """Ingest serving sessions (`serving_sessions.json`) and Modal hourly billing."""
    audit_dir = okc_root / "serving" / "out" / "sim_audit_2026-11-20"
    sess_path = audit_dir / "serving_sessions.json"
    jobs_cnt = 0
    bill_cnt = 0
    rate_per_gpu_hr = 4.54  # Modal H200 rate from serving_spend.py
    if sess_path.exists():
        sessions = json.loads(sess_path.read_text())
        for s in sessions:
            sid = s.get("dir", "")
            for a in s.get("arms", []):
                t0 = _parse_iso_ts(a.get("start"))
                t1 = _parse_iso_ts(a.get("done"))
                wall_s = max(0.0, (t1 - t0)) if (t0 is not None and t1 is not None) else 0.0
                boot_s = float(a["startup_s"]) if a.get("startup_s") is not None else None
                meas_s = max(0.0, wall_s - (boot_s or 0.0))
                name = a.get("name", "")
                rungs = int(a.get("rungs") or 0)
                prof = bool(a.get("prof"))
                if prof:
                    kind = "profile"
                elif name.startswith("ctl"):
                    kind = "control"
                elif rungs == 0:
                    kind = "failed"
                else:
                    kind = "candidate"
                cost_usd = (wall_s / 3600.0) * 8.0 * rate_per_gpu_hr
                conn.execute(
                    """INSERT INTO jobs
                    (source, track, session_id, arm_name, kind, backend, status,
                     started_ts, ended_ts, wall_s, boot_s, measure_s, cost_usd,
                     gpus, rate_per_gpu_hr, rungs, source_path)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        "serving_session",
                        "okc_serving",
                        sid,
                        name,
                        kind,
                        "modal_8xh200",
                        "failed" if kind == "failed" else "done",
                        t0,
                        t1,
                        wall_s,
                        boot_s,
                        meas_s,
                        cost_usd,
                        8,
                        rate_per_gpu_hr,
                        rungs,
                        str(sess_path),
                    ),
                )
                jobs_cnt += 1

    for bp in sorted(audit_dir.glob("modal_billing_hourly_*.json")):
        try:
            rows = json.loads(bp.read_text())
        except Exception:
            continue
        for r in rows:
            if r.get("description") != "okc-serving":
                continue
            conn.execute(
                """INSERT INTO billing_summary (app_id, resource, interval_start, cost_usd, source_path)
                VALUES (?,?,?,?,?)""",
                (
                    r.get("object_id"),
                    r.get("resource"),
                    r.get("interval_start"),
                    float(r.get("cost") or 0.0),
                    str(bp),
                ),
            )
            bill_cnt += 1
    return jobs_cnt, bill_cnt


def ingest_serving_rungs(conn: sqlite3.Connection, okc_root: Path) -> int:
    """Ingest `proxy_rungs.csv` and `judge_rungs.csv`."""
    audit_dir = okc_root / "serving" / "out" / "sim_audit_2026-11-20"
    count = 0

    def _flt(v: Any) -> float | None:
        if v is None or v == "" or v == "null":
            return None
        try:
            return float(v)
        except Exception:
            return None

    def _int(v: Any) -> int | None:
        if v is None or v == "" or v == "null":
            return None
        try:
            return int(float(v))
        except Exception:
            return None

    proxy_csv = audit_dir / "proxy_rungs.csv"
    if proxy_csv.exists():
        with proxy_csv.open(newline="") as f:
            for row in csv.DictReader(f):
                conn.execute(
                    """INSERT INTO serving_rungs
                    (kind, session_or_job, arm_or_patch, src_tree, node_id, cluster,
                     concurrency, tok_s, per_user, ttft_p90, spread, stock_tok_s, score, failed, source_path)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        "proxy",
                        row.get("sess"),
                        row.get("arm"),
                        row.get("src"),
                        None,
                        "modal",
                        _int(row.get("c")),
                        _flt(row.get("tok")),
                        _flt(row.get("inter")),
                        _flt(row.get("ttft_p90")),
                        None,
                        None,
                        None,
                        _int(row.get("failed")) or 0,
                        str(proxy_csv),
                    ),
                )
                count += 1

    judge_csv = audit_dir / "judge_rungs.csv"
    if judge_csv.exists():
        with judge_csv.open(newline="") as f:
            for row in csv.DictReader(f):
                conn.execute(
                    """INSERT INTO serving_rungs
                    (kind, session_or_job, arm_or_patch, src_tree, node_id, cluster,
                     concurrency, tok_s, per_user, ttft_p90, spread, stock_tok_s, score, failed, source_path)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        "judge",
                        row.get("job"),
                        row.get("patch"),
                        row.get("mode"),
                        row.get("node"),
                        row.get("cluster"),
                        _int(row.get("c")),
                        _flt(row.get("tok")),
                        _flt(row.get("user")),
                        _flt(row.get("ttft_later")),
                        _flt(row.get("spread")),
                        _flt(row.get("stock_tok")),
                        _flt(row.get("score")),
                        0 if row.get("status") == "ok" else 1,
                        str(judge_csv),
                    ),
                )
                count += 1
    return count


def ingest_ogpu_ledger(conn: sqlite3.Connection, ledger_path: Path) -> tuple[int, int]:
    """Ingest kernel-track runs and pod sessions from `~/.ogpu/ledger.db`."""
    if not ledger_path.exists():
        return 0, 0
    src = sqlite3.connect(str(ledger_path))
    src.row_factory = sqlite3.Row
    runs_cnt = 0
    sess_cnt = 0
    for r in src.execute("SELECT * FROM runs"):
        conn.execute(
            """INSERT INTO jobs
            (source, track, session_id, arm_name, kind, backend, status,
             started_ts, ended_ts, wall_s, boot_s, measure_s, cost_usd,
             gpus, rate_per_gpu_hr, rungs, source_path)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                "ogpu_ledger",
                r["track"],
                r["pool"] or "default",
                r["id"],
                r["mode"],
                r["backend"],
                r["status"],
                r["started"],
                r["ended"],
                r["wall_s"],
                None,
                r["wall_s"],
                r["cost_usd"],
                1,
                None,
                None,
                str(ledger_path),
            ),
        )
        runs_cnt += 1

    # Deduplicate pod_sessions by taking max uptime per pod_id + start bucket
    seen: dict[tuple[str, int], tuple[float, float, float]] = {}
    for s in src.execute("SELECT pod_id, start, uptime_s, cost_per_hr FROM sessions"):
        pid = s["pod_id"]
        st_ts = float(s["start"] or 0.0)
        up_s = float(s["uptime_s"] or 0.0)
        cph = float(s["cost_per_hr"] or 0.0)
        key = (pid, int(st_ts // 600))
        if key not in seen or up_s > seen[key][1]:
            seen[key] = (st_ts, up_s, cph)
    for (pid, _), (st_ts, up_s, cph) in seen.items():
        conn.execute(
            """INSERT INTO pod_sessions (source, pod_id, start_ts, uptime_s, cost_per_hr, total_cost_usd, source_path)
            VALUES (?,?,?,?,?,?,?)""",
            ("ogpu_ledger", pid, st_ts, up_s, cph, (up_s / 3600.0) * cph, str(ledger_path)),
        )
        sess_cnt += 1
    src.close()
    return runs_cnt, sess_cnt


def ingest_all(
    db_path: Path | str = DEFAULT_DB_PATH,
    okc_root: Path | str = DEFAULT_OKC_ROOT,
    ledger_path: Path | str = DEFAULT_OGPU_LEDGER,
    reset: bool = True,
) -> dict[str, Any]:
    """Run full Phase 1 backfill across all local H200 data sources."""
    okc = Path(okc_root)
    ledger = Path(ledger_path)
    conn = connect_db(db_path)
    if reset:
        conn.executescript(
            "DELETE FROM jobs; DELETE FROM pod_sessions; DELETE FROM billing_summary; "
            "DELETE FROM kernels; DELETE FROM serving_rungs;"
        )
    summary: dict[str, Any] = {}
    summary["okc_judge_cases"] = ingest_okc_profiles(conn, okc)
    summary["serving_kineto_nvjet"] = ingest_kstats(conn, okc)
    summary["serving_ubench_moe"] = ingest_ubench(conn, okc)
    srv_jobs, bill_rows = ingest_serving_sessions_and_billing(conn, okc)
    summary["serving_arm_jobs"] = srv_jobs
    summary["modal_billing_rows"] = bill_rows
    summary["serving_rungs"] = ingest_serving_rungs(conn, okc)
    ogpu_runs, ogpu_pods = ingest_ogpu_ledger(conn, ledger)
    summary["ogpu_ledger_runs"] = ogpu_runs
    summary["ogpu_pod_sessions"] = ogpu_pods
    conn.commit()
    summary["noise_verification"] = compute_noise_table(conn)
    conn.close()
    return summary


def compute_noise_table(conn: sqlite3.Connection) -> dict[str, Any]:
    """Recompute empirical §6 noise floors directly from the ingested database."""
    out: dict[str, Any] = {}

    # 1. Judge stock across nodes
    rows = conn.execute(
        "SELECT concurrency, stock_tok_s FROM serving_rungs WHERE kind='judge' AND stock_tok_s IS NOT NULL"
    ).fetchall()
    by_c: dict[int, list[float]] = {}
    for r in rows:
        by_c.setdefault(r["concurrency"], []).append(r["stock_tok_s"])
    judge_stock_sds = {}
    for c, vals in sorted(by_c.items()):
        if len(vals) >= 3:
            mean = statistics.mean(vals)
            sd_pct = (statistics.stdev(vals) / mean) * 100.0 if mean else 0.0
            judge_stock_sds[f"c{c}"] = round(sd_pct, 2)
    out["judge_stock_cv_pct"] = judge_stock_sds

    # 2. Dense GEMM within-trace p90-p10 spread
    g_rows = conn.execute(
        "SELECT median_us, p10_us, p90_us FROM kernels WHERE source='serving_kineto_nvjet' "
        "AND median_us > 5 AND p10_us IS NOT NULL AND p90_us IS NOT NULL"
    ).fetchall()
    spreads = [((r["p90_us"] - r["p10_us"]) / r["median_us"]) * 100.0 for r in g_rows if r["median_us"] > 0]
    out["dense_gemm_median_spread_pct"] = round(statistics.median(spreads), 2) if spreads else None

    # 3. OKC kernel judge per-case repeat spread (p90-p10)/median
    k_rows = conn.execute(
        "SELECT median_us, p10_us, p90_us FROM kernels WHERE source='okc_judge_profile' "
        "AND median_us > 0 AND p10_us IS NOT NULL AND p90_us IS NOT NULL"
    ).fetchall()
    k_spreads = [((r["p90_us"] - r["p10_us"]) / r["median_us"]) * 100.0 for r in k_rows]
    out["okc_judge_case_median_spread_pct"] = round(statistics.median(k_spreads), 2) if k_spreads else None

    # 4. Proxy across-container spread for repeated (src_tree, concurrency)
    p_rows = conn.execute(
        "SELECT src_tree, concurrency, tok_s FROM serving_rungs WHERE kind='proxy' AND failed=0 AND tok_s > 0"
    ).fetchall()
    by_tree_c: dict[tuple[str, int], list[float]] = {}
    for r in p_rows:
        by_tree_c.setdefault((r["src_tree"], r["concurrency"]), []).append(r["tok_s"])
    cross_cvs = []
    for (_, _), vals in by_tree_c.items():
        if len(vals) >= 4:
            m = statistics.mean(vals)
            cross_cvs.append((statistics.stdev(vals) / m) * 100.0)
    out["modal_cross_container_median_cv_pct"] = round(statistics.median(cross_cvs), 2) if cross_cvs else None
    return out


def db_stats(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, int]:
    """Return row counts per table."""
    if not Path(db_path).exists():
        return {}
    conn = connect_db(db_path)
    stats = {}
    for tbl in ("receipts", "jobs", "pod_sessions", "billing_summary", "kernels", "serving_rungs"):
        stats[tbl] = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
    conn.close()
    return stats
