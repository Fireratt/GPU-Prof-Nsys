#!/usr/bin/env python3
"""Standalone, project-agnostic Nsight Systems (nsys) profiling & SQLite analysis tool.

Python 3 stdlib only (no pandas/numpy). Supports Vulkan, CUDA, OpenGL, and Python targets.
Modes:
  1. Capture + Analyze (default): runs `nsys profile`, exports SQLite, analyzes trace & logs.
  2. Analyze Only (--analyze-only <file.nsys-rep|file.sqlite>): analyzes existing trace.
  3. Compare (--compare <dir_or_json1> <dir_or_json2> ... --out-dir <dir>): side-by-side table.
"""

import argparse
import bisect
import csv
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys


NVTX_RANGE_EVENT_TYPES = (59, 60, 70, 71)  # PushPop / StartEnd (NVTX & NVTX-T)
NVTX_DOMAIN_CREATE_TYPE = 75
VULKAN_API_EVENT_CLASS = 53
MAX_NVTX_REGIONS = 64

# Canonical hardware GPU metric highlights:
#   (summary_key, candidate_base_names, preferred_submetric_suffixes)
CANONICAL_HW_METRICS = [
    ("hw_gpu_active_pct", ("GPU Active",), ("Throughput %",)),
    ("hw_gr_active_pct", ("GR Active",), ("Throughput %",)),
    ("hw_async_copy_pct", ("Async Copy Engine Active",), ("Throughput %",)),
    ("hw_fe_stalled_sync_pct", ("FE Stalled Sync",), ("Throughput %",)),
    ("hw_fe_stalled_async_pct", ("FE Stalled Async",), ("Throughput %",)),
    ("hw_go_idle_sync", ("Go Idle Sync",), ("Commands",)),
    ("hw_subch_switch_sync", ("Subchannel Switch Sync",), ("Commands",)),
    ("hw_l2_hit_rate_pct", ("L2 Hit Rate",), ("Ratio %",)),
    ("hw_l2_hit_rate_l1_pct", ("L2 Hit Rate from L1",), ("Ratio %",)),
    ("hw_l1_hit_rate_pct", ("L1 Hit Rate",), ("Ratio %",)),
    ("hw_sm_throughput_pct", ("SM Throughput",), ("Throughput %",)),
    ("hw_l1_throughput_pct", ("L1 Throughput",), ("Throughput %",)),
    ("hw_l2_throughput_pct", ("L2 Throughput",), ("Throughput %",)),
    ("hw_vram_throughput_pct", ("VRAM Throughput",), ("Throughput %",)),
    (
        "hw_dram_read_bw_pct",
        ("GPU Memory Read Bandwidth", "DRAM Read Bandwidth"),
        ("Throughput %",),
    ),
    (
        "hw_dram_write_bw_pct",
        ("GPU Memory Write Bandwidth", "DRAM Write Bandwidth"),
        ("Throughput %",),
    ),
    ("hw_raster_throughput_pct", ("RASTER Throughput",), ("Throughput %",)),
    ("hw_zrop_throughput_pct", ("ZROP Throughput",), ("Throughput %",)),
    ("hw_crop_throughput_pct", ("CROP Throughput",), ("Throughput %",)),
    ("hw_active_threads_per_warp", ("Active Threads Per Warp",), ("Threads/Warp",)),
]

ZCULL_REJECTED_BASES = ("ZCULL Rejected Samples",)
ZCULL_INPUT_BASES = ("ZCULL Input Samples",)

ALL_HW_HIGHLIGHT_KEYS = [
    "hw_gpu_active_pct",
    "hw_gr_active_pct",
    "hw_gpu_bubble_pct",
    "hw_async_copy_pct",
    "hw_fe_stalled_sync_pct",
    "hw_fe_stalled_async_pct",
    "hw_go_idle_sync",
    "hw_subch_switch_sync",
    "hw_l2_hit_rate_pct",
    "hw_l2_hit_rate_l1_pct",
    "hw_l1_hit_rate_pct",
    "hw_sm_throughput_pct",
    "hw_l1_throughput_pct",
    "hw_l2_throughput_pct",
    "hw_vram_throughput_pct",
    "hw_dram_read_bw_pct",
    "hw_dram_write_bw_pct",
    "hw_raster_throughput_pct",
    "hw_zrop_throughput_pct",
    "hw_crop_throughput_pct",
    "hw_active_threads_per_warp",
    "hw_zcull_reject_pct",
]

KEY_SYNC_API_CALLS = (
    "vkWaitForFences",
    "vkWaitSemaphores",
    "vkQueueSubmit",
    "vkQueueWaitIdle",
    "vkDeviceWaitIdle",
    "vkAcquireNextImageKHR",
    "vkQueuePresentKHR",
    "cudaDeviceSynchronize",
    "cudaStreamSynchronize",
    "cudaEventSynchronize",
)

SYNC_WAIT_API_SET = {
    "vkWaitForFences",
    "vkWaitSemaphores",
    "vkQueueWaitIdle",
    "vkDeviceWaitIdle",
    "cudaDeviceSynchronize",
    "cudaStreamSynchronize",
    "cudaEventSynchronize",
}

TIMELINE_SUMMARY_KEYS = [
    "total_span_ms",
    "gpu_active_ms",
    "gpu_bubble_ms",
    "gpu_active_pct",
    "gpu_bubble_pct",
    "active_intervals",
    "gap_count",
    "gap_total_ms",
    "gap_mean_us",
    "gap_p50_us",
    "gap_p95_us",
    "gap_max_us",
    "gaps_lt_10us",
    "gaps_10_100us",
    "gaps_100us_1ms",
    "gaps_ge_1ms",
    "profiler_overhead_excluded_ms",
]

PSTATS_SUMMARY_KEYS = [
    "pstats_frames",
    "pstats_avg_ia_verts",
    "pstats_avg_ia_prims",
    "pstats_avg_vs",
    "pstats_avg_clip_in",
    "pstats_avg_clip_prims",
    "pstats_avg_fs",
    "pstats_avg_cs",
    "pstats_overdraw",
]


# ---------------------------------------------------------------------------
# Generic utilities
# ---------------------------------------------------------------------------

def percentile(sorted_vals, pct):
    if not sorted_vals:
        return None
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    k = (n - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, n - 1)
    frac = k - lo
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac)


def summarize_values(vals):
    if not vals:
        return None
    s = sorted(vals)
    return {
        "samples": len(s),
        "mean": float(statistics.fmean(s)),
        "p50": percentile(s, 50.0),
        "p95": percentile(s, 95.0),
        "min": float(s[0]),
        "max": float(s[-1]),
        "sum": float(sum(s)),
    }


def fmt_num(val, digits=3):
    if val is None:
        return "-"
    if isinstance(val, int):
        return str(val)
    return f"{val:.{digits}f}"


def fmt_csv(val, digits=4):
    if val is None:
        return ""
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def find_nsys():
    found = shutil.which("nsys")
    if found:
        return found
    for cand in (
        "/usr/local/cuda/bin/nsys",
        "/opt/nvidia/nsight-systems/bin/nsys",
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


# ---------------------------------------------------------------------------
# Hardware / permission detection
# ---------------------------------------------------------------------------

def read_rm_profiling_admin_only():
    params_path = Path("/proc/driver/nvidia/params")
    if not params_path.is_file():
        return None
    try:
        text = params_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    m = re.search(r"RmProfilingAdminOnly\s*:\s*(\d+)", text)
    if not m:
        return None
    return int(m.group(1))


def detect_gpu_name(device=0):
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    names = [line.strip() for line in out.splitlines() if line.strip()]
    if not names:
        return None
    if 0 <= device < len(names):
        return names[device]
    return names[0]


def detect_gpu_metrics_set(gpu_name, trace_str, freq):
    if not gpu_name:
        return None
    u = gpu_name.upper()
    trace_tokens = {t.strip().lower() for t in trace_str.split(",") if t.strip()}
    is_gfx = bool(trace_tokens & {"vulkan", "vulkan-annotations", "opengl", "opengl-annotations"})
    use_gfxt = is_gfx and freq >= 10000

    # Hopper
    if re.search(r"\bH(100|200|800)\b", u) or "GH100" in u:
        return "gh100"
    # Ada Lovelace (RTX 40xx, L40, L4, RTX * Ada)
    if (
        re.search(r"RTX\s*40\d\d", u)
        or re.search(r"\bL40S?\b|\bL4\b", u)
        or "ADA" in u
        or "AD10" in u
    ):
        return "ad10x-gfxt" if use_gfxt else "ad10x"
    # Ampere data-center GA100
    if re.search(r"\bA100\b|\bA30\b|\bA800\b", u) or "GA100" in u:
        return "ga100"
    # Ampere GA10x (RTX 30xx, RTX A2000-A6000, A40, A10, A16)
    if (
        re.search(r"RTX\s*30\d\d", u)
        or re.search(r"RTX\s*A[2456]\d{3}", u)
        or re.search(r"\bA(40|10|16|2)\b", u)
        or "GA10" in u
    ):
        return "ga10x-gfxt" if use_gfxt else "ga10x"
    # Turing TU10x / TU11x (RTX 20xx, TITAN RTX, Quadro RTX, T4, GTX 16xx)
    if re.search(r"GTX\s*16\d\d", u) or "TU11" in u:
        return "tu11x"
    if (
        re.search(r"RTX\s*20\d\d", u)
        or "TITAN RTX" in u
        or "QUADRO RTX" in u
        or re.search(r"\bT4\b", u)
        or "TU10" in u
    ):
        return "tu10x-gfxt" if use_gfxt else "tu10x"
    return None


def resolve_gpu_metrics_config(mode, requested_set, freq, device, trace_str):
    gpu_name = detect_gpu_name(device)
    is_root = getattr(os, "geteuid", lambda: -1)() == 0
    rm_admin_only = read_rm_profiling_admin_only()

    if mode == "off":
        return False, None, gpu_name, "disabled by --gpu-metrics off"

    if mode == "auto":
        allowed = is_root or (rm_admin_only == 0)
        if not allowed:
            reason = f"RmProfilingAdminOnly={rm_admin_only if rm_admin_only is not None else 'unknown'}, non-root"
            print(
                f"[gpu_prof_nsys] Note: GPU HW metrics skipped ({reason}); "
                "running timeline + API/NVTX/pstats profiling (use sudo or "
                "NVreg_RestrictProfilingToAdminUsers=0 to enable HW counters)."
            )
            return False, None, gpu_name, reason

    if requested_set == "auto":
        resolved_set = detect_gpu_metrics_set(gpu_name, trace_str, freq)
    else:
        resolved_set = requested_set
    return True, resolved_set, gpu_name, "enabled"


# ---------------------------------------------------------------------------
# Capture & export
# ---------------------------------------------------------------------------

def run_capture(args, out_dir, run_name):
    nsys_bin = find_nsys()
    if not nsys_bin:
        sys.exit("[gpu_prof_nsys] Error: `nsys` not found in PATH.")

    cmd_args = list(args.command)
    if cmd_args and cmd_args[0] == "--":
        cmd_args = cmd_args[1:]
    if not cmd_args:
        sys.exit("[gpu_prof_nsys] Error: no target command provided after `--`.")

    trace_tokens = [t.strip() for t in args.trace.split(",") if t.strip()]
    if args.capture_nvtx and "nvtx" not in [t.lower() for t in trace_tokens]:
        trace_tokens.append("nvtx")
    trace_str = ",".join(trace_tokens)

    hw_enabled, metrics_set, gpu_name, hw_reason = resolve_gpu_metrics_config(
        args.gpu_metrics, args.gpu_metrics_set, args.gpu_metrics_freq, args.device, trace_str
    )

    out_prefix = out_dir / run_name
    nsys_cmd = [
        nsys_bin,
        "profile",
        f"--trace={trace_str}",
        "--sample=none",
        "--cpuctxsw=none",
        "--stop-on-exit=true",
        "--force-overwrite=true",
        f"--output={out_prefix}",
    ]

    lower_tokens = {t.lower() for t in trace_tokens}
    if "vulkan" in lower_tokens or "vulkan-annotations" in lower_tokens:
        nsys_cmd.append("--vulkan-gpu-workload=individual")

    if args.capture_nvtx:
        nsys_cmd.append("--env-var=NSYS_NVTX_PROFILER_REGISTER_ONLY=0")
        nsys_cmd.append("--capture-range=nvtx")
        nsys_cmd.append(f"--nvtx-capture={args.capture_nvtx}")
        nsys_cmd.append(
            "--capture-range-end=repeat" if args.capture_repeat else "--capture-range-end=stop"
        )

    if hw_enabled:
        nsys_cmd.append(f"--gpu-metrics-device={args.device}")
        if metrics_set:
            nsys_cmd.append(f"--gpu-metrics-set={metrics_set}")
        nsys_cmd.append(f"--gpu-metrics-frequency={args.gpu_metrics_freq}")

    nsys_cmd.extend(cmd_args)

    env = os.environ.copy()
    if args.pstats:
        env["GPU_PROF_PIPELINE_STATS"] = "1"

    log_path = out_dir / "target.log"
    print(f"[gpu_prof_nsys] Running: {' '.join(nsys_cmd)}")
    with open(log_path, "w", encoding="utf-8", errors="replace") as log_f:
        proc = subprocess.Popen(
            nsys_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log_f.write(line)
        ret = proc.wait()

    rep_path = out_dir / f"{run_name}.nsys-rep"
    if not rep_path.is_file():
        candidates = sorted(
            out_dir.glob(f"{run_name}*.nsys-rep"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            rep_path = candidates[0]

    if not rep_path.is_file():
        sys.exit(
            f"[gpu_prof_nsys] Error: nsys exited with code {ret} and no .nsys-rep was produced."
        )
    if ret != 0:
        print(
            f"[gpu_prof_nsys] Warning: target/nsys exited with code {ret}; "
            f"proceeding to analyze {rep_path}.",
            file=sys.stderr,
        )

    return {
        "rep_path": rep_path,
        "log_path": log_path,
        "command": cmd_args,
        "gpu_name": gpu_name,
        "gpu_metrics_enabled": hw_enabled,
        "gpu_metrics_set": metrics_set,
        "gpu_metrics_note": hw_reason,
    }


def export_nsys_to_sqlite(rep_path, out_dir):
    nsys_bin = find_nsys()
    if not nsys_bin:
        sys.exit("[gpu_prof_nsys] Error: `nsys` not found in PATH for .nsys-rep export.")
    sqlite_path = out_dir / f"{rep_path.stem}.sqlite"
    cmd = [
        nsys_bin,
        "export",
        "--type=sqlite",
        "--force-overwrite=true",
        f"--output={sqlite_path}",
        str(rep_path),
    ]
    print(f"[gpu_prof_nsys] Exporting SQLite: {sqlite_path}")
    subprocess.run(cmd, check=True)
    return sqlite_path


# ---------------------------------------------------------------------------
# Interval math & bubble analysis
# ---------------------------------------------------------------------------

def merge_intervals(intervals):
    valid = [(int(s), int(e)) for s, e in intervals if s is not None and e is not None and e > s]
    if not valid:
        return []
    valid.sort()
    merged = [valid[0]]
    for s, e in valid[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            if e > prev_e:
                merged[-1] = (prev_s, e)
        else:
            merged.append((s, e))
    return merged


def subtract_intervals(intervals, excludes):
    """Subtract sorted/merged `excludes` from sorted/merged `intervals`."""
    if not intervals or not excludes:
        return list(intervals)
    out = []
    j = 0
    m = len(excludes)
    for s, e in intervals:
        cur = s
        while j < m and excludes[j][1] <= cur:
            j += 1
        k = j
        while k < m and excludes[k][0] < e:
            ex_s, ex_e = excludes[k]
            if ex_s > cur:
                out.append((cur, ex_s))
            if ex_e > cur:
                cur = ex_e
            if cur >= e:
                break
            k += 1
        if cur < e:
            out.append((cur, e))
    return out


def clip_merged_intervals(merged_active, starts_index, ws, we):
    """Clip sorted non-overlapping `merged_active` to `[ws, we]` using binary search."""
    if not merged_active or we <= ws:
        return []
    idx = bisect.bisect_right(starts_index, ws) - 1
    if idx < 0:
        idx = 0
    clipped = []
    n = len(merged_active)
    while idx < n:
        s, e = merged_active[idx]
        if s >= we:
            break
        if e > ws:
            cs = s if s > ws else ws
            ce = e if e < we else we
            if ce > cs:
                clipped.append((cs, ce))
        idx += 1
    return clipped


def compute_bubble_stats_from_windows(windows, merged_active, active_starts, overhead_merged):
    """Compute GPU active & bubble statistics across one or more non-overlapping windows."""
    total_active_ns = 0
    active_count = 0
    raw_gaps = []
    raw_gap_ns = 0

    for ws, we in windows:
        if we <= ws:
            continue
        clipped = clip_merged_intervals(merged_active, active_starts, ws, we)
        active_count += len(clipped)
        cur = ws
        for s, e in clipped:
            total_active_ns += e - s
            if s > cur:
                raw_gaps.append((cur, s))
                raw_gap_ns += s - cur
            cur = e
        if cur < we:
            raw_gaps.append((cur, we))
            raw_gap_ns += we - cur

    real_gaps = subtract_intervals(raw_gaps, overhead_merged)
    gap_ns_total = sum(ge - gs for gs, ge in real_gaps)
    overhead_excluded_ns = max(0, raw_gap_ns - gap_ns_total)
    effective_span_ns = total_active_ns + gap_ns_total

    total_span_ms = effective_span_ns / 1e6
    gpu_active_ms = total_active_ns / 1e6
    gpu_bubble_ms = gap_ns_total / 1e6
    gpu_active_pct = (100.0 * gpu_active_ms / total_span_ms) if total_span_ms > 0.0 else 0.0
    gpu_bubble_pct = (100.0 * gpu_bubble_ms / total_span_ms) if total_span_ms > 0.0 else 0.0

    gap_us_list = [(ge - gs) / 1e3 for gs, ge in real_gaps]
    gap_us_sorted = sorted(gap_us_list)

    b_lt10 = b_10_100 = b_100_1000 = b_ge1000 = 0
    b_lt10_ms = b_10_100_ms = b_100_1000_ms = b_ge1000_ms = 0.0
    for g in gap_us_list:
        if g < 10.0:
            b_lt10 += 1
            b_lt10_ms += g / 1e3
        elif g < 100.0:
            b_10_100 += 1
            b_10_100_ms += g / 1e3
        elif g < 1000.0:
            b_100_1000 += 1
            b_100_1000_ms += g / 1e3
        else:
            b_ge1000 += 1
            b_ge1000_ms += g / 1e3

    summary = {
        "total_span_ms": total_span_ms,
        "gpu_active_ms": gpu_active_ms,
        "gpu_bubble_ms": gpu_bubble_ms,
        "gpu_active_pct": gpu_active_pct,
        "gpu_bubble_pct": gpu_bubble_pct,
        "active_intervals": active_count,
        "gap_count": len(real_gaps),
        "gap_total_ms": gpu_bubble_ms,
        "gap_mean_us": float(statistics.fmean(gap_us_sorted)) if gap_us_sorted else 0.0,
        "gap_p50_us": percentile(gap_us_sorted, 50.0) if gap_us_sorted else 0.0,
        "gap_p95_us": percentile(gap_us_sorted, 95.0) if gap_us_sorted else 0.0,
        "gap_max_us": float(gap_us_sorted[-1]) if gap_us_sorted else 0.0,
        "gaps_lt_10us": b_lt10,
        "gaps_10_100us": b_10_100,
        "gaps_100us_1ms": b_100_1000,
        "gaps_ge_1ms": b_ge1000,
        "profiler_overhead_excluded_ms": overhead_excluded_ns / 1e6,
    }
    buckets = [
        {"bucket": "<10us", "count": b_lt10, "total_ms": b_lt10_ms},
        {"bucket": "10-100us", "count": b_10_100, "total_ms": b_10_100_ms},
        {"bucket": "100us-1ms", "count": b_100_1000, "total_ms": b_100_1000_ms},
        {"bucket": ">=1ms", "count": b_ge1000, "total_ms": b_ge1000_ms},
    ]
    return summary, buckets, real_gaps


# ---------------------------------------------------------------------------
# SQLite extraction helpers
# ---------------------------------------------------------------------------

def get_tables(conn):
    return {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
        )
    }


def get_columns(conn, table):
    return {row[1] for row in conn.execute(f'PRAGMA table_info("{table}")')}


def load_gpu_workloads_and_overhead(conn, tables):
    raw_intervals = []
    sources_used = []

    if "VULKAN_WORKLOAD" in tables:
        vk_cols = get_columns(conn, "VULKAN_WORKLOAD")
        if "textId" in vk_cols:
            unlabeled_cnt = conn.execute(
                "SELECT COUNT(*) FROM VULKAN_WORKLOAD WHERE textId IS NULL AND start > 0 AND end > start"
            ).fetchone()[0]
            if unlabeled_cnt > 0:
                rows = conn.execute(
                    "SELECT start, end FROM VULKAN_WORKLOAD WHERE textId IS NULL AND start > 0 AND end > start"
                ).fetchall()
                sources_used.append("VULKAN_WORKLOAD(leaf)")
            else:
                rows = conn.execute(
                    "SELECT start, end FROM VULKAN_WORKLOAD WHERE start > 0 AND end > start"
                ).fetchall()
                sources_used.append("VULKAN_WORKLOAD(all)")
        else:
            rows = conn.execute(
                "SELECT start, end FROM VULKAN_WORKLOAD WHERE start > 0 AND end > start"
            ).fetchall()
            sources_used.append("VULKAN_WORKLOAD")
        raw_intervals.extend(rows)

    for tbl in (
        "CUPTI_ACTIVITY_KIND_KERNEL",
        "CUPTI_ACTIVITY_KIND_MEMCPY",
        "CUPTI_ACTIVITY_KIND_MEMSET",
        "OPENGL_WORKLOAD",
    ):
        if tbl in tables:
            rows = conn.execute(
                f'SELECT start, end FROM "{tbl}" WHERE start > 0 AND end > start'
            ).fetchall()
            if rows:
                raw_intervals.extend(rows)
                sources_used.append(tbl)

    overhead = []
    if "PROFILER_OVERHEAD" in tables:
        overhead = conn.execute(
            "SELECT start, end FROM PROFILER_OVERHEAD WHERE start > 0 AND end > start"
        ).fetchall()

    return merge_intervals(raw_intervals), merge_intervals(overhead), sources_used


def load_nvtx_regions(conn, tables):
    if "NVTX_EVENTS" not in tables:
        return {}
    cols = get_columns(conn, "NVTX_EVENTS")
    has_string_ids = "StringIds" in tables

    domain_map = {}
    if "eventType" in cols and "domainId" in cols and "text" in cols:
        for dom_id, gtid, dom_name in conn.execute(
            f"SELECT domainId, globalTid, text FROM NVTX_EVENTS "
            f"WHERE eventType = {NVTX_DOMAIN_CREATE_TYPE} AND text IS NOT NULL"
        ):
            pid_key = (gtid & 0x0000FFFFFF000000) if gtid is not None else 0
            domain_map[(dom_id, pid_key)] = dom_name

    name_parts = []
    joins = []
    if has_string_ids and "textId" in cols:
        joins.append("LEFT JOIN StringIds AS sid ON ne.textId = sid.id")
        name_parts.append("sid.value")
    if "text" in cols:
        name_parts.append("ne.text")
    name_expr = f"COALESCE({', '.join(name_parts)})" if name_parts else "'(unnamed)'"

    dom_expr = "ne.domainId" if "domainId" in cols else "NULL"
    gtid_expr = "ne.globalTid" if "globalTid" in cols else "NULL"
    where_clauses = ["ne.start > 0", "ne.end IS NOT NULL", "ne.end > ne.start"]
    if "eventType" in cols:
        et_list = ",".join(str(x) for x in NVTX_RANGE_EVENT_TYPES)
        where_clauses.append(f"ne.eventType IN ({et_list})")

    sql = (
        f"SELECT ne.start, ne.end, {name_expr} AS name, {dom_expr}, {gtid_expr} "
        f"FROM NVTX_EVENTS AS ne {' '.join(joins)} "
        f"WHERE {' AND '.join(where_clauses)}"
    )

    by_name = {}
    for s, e, name, dom_id, gtid in conn.execute(sql):
        if not name:
            continue
        if dom_id is not None:
            pid_key = (gtid & 0x0000FFFFFF000000) if gtid is not None else 0
            dom_name = domain_map.get((dom_id, pid_key))
            if dom_name:
                name = f"{dom_name}:{name}"
        by_name.setdefault(name, []).append((int(s), int(e)))

    # Keep all regions up to MAX_NVTX_REGIONS (ranked by total duration if many)
    regions = {}
    for name, ivals in by_name.items():
        merged = merge_intervals(ivals)
        if not merged:
            continue
        total_ns = sum(e - s for s, e in ivals)
        regions[name] = {
            "instances": len(ivals),
            "nvtx_total_ms": total_ns / 1e6,
            "windows": merged,
            "window_starts": [w[0] for w in merged],
        }

    if len(regions) > MAX_NVTX_REGIONS:
        top_names = sorted(
            regions.keys(), key=lambda k: regions[k]["nvtx_total_ms"], reverse=True
        )[:MAX_NVTX_REGIONS]
        regions = {k: regions[k] for k in top_names}

    return regions


def load_gpu_passes(conn, tables, gpu_active_ms):
    passes = []
    has_string_ids = "StringIds" in tables

    if "VULKAN_WORKLOAD" in tables and has_string_ids:
        vk_cols = get_columns(conn, "VULKAN_WORKLOAD")
        labeled_rows = []
        if "textId" in vk_cols:
            labeled_rows = conn.execute(
                """
                SELECT ids.value, (vw.end - vw.start)
                FROM VULKAN_WORKLOAD AS vw
                JOIN StringIds AS ids ON ids.id = vw.textId
                WHERE vw.textId IS NOT NULL AND vw.start > 0 AND vw.end > vw.start
                """
            ).fetchall()

        if labeled_rows:
            grouped = {}
            for name, dur in labeled_rows:
                grouped.setdefault(name, []).append(dur / 1e6)
            for name, durs_ms in grouped.items():
                st = summarize_values(durs_ms)
                passes.append(
                    {
                        "source": "vulkan_label",
                        "name": name,
                        "count": st["samples"],
                        "total_ms": st["sum"],
                        "avg_ms": st["mean"],
                        "p50_ms": st["p50"],
                        "p95_ms": st["p95"],
                        "min_ms": st["min"],
                        "max_ms": st["max"],
                        "pct_of_active_gpu": (
                            (100.0 * st["sum"] / gpu_active_ms) if gpu_active_ms > 0.0 else 0.0
                        ),
                    }
                )
        elif "nameId" in vk_cols:
            cmd_rows = conn.execute(
                """
                SELECT ids.value, (vw.end - vw.start)
                FROM VULKAN_WORKLOAD AS vw
                JOIN StringIds AS ids ON ids.id = vw.nameId
                WHERE vw.start > 0 AND vw.end > vw.start
                """
            ).fetchall()
            grouped = {}
            for name, dur in cmd_rows:
                grouped.setdefault(name, []).append(dur / 1e6)
            for name, durs_ms in grouped.items():
                st = summarize_values(durs_ms)
                passes.append(
                    {
                        "source": "vulkan_cmd",
                        "name": name,
                        "count": st["samples"],
                        "total_ms": st["sum"],
                        "avg_ms": st["mean"],
                        "p50_ms": st["p50"],
                        "p95_ms": st["p95"],
                        "min_ms": st["min"],
                        "max_ms": st["max"],
                        "pct_of_active_gpu": (
                            (100.0 * st["sum"] / gpu_active_ms) if gpu_active_ms > 0.0 else 0.0
                        ),
                    }
                )

    if "CUPTI_ACTIVITY_KIND_KERNEL" in tables and has_string_ids:
        k_cols = get_columns(conn, "CUPTI_ACTIVITY_KIND_KERNEL")
        if "shortName" in k_cols and "demangledName" in k_cols:
            sql = """
                SELECT COALESCE(s1.value, s2.value), (k.end - k.start)
                FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
                LEFT JOIN StringIds AS s1 ON s1.id = k.shortName
                LEFT JOIN StringIds AS s2 ON s2.id = k.demangledName
                WHERE k.start > 0 AND k.end > k.start
            """
        elif "demangledName" in k_cols:
            sql = """
                SELECT s.value, (k.end - k.start)
                FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
                LEFT JOIN StringIds AS s ON s.id = k.demangledName
                WHERE k.start > 0 AND k.end > k.start
            """
        elif "shortName" in k_cols:
            sql = """
                SELECT s.value, (k.end - k.start)
                FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
                LEFT JOIN StringIds AS s ON s.id = k.shortName
                WHERE k.start > 0 AND k.end > k.start
            """
        else:
            sql = None

        if sql:
            grouped = {}
            for name, dur in conn.execute(sql):
                grouped.setdefault(name or "(unknown_kernel)", []).append(dur / 1e6)
            for name, durs_ms in grouped.items():
                st = summarize_values(durs_ms)
                passes.append(
                    {
                        "source": "cuda_kernel",
                        "name": name,
                        "count": st["samples"],
                        "total_ms": st["sum"],
                        "avg_ms": st["mean"],
                        "p50_ms": st["p50"],
                        "p95_ms": st["p95"],
                        "min_ms": st["min"],
                        "max_ms": st["max"],
                        "pct_of_active_gpu": (
                            (100.0 * st["sum"] / gpu_active_ms) if gpu_active_ms > 0.0 else 0.0
                        ),
                    }
                )

    passes.sort(key=lambda r: r["total_ms"], reverse=True)
    return passes


def _match_metric_name(available_names, base_names, preferred_suffixes=()):
    for base in base_names:
        if base in available_names:
            return base
    for base in base_names:
        for suf in preferred_suffixes:
            cand = f"{base} [{suf}]"
            if cand in available_names:
                return cand
    for base in base_names:
        prefix = f"{base} ["
        for name in available_names:
            if name.startswith(prefix):
                return name
    return None


def extract_canonical_highlights(metric_stats_map):
    available = set(metric_stats_map.keys())
    highlights = {k: None for k in ALL_HW_HIGHLIGHT_KEYS}

    for key, bases, suffixes in CANONICAL_HW_METRICS:
        matched = _match_metric_name(available, bases, suffixes)
        if matched is not None and metric_stats_map[matched] is not None:
            highlights[key] = metric_stats_map[matched]["mean"]

    if highlights["hw_gr_active_pct"] is not None:
        highlights["hw_gpu_bubble_pct"] = 100.0 - highlights["hw_gr_active_pct"]

    rej_name = _match_metric_name(available, ZCULL_REJECTED_BASES, ("Sum",))
    inp_name = _match_metric_name(available, ZCULL_INPUT_BASES, ("Sum",))
    if rej_name is not None and inp_name is not None:
        rej_sum = metric_stats_map[rej_name]["sum"]
        inp_sum = metric_stats_map[inp_name]["sum"]
        if inp_sum > 0.0:
            highlights["hw_zcull_reject_pct"] = 100.0 * rej_sum / inp_sum

    return highlights


def _ts_in_windows(ts, windows, starts):
    idx = bisect.bisect_right(starts, ts) - 1
    if idx >= 0:
        ws, we = windows[idx]
        if ws <= ts <= we:
            return True
    return False


def load_gpu_metrics(conn, tables, nvtx_regions):
    """Load hardware GPU metrics from GPU_METRICS (preferred) or GENERIC_EVENTS fallback."""
    values_by_metric = {}
    # Per-NVTX accumulators: region -> metric_name -> [sum, count]
    nvtx_acc = {r: {} for r in nvtx_regions}
    nvtx_items = [
        (rname, rdata["windows"], rdata["window_starts"])
        for rname, rdata in nvtx_regions.items()
    ]

    # Resolve which metric names matter for per-NVTX tracking so we avoid unnecessary checks
    def build_highlight_name_set(names_iterable):
        avail = set(names_iterable)
        keep = set()
        for _, bases, suffixes in CANONICAL_HW_METRICS:
            m = _match_metric_name(avail, bases, suffixes)
            if m:
                keep.add(m)
        for bases in (ZCULL_REJECTED_BASES, ZCULL_INPUT_BASES):
            m = _match_metric_name(avail, bases, ("Sum",))
            if m:
                keep.add(m)
        return keep

    loaded_schema = None

    # Schema 1: GPU_METRICS + TARGET_INFO_GPU_METRICS
    if "GPU_METRICS" in tables and "TARGET_INFO_GPU_METRICS" in tables:
        gm_cols = get_columns(conn, "GPU_METRICS")
        ti_cols = get_columns(conn, "TARGET_INFO_GPU_METRICS")
        use_type_id = ("typeId" in gm_cols) and ("typeId" in ti_cols)

        metric_lookup = {}
        if use_type_id:
            for tid, mid, mname in conn.execute(
                "SELECT typeId, metricId, metricName FROM TARGET_INFO_GPU_METRICS"
            ):
                metric_lookup[(tid, mid)] = mname
        else:
            for mid, mname in conn.execute(
                "SELECT metricId, metricName FROM TARGET_INFO_GPU_METRICS"
            ):
                metric_lookup[mid] = mname

        highlight_names = build_highlight_name_set(metric_lookup.values()) if nvtx_items else set()
        has_ts = "timestamp" in gm_cols

        if use_type_id:
            sql = (
                "SELECT timestamp, typeId, metricId, value FROM GPU_METRICS"
                if has_ts
                else "SELECT NULL, typeId, metricId, value FROM GPU_METRICS"
            )
            cur = conn.execute(sql)
            for ts, tid, mid, val in cur:
                mname = metric_lookup.get((tid, mid))
                if mname is None or val is None:
                    continue
                fval = float(val)
                values_by_metric.setdefault(mname, []).append(fval)
                if ts is not None and mname in highlight_names:
                    for rname, wins, starts in nvtx_items:
                        if _ts_in_windows(ts, wins, starts):
                            acc = nvtx_acc[rname].get(mname)
                            if acc is None:
                                nvtx_acc[rname][mname] = [fval, 1]
                            else:
                                acc[0] += fval
                                acc[1] += 1
        else:
            sql = (
                "SELECT timestamp, metricId, value FROM GPU_METRICS"
                if has_ts
                else "SELECT NULL, metricId, value FROM GPU_METRICS"
            )
            cur = conn.execute(sql)
            for ts, mid, val in cur:
                mname = metric_lookup.get(mid)
                if mname is None or val is None:
                    continue
                fval = float(val)
                values_by_metric.setdefault(mname, []).append(fval)
                if ts is not None and mname in highlight_names:
                    for rname, wins, starts in nvtx_items:
                        if _ts_in_windows(ts, wins, starts):
                            acc = nvtx_acc[rname].get(mname)
                            if acc is None:
                                nvtx_acc[rname][mname] = [fval, 1]
                            else:
                                acc[0] += fval
                                acc[1] += 1

        if values_by_metric:
            loaded_schema = "GPU_METRICS"

    # Schema 2: GENERIC_EVENTS fallback (JSON dict in `data`)
    if not values_by_metric and "GENERIC_EVENTS" in tables:
        ge_cols = get_columns(conn, "GENERIC_EVENTS")
        if "data" in ge_cols:
            if "timestamp" in ge_cols and "rawTimestamp" in ge_cols:
                ts_expr = "COALESCE(timestamp, rawTimestamp)"
            elif "timestamp" in ge_cols:
                ts_expr = "timestamp"
            elif "rawTimestamp" in ge_cols:
                ts_expr = "rawTimestamp"
            else:
                ts_expr = "NULL"

            # Optional filter to GPU metric event types if GENERIC_EVENT_TYPES exists
            gpu_type_ids = None
            if "GENERIC_EVENT_TYPES" in tables and "typeId" in ge_cols:
                get_cols = get_columns(conn, "GENERIC_EVENT_TYPES")
                if "typeId" in get_cols and "name" in get_cols:
                    rows = conn.execute(
                        "SELECT typeId, name FROM GENERIC_EVENT_TYPES"
                    ).fetchall()
                    matched_ids = {
                        tid for tid, nm in rows if nm and "gpu" in nm.lower()
                    }
                    if matched_ids:
                        gpu_type_ids = matched_ids

            sql = (
                f"SELECT {ts_expr}, typeId, data FROM GENERIC_EVENTS"
                if "typeId" in ge_cols
                else f"SELECT {ts_expr}, NULL, data FROM GENERIC_EVENTS"
            )
            cur = conn.execute(sql)
            for ts, tid, data_str in cur:
                if gpu_type_ids is not None and tid not in gpu_type_ids:
                    continue
                if not data_str:
                    continue
                try:
                    payload = json.loads(data_str)
                except (ValueError, TypeError):
                    continue
                if not isinstance(payload, dict):
                    continue
                matching_regions = []
                if ts is not None and nvtx_items:
                    for rname, wins, starts in nvtx_items:
                        if _ts_in_windows(ts, wins, starts):
                            matching_regions.append(rname)
                for k, v in payload.items():
                    if isinstance(v, bool) or not isinstance(v, (int, float)):
                        continue
                    fval = float(v)
                    values_by_metric.setdefault(k, []).append(fval)
                    for rname in matching_regions:
                        acc = nvtx_acc[rname].get(k)
                        if acc is None:
                            nvtx_acc[rname][k] = [fval, 1]
                        else:
                            acc[0] += fval
                            acc[1] += 1

            if values_by_metric:
                loaded_schema = "GENERIC_EVENTS"

    if not values_by_metric:
        return {}, {k: None for k in ALL_HW_HIGHLIGHT_KEYS}, {}, None

    all_metrics = {}
    for mname in sorted(values_by_metric.keys()):
        all_metrics[mname] = summarize_values(values_by_metric[mname])

    global_highlights = extract_canonical_highlights(all_metrics)

    per_nvtx_highlights = {}
    for rname, mdict in nvtx_acc.items():
        if not mdict:
            continue
        rstats = {
            mname: {"mean": s_val / cnt, "sum": s_val, "samples": cnt}
            for mname, (s_val, cnt) in mdict.items()
            if cnt > 0
        }
        per_nvtx_highlights[rname] = extract_canonical_highlights(rstats)

    return all_metrics, global_highlights, per_nvtx_highlights, loaded_schema


def load_api_calls(conn, tables):
    if "StringIds" not in tables:
        return []
    grouped = {}

    def ingest_rows(rows, api_kind):
        for name, dur_ns in rows:
            if not name:
                continue
            clean_name = re.sub(r"_v\d+$", "", name)
            grouped.setdefault((api_kind, clean_name), []).append(dur_ns / 1e6)

    if "VULKAN_API" in tables:
        cols = get_columns(conn, "VULKAN_API")
        where = "va.start > 0 AND va.end >= va.start"
        if "eventClass" in cols:
            c53 = conn.execute(
                f"SELECT COUNT(*) FROM VULKAN_API WHERE eventClass = {VULKAN_API_EVENT_CLASS}"
            ).fetchone()[0]
            if c53 > 0:
                where += f" AND va.eventClass = {VULKAN_API_EVENT_CLASS}"
        rows = conn.execute(
            f"""
            SELECT ids.value, (va.end - va.start)
            FROM VULKAN_API AS va
            JOIN StringIds AS ids ON ids.id = va.nameId
            WHERE {where}
            """
        ).fetchall()
        ingest_rows(rows, "vulkan")

    if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
        rows = conn.execute(
            """
            SELECT ids.value, (r.end - r.start)
            FROM CUPTI_ACTIVITY_KIND_RUNTIME AS r
            JOIN StringIds AS ids ON ids.id = r.nameId
            WHERE r.start > 0 AND r.end >= r.start
            """
        ).fetchall()
        ingest_rows(rows, "cuda_runtime")

    out = []
    for (api_kind, name), durs_ms in grouped.items():
        st = summarize_values(durs_ms)
        out.append(
            {
                "api": api_kind,
                "name": name,
                "count": st["samples"],
                "total_ms": st["sum"],
                "avg_ms": st["mean"],
                "p50_ms": st["p50"],
                "p95_ms": st["p95"],
                "max_ms": st["max"],
            }
        )
    out.sort(key=lambda r: r["total_ms"], reverse=True)
    return out


# ---------------------------------------------------------------------------
# Target log parsing: GPU_PROF,pstats & auto-resolution detection
# ---------------------------------------------------------------------------

def detect_resolution(width_arg, height_arg, command_args, log_text):
    if width_arg and height_arg:
        return int(width_arg), int(height_arg)

    w, h = width_arg, height_arg
    if command_args:
        i = 0
        while i < len(command_args):
            tok = command_args[i]
            m = re.match(r"^--width=(\d+)$", tok)
            if m and not w:
                w = int(m.group(1))
            elif tok in ("--width", "-w") and i + 1 < len(command_args) and command_args[i + 1].isdigit() and not w:
                w = int(command_args[i + 1])
                i += 1
            m = re.match(r"^--height=(\d+)$", tok)
            if m and not h:
                h = int(m.group(1))
            elif tok in ("--height", "-h") and i + 1 < len(command_args) and command_args[i + 1].isdigit() and not h:
                h = int(command_args[i + 1])
                i += 1
            m = re.match(r"^(?:--(?:resolution|size)=)?(\d{3,5})x(\d{3,5})$", tok)
            if m and (not w or not h):
                w = w or int(m.group(1))
                h = h or int(m.group(2))
            i += 1

    if (not w or not h) and log_text:
        m = re.search(r"PROFILE,image,[^,\r\n]+,\d+,(\d+),(\d+)", log_text)
        if m:
            w = w or int(m.group(1))
            h = h or int(m.group(2))

    if w and h and w > 0 and h > 0:
        return int(w), int(h)
    return None, None


def parse_pipeline_stats(log_text, width, height):
    if not log_text:
        return {"width": width, "height": height, "overall": None, "by_tag": {}}

    rows_by_tag = {}
    all_rows = []
    pattern = re.compile(
        r"GPU_PROF,pstats,([^,\r\n]*),(\d+),(\d+),(\d+),(\d+),(\d+),(\d+),(\d+),(\d+)"
    )
    for m in pattern.finditer(log_text):
        tag = m.group(1).strip() or "default"
        rec = {
            "tag": tag,
            "frame": int(m.group(2)),
            "ia_verts": int(m.group(3)),
            "ia_prims": int(m.group(4)),
            "vs": int(m.group(5)),
            "clip_in": int(m.group(6)),
            "clip_prims": int(m.group(7)),
            "fs": int(m.group(8)),
            "cs": int(m.group(9)),
        }
        rows_by_tag.setdefault(tag, []).append(rec)
        all_rows.append(rec)

    if not all_rows:
        return {"width": width, "height": height, "overall": None, "by_tag": {}}

    pixels = (width * height) if (width and height and width > 0 and height > 0) else None

    def agg(records):
        n = len(records)
        avg_fs = sum(r["fs"] for r in records) / n
        return {
            "frames": n,
            "avg_ia_verts": sum(r["ia_verts"] for r in records) / n,
            "avg_ia_prims": sum(r["ia_prims"] for r in records) / n,
            "avg_vs": sum(r["vs"] for r in records) / n,
            "avg_clip_in": sum(r["clip_in"] for r in records) / n,
            "avg_clip_prims": sum(r["clip_prims"] for r in records) / n,
            "avg_fs": avg_fs,
            "avg_cs": sum(r["cs"] for r in records) / n,
            "overdraw": (avg_fs / pixels) if pixels else None,
        }

    return {
        "width": width,
        "height": height,
        "overall": agg(all_rows),
        "by_tag": {tag: agg(recs) for tag, recs in sorted(rows_by_tag.items())},
    }


# ---------------------------------------------------------------------------
# Full SQLite + log analyzer
# ---------------------------------------------------------------------------

def find_enclosing_nvtx(ts_mid, nvtx_regions):
    for rname, rdata in nvtx_regions.items():
        if _ts_in_windows(ts_mid, rdata["windows"], rdata["window_starts"]):
            return rname
    return ""


def analyze_trace(sqlite_path, out_dir, run_name, meta):
    out_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(sqlite_path))
    try:
        tables = get_tables(conn)

        # A. GPU workloads, overhead, global bubbles
        active_merged, overhead_merged, workload_sources = load_gpu_workloads_and_overhead(
            conn, tables
        )
        active_starts = [iv[0] for iv in active_merged]

        if active_merged:
            global_windows = [(active_merged[0][0], active_merged[-1][1])]
            global_bubbles, global_buckets, global_gaps = compute_bubble_stats_from_windows(
                global_windows, active_merged, active_starts, overhead_merged
            )
        else:
            global_bubbles = {k: 0.0 if ("ms" in k or "pct" in k or "us" in k) else 0 for k in TIMELINE_SUMMARY_KEYS}
            global_buckets = [
                {"bucket": "<10us", "count": 0, "total_ms": 0.0},
                {"bucket": "10-100us", "count": 0, "total_ms": 0.0},
                {"bucket": "100us-1ms", "count": 0, "total_ms": 0.0},
                {"bucket": ">=1ms", "count": 0, "total_ms": 0.0},
            ]
            global_gaps = []

        # NVTX regions & per-region bubbles
        nvtx_raw = load_nvtx_regions(conn, tables)
        nvtx_summary = {}
        gpu_min_ts = active_merged[0][0] if active_merged else None
        gpu_max_ts = active_merged[-1][1] if active_merged else None
        for rname, rdata in nvtx_raw.items():
            # Clip NVTX windows to observed GPU workload coverage so nsys Vulkan
            # timestamp pool truncation at the tail never creates fake bubbles.
            eval_windows = rdata["windows"]
            if gpu_min_ts is not None and gpu_max_ts is not None:
                clipped_wins = [
                    (max(ws, gpu_min_ts), min(we, gpu_max_ts))
                    for ws, we in eval_windows
                    if min(we, gpu_max_ts) > max(ws, gpu_min_ts)
                ]
                if clipped_wins:
                    eval_windows = clipped_wins
            rbub, _, _ = compute_bubble_stats_from_windows(
                eval_windows, active_merged, active_starts, overhead_merged
            )
            nvtx_summary[rname] = {
                "instances": rdata["instances"],
                "nvtx_total_ms": rdata["nvtx_total_ms"],
                "bubbles": rbub,
                "hw_metrics": {k: None for k in ALL_HW_HIGHLIGHT_KEYS},
            }

        # B. GPU pass / kernel breakdown
        gpu_passes = load_gpu_passes(conn, tables, global_bubbles["gpu_active_ms"])

        # C. Hardware GPU metrics (global + per-NVTX)
        all_hw_metrics, global_hw_highlights, per_nvtx_hw, hw_schema = load_gpu_metrics(
            conn, tables, nvtx_raw
        )
        for rname, hw_dict in per_nvtx_hw.items():
            if rname in nvtx_summary:
                nvtx_summary[rname]["hw_metrics"] = hw_dict

        # D. API sync stall breakdown
        api_calls = load_api_calls(conn, tables)
    finally:
        conn.close()

    # E. Target log & hardware pipeline statistics
    log_path = meta.get("log_path")
    log_text = ""
    if log_path and Path(log_path).is_file():
        log_text = Path(log_path).read_text(encoding="utf-8", errors="replace")

    width, height = detect_resolution(
        meta.get("width"), meta.get("height"), meta.get("command"), log_text
    )
    pstats = parse_pipeline_stats(log_text, width, height)

    # API sync highlight totals
    api_by_name = {}
    for row in api_calls:
        api_by_name[row["name"]] = row
    api_sync_wait_ms = sum(
        row["total_ms"] for row in api_calls if row["name"] in SYNC_WAIT_API_SET
    )
    vk_queue_submit_ms = (
        api_by_name["vkQueueSubmit"]["total_ms"] if "vkQueueSubmit" in api_by_name else 0.0
    )

    # Build flat global summary row
    global_flat = {}
    global_flat.update(global_bubbles)
    global_flat.update(global_hw_highlights)
    global_flat["api_sync_wait_ms"] = api_sync_wait_ms if api_calls else None
    global_flat["vk_queue_submit_ms"] = (
        vk_queue_submit_ms if "vkQueueSubmit" in api_by_name else None
    )

    ov = pstats["overall"]
    for pk in PSTATS_SUMMARY_KEYS:
        short = pk[len("pstats_"):]
        global_flat[pk] = ov[short] if ov else None

    # Top gaps (top 200 by duration descending)
    top_gaps = []
    if global_gaps:
        ranked = sorted(global_gaps, key=lambda iv: iv[1] - iv[0], reverse=True)[:200]
        bubble_ms = global_bubbles["gpu_bubble_ms"]
        for rank, (gs, ge) in enumerate(ranked, start=1):
            dur_us = (ge - gs) / 1e3
            dur_ms = dur_us / 1e3
            pct = (100.0 * dur_ms / bubble_ms) if bubble_ms > 0.0 else 0.0
            top_gaps.append(
                {
                    "rank": rank,
                    "start_ns": gs,
                    "end_ns": ge,
                    "duration_us": dur_us,
                    "duration_ms": dur_ms,
                    "pct_of_bubble_time": pct,
                    "nvtx_region": find_enclosing_nvtx((gs + ge) // 2, nvtx_raw),
                }
            )

    payload = {
        "run_name": run_name,
        "sqlite_path": str(sqlite_path),
        "nsys_rep_path": str(meta["rep_path"]) if meta.get("rep_path") else None,
        "log_path": str(log_path) if (log_path and Path(log_path).is_file()) else None,
        "command": meta.get("command") or [],
        "gpu_name": meta.get("gpu_name"),
        "gpu_metrics_enabled": bool(all_hw_metrics),
        "gpu_metrics_set": meta.get("gpu_metrics_set"),
        "gpu_metrics_schema": hw_schema,
        "workload_sources": workload_sources,
        "resolution": {"width": width, "height": height},
        "global": global_flat,
        "bubbles": {
            "summary": global_bubbles,
            "buckets": global_buckets,
            "top_gaps": top_gaps,
        },
        "nvtx_regions": nvtx_summary,
        "gpu_passes": gpu_passes,
        "gpu_metrics": all_hw_metrics,
        "gpu_metrics_highlights": global_hw_highlights,
        "api_calls": api_calls,
        "api_sync_calls": {k: api_by_name[k] for k in KEY_SYNC_API_CALLS if k in api_by_name},
        "pipeline_stats": pstats,
    }

    write_outputs(out_dir, payload)
    return payload


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def write_outputs(out_dir, payload):
    write_summary_json(out_dir / "summary.json", payload)
    write_summary_csv(out_dir / "summary.csv", payload)
    write_gpu_passes_csv(out_dir / "gpu_passes.csv", payload["gpu_passes"])
    if payload["gpu_metrics"]:
        write_gpu_metrics_csv(out_dir / "gpu_metrics.csv", payload["gpu_metrics"])
    write_bubbles_csv(out_dir / "bubbles.csv", payload["bubbles"])
    write_report_md(out_dir / "report.md", payload)


def write_summary_json(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def write_summary_csv(path, payload):
    fieldnames = (
        ["run_name", "scope", "region", "nvtx_instances", "nvtx_total_ms"]
        + TIMELINE_SUMMARY_KEYS
        + ALL_HW_HIGHLIGHT_KEYS
        + ["api_sync_wait_ms", "vk_queue_submit_ms"]
        + PSTATS_SUMMARY_KEYS
    )

    rows = []
    g = payload["global"]
    g_row = {
        "run_name": payload["run_name"],
        "scope": "global",
        "region": "ALL",
        "nvtx_instances": "",
        "nvtx_total_ms": "",
    }
    for k in fieldnames[5:]:
        g_row[k] = fmt_csv(g.get(k))
    rows.append(g_row)

    by_tag = payload["pipeline_stats"]["by_tag"]
    for rname, rdata in sorted(payload["nvtx_regions"].items()):
        r_row = {
            "run_name": payload["run_name"],
            "scope": "nvtx",
            "region": rname,
            "nvtx_instances": str(rdata["instances"]),
            "nvtx_total_ms": fmt_csv(rdata["nvtx_total_ms"]),
        }
        for k in TIMELINE_SUMMARY_KEYS:
            r_row[k] = fmt_csv(rdata["bubbles"].get(k))
        for k in ALL_HW_HIGHLIGHT_KEYS:
            r_row[k] = fmt_csv(rdata["hw_metrics"].get(k))
        r_row["api_sync_wait_ms"] = ""
        r_row["vk_queue_submit_ms"] = ""

        # Attach matching pstats tag if NVTX region matches exact tag or suffix after ':'
        tag_cand = rname.split(":")[-1] if ":" in rname else rname
        tag_stats = by_tag.get(rname) or by_tag.get(tag_cand)
        for pk in PSTATS_SUMMARY_KEYS:
            short = pk[len("pstats_"):]
            r_row[pk] = fmt_csv(tag_stats[short]) if tag_stats else ""
        rows.append(r_row)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_gpu_passes_csv(path, gpu_passes):
    fieldnames = [
        "source",
        "name",
        "count",
        "total_ms",
        "avg_ms",
        "p50_ms",
        "p95_ms",
        "min_ms",
        "max_ms",
        "pct_of_active_gpu",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for p in gpu_passes:
            writer.writerow({k: fmt_csv(p.get(k)) for k in fieldnames})


def write_gpu_metrics_csv(path, gpu_metrics):
    fieldnames = ["metric_name", "samples", "mean", "p50", "p95", "min", "max"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for mname, st in gpu_metrics.items():
            writer.writerow(
                {
                    "metric_name": mname,
                    "samples": st["samples"],
                    "mean": fmt_csv(st["mean"]),
                    "p50": fmt_csv(st["p50"]),
                    "p95": fmt_csv(st["p95"]),
                    "min": fmt_csv(st["min"]),
                    "max": fmt_csv(st["max"]),
                }
            )


def write_bubbles_csv(path, bubbles_data):
    fieldnames = [
        "record_type",
        "bucket_or_rank",
        "start_ns",
        "end_ns",
        "duration_us",
        "duration_ms",
        "count",
        "pct_of_bubble_time",
        "nvtx_region",
    ]
    total_bubble_ms = bubbles_data["summary"]["gpu_bubble_ms"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for b in bubbles_data["buckets"]:
            pct = (100.0 * b["total_ms"] / total_bubble_ms) if total_bubble_ms > 0.0 else 0.0
            writer.writerow(
                {
                    "record_type": "bucket",
                    "bucket_or_rank": b["bucket"],
                    "start_ns": "",
                    "end_ns": "",
                    "duration_us": "",
                    "duration_ms": fmt_csv(b["total_ms"]),
                    "count": b["count"],
                    "pct_of_bubble_time": fmt_csv(pct, 2),
                    "nvtx_region": "",
                }
            )
        for g in bubbles_data["top_gaps"]:
            writer.writerow(
                {
                    "record_type": "top_gap",
                    "bucket_or_rank": g["rank"],
                    "start_ns": g["start_ns"],
                    "end_ns": g["end_ns"],
                    "duration_us": fmt_csv(g["duration_us"], 2),
                    "duration_ms": fmt_csv(g["duration_ms"], 4),
                    "count": 1,
                    "pct_of_bubble_time": fmt_csv(g["pct_of_bubble_time"], 2),
                    "nvtx_region": g["nvtx_region"],
                }
            )


def write_report_md(path, payload):
    g = payload["global"]
    bub = payload["bubbles"]
    lines = []

    lines.append(f"# GPU Profiling Report: `{payload['run_name']}`")
    lines.append("")
    lines.append("## Metadata")
    lines.append(f"- **SQLite**: `{payload['sqlite_path']}`")
    if payload.get("nsys_rep_path"):
        lines.append(f"- **Nsight Report**: `{payload['nsys_rep_path']}`")
    if payload.get("gpu_name"):
        lines.append(f"- **GPU**: {payload['gpu_name']}")
    if payload.get("workload_sources"):
        lines.append(f"- **Workload Sources**: {', '.join(payload['workload_sources'])}")
    res = payload["resolution"]
    if res["width"] and res["height"]:
        lines.append(f"- **Resolution**: {res['width']}x{res['height']}")
    hw_status = (
        f"collected ({len(payload['gpu_metrics'])} metrics via `{payload['gpu_metrics_schema']}`)"
        if payload["gpu_metrics"]
        else "not collected"
    )
    lines.append(f"- **Hardware GPU Metrics**: {hw_status}")
    lines.append("")

    # 1. Timeline & Bubbles
    lines.append("## GPU Timeline & Bubbles")
    lines.append("")
    lines.append(
        "| Region | Span (ms) | Active (ms) | Bubble (ms) | Active (%) | Bubble (%) | Gaps | Mean Gap (us) | P50 Gap (us) | P95 Gap (us) | Max Gap (us) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| **ALL (Global)** | {fmt_num(g['total_span_ms'], 2)} | {fmt_num(g['gpu_active_ms'], 2)} | "
        f"{fmt_num(g['gpu_bubble_ms'], 2)} | {fmt_num(g['gpu_active_pct'], 2)}% | "
        f"{fmt_num(g['gpu_bubble_pct'], 2)}% | {g['gap_count']} | "
        f"{fmt_num(g['gap_mean_us'], 1)} | {fmt_num(g['gap_p50_us'], 1)} | "
        f"{fmt_num(g['gap_p95_us'], 1)} | {fmt_num(g['gap_max_us'], 1)} |"
    )
    for rname, rdata in sorted(payload["nvtx_regions"].items()):
        rb = rdata["bubbles"]
        lines.append(
            f"| `{rname}` ({rdata['instances']}x) | {fmt_num(rb['total_span_ms'], 2)} | "
            f"{fmt_num(rb['gpu_active_ms'], 2)} | {fmt_num(rb['gpu_bubble_ms'], 2)} | "
            f"{fmt_num(rb['gpu_active_pct'], 2)}% | {fmt_num(rb['gpu_bubble_pct'], 2)}% | "
            f"{rb['gap_count']} | {fmt_num(rb['gap_mean_us'], 1)} | "
            f"{fmt_num(rb['gap_p50_us'], 1)} | {fmt_num(rb['gap_p95_us'], 1)} | "
            f"{fmt_num(rb['gap_max_us'], 1)} |"
        )
    lines.append("")

    lines.append("### Gap Duration Buckets")
    lines.append("")
    lines.append("| Bucket | Count | Total (ms) | % of Bubble Time |")
    lines.append("|---|---:|---:|---:|")
    tot_bub = bub["summary"]["gpu_bubble_ms"]
    for b in bub["buckets"]:
        pct = (100.0 * b["total_ms"] / tot_bub) if tot_bub > 0.0 else 0.0
        lines.append(f"| `{b['bucket']}` | {b['count']} | {fmt_num(b['total_ms'], 3)} | {fmt_num(pct, 2)}% |")
    lines.append("")

    # 2. GPU Pass / Kernel Breakdown
    if payload["gpu_passes"]:
        lines.append("## GPU Pass / Kernel Breakdown (Top 25)")
        lines.append("")
        lines.append(
            "| Source | Pass / Kernel | Count | Total (ms) | Avg (ms) | P50 (ms) | P95 (ms) | Min (ms) | Max (ms) | % Active GPU |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for p in payload["gpu_passes"][:25]:
            lines.append(
                f"| `{p['source']}` | `{p['name']}` | {p['count']} | {fmt_num(p['total_ms'], 3)} | "
                f"{fmt_num(p['avg_ms'], 4)} | {fmt_num(p['p50_ms'], 4)} | {fmt_num(p['p95_ms'], 4)} | "
                f"{fmt_num(p['min_ms'], 4)} | {fmt_num(p['max_ms'], 4)} | {fmt_num(p['pct_of_active_gpu'], 2)}% |"
            )
        lines.append("")

    # 3. Hardware GPU Metrics Highlights
    hw = payload["gpu_metrics_highlights"]
    non_null_hw = [(k, hw[k]) for k in ALL_HW_HIGHLIGHT_KEYS if hw.get(k) is not None]
    if non_null_hw:
        lines.append("## Hardware GPU Metrics Highlights")
        lines.append("")
        lines.append("| Metric | Global Value |")
        lines.append("|---|---:|")
        for k, v in non_null_hw:
            suffix = "%" if k.endswith("_pct") else ""
            lines.append(f"| `{k}` | {fmt_num(v, 2)}{suffix} |")
        lines.append("")

        nvtx_with_hw = [
            (rname, rdata["hw_metrics"])
            for rname, rdata in sorted(payload["nvtx_regions"].items())
            if any(v is not None for v in rdata["hw_metrics"].values())
        ]
        if nvtx_with_hw:
            present_keys = [
                k for k in ALL_HW_HIGHLIGHT_KEYS
                if any(h.get(k) is not None for _, h in nvtx_with_hw)
            ]
            lines.append("### Hardware GPU Metrics per NVTX Region")
            lines.append("")
            lines.append("| Metric | " + " | ".join(f"`{r}`" for r, _ in nvtx_with_hw) + " |")
            lines.append("|---|" + "|".join("---:" for _ in nvtx_with_hw) + "|")
            for k in present_keys:
                suffix = "%" if k.endswith("_pct") else ""
                vals = [
                    f"{fmt_num(h.get(k), 2)}{suffix}" if h.get(k) is not None else "-"
                    for _, h in nvtx_with_hw
                ]
                lines.append(f"| `{k}` | " + " | ".join(vals) + " |")
            lines.append("")

    # 4. API Sync Stalls
    if payload["api_calls"]:
        lines.append("## API Sync & Submission Breakdown (Top 15)")
        lines.append("")
        lines.append("| API | Function | Calls | Total (ms) | Avg (ms) | P95 (ms) | Max (ms) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for row in payload["api_calls"][:15]:
            lines.append(
                f"| `{row['api']}` | `{row['name']}` | {row['count']} | {fmt_num(row['total_ms'], 3)} | "
                f"{fmt_num(row['avg_ms'], 4)} | {fmt_num(row['p95_ms'], 4)} | {fmt_num(row['max_ms'], 4)} |"
            )
        lines.append("")

    # 5. Hardware Pipeline Statistics
    pstats = payload["pipeline_stats"]
    if pstats["overall"]:
        lines.append("## Hardware Pipeline Statistics")
        lines.append("")
        lines.append(
            "| Tag | Frames | Avg IA Verts | Avg IA Prims | Avg VS | Avg Clip In | Avg Clip Prims | Avg FS | Avg CS | Overdraw |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        ov = pstats["overall"]
        lines.append(
            f"| **ALL** | {ov['frames']} | {fmt_num(ov['avg_ia_verts'], 0)} | {fmt_num(ov['avg_ia_prims'], 0)} | "
            f"{fmt_num(ov['avg_vs'], 0)} | {fmt_num(ov['avg_clip_in'], 0)} | {fmt_num(ov['avg_clip_prims'], 0)} | "
            f"{fmt_num(ov['avg_fs'], 0)} | {fmt_num(ov['avg_cs'], 0)} | {fmt_num(ov['overdraw'], 3)} |"
        )
        for tag, st in pstats["by_tag"].items():
            lines.append(
                f"| `{tag}` | {st['frames']} | {fmt_num(st['avg_ia_verts'], 0)} | {fmt_num(st['avg_ia_prims'], 0)} | "
                f"{fmt_num(st['avg_vs'], 0)} | {fmt_num(st['avg_clip_in'], 0)} | {fmt_num(st['avg_clip_prims'], 0)} | "
                f"{fmt_num(st['avg_fs'], 0)} | {fmt_num(st['avg_cs'], 0)} | {fmt_num(st['overdraw'], 3)} |"
            )
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Compare mode
# ---------------------------------------------------------------------------

def load_summary_json(path_str):
    p = Path(path_str)
    if p.is_dir():
        p = p / "summary.json"
    if not p.is_file():
        sys.exit(f"[gpu_prof_nsys] Error: summary.json not found at {p}")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def rel_delta_pct(val, base):
    if val is None or base is None or base == 0:
        return None
    return 100.0 * (val - base) / abs(base)


def fmt_delta(val, base, digits=2, suffix=""):
    if val is None:
        return "-"
    s = f"{fmt_num(val, digits)}{suffix}"
    d = rel_delta_pct(val, base)
    if d is None:
        return s
    sign = "+" if d >= 0 else ""
    return f"{s} ({sign}{d:.1f}%)"


def run_compare(input_paths, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = [load_summary_json(p) for p in input_paths]

    # Ensure unique column labels
    labels = []
    seen = {}
    for idx, r in enumerate(runs):
        base_lbl = r.get("run_name") or f"run{idx + 1}"
        count = seen.get(base_lbl, 0) + 1
        seen[base_lbl] = count
        labels.append(base_lbl if count == 1 else f"{base_lbl}_{count}")

    csv_rows = []

    def add_metric_row(category, metric, values, digits=3, suffix=""):
        if all(v is None for v in values):
            return None
        base = values[0]
        row = {"category": category, "metric": metric, labels[0]: fmt_csv(base)}
        for lbl, val in zip(labels[1:], values[1:]):
            row[lbl] = fmt_csv(val)
            row[f"{lbl}_delta_pct"] = fmt_csv(rel_delta_pct(val, base), 2)
        csv_rows.append(row)
        return (metric, values, digits, suffix)

    md_sections = []

    # 1. Timeline & Bubbles
    sec_rows = []
    for k in TIMELINE_SUMMARY_KEYS:
        if k == "profiler_overhead_excluded_ms" and all((r["global"].get(k) or 0.0) == 0.0 for r in runs):
            continue
        suffix = "%" if k.endswith("_pct") else ""
        digits = 0 if k in ("active_intervals", "gap_count", "gaps_lt_10us", "gaps_10_100us", "gaps_100us_1ms", "gaps_ge_1ms") else 2
        item = add_metric_row("timeline", k, [r["global"].get(k) for r in runs], digits=digits, suffix=suffix)
        if item:
            sec_rows.append(item)
    if sec_rows:
        md_sections.append(("Timeline & GPU Bubbles", sec_rows))

    # 2. Hardware GPU Metrics
    sec_rows = []
    for k in ALL_HW_HIGHLIGHT_KEYS:
        suffix = "%" if k.endswith("_pct") else ""
        item = add_metric_row("hw_metrics", k, [r["global"].get(k) for r in runs], digits=2, suffix=suffix)
        if item:
            sec_rows.append(item)
    if sec_rows:
        md_sections.append(("Hardware GPU Metrics", sec_rows))

    # 3. Pipeline Statistics
    sec_rows = []
    for k in PSTATS_SUMMARY_KEYS:
        digits = 3 if k == "pstats_overdraw" else 0
        item = add_metric_row("pstats", k, [r["global"].get(k) for r in runs], digits=digits)
        if item:
            sec_rows.append(item)
    all_tags = sorted({t for r in runs for t in r.get("pipeline_stats", {}).get("by_tag", {}).keys()})
    for tag in all_tags:
        for field, digits in (("avg_fs", 0), ("avg_vs", 0), ("avg_cs", 0), ("overdraw", 3)):
            vals = [
                r.get("pipeline_stats", {}).get("by_tag", {}).get(tag, {}).get(field)
                for r in runs
            ]
            item = add_metric_row(f"pstats:{tag}", f"{tag}.{field}", vals, digits=digits)
            if item:
                sec_rows.append(item)
    if sec_rows:
        md_sections.append(("Hardware Pipeline Statistics & Overdraw", sec_rows))

    # 4. GPU Pass Breakdown (union of top passes)
    pass_maps = [{p["name"]: p for p in r.get("gpu_passes", [])} for r in runs]
    all_pass_names = sorted(
        {name for pm in pass_maps for name in pm.keys()},
        key=lambda n: max((pm[n]["total_ms"] for pm in pass_maps if n in pm), default=0.0),
        reverse=True,
    )[:25]
    if all_pass_names:
        sec_tot = []
        sec_avg = []
        for pname in all_pass_names:
            it_t = add_metric_row(
                "gpu_pass_total_ms",
                pname,
                [pm[pname]["total_ms"] if pname in pm else None for pm in pass_maps],
                digits=3,
            )
            it_a = add_metric_row(
                "gpu_pass_avg_ms",
                pname,
                [pm[pname]["avg_ms"] if pname in pm else None for pm in pass_maps],
                digits=4,
            )
            if it_t:
                sec_tot.append(it_t)
            if it_a:
                sec_avg.append(it_a)
        if sec_tot:
            md_sections.append(("GPU Pass Total Time (ms)", sec_tot))
        if sec_avg:
            md_sections.append(("GPU Pass Avg Time (ms)", sec_avg))

    # 5. API Sync Breakdown
    sec_rows = []
    for k in ("api_sync_wait_ms", "vk_queue_submit_ms"):
        item = add_metric_row("api_sync", k, [r["global"].get(k) for r in runs], digits=3)
        if item:
            sec_rows.append(item)
    api_maps = [{a["name"]: a["total_ms"] for a in r.get("api_calls", [])} for r in runs]
    for fn in KEY_SYNC_API_CALLS:
        vals = [am.get(fn) for am in api_maps]
        item = add_metric_row("api_sync_call_ms", f"{fn} (ms)", vals, digits=3)
        if item:
            sec_rows.append(item)
    if sec_rows:
        md_sections.append(("API Sync & Submission Calls (ms)", sec_rows))

    # 6. Per-NVTX Region Comparison
    all_nvtx = sorted({rn for r in runs for rn in r.get("nvtx_regions", {}).keys()})
    for rn in all_nvtx:
        sec_rows = []
        for bk, digits, suf in (
            ("total_span_ms", 2, ""),
            ("gpu_active_ms", 2, ""),
            ("gpu_bubble_ms", 2, ""),
            ("gpu_bubble_pct", 2, "%"),
            ("gap_count", 0, ""),
            ("gap_p95_us", 1, ""),
        ):
            vals = [
                r.get("nvtx_regions", {}).get(rn, {}).get("bubbles", {}).get(bk)
                for r in runs
            ]
            item = add_metric_row(f"nvtx:{rn}", bk, vals, digits=digits, suffix=suf)
            if item:
                sec_rows.append(item)
        for hk in ALL_HW_HIGHLIGHT_KEYS:
            vals = [
                r.get("nvtx_regions", {}).get(rn, {}).get("hw_metrics", {}).get(hk)
                for r in runs
            ]
            suf = "%" if hk.endswith("_pct") else ""
            item = add_metric_row(f"nvtx:{rn}", hk, vals, digits=2, suffix=suf)
            if item:
                sec_rows.append(item)
        if sec_rows:
            md_sections.append((f"NVTX Region: `{rn}`", sec_rows))

    # Write comparison.csv
    fieldnames = ["category", "metric", labels[0]]
    for lbl in labels[1:]:
        fieldnames.extend([lbl, f"{lbl}_delta_pct"])

    csv_path = out_dir / "comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    # Write comparison.md
    md_lines = [
        "# GPU Profiling Comparison",
        "",
        f"- **Baseline**: `{labels[0]}`",
        "- **Runs**: " + ", ".join(f"`{lbl}`" for lbl in labels),
        "- Deltas shown as relative `%` change vs baseline (`(val - base) / |base| * 100`).",
        "",
    ]
    for title, sec_rows in md_sections:
        md_lines.append(f"## {title}")
        md_lines.append("")
        header = "| Metric | " + " | ".join(
            f"`{lbl}` (base)" if i == 0 else f"`{lbl}` (vs base)"
            for i, lbl in enumerate(labels)
        ) + " |"
        sep = "|---|" + "|".join("---:" for _ in labels) + "|"
        md_lines.append(header)
        md_lines.append(sep)
        for metric, values, digits, suffix in sec_rows:
            base = values[0]
            cells = [f"{fmt_num(base, digits)}{suffix}" if base is not None else "-"]
            for val in values[1:]:
                cells.append(fmt_delta(val, base, digits=digits, suffix=suffix))
            md_lines.append(f"| `{metric}` | " + " | ".join(cells) + " |")
        md_lines.append("")

    md_path = out_dir / "comparison.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[gpu_prof_nsys] Comparison written to {csv_path} and {md_path}")


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        prog="gpu_prof_nsys.py",
        description=(
            "Standalone Nsight Systems (nsys) capture, SQLite analyzer, and run comparator "
            "(Python 3 stdlib only)."
        ),
    )
    p.add_argument("--out-dir", type=Path, help="Output directory for reports/CSVs/JSON.")
    p.add_argument("--name", type=str, default=None, help="Run name (default: out-dir or input stem).")

    mode_group = p.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--analyze-only",
        type=Path,
        default=None,
        metavar="PATH",
        help="Analyze an existing .nsys-rep or .sqlite trace without launching a target.",
    )
    mode_group.add_argument(
        "--compare",
        nargs="+",
        metavar="DIR_OR_JSON",
        default=None,
        help="Compare multiple runs (directories with summary.json or summary.json paths); first is baseline.",
    )

    # Capture options
    p.add_argument(
        "--trace",
        type=str,
        default="vulkan-annotations,nvtx,osrt",
        help="Comma-separated nsys --trace APIs (default: vulkan-annotations,nvtx,osrt).",
    )
    p.add_argument(
        "--capture-nvtx",
        type=str,
        default=None,
        metavar="RANGE",
        help="Only capture inside this NVTX range (`range` or `range@domain`).",
    )
    p.add_argument(
        "--capture-repeat",
        action="store_true",
        help="Use --capture-range-end=repeat instead of stop when --capture-nvtx is set.",
    )
    p.add_argument(
        "--gpu-metrics",
        choices=("auto", "on", "off"),
        default="auto",
        help="Hardware GPU counter sampling policy (default: auto).",
    )
    p.add_argument(
        "--gpu-metrics-set",
        type=str,
        default="auto",
        help="nsys --gpu-metrics-set value (e.g. auto, ga10x-gfxt, ga10x, ga10x-gfxact, ad10x-gfxt).",
    )
    p.add_argument(
        "--gpu-metrics-freq",
        type=int,
        default=10000,
        help="GPU metrics sampling frequency in Hz (default: 10000).",
    )
    p.add_argument("--device", type=int, default=0, help="GPU device index (default: 0).")
    p.add_argument(
        "--pstats",
        action="store_true",
        help="Set GPU_PROF_PIPELINE_STATS=1 in target process environment.",
    )

    # Analysis options
    p.add_argument("--width", type=int, default=None, help="Render width in pixels (for overdraw).")
    p.add_argument("--height", type=int, default=None, help="Render height in pixels (for overdraw).")
    p.add_argument(
        "--log",
        type=Path,
        default=None,
        help="Optional target.log path for --analyze-only (auto-detected if omitted).",
    )
    p.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Target command to profile (place after `--`).",
    )
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    # Mode 3: Compare
    if args.compare:
        if not args.out_dir:
            parser.error("--out-dir is required with --compare.")
        run_compare(args.compare, args.out_dir)
        return 0

    # Mode 2: Analyze Only
    if args.analyze_only:
        in_path = args.analyze_only
        if not in_path.is_file():
            sys.exit(f"[gpu_prof_nsys] Error: input file not found: {in_path}")
        out_dir = args.out_dir or (in_path.parent / f"{in_path.stem}_analysis")
        out_dir.mkdir(parents=True, exist_ok=True)
        run_name = args.name or in_path.stem

        rep_path = None
        if in_path.suffix == ".nsys-rep":
            rep_path = in_path
            sqlite_path = export_nsys_to_sqlite(in_path, out_dir)
        elif in_path.suffix in (".sqlite", ".db"):
            sqlite_path = in_path
        else:
            sys.exit(
                f"[gpu_prof_nsys] Error: unsupported input extension `{in_path.suffix}` "
                "(expected .nsys-rep or .sqlite)."
            )

        log_path = args.log
        if log_path is None:
            for cand in (in_path.parent / "target.log", out_dir / "target.log"):
                if cand.is_file():
                    log_path = cand
                    break

        meta = {
            "rep_path": rep_path,
            "log_path": log_path,
            "command": [],
            "gpu_name": detect_gpu_name(args.device),
            "gpu_metrics_set": None,
            "width": args.width,
            "height": args.height,
        }
        analyze_trace(sqlite_path, out_dir, run_name, meta)
        print(f"[gpu_prof_nsys] Analysis complete: {out_dir / 'report.md'}")
        return 0

    # Mode 1: Capture + Analyze
    if not args.out_dir:
        parser.error("--out-dir is required for capture mode.")
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.name or out_dir.name

    cap_meta = run_capture(args, out_dir, run_name)
    sqlite_path = export_nsys_to_sqlite(cap_meta["rep_path"], out_dir)
    cap_meta["width"] = args.width
    cap_meta["height"] = args.height
    analyze_trace(sqlite_path, out_dir, run_name, cap_meta)
    print(f"[gpu_prof_nsys] Capture & analysis complete: {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
