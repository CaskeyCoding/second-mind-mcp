"""Pure-stdlib recall ROI and prefix-cache determinism reporter."""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from . import paths

REPORT_SCHEMA = "sm-recall-roi.v1"

_REL_DAYS_RE = re.compile(r"^(\d+)d$", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def parse_since(value: str, today: date | None = None) -> date:
    raw = (value or "").strip()
    ref_day = today or datetime.now(timezone.utc).date()
    m = _REL_DAYS_RE.fullmatch(raw)
    if m:
        return ref_day - timedelta(days=int(m.group(1)))
    if _ISO_DATE_RE.fullmatch(raw):
        return date.fromisoformat(raw)
    raise ValueError(f"invalid --since value {value!r}; expected <n>d or YYYY-MM-DD")


def _parse_day(value) -> date | None:
    if not isinstance(value, str) or not _ISO_DATE_RE.fullmatch(value.strip()):
        return None
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        return None


def _int_ids(raw) -> list[int]:
    if not isinstance(raw, list):
        return []
    return [item for item in raw if type(item) is int and item >= 0]


def _rate(matches: int, pairs: int) -> float | None:
    return round(matches / pairs, 4) if pairs > 0 else None


def compute_roi(
    log_path: str | Path,
    *,
    since: str = "7d",
    today: date | None = None,
) -> dict:
    """Aggregate recall ROI and prefix-cache determinism metrics from JSONL telemetry."""
    path = Path(log_path)
    ref_day = today or datetime.now(timezone.utc).date()
    cutoff = parse_since(since, ref_day)

    base = {
        "by_provider": {},
        "by_tool": {},
        "cutoff_day": cutoff.isoformat(),
        "hook_injections_total": 0,
        "injected_to_queried_overlap_count": 0,
        "injected_unique_fact_ids": 0,
        "log_path": str(path),
        "malformed_lines": 0,
        "mcp_queries_total": 0,
        "prefix_determinism_matches": 0,
        "prefix_determinism_pairs": 0,
        "prefix_determinism_rate": None,
        "queried_unique_fact_ids": 0,
        "schema": REPORT_SCHEMA,
        "sessions_injected": 0,
        "since": since,
        "status": "missing",
        "total_injected_tokens": 0,
    }
    if not path.is_file():
        return base

    malformed = 0
    hook_records: list[dict] = []
    mcp_records: list[dict] = []

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                malformed += 1
                continue
            if not isinstance(obj, dict):
                malformed += 1
                continue
            rec_day = _parse_day(obj.get("ts_day"))
            if rec_day is None:
                malformed += 1
                continue
            if rec_day < cutoff:
                continue
            event_type = obj.get("event_type")
            if event_type == "hook_inject":
                hook_records.append(obj)
            elif event_type == "mcp_query":
                mcp_records.append(obj)

    base["malformed_lines"] = malformed
    if not hook_records and not mcp_records:
        base["status"] = "empty"
        return base

    sessions_seen: set[tuple[str, str]] = set()
    injected_facts: set[int] = set()
    queried_facts: set[int] = set()
    total_tokens = 0
    last_sha: dict[tuple[str, str, str, str], str] = {}
    det_pairs = 0
    det_matches = 0
    provider_acc: dict[str, dict] = {}

    for rec in hook_records:
        provider = str(rec.get("provider") or "unknown")
        session_id = str(rec.get("session_id") or "")
        hook_event = str(rec.get("hook_event") or "unknown")
        ts_day = str(rec.get("ts_day") or "")
        tokens = rec.get("approx_tokens")
        tok_val = int(tokens) if isinstance(tokens, int) and tokens > 0 else 0
        fids = _int_ids(rec.get("injected_fact_ids"))
        sha = rec.get("payload_sha256")
        sha_str = sha if isinstance(sha, str) and sha else None

        total_tokens += tok_val
        injected_facts.update(fids)

        p = provider_acc.setdefault(
            provider,
            {
                "by_hook_event": {},
                "fact_ids": set(),
                "hook_injections": 0,
                "prefix_determinism_matches": 0,
                "prefix_determinism_pairs": 0,
                "sessions": set(),
                "total_injected_tokens": 0,
            },
        )
        p["hook_injections"] += 1
        p["total_injected_tokens"] += tok_val
        p["fact_ids"].update(fids)
        p["by_hook_event"][hook_event] = p["by_hook_event"].get(hook_event, 0) + 1

        if session_id:
            sessions_seen.add((provider, session_id))
            p["sessions"].add(session_id)
            if sha_str is not None:
                key = (provider, session_id, hook_event, ts_day)
                prev = last_sha.get(key)
                if prev is not None:
                    det_pairs += 1
                    p["prefix_determinism_pairs"] += 1
                    if prev == sha_str:
                        det_matches += 1
                        p["prefix_determinism_matches"] += 1
                last_sha[key] = sha_str

    tool_acc: dict[str, dict] = {}
    for rec in mcp_records:
        tool = str(rec.get("tool") or "unknown")
        res_cnt = rec.get("result_count")
        res_val = int(res_cnt) if isinstance(res_cnt, int) and res_cnt > 0 else 0
        col_cnt = rec.get("collapsed_count")
        col_val = int(col_cnt) if isinstance(col_cnt, int) and col_cnt > 0 else 0
        dur = rec.get("duration_ms")
        dur_val = float(dur) if isinstance(dur, (int, float)) and dur >= 0 else 0.0
        fids = _int_ids(rec.get("returned_fact_ids"))
        queried_facts.update(fids)

        t = tool_acc.setdefault(
            tool,
            {
                "duration_sum": 0.0,
                "fact_ids": set(),
                "queries": 0,
                "total_collapsed": 0,
                "total_results": 0,
            },
        )
        t["queries"] += 1
        t["total_results"] += res_val
        t["total_collapsed"] += col_val
        t["duration_sum"] += dur_val
        t["fact_ids"].update(fids)

    by_provider = {
        name: {
            "by_hook_event": dict(sorted(acc["by_hook_event"].items())),
            "hook_injections": acc["hook_injections"],
            "prefix_determinism_matches": acc["prefix_determinism_matches"],
            "prefix_determinism_pairs": acc["prefix_determinism_pairs"],
            "prefix_determinism_rate": _rate(
                acc["prefix_determinism_matches"], acc["prefix_determinism_pairs"]
            ),
            "sessions_injected": len(acc["sessions"]),
            "total_injected_tokens": acc["total_injected_tokens"],
            "unique_fact_ids": len(acc["fact_ids"]),
        }
        for name, acc in sorted(provider_acc.items())
    }

    by_tool = {
        name: {
            "avg_duration_ms": round(acc["duration_sum"] / acc["queries"], 2)
            if acc["queries"]
            else 0.0,
            "queries": acc["queries"],
            "total_collapsed": acc["total_collapsed"],
            "total_results": acc["total_results"],
            "unique_fact_ids": len(acc["fact_ids"]),
        }
        for name, acc in sorted(tool_acc.items())
    }

    overlap = injected_facts & queried_facts
    base.update(
        {
            "by_provider": by_provider,
            "by_tool": by_tool,
            "hook_injections_total": len(hook_records),
            "injected_to_queried_overlap_count": len(overlap),
            "injected_unique_fact_ids": len(injected_facts),
            "mcp_queries_total": len(mcp_records),
            "prefix_determinism_matches": det_matches,
            "prefix_determinism_pairs": det_pairs,
            "prefix_determinism_rate": _rate(det_matches, det_pairs),
            "queried_unique_fact_ids": len(queried_facts),
            "sessions_injected": len(sessions_seen),
            "status": "ok",
            "total_injected_tokens": total_tokens,
        }
    )
    return base


def format_text(report: dict) -> str:
    rate = report["prefix_determinism_rate"]
    rate_str = f"{rate:.4f}" if isinstance(rate, float) else "n/a"
    lines = [
        f"Second Mind recall ROI (status={report['status']}, since={report['since']}, cutoff={report['cutoff_day']})",
        f"  log: {report['log_path']}",
        f"  sessions_injected: {report['sessions_injected']}",
        f"  hook_injections_total: {report['hook_injections_total']}",
        f"  total_injected_tokens: {report['total_injected_tokens']}",
        (
            f"  prefix_determinism_rate: {rate_str} "
            f"({report['prefix_determinism_matches']}/{report['prefix_determinism_pairs']} consecutive pairs)"
        ),
        f"  mcp_queries_total: {report['mcp_queries_total']}",
        (
            f"  injected_to_queried_overlap_count: {report['injected_to_queried_overlap_count']} "
            f"(injected={report['injected_unique_fact_ids']}, queried={report['queried_unique_fact_ids']})"
        ),
    ]
    if report["by_provider"]:
        lines.append("  by_provider:")
        for prov, stats in report["by_provider"].items():
            p_rate = stats["prefix_determinism_rate"]
            p_rate_str = f"{p_rate:.4f}" if isinstance(p_rate, float) else "n/a"
            lines.append(
                f"    - {prov}: injections={stats['hook_injections']}, "
                f"sessions={stats['sessions_injected']}, "
                f"tokens={stats['total_injected_tokens']}, "
                f"determinism={p_rate_str}"
            )
    if report["by_tool"]:
        lines.append("  by_tool:")
        for tool, stats in report["by_tool"].items():
            lines.append(
                f"    - {tool}: queries={stats['queries']}, "
                f"results={stats['total_results']}, "
                f"collapsed={stats['total_collapsed']}, "
                f"avg_ms={stats['avg_duration_ms']}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="second-mind-roi",
        description="Report recall ROI and prefix-cache determinism metrics.",
    )
    ap.add_argument("--since", default="7d", help="Window start (<n>d or YYYY-MM-DD; default: 7d)")
    ap.add_argument("--log", type=Path, default=None, help="Path to recall-telemetry.jsonl")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output")
    ap.add_argument("--now", default=None, help="Override UTC date (YYYY-MM-DD)")
    args = ap.parse_args(argv)
    try:
        today = date.fromisoformat(args.now) if args.now else None
        report = compute_roi(paths.telemetry_log_path(args.log), since=args.since, today=today)
    except ValueError as exc:
        print(f"second-mind-roi: {exc}", file=sys.stderr)
        return 2
    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(format_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
