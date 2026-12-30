"""Multi-provider session distiller orchestrator.

Selects undistilled sessions (recent 14 days newest first, then older sessions
oldest first), splits each into bounded chunks, filters low-information chunks
before any LLM call, extracts candidate facts through an injectable runner
(defaulting to the local ``claude -p`` CLI inside an isolated working
directory), stamps ``distilled_at`` only on complete session success, and runs
the deterministic resolver.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone
from importlib import resources
from pathlib import Path

from . import chunker, paths, resolver, schema
from .norm_key import norm_key

CAP = 200
MAX_WORKERS = 4
CHUNK_TIMEOUT_SECONDS = 300
MAX_CHUNK_ATTEMPTS = 2
VALID_KINDS = {"fact", "decision", "open_loop", "preference"}
OUTAGE_REASONS = ("quota", "rate_limit")

_EXPIRES_ON = re.compile(r"^\d{4}-\d{2}-\d{2}$")

HAS_CONTENT = (
    "EXISTS (SELECT 1 FROM messages m WHERE m.session_id = s.id "
    "AND m.kind NOT IN ('meta', 'unknown'))"
)


class DistillError(Exception):
    """Error raised when chunk extraction fails."""


class AccountLimitError(DistillError):
    """Account quota or rate limit error (never counts toward poison chunks)."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(f"provider account {reason}; session remains pending")


class RoutingError(ValueError):
    """Invalid provider routing configuration."""


class RunnerResult(str):
    """String payload carrying per-call usage metadata and effective model."""

    def __new__(cls, text: str, usage=None, model: str | None = None):
        obj = super().__new__(cls, text)
        obj.usage = usage
        obj.model = model
        return obj


def _as_result(value, model: str | None = None):
    if isinstance(value, RunnerResult):
        if model is not None and value.model is None:
            return RunnerResult(str(value), value.usage, model)
        return value
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], str):
        return RunnerResult(value[0], value[1], model)
    if isinstance(value, str):
        return RunnerResult(value, None, model)
    return value


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_prompt() -> str:
    return resources.files("second_mind.prompts").joinpath("distill.txt").read_text(
        encoding="utf-8"
    )


def load_routing(path: str | Path | None = None) -> dict:
    if path is None:
        raw = resources.files("second_mind.prompts").joinpath("routing.json").read_text(
            encoding="utf-8"
        )
    else:
        raw = Path(path).read_text(encoding="utf-8")
    try:
        table = json.loads(raw)
    except ValueError as exc:
        raise RoutingError(f"routing table is not valid JSON: {exc}") from exc
    return validate_routing(table)


def validate_routing(table: dict) -> dict:
    if not isinstance(table, dict) or not table:
        raise RoutingError("routing table must be a non-empty JSON object")
    routes: dict[str, dict] = {}
    for provider, route in table.items():
        if not isinstance(route, dict):
            raise RoutingError(f"route {provider!r} must be an object")
        runner = route.get("runner")
        model = route.get("model")
        workers = route.get("workers", 2)
        cross_route = route.get("cross_route", False)
        if not isinstance(runner, str) or not runner:
            raise RoutingError(f"route {provider!r}: runner must be a non-empty string")
        if not isinstance(model, str) or not model:
            raise RoutingError(f"route {provider!r}: model must be a non-empty string")
        if not isinstance(cross_route, bool):
            raise RoutingError(f"route {provider!r}: cross_route must be a boolean")
        if (
            not isinstance(workers, int)
            or isinstance(workers, bool)
            or workers < 1
            or workers > MAX_WORKERS
        ):
            raise RoutingError(f"route {provider!r}: workers must be 1..{MAX_WORKERS}")
        if runner != provider and not (runner == "claude" and cross_route):
            raise RoutingError(
                f"route {provider!r}: cross-route to {runner!r} requires cross_route=true"
            )
        routes[provider] = {
            "runner": runner,
            "model": model,
            "workers": workers,
            "cross_route": runner != provider,
        }
    return routes


def apply_model_override(routes: dict, model: str | None) -> dict:
    if model is None:
        return routes
    return {
        provider: (dict(route, model=model) if route["runner"] == "claude" else route)
        for provider, route in routes.items()
    }


def _account_limit(envelope: dict) -> AccountLimitError | None:
    detail = " ".join(
        str(envelope.get(key) or "") for key in ("result", "terminal_reason", "error", "errors")
    ).lower()
    quota_markers = (
        "model_requires_usage_credits",
        "insufficient_quota",
        "reached your limit",
        "hit your limit",
        "usage limit",
        "weekly limit",
    )
    if any(marker in detail for marker in quota_markers):
        return AccountLimitError("quota")
    if envelope.get("api_error_status") in (429, 529) or any(
        marker in detail for marker in ("rate limit", "rate_limit", "too many requests", "overloaded")
    ):
        return AccountLimitError("rate_limit")
    return None


class QuotaFallbackRunner:
    """Switch once to a fallback model when a quota error occurs."""

    def __init__(self, runner, model: str, fallback_model: str | None = None):
        self.runner = runner
        self.effective_model = model
        self.fallback_model = fallback_model
        self.fallback_used = False
        self.model_calls = 0
        self._lock = threading.Lock()

    def __call__(self, prompt: str, chunk_text: str, model: str, on_call=None):
        with self._lock:
            self.model_calls += 1
            current = self.effective_model if self.fallback_used else model
        if on_call is not None:
            on_call()
        try:
            return _as_result(self.runner(prompt, chunk_text, current), current)
        except AccountLimitError as exc:
            if exc.reason != "quota" or not self.fallback_model or current == self.fallback_model:
                raise
            with self._lock:
                self.fallback_used = True
                self.effective_model = self.fallback_model
                self.model_calls += 1
                retry_model = self.effective_model
            if on_call is not None:
                on_call()
            return _as_result(self.runner(prompt, chunk_text, retry_model), retry_model)


def default_claude_runner(prompt: str, chunk_text: str, model: str) -> RunnerResult:
    """Invoke the local ``claude -p`` CLI inside an isolated working directory."""
    cwd = paths.distill_cwd()
    cwd.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(
            ["claude", "-p", "--model", model, "--output-format", "json"],
            input=prompt + "\n\n" + chunk_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(cwd),
            timeout=CHUNK_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise DistillError(f"claude timeout after {CHUNK_TIMEOUT_SECONDS}s") from exc

    try:
        env = json.loads(proc.stdout)
    except ValueError:
        env = None
    usage = env.get("usage") if isinstance(env, dict) else None
    if proc.returncode != 0 or (isinstance(env, dict) and env.get("is_error")):
        account_err = _account_limit(env) if isinstance(env, dict) else None
        if account_err:
            account_err.usage = usage
            raise account_err
        err = DistillError(f"claude exit {proc.returncode}: unclassified CLI error")
        err.usage = usage
        raise err
    text = env.get("result", proc.stdout) if isinstance(env, dict) else proc.stdout
    return RunnerResult("" if text is None else str(text), usage, model)


RUNNERS = {"claude": lambda prompt, chunk_text, model: default_claude_runner(prompt, chunk_text, model)}


def extract_json(text: str) -> dict:
    """Extract a JSON object from model output, tolerating markdown fences."""
    text = (text or "").strip()
    try:
        return json.loads(text)
    except ValueError:
        pass
    if text.startswith("```"):
        inner = text.split("```", 2)
        if len(inner) >= 2:
            body = inner[1]
            if body.lower().startswith("json"):
                body = body[4:]
            try:
                return json.loads(body.strip())
            except ValueError:
                pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start : end + 1])
    raise ValueError("no JSON object found in payload")


def parse_payload(text: str) -> tuple[list, str]:
    payload = extract_json(text)
    if not isinstance(payload, dict):
        raise DistillError("payload is not a JSON object")
    facts = payload.get("facts", [])
    if not isinstance(facts, list):
        raise DistillError("facts is not a list")
    return facts, payload.get("summary_note", "") or ""


def _chunk_failure_reason(exc: Exception) -> str:
    if isinstance(exc, AccountLimitError):
        return exc.reason
    if isinstance(exc, subprocess.TimeoutExpired):
        return "timeout"
    msg = str(exc).lower()
    if "timeout" in msg or "timed out" in msg:
        return "timeout"
    if (isinstance(exc, ValueError) and not isinstance(exc, DistillError)) or (
        "invalid distiller json" in msg
    ):
        return "invalid_json"
    return "cli_error"


def _upsert_chunk_failure(conn, record, stamp: str) -> None:
    session_id, chunk_sha256, reason, stdout_tail = record
    if reason in OUTAGE_REASONS:
        return
    conn.execute(
        """
        INSERT INTO chunk_failures(session_id, chunk_sha256, attempts, last_reason,
                                   stdout_tail, last_attempt_at, disabled)
        VALUES(?, ?, 1, ?, ?, ?, 0)
        ON CONFLICT(session_id, chunk_sha256) DO UPDATE SET
          attempts = attempts + 1,
          last_reason = excluded.last_reason,
          stdout_tail = excluded.stdout_tail,
          last_attempt_at = excluded.last_attempt_at,
          disabled = CASE WHEN attempts + 1 >= ? THEN 1 ELSE disabled END
        """,
        (session_id, chunk_sha256, reason, stdout_tail, stamp, MAX_CHUNK_ATTEMPTS),
    )


def distill_chunk(
    prompt_tpl: str,
    chunk_text: str,
    session_date: str,
    runner,
    model: str = "sonnet",
    session_id: str | None = None,
    conn=None,
) -> tuple[list, str]:
    prompt = prompt_tpl.replace("{session_date}", session_date)
    raw = ""
    try:
        last_err: Exception | None = None
        for _attempt in (1, 2):
            raw = runner(prompt, chunk_text, model)
            try:
                return parse_payload(raw)
            except (ValueError, DistillError) as exc:
                last_err = exc
        raise DistillError(f"invalid distiller JSON after retry: {last_err}")
    except Exception as exc:
        record = (
            session_id,
            hashlib.sha256(chunk_text.encode("utf-8")).hexdigest(),
            _chunk_failure_reason(exc),
            (raw or "")[-500:],
        )
        if conn is not None and session_id is not None:
            _upsert_chunk_failure(conn, record, _now_iso())
        exc._chunk_failure = record
        raise


def index_keys(text: str, entities: list) -> str:
    return " ".join([str(e) for e in entities] + [text])[:500]


def clean_anchor(value) -> str | None:
    if not isinstance(value, str):
        return None
    v = value.strip()
    return v if 0 < len(v) <= 200 else None


def clean_spo_key(value) -> str | None:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    if not all(isinstance(p, str) and p.strip() for p in value):
        return None
    return "|".join(p.strip().lower() for p in value)


def clean_expires_on(value) -> str | None:
    if isinstance(value, str) and _EXPIRES_ON.match(value):
        return value
    return None


def _session_messages(conn, sid: str) -> list[dict]:
    rows = conn.execute(
        "SELECT role, kind, ts, text, blob_sha256, uuid FROM messages "
        "WHERE session_id=? AND kind NOT IN ('meta', 'unknown') ORDER BY id",
        (sid,),
    ).fetchall()
    return [
        {
            "role": r[0],
            "kind": r[1],
            "ts": r[2],
            "text": r[3],
            "blob_sha256": r[4],
            "uuid": r[5],
        }
        for r in rows
    ]


def _distilled_blob_shas(conn) -> frozenset[str]:
    return frozenset(
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT m.blob_sha256 FROM messages m "
            "JOIN sessions s ON m.session_id = s.id "
            "WHERE s.distilled_at IS NOT NULL AND m.blob_sha256 IS NOT NULL"
        ).fetchall()
    )


def sessions_to_distill(conn, cap: int = CAP):
    """Select undistilled sessions: trailing 14 days newest first, then older oldest first."""
    if cap < 1:
        raise ValueError("cap must be >= 1")
    cutoff = (datetime.now(timezone.utc) - timedelta(days=14)).isoformat()
    return conn.execute(
        f"SELECT id, started_at FROM sessions s WHERE distilled_at IS NULL AND {HAS_CONTENT} "
        "ORDER BY "
        "CASE WHEN started_at IS NOT NULL AND started_at >= ? THEN 0 ELSE 1 END, "
        "CASE WHEN started_at IS NOT NULL AND started_at >= ? THEN started_at END DESC, "
        "CASE WHEN started_at IS NULL OR started_at < ? THEN COALESCE(started_at, '9999') END ASC, "
        "id ASC LIMIT ?",
        (cutoff, cutoff, cutoff, cap),
    ).fetchall()


class _SessionWork:
    def __init__(self, sid: str, provider: str, session_date: str):
        self.sid = sid
        self.provider = provider
        self.session_date = session_date
        self.results: dict[int, tuple[list, str, str]] = {}
        self.errors: list[tuple[int, Exception]] = []
        self.attempted = 0
        self.remaining = 0
        self.low_info_skips = 0
        self.disabled_skips = 0
        self.abandoned = False


class _RunnerShare:
    def __init__(self, runner: QuotaFallbackRunner):
        self.runner = runner
        self.stop = threading.Event()
        self.outage: str | None = None


class _ProviderQueue:
    def __init__(self, provider: str, route: dict | None, share: _RunnerShare | None, sessions):
        self.provider = provider
        self.route = route
        self.share = share
        self.runner = share.runner if share else None
        self.sessions = deque(sessions)
        self.selected = len(sessions)
        self.jobs: deque = deque()
        self.inflight = 0
        self.stop = share.stop if share else threading.Event()
        self.stamped = 0
        self.failed = 0
        self.chunks = 0
        self.executor = None
        self._lock = threading.Lock()
        self.model_calls = 0
        self.calls_completed = 0

    @property
    def outage(self) -> str | None:
        return self.share.outage if self.share else None

    def count_call(self) -> None:
        with self._lock:
            self.model_calls += 1

    def count_completed(self) -> None:
        with self._lock:
            self.calls_completed += 1


def _run_chunk(queue: _ProviderQueue, work: _SessionWork, idx: int, chunk_text: str, prompt_tpl: str):
    if queue.stop.is_set():
        return ("skipped", None)
    used: dict[str, str] = {}

    def recording(prompt: str, text: str, model: str):
        out = _as_result(queue.runner(prompt, text, model, on_call=queue.count_call))
        queue.count_completed()
        used["model"] = getattr(out, "model", None) or model
        return out

    try:
        facts, note = distill_chunk(
            prompt_tpl,
            chunk_text,
            work.session_date,
            recording,
            queue.route["model"],
            session_id=work.sid,
            conn=None,
        )
    except Exception as exc:
        if isinstance(exc, AccountLimitError):
            queue.stop.set()
        return ("error", exc)
    return ("ok", (facts, note, used.get("model", queue.route["model"])))


def _session_providers(conn, ids) -> dict[str, str]:
    providers: dict[str, str] = {}
    id_list = list(ids)
    for start in range(0, len(id_list), 500):
        batch = id_list[start : start + 500]
        marks = ",".join("?" * len(batch))
        for sid, prov in conn.execute(
            f"SELECT id, provider FROM sessions WHERE id IN ({marks})", batch
        ):
            providers[sid] = prov or "claude"
    return providers


class _DistillRun:
    def __init__(self, conn, prompt_tpl: str, now: str, compression_floor):
        self.conn = conn
        self.prompt_tpl = prompt_tpl
        self.now = now
        self.compression_floor = compression_floor
        self.futures = {}
        self.n_sessions = 0
        self.n_failed = 0
        self.n_chunks = 0
        self.n_chunks_skipped_disabled = 0
        self.disabled_chunks: list[tuple[str, str]] = []
        self.n_chunks_skipped_low_info = 0
        self.skipped_low_info_chunks: list[dict] = []
        self.distilled_blob_shas = _distilled_blob_shas(conn)
        self.failures: list[str] = []
        self.outage_failure_entries = 0
        self.fingerprints_counted: set[tuple[str, str]] = set()
        self.sessions_with_facts = 0
        self.sessions_zero_fact = 0
        self.zero_fact_cohort: list[str] = []
        self.sessions_blocked_disabled = 0
        self.sessions_all_chunks_low_info = 0
        self.sessions_all_chunks_low_info_ids: list[str] = []

    def prepare(self, queue: _ProviderQueue) -> None:
        sid, started = queue.sessions.popleft()
        work = _SessionWork(sid, queue.provider, (started or self.now)[:10])
        for ch in chunker.chunk_messages(_session_messages(self.conn, sid)):
            self.n_chunks += 1
            queue.chunks += 1
            chunk_text = chunker.render_chunk(ch)
            chunk_sha256 = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()
            disabled_row = self.conn.execute(
                "SELECT disabled FROM chunk_failures WHERE session_id=? AND chunk_sha256=?",
                (sid, chunk_sha256),
            ).fetchone()
            if disabled_row and disabled_row[0]:
                self.n_chunks_skipped_disabled += 1
                work.disabled_skips += 1
                self.disabled_chunks.append((sid, chunk_sha256[:8]))
                continue
            reason = chunker.low_info_reason(ch, self.distilled_blob_shas, self.compression_floor)
            if reason is not None:
                self.n_chunks_skipped_low_info += 1
                work.low_info_skips += 1
                self.skipped_low_info_chunks.append(
                    {"session_id": sid, "chunk_id": chunk_sha256, "reason": reason}
                )
                continue
            queue.jobs.append((work, work.attempted, chunk_text))
            work.attempted += 1
        work.remaining = work.attempted
        if work.attempted == 0:
            self.finalize(queue, work)

    def fill(self, queue: _ProviderQueue) -> None:
        while (
            queue.runner is not None
            and not queue.stop.is_set()
            and queue.inflight < queue.route["workers"]
        ):
            if not queue.jobs:
                if not queue.sessions:
                    return
                self.prepare(queue)
                continue
            work, idx, chunk_text = queue.jobs.popleft()
            future = queue.executor.submit(_run_chunk, queue, work, idx, chunk_text, self.prompt_tpl)
            self.futures[future] = (queue, work, idx)
            queue.inflight += 1

    def collect(self, future) -> None:
        queue, work, idx = self.futures.pop(future)
        queue.inflight -= 1
        status, value = future.result()
        work.remaining -= 1
        if status == "ok":
            work.results[idx] = value
        elif status == "skipped":
            work.abandoned = True
        else:
            work.errors.append((idx, value))
            if isinstance(value, AccountLimitError):
                queue.stop.set()
                if queue.share.outage is None:
                    queue.share.outage = value.reason
            kept = deque(job for job in queue.jobs if job[0] is not work)
            work.remaining -= len(queue.jobs) - len(kept)
            queue.jobs = kept
        if work.remaining == 0:
            self.finalize(queue, work)

    def finalize(self, queue: _ProviderQueue, work: _SessionWork) -> None:
        conn = self.conn
        if work.errors:
            errors = sorted(work.errors, key=lambda item: item[0])
            for _idx, error in errors:
                record = getattr(error, "_chunk_failure", None)
                if record is not None:
                    key = (record[0], record[1])
                    if key not in self.fingerprints_counted:
                        self.fingerprints_counted.add(key)
                        _upsert_chunk_failure(conn, record, self.now)
            conn.commit()
            self.failures.append(f"{work.sid}: {errors[0][1]}")
            if all(_chunk_failure_reason(err) in OUTAGE_REASONS for _i, err in errors):
                self.outage_failure_entries += 1
            self.n_failed += 1
            queue.failed += 1
            return
        if work.abandoned:
            return
        if work.attempted == 0 and work.disabled_skips:
            self.sessions_blocked_disabled += 1
            self.failures.append(
                f"{work.sid}: disabled chunks require review; session remains pending"
            )
            return
        cur = conn.cursor()
        notes: list[str] = []
        session_facts = 0
        for idx in sorted(work.results):
            facts, note, model_used = work.results[idx]
            if note:
                notes.append(note)
            for fct in facts:
                if not isinstance(fct, dict):
                    self.failures.append(
                        f"{work.sid}: skipped non-object fact ({type(fct).__name__})"
                    )
                    continue
                kind = fct.get("kind")
                text = (fct.get("text") or "").strip()
                if kind not in VALID_KINDS or not text:
                    continue
                entities = fct.get("entities") or []
                cur.execute(
                    "INSERT INTO candidates(session_id, kind, text, norm_key, "
                    "index_keys, entities, extracted_at, status, "
                    "anchor, spo_key, expires_on, distill_provider, distill_model) "
                    "VALUES(?,?,?,?,?,?,?, 'pending', ?,?,?,?,?)",
                    (
                        work.sid,
                        kind,
                        text,
                        norm_key(text),
                        index_keys(text, entities),
                        json.dumps(entities, ensure_ascii=False),
                        self.now,
                        clean_anchor(fct.get("anchor")),
                        clean_spo_key(fct.get("spo")),
                        clean_expires_on(fct.get("expires_on")),
                        queue.route["runner"],
                        model_used,
                    ),
                )
                session_facts += 1
        self.n_sessions += 1
        queue.stamped += 1
        if session_facts:
            self.sessions_with_facts += 1
        elif work.attempted == 0 and work.low_info_skips > 0:
            self.sessions_all_chunks_low_info += 1
            self.sessions_all_chunks_low_info_ids.append(work.sid)
        else:
            self.sessions_zero_fact += 1
            self.zero_fact_cohort.append(work.sid)
        summary = " ".join(notes)[:400] if notes else None
        cur.execute(
            "UPDATE sessions SET summary=?, distilled_at=? WHERE id=?",
            (summary, self.now, work.sid),
        )
        conn.commit()

    def drive(self, queues: list[_ProviderQueue]) -> None:
        try:
            for queue in queues:
                if queue.runner is not None and queue.sessions:
                    queue.executor = ThreadPoolExecutor(
                        max_workers=queue.route["workers"],
                        thread_name_prefix=f"distill-{queue.provider}",
                    )
            while True:
                for queue in queues:
                    self.fill(queue)
                if not self.futures:
                    break
                done, _pending = wait(list(self.futures), return_when=FIRST_COMPLETED)
                for future in done:
                    self.collect(future)
        finally:
            for queue in queues:
                if queue.executor is not None:
                    queue.executor.shutdown(wait=True, cancel_futures=True)


def run(
    db_path: str | Path,
    *,
    runner=None,
    model: str | None = None,
    now: str | None = None,
    cap: int = CAP,
    low_info_compression_floor: float | None = None,
    quota_fallback_model: str | None = None,
    routing=None,
    runners: dict | None = None,
) -> dict:
    """Distill one batch of sessions and run the deterministic resolver."""
    if routing is None:
        routes = load_routing()
    elif isinstance(routing, (str, Path)):
        routes = load_routing(routing)
    else:
        routes = validate_routing(routing)
    routes = apply_model_override(routes, model)

    registry = dict(RUNNERS)
    if runners:
        registry.update(runners)
    if runner is not None:
        registry["claude"] = runner

    now = now or _now_iso()
    compression_floor = (
        chunker.COMPRESSION_RATIO_FLOOR_DEFAULT
        if low_info_compression_floor is None
        else low_info_compression_floor
    )

    conn = schema.connect(db_path)
    try:
        schema.create_schema(conn)
        prompt_tpl = load_prompt()
        state = _DistillRun(conn, prompt_tpl, now, compression_floor)

        selected = sessions_to_distill(conn, cap)
        providers = _session_providers(conn, [sid for sid, _ in selected])
        partition: dict[str, list] = {}
        for sid, started in selected:
            partition.setdefault(providers.get(sid, "claude"), []).append((sid, started))

        order = list(routes) + sorted(p for p in partition if p not in routes)
        queues: list[_ProviderQueue] = []
        shares: dict[str, _RunnerShare] = {}
        for provider in order:
            route = routes.get(provider)
            share = None
            if route is not None and route["runner"] in registry:
                rname = route["runner"]
                share = shares.get(rname)
                if share is None:
                    share = shares[rname] = _RunnerShare(
                        QuotaFallbackRunner(
                            registry[rname],
                            route["model"],
                            quota_fallback_model if rname == "claude" else None,
                        )
                    )
            queues.append(_ProviderQueue(provider, route, share, partition.get(provider, [])))

        state.drive(queues)

        zero_fact_tripwire = (
            state.sessions_zero_fact >= 5
            and state.sessions_zero_fact
            > 0.5 * (state.sessions_with_facts + state.sessions_zero_fact)
        )
        failures = state.failures
        if zero_fact_tripwire:
            failures.append(
                f"zero_fact_tripwire: {state.sessions_zero_fact} of "
                f"{state.sessions_with_facts + state.sessions_zero_fact} stamped sessions "
                f"produced zero facts; cohort: {', '.join(state.zero_fact_cohort)}"
            )

        res = resolver.resolve(conn, now=now)
        if res.get("queue_alert"):
            failures.append(res["queue_alert"])
        undistilled = conn.execute(
            f"SELECT COUNT(*) FROM sessions s WHERE distilled_at IS NULL AND {HAS_CONTENT}"
        ).fetchone()[0]
    finally:
        conn.close()

    by_provider = {}
    for queue in queues:
        route = queue.route or {}
        rfn = queue.runner
        by_provider[queue.provider] = {
            "runner": route.get("runner"),
            "cross_route": bool(route.get("cross_route", False)),
            "runner_missing": rfn is None,
            "sessions": queue.stamped,
            "sessions_failed": queue.failed,
            "chunks": queue.chunks,
            "model_calls": queue.model_calls,
            "effective_model": (
                rfn.effective_model if rfn and rfn.fallback_used else route.get("model")
            ),
            "account_outage": queue.outage,
            "pending": queue.selected - queue.stamped,
        }

    account_outage = next((q.outage for q in queues if q.outage), None)
    lead = next((q for q in queues if q.provider == "claude" and q.runner), None) or next(
        (q for q in queues if q.runner), None
    )
    model_calls_completed = sum(q.calls_completed for q in queues)
    partial = (
        bool(account_outage)
        and len(failures) == state.outage_failure_entries
        and model_calls_completed > 0
    )
    return {
        "sessions": state.n_sessions,
        "sessions_failed": state.n_failed,
        "chunks": state.n_chunks,
        "failures": failures,
        "undistilled": undistilled,
        "account_outage": account_outage,
        "partial": partial,
        "effective_model": (
            by_provider[lead.provider]["effective_model"]
            if lead
            else model or routes.get("claude", {}).get("model")
        ),
        "quota_fallback_used": any(s.runner.fallback_used for s in shares.values()),
        "model_calls": sum(s.runner.model_calls for s in shares.values()),
        "model_calls_completed": model_calls_completed,
        "by_provider": by_provider,
        "sessions_blocked_disabled": state.sessions_blocked_disabled,
        "chunks_skipped_disabled": state.n_chunks_skipped_disabled,
        "disabled_chunks": state.disabled_chunks,
        "skipped_low_info": {
            "count": state.n_chunks_skipped_low_info,
            "chunks": state.skipped_low_info_chunks,
        },
        "sessions_all_chunks_low_info": state.sessions_all_chunks_low_info,
        "zero_activity": bool(state.n_sessions == 0 and undistilled > 0),
        "sessions_with_facts": state.sessions_with_facts,
        "sessions_zero_fact": state.sessions_zero_fact,
        "zero_fact_tripwire": zero_fact_tripwire,
        "resolve": res,
    }


def _positive_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid int value: {raw!r}") from exc
    if val < 1:
        raise argparse.ArgumentTypeError("value must be >= 1")
    return val


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="second-mind-distill",
        description="Distill ingested transcripts into structured SQLite facts and entities.",
    )
    ap.add_argument(
        "--db",
        default=None,
        help="SQLite database path (default: $SECOND_MIND_HOME/second-mind.db)",
    )
    ap.add_argument("--model", default=None, help="Override distiller model name (e.g. sonnet)")
    ap.add_argument(
        "--quota-fallback-model",
        default=None,
        help="Fallback model on quota refusal",
    )
    ap.add_argument("--cap", type=_positive_int, default=CAP, help="Max sessions per run")
    ap.add_argument("--routing", default=None, help="Custom routing JSON path")
    ap.add_argument(
        "--low-info-compression-floor",
        type=float,
        default=None,
        help="Compression ratio floor for low-info skip (0 disables)",
    )
    args = ap.parse_args(argv)
    db = paths.db_path(args.db)
    try:
        summary = run(
            db,
            model=args.model,
            cap=args.cap,
            low_info_compression_floor=args.low_info_compression_floor,
            quota_fallback_model=args.quota_fallback_model,
            routing=args.routing,
        )
    except RoutingError as exc:
        print(f"second-mind-distill: routing error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    return 0 if (not summary["failures"] or summary["partial"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
