"""Analyze XNIMBUS chat JSONL logs and SQLite conversation history for iterative improvement."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import statistics
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_SHORT_MAX_WORDS = 5
_MEDIUM_MAX_WORDS = 29
_TOP_N = 15
_SLOWEST_N = 5
_EXCERPT_CHARS = 140
_P95_FRACTION = 0.95
_HIGH_CLARIFICATION_RATE = 0.15

_ANSWERED_STATUSES = frozenset({"verified", "partial", "fallback"})
_VERIFIED_STATUSES = frozenset({"verified", "partial"})
_ISSUE_STATUSES = frozenset({"fallback", "abstained", "rejected", "blocked", "unavailable"})


def _classify_length(message: str) -> str:
    words = len(message.split())
    if words <= _SHORT_MAX_WORDS:
        return "short"
    if words <= _MEDIUM_MAX_WORDS:
        return "medium"
    return "long"


def load_jsonl_records(paths: Sequence[Path]) -> tuple[list[dict[str, Any]], int]:
    """Read UTF-8 JSONL files into normalized dictionaries, counting malformed lines."""
    records: list[dict[str, Any]] = []
    skipped = 0
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"JSONL log file not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError:
                    skipped += 1
                    continue
                if isinstance(parsed, dict):
                    parsed.setdefault("event", "chat_turn")
                    records.append(parsed)
                else:
                    skipped += 1
    return records, skipped


def _parse_json_column(raw: object) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None
    return None


def _sqlite_row_to_record(assistant_row: sqlite3.Row, user_row: sqlite3.Row | None) -> dict[str, Any]:
    raw_message = str(user_row["content"]) if user_row is not None else ""
    payload = _parse_json_column(assistant_row["model_answer_json"])
    payload_dict = payload if isinstance(payload, dict) else {}
    audit = payload_dict.get("audit")
    audit_dict = audit if isinstance(audit, dict) else {}
    attempts = payload_dict.get("attempts")
    raw_model_answers = attempts if isinstance(attempts, list) else []

    typos = audit_dict.get("typo_corrections")
    resolutions = audit_dict.get("objective_resolutions")
    ambiguities = audit_dict.get("ambiguities")
    verifier_reasons = audit_dict.get("verifier_reasons")
    cited = audit_dict.get("cited_evidence_ids")
    token_usage = audit_dict.get("token_usage")
    intent_tokens = audit_dict.get("intent_check_token_usage")
    status = str(assistant_row["verification_status"] or "unknown")
    reason = assistant_row["rejection_reason"]

    return {
        "schema_version": 1,
        "event": "chat_turn",
        "timestamp": str(assistant_row["created_at"] or ""),
        "conversation_id": assistant_row["conversation_id"],
        "user_id": assistant_row["user_id"],
        "session_id": assistant_row["session_id"],
        "problem_id": assistant_row["problem_id"],
        "state_id": assistant_row["state_id"],
        "solution_index": assistant_row["solution_index"],
        "raw_message": raw_message,
        "normalized_message": audit_dict.get("normalized_message"),
        "message_word_count": len(raw_message.split()),
        "message_length_bucket": _classify_length(raw_message),
        "typo_corrections": typos if isinstance(typos, list) else [],
        "objective_resolutions": resolutions if isinstance(resolutions, list) else [],
        "ambiguities": ambiguities if isinstance(ambiguities, list) else [],
        "intent": assistant_row["intent"],
        "intent_label": audit_dict.get("intent_label"),
        "intent_check_error": audit_dict.get("intent_check_error"),
        "status": status,
        "verified": status == "verified",
        "reason": str(reason) if reason is not None else None,
        "provider_error": status == "provider_error",
        "use_model": bool(audit_dict.get("use_model", True)),
        "cloud_consent": bool(audit_dict.get("cloud_consent", False)),
        "model_profile_id": assistant_row["model_profile_id"],
        "provider": audit_dict.get("provider"),
        "model_id": audit_dict.get("model_id"),
        "prompt_version": audit_dict.get("prompt_version") or "unknown",
        "explanation_mode": audit_dict.get("explanation_mode"),
        "fact_sheet_hash": audit_dict.get("fact_sheet_hash"),
        "attempts": audit_dict.get("generation_attempts") or len(raw_model_answers),
        "verifier_reasons": verifier_reasons if isinstance(verifier_reasons, list) else [],
        "cited_evidence_ids": cited if isinstance(cited, list) else [],
        "has_draft_move": bool(audit_dict.get("has_draft_move", False)),
        "draft_move_tier": audit_dict.get("draft_move_tier"),
        "needs_clarification": bool(audit_dict.get("needs_clarification", reason == "ambiguous_objective_reference")),
        "displayed_answer": str(assistant_row["content"] or ""),
        "raw_model_answers": raw_model_answers,
        "latency_ms": audit_dict.get("latency_ms"),
        "total_turn_ms": audit_dict.get("total_turn_ms"),
        "token_usage": token_usage if isinstance(token_usage, dict) else {},
        "intent_check_token_usage": intent_tokens if isinstance(intent_tokens, dict) else {},
    }


def load_sqlite_records(db_paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Read paired user/assistant chat turns from DESDEO SQLite databases."""
    records: list[dict[str, Any]] = []
    query = """
        SELECT
            m.id,
            m.conversation_id,
            m.role,
            m.content,
            m.state_id,
            m.solution_index,
            m.verification_status,
            m.intent,
            m.rejection_reason,
            m.model_profile_id,
            m.model_answer_json,
            m.created_at,
            c.user_id,
            c.problem_id,
            c.session_id
        FROM chat_messages AS m
        JOIN chat_conversations AS c ON c.id = m.conversation_id
        ORDER BY m.conversation_id ASC, m.id ASC
    """
    for db_path in db_paths:
        if not db_path.exists():
            raise FileNotFoundError(f"SQLite database not found: {db_path}")
        uri = f"file:{db_path.resolve()}?mode=ro"
        with sqlite3.connect(uri, uri=True) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query).fetchall()
        last_user_by_conv: dict[int, sqlite3.Row] = {}
        for row in rows:
            conv_id = int(row["conversation_id"])
            if row["role"] == "user":
                last_user_by_conv[conv_id] = row
            elif row["role"] == "assistant":
                records.append(_sqlite_row_to_record(row, last_user_by_conv.pop(conv_id, None)))
    return records


def filter_records(
    records: Sequence[dict[str, Any]],
    *,
    model: str | None = None,
    status: str | None = None,
    intent: str | None = None,
    since: str | None = None,
) -> list[dict[str, Any]]:
    """Filter log records by model substring, exact status/intent, and ISO timestamp."""
    needle = model.casefold() if model else None
    out: list[dict[str, Any]] = []
    for rec in records:
        if needle is not None:
            model_text = str(rec.get("model_id") or rec.get("model_profile_id") or "").casefold()
            if needle not in model_text:
                continue
        if status is not None and rec.get("status") != status:
            continue
        if intent is not None and rec.get("intent") != intent:
            continue
        if since is not None and str(rec.get("timestamp") or "") < since:
            continue
        out.append(rec)
    return out


def _latency_stats(values: Sequence[int]) -> dict[str, int | float | None]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "max": None}
    ordered = sorted(values)
    p95_idx = min(len(ordered) - 1, max(0, math.ceil(_P95_FRACTION * len(ordered)) - 1))
    return {
        "count": len(ordered),
        "mean": round(statistics.fmean(ordered), 1),
        "p50": round(statistics.median(ordered), 1),
        "p95": ordered[p95_idx],
        "max": ordered[-1],
    }


def _token_totals(turns: Sequence[dict[str, Any]]) -> dict[str, int]:
    totals = Counter({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
    for turn in turns:
        for field in ("token_usage", "intent_check_token_usage"):
            usage = turn.get(field)
            if not isinstance(usage, dict):
                continue
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                val = usage.get(key)
                if isinstance(val, int):
                    totals[key] += val
    return dict(totals)


def _model_excerpt(raw_answers: object) -> str:
    if not isinstance(raw_answers, list) or not raw_answers:
        return ""
    last = raw_answers[-1]
    text = str(last.get("answer") or "") if isinstance(last, dict) else str(last)
    flat = " ".join(text.split())
    if len(flat) <= _EXCERPT_CHARS:
        return flat
    return flat[: _EXCERPT_CHARS - 3] + "..."


def _collect_rates(turns: Sequence[dict[str, Any]], errors: Sequence[dict[str, Any]]) -> dict[str, Any]:
    total = len(turns)
    div = total or 1
    answered = sum(1 for t in turns if t.get("status") in _ANSWERED_STATUSES)
    verified = sum(1 for t in turns if t.get("status") in _VERIFIED_STATUSES)
    fallback = sum(1 for t in turns if t.get("status") == "fallback")
    abstained = sum(1 for t in turns if t.get("status") == "abstained")
    blocked = sum(1 for t in turns if t.get("status") == "blocked")
    provider_errors = sum(1 for t in turns if t.get("provider_error"))
    clarifications = sum(1 for t in turns if t.get("needs_clarification"))
    draft_moves = sum(1 for t in turns if t.get("has_draft_move"))
    return {
        "total_turns": total,
        "error_events": len(errors),
        "unique_conversations": len({t.get("conversation_id") for t in turns if t.get("conversation_id") is not None}),
        "unique_problems": len({t.get("problem_id") for t in turns if t.get("problem_id") is not None}),
        "answered_count": answered,
        "answered_rate": answered / div if total else 0.0,
        "verified_count": verified,
        "verified_rate": verified / div if total else 0.0,
        "fallback_count": fallback,
        "fallback_rate": fallback / div if total else 0.0,
        "abstained_count": abstained,
        "abstained_rate": abstained / div if total else 0.0,
        "blocked_count": blocked,
        "blocked_rate": blocked / div if total else 0.0,
        "provider_error_count": provider_errors,
        "clarification_count": clarifications,
        "clarification_rate": clarifications / div if total else 0.0,
        "draft_move_count": draft_moves,
        "draft_move_rate": draft_moves / div if total else 0.0,
    }


def _collect_diagnostics(
    turns: Sequence[dict[str, Any]],
    limit_examples: int,
) -> dict[str, Any]:
    verifier_reason_counts: Counter[str] = Counter()
    verifier_examples: list[dict[str, Any]] = []
    fallback_reasons: Counter[str] = Counter()
    fallback_examples: list[dict[str, Any]] = []
    typo_counts: Counter[str] = Counter()
    alias_counts: Counter[str] = Counter()
    ambiguity_counts: Counter[str] = Counter()

    for turn in turns:
        reasons = [str(r) for r in (turn.get("verifier_reasons") or []) if r]
        for reason in reasons:
            verifier_reason_counts[reason] += 1
        if reasons and len(verifier_examples) < limit_examples:
            verifier_examples.append(
                {
                    "raw_message": turn.get("raw_message", ""),
                    "normalized_message": turn.get("normalized_message") or "",
                    "status": turn.get("status", ""),
                    "verifier_reasons": reasons,
                    "raw_model_excerpt": _model_excerpt(turn.get("raw_model_answers")),
                    "displayed_answer": turn.get("displayed_answer", ""),
                }
            )
        if turn.get("status") in {"fallback", "abstained", "rejected"}:
            reason_key = str(turn.get("reason") or "unspecified")
            fallback_reasons[reason_key] += 1
            if len(fallback_examples) < limit_examples:
                fallback_examples.append(
                    {
                        "raw_message": turn.get("raw_message", ""),
                        "intent": turn.get("intent") or "-",
                        "status": turn.get("status", ""),
                        "reason": reason_key,
                    }
                )
        for pair in turn.get("typo_corrections") or []:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:  # noqa: PLR2004
                typo_counts[f"{pair[0]} -> {pair[1]}"] += 1
        for res in turn.get("objective_resolutions") or []:
            if isinstance(res, dict) and res.get("raw") and res.get("canonical"):
                alias_counts[f"{res['raw']} -> {res['canonical']}"] += 1
        for phrase in turn.get("ambiguities") or []:
            ambiguity_counts[str(phrase)] += 1

    return {
        "turns_with_verifier_rejections": sum(1 for t in turns if t.get("verifier_reasons")),
        "top_verifier_reasons": verifier_reason_counts.most_common(_TOP_N),
        "verifier_examples": verifier_examples,
        "fallback_abstention_reasons": fallback_reasons.most_common(_TOP_N),
        "fallback_examples": fallback_examples,
        "top_typos": typo_counts.most_common(_TOP_N),
        "top_aliases": alias_counts.most_common(_TOP_N),
        "top_ambiguities": ambiguity_counts.most_common(_TOP_N),
    }


def _suggestions(metrics: dict[str, Any], diagnostics: dict[str, Any], error_count: int) -> list[str]:
    notes: list[str] = []
    if metrics["total_turns"] == 0 and error_count == 0:
        return ["No chat turns matched the current filter criteria."]
    top_ver = diagnostics["top_verifier_reasons"]
    if top_ver:
        reason, count = top_ver[0]
        notes.append(f"Top verifier rejection ({count}x): {reason}")
    top_fb = diagnostics["fallback_abstention_reasons"]
    if top_fb:
        reason, count = top_fb[0]
        notes.append(f"Most frequent fallback/abstention reason ({count}x): {reason}")
    if metrics["clarification_rate"] > _HIGH_CLARIFICATION_RATE:
        notes.append(
            f"High ambiguity clarification rate ({metrics['clarification_rate']:.0%}): "
            "review top ambiguous phrases to improve objective hints or UI labels."
        )
    if metrics["provider_error_count"] > 0 or error_count > 0:
        notes.append(
            f"Recorded {metrics['provider_error_count']} provider error(s) and {error_count} HTTP error event(s)."
        )
    if not notes:
        notes.append("No verifier rejections, fallbacks, or errors observed in the selected turns.")
    return notes


def summarize_records(records: Sequence[dict[str, Any]], *, limit_examples: int = 10) -> dict[str, Any]:
    """Compute counts, rates, verifier/fallback diagnostics, latency, and suggestions."""
    turns = [r for r in records if r.get("event") != "chat_error"]
    errors = [r for r in records if r.get("event") == "chat_error"]
    metrics = _collect_rates(turns, errors)
    diagnostics = _collect_diagnostics(turns, limit_examples)

    by_status = Counter(str(t.get("status") or "unknown") for t in turns)
    by_intent = Counter(str(t.get("intent") or "unknown") for t in turns)
    by_model = Counter(str(t.get("model_id") or t.get("model_profile_id") or "none") for t in turns)
    by_prompt = Counter(str(t.get("prompt_version") or "unknown") for t in turns)
    by_mode = Counter(str(t.get("explanation_mode") or "unknown") for t in turns)
    by_length = Counter(
        str(t.get("message_length_bucket") or _classify_length(str(t.get("raw_message") or ""))) for t in turns
    )
    by_tier = Counter(str(t["draft_move_tier"]) for t in turns if t.get("draft_move_tier"))

    model_latencies = [int(t["latency_ms"]) for t in turns if isinstance(t.get("latency_ms"), int)]
    turn_latencies = [int(t["total_turn_ms"]) for t in turns if isinstance(t.get("total_turn_ms"), int)]
    slowest_turns = sorted(
        (t for t in turns if isinstance(t.get("total_turn_ms") or t.get("latency_ms"), int)),
        key=lambda t: int(t.get("total_turn_ms") or t.get("latency_ms") or 0),
        reverse=True,
    )[:_SLOWEST_N]

    return {
        "metrics": metrics,
        "distributions": {
            "status": by_status.most_common(),
            "intent": by_intent.most_common(),
            "model": by_model.most_common(),
            "prompt_version": by_prompt.most_common(),
            "explanation_mode": by_mode.most_common(),
            "length_bucket": by_length.most_common(),
            "draft_move_tier": by_tier.most_common(),
        },
        "diagnostics": diagnostics,
        "latency": {
            "model_ms": _latency_stats(model_latencies),
            "turn_ms": _latency_stats(turn_latencies),
            "slowest": [
                {
                    "ms": int(t.get("total_turn_ms") or t.get("latency_ms") or 0),
                    "status": t.get("status", ""),
                    "model": t.get("model_id") or t.get("model_profile_id") or "none",
                    "raw_message": t.get("raw_message", ""),
                }
                for t in slowest_turns
            ],
        },
        "tokens": _token_totals(turns),
        "errors": [
            {
                "timestamp": e.get("timestamp", ""),
                "http_status": e.get("http_status"),
                "error_detail": e.get("error_detail") or "",
                "raw_message": e.get("raw_message") or "",
            }
            for e in errors[:limit_examples]
        ],
        "suggestions": _suggestions(metrics, diagnostics, len(errors)),
    }


def _escape_cell(value: object) -> str:
    return " ".join(str(value).split()).replace("|", "\\|")


def _counter_table(title: str, counts: Sequence[tuple[str, int]], total: int, label: str) -> list[str]:
    if not counts:
        return []
    lines = [f"### {title}", "", f"| {label} | Count | Share |", "| --- | ---: | ---: |"]
    div = total or 1
    for name, count in counts:
        lines.append(f"| {_escape_cell(name)} | {count} | {count / div:.1%} |")
    lines.append("")
    return lines


def _append_diagnostics_sections(lines: list[str], summary: dict[str, Any]) -> None:
    diag = summary["diagnostics"]
    total = summary["metrics"]["total_turns"]
    lines.append("## Verifier & Fallback Diagnostics\n")
    lines.append(f"- Turns with verifier rejections/warnings: **{diag['turns_with_verifier_rejections']}**")
    lines.append("")
    lines.extend(_counter_table("Top verifier rejection reasons", diag["top_verifier_reasons"], total, "Reason"))
    if diag["verifier_examples"]:
        lines.append("### Verifier rejection examples\n")
        for ex in diag["verifier_examples"]:
            lines.append(
                f"- **[{ex['status']}]** `{_escape_cell(ex['raw_message'])}` "
                f"-> reasons: `{', '.join(ex['verifier_reasons'])}`"
            )
            if ex["raw_model_excerpt"]:
                lines.append(f"  - Model excerpt: `{_escape_cell(ex['raw_model_excerpt'])}`")
        lines.append("")

    lines.extend(_counter_table("Fallback & abstention reasons", diag["fallback_abstention_reasons"], total, "Reason"))
    if diag["fallback_examples"]:
        lines.append("### Fallback & abstention examples\n")
        for ex in diag["fallback_examples"]:
            lines.append(
                f"- **[{ex['status']} / {ex['intent']}]** (`{ex['reason']}`): `{_escape_cell(ex['raw_message'])}`"
            )
        lines.append("")

    lines.extend(_counter_table("Top typo corrections", diag["top_typos"], total, "Correction"))
    lines.extend(_counter_table("Top objective alias resolutions", diag["top_aliases"], total, "Alias"))
    lines.extend(_counter_table("Top ambiguous phrases", diag["top_ambiguities"], total, "Phrase"))


def render_markdown_report(summary: dict[str, Any], *, skipped_lines: int = 0) -> str:
    """Render a human-readable Markdown analysis report from ``summarize_records``."""
    m = summary["metrics"]
    dist = summary["distributions"]
    lat = summary["latency"]
    tok = summary["tokens"]
    total = m["total_turns"]

    lines = ["# XNIMBUS Chat Log Analysis\n"]
    lines.append("## Summary\n")
    lines.append(f"- Total chat turns: **{total}** (HTTP error events: **{m['error_events']}**)")
    if skipped_lines:
        lines.append(f"- Skipped malformed JSONL lines: **{skipped_lines}**")
    lines.append(
        f"- Unique conversations: **{m['unique_conversations']}** | Unique problems: **{m['unique_problems']}**"
    )
    lines.append(
        f"- Answered rate (`verified`/`partial`/`fallback`): "
        f"**{m['answered_rate']:.1%}** ({m['answered_count']}/{total})"
    )
    lines.append(
        f"- Verified LLM rate (`verified`/`partial`): **{m['verified_rate']:.1%}** ({m['verified_count']}/{total})"
    )
    lines.append(
        f"- Fallback: **{m['fallback_rate']:.1%}** ({m['fallback_count']}) | "
        f"Abstained: **{m['abstained_rate']:.1%}** ({m['abstained_count']}) | "
        f"Action guidance (`blocked`): **{m['blocked_rate']:.1%}** ({m['blocked_count']})"
    )
    lines.append(
        f"- Draft Move attachments: **{m['draft_move_count']}** ({m['draft_move_rate']:.1%}) | "
        f"Clarifications: **{m['clarification_count']}** ({m['clarification_rate']:.1%})"
    )
    lines.append("")

    lines.append("## Improvement Focus\n")
    for note in summary["suggestions"]:
        lines.append(f"- {note}")
    lines.append("")

    lines.append("## Distributions\n")
    lines.extend(_counter_table("By status", dist["status"], total, "Status"))
    lines.extend(_counter_table("By intent", dist["intent"], total, "Intent"))
    lines.extend(_counter_table("By model", dist["model"], total, "Model"))
    lines.extend(_counter_table("By prompt version", dist["prompt_version"], total, "Prompt version"))
    lines.extend(_counter_table("By explanation mode", dist["explanation_mode"], total, "Mode"))
    lines.extend(_counter_table("By message length", dist["length_bucket"], total, "Length bucket"))
    lines.extend(_counter_table("By Draft Move locality tier", dist["draft_move_tier"], total, "Locality tier"))

    _append_diagnostics_sections(lines, summary)

    lines.append("## Latency & Tokens\n")
    for label, stats in (("Model latency (ms)", lat["model_ms"]), ("Total turn latency (ms)", lat["turn_ms"])):
        if stats["count"]:
            lines.append(
                f"- {label}: count={stats['count']}, mean={stats['mean']}, "
                f"p50={stats['p50']}, p95={stats['p95']}, max={stats['max']}"
            )
    lines.append(
        f"- Token totals: prompt={tok['prompt_tokens']}, "
        f"completion={tok['completion_tokens']}, total={tok['total_tokens']}"
    )
    lines.append("")
    if lat["slowest"]:
        lines.append("### Slowest turns\n")
        for item in lat["slowest"]:
            lines.append(
                f"- **{item['ms']} ms** [{item['status']}] (`{item['model']}`): `{_escape_cell(item['raw_message'])}`"
            )
        lines.append("")

    if summary["errors"]:
        lines.append("## HTTP Error Events\n")
        for err in summary["errors"]:
            lines.append(
                f"- HTTP **{err['http_status']}** (`{_escape_cell(err['error_detail'])}`): "
                f"`{_escape_cell(err['raw_message'])}`"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def export_review_cases(records: Sequence[dict[str, Any]], *, include_all: bool = False) -> list[dict[str, Any]]:
    """Extract deduplicated turns for human review and question-bank expansion."""
    seen: set[tuple[str, str, str]] = set()
    exported: list[dict[str, Any]] = []
    for rec in records:
        if rec.get("event") == "chat_error":
            continue
        status = str(rec.get("status") or "")
        reason = str(rec.get("reason") or "")
        is_interesting = (
            status in _ISSUE_STATUSES
            or bool(rec.get("verifier_reasons"))
            or bool(rec.get("provider_error"))
            or bool(rec.get("needs_clarification"))
        )
        if not include_all and not is_interesting:
            continue
        question = str(rec.get("raw_message") or "").strip()
        if not question:
            continue
        dedup_key = (question.casefold(), status, reason)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        exported.append(
            {
                "question": question,
                "normalized_message": rec.get("normalized_message"),
                "length_bucket": rec.get("message_length_bucket") or _classify_length(question),
                "observed_intent": rec.get("intent"),
                "observed_status": status,
                "observed_reason": rec.get("reason"),
                "verifier_reasons": rec.get("verifier_reasons") or [],
                "raw_model_answers": rec.get("raw_model_answers") or [],
                "displayed_answer": rec.get("displayed_answer") or "",
                "model_id": rec.get("model_id") or rec.get("model_profile_id"),
                "prompt_version": rec.get("prompt_version"),
                "conversation_id": rec.get("conversation_id"),
                "timestamp": rec.get("timestamp"),
            }
        )
    return exported


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze XNIMBUS chat JSONL logs and/or SQLite chat tables.",
    )
    parser.add_argument("--jsonl", nargs="+", type=Path, default=[], help="JSONL log file path(s).")
    parser.add_argument("--db", nargs="+", type=Path, default=[], help="DESDEO SQLite database path(s).")
    parser.add_argument("--model", default=None, help="Filter by substring in model_id/model_profile_id.")
    parser.add_argument("--status", default=None, help="Filter by exact status (verified, fallback, blocked, ...).")
    parser.add_argument("--intent", default=None, help="Filter by exact intent (explanation, comparison, ...).")
    parser.add_argument("--since", default=None, help="Include records with ISO timestamp >= VALUE.")
    parser.add_argument("--limit-examples", type=int, default=10, help="Max example entries per diagnostic list.")
    parser.add_argument("--out", type=Path, default=None, help="Write Markdown report to this file instead of stdout.")
    parser.add_argument("--export-cases", type=Path, default=None, help="Export review candidates as JSON.")
    parser.add_argument(
        "--export-all",
        action="store_true",
        help="Include all turns (not only fallbacks/rejections/clarifications) in --export-cases.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for inspecting XNIMBUS chat logs."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    jsonl_paths = list(args.jsonl)
    db_paths = list(args.db)
    if not jsonl_paths and not db_paths:
        default_log = Path("logs/xnimbus_chat.jsonl")
        if default_log.exists():
            jsonl_paths = [default_log]
        else:
            print(
                "No --jsonl or --db path given and default logs/xnimbus_chat.jsonl does not exist.",
                file=sys.stderr,
            )
            return 2

    records, skipped = load_jsonl_records(jsonl_paths)
    if db_paths:
        records.extend(load_sqlite_records(db_paths))
    filtered = filter_records(
        records,
        model=args.model,
        status=args.status,
        intent=args.intent,
        since=args.since,
    )
    summary = summarize_records(filtered, limit_examples=args.limit_examples)
    report = render_markdown_report(summary, skipped_lines=skipped)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
    else:
        print(report, end="")

    if args.export_cases is not None:
        cases = export_review_cases(filtered, include_all=args.export_all)
        args.export_cases.parent.mkdir(parents=True, exist_ok=True)
        args.export_cases.write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
