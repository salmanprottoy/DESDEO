"""Structured JSONL and Python logging for XNIMBUS conversational turns.

Captures every live, demo, and experiment chat turn (plus HTTP-level chat errors)
with preprocessing diagnostics, model/provider provenance, verifier rejections, raw
model candidates, latency, and token usage so the assistant can be inspected and
improved systematically without exposing credentials or breaking responses.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Any, Literal

from pydantic import BaseModel, Field

from desdeo.api.grounded_chat import PROMPT_VERSION, ChatOutcome, ModelProfile

CHAT_LOG_ENV = "XNIMBUS_CHAT_LOG_PATH"
CHAT_LOG_LEVEL_ENV = "XNIMBUS_CHAT_LOG_LEVEL"
DEFAULT_CHAT_LOG_PATH = Path("logs/xnimbus_chat.jsonl")

_DISABLE_VALUES = frozenset({"", "0", "off", "false", "none"})
_SHORT_MAX_WORDS = 5
_MEDIUM_MAX_WORDS = 29
_PREVIEW_CHARS = 80
_WARNING_STATUSES = frozenset({"fallback", "abstained", "rejected", "unavailable"})

LOGGER = logging.getLogger("desdeo.xnimbus.chat")
_LOG_LOCK = Lock()

_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]+", re.IGNORECASE)
_TOKEN_PREFIX_RE = re.compile(r"\b(?:sk|gsk|AIza)[A-Za-z0-9_-]{10,}\b")
_KV_SECRET_RE = re.compile(
    r"(?i)(api[_-]?key|token|authorization|password|secret)\s*([:=])\s*([^\s,;]+)",
)


def _configure_logger_level() -> None:
    level_name = os.environ.get(CHAT_LOG_LEVEL_ENV, "").strip().upper()
    if level_name and isinstance(getattr(logging, level_name, None), int):
        LOGGER.setLevel(getattr(logging, level_name))


_configure_logger_level()


def _redact_secrets(text: str | None) -> str | None:
    """Mask common credential shapes in diagnostic strings before logging."""
    if text is None:
        return None
    cleaned = _BEARER_RE.sub(r"\1[REDACTED]", text)
    cleaned = _TOKEN_PREFIX_RE.sub("[REDACTED_KEY]", cleaned)
    return _KV_SECRET_RE.sub(r"\1\2[REDACTED]", cleaned)


def configured_log_path() -> Path | None:
    """Resolve the JSONL log file path, disabling automatic disk writes under pytest."""
    raw = os.environ.get(CHAT_LOG_ENV)
    if raw is not None:
        stripped = raw.strip()
        if stripped.casefold() in _DISABLE_VALUES:
            return None
        return Path(stripped).expanduser()
    if "PYTEST_CURRENT_TEST" in os.environ:
        return None
    return DEFAULT_CHAT_LOG_PATH


def classify_message_length(message: str) -> Literal["short", "medium", "long"]:
    """Bucket a chat message into short (<=5w), medium (6-29w), or long (>=30w)."""
    words = len(message.split())
    if words <= _SHORT_MAX_WORDS:
        return "short"
    if words <= _MEDIUM_MAX_WORDS:
        return "medium"
    return "long"


@dataclass(frozen=True)
class ChatTurnScope:
    """Session, request, and provenance metadata supplied by the chat router."""

    conversation_id: int | None = None
    user_id: int | None = None
    session_id: int | None = None
    problem_id: int | None = None
    state_id: int | None = None
    solution_index: int | None = None
    history_turns: int = 0
    use_model: bool = True
    cloud_consent: bool = False
    model_profile_id: str | None = None
    explanation_mode: str | None = None
    fact_sheet_hash: str | None = None
    evidence_count: int = 0
    total_turn_ms: int | None = None
    participant_id: str | None = None
    study_condition: Literal["A", "B"] | None = None


class ChatTurnLogEntry(BaseModel):
    """Structured JSONL record representing one XNIMBUS chat turn or HTTP error."""

    schema_version: int = 1
    event: Literal["chat_turn", "chat_error"] = "chat_turn"
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())

    conversation_id: int | None = None
    user_id: int | None = None
    session_id: int | None = None
    problem_id: int | None = None
    state_id: int | None = None
    solution_index: int | None = None
    history_turns: int = 0

    raw_message: str
    normalized_message: str | None = None
    message_word_count: int = 0
    message_length_bucket: Literal["short", "medium", "long"] = "short"
    typo_corrections: list[list[str]] = Field(default_factory=list)
    objective_resolutions: list[dict[str, Any]] = Field(default_factory=list)
    ambiguities: list[str] = Field(default_factory=list)

    intent: str | None = None
    intent_label: str | None = None
    intent_check_error: str | None = None
    status: str
    verified: bool = False
    reason: str | None = None
    provider_error: bool = False

    use_model: bool = True
    cloud_consent: bool = False
    model_profile_id: str | None = None
    provider: str | None = None
    model_id: str | None = None
    deployment: str | None = None
    prompt_version: str = PROMPT_VERSION
    explanation_mode: str | None = None
    fact_sheet_hash: str | None = None
    evidence_count: int = 0

    attempts: int = 0
    verifier_reasons: list[str] = Field(default_factory=list)
    cited_evidence_ids: list[str] = Field(default_factory=list)
    claim_count: int = 0
    uncertainty: str | None = None
    has_draft_move: bool = False
    draft_move_tier: str | None = None
    has_data_table: bool = False
    needs_clarification: bool = False
    displayed_answer: str = ""
    follow_up_questions: list[str] = Field(default_factory=list)
    raw_model_answers: list[dict[str, Any]] = Field(default_factory=list)

    latency_ms: int | None = None
    total_turn_ms: int | None = None
    token_usage: dict[str, Any] = Field(default_factory=dict)
    intent_check_token_usage: dict[str, Any] = Field(default_factory=dict)
    http_status: int | None = None
    error_detail: str | None = None
    participant_id: str | None = None
    study_condition: Literal["A", "B"] | None = None


def build_turn_log_entry(
    *,
    raw_message: str,
    outcome: ChatOutcome,
    profile: ModelProfile | None = None,
    scope: ChatTurnScope | None = None,
) -> ChatTurnLogEntry:
    """Build a secret-free ``ChatTurnLogEntry`` from a completed ``ChatOutcome``."""
    meta = scope or ChatTurnScope()
    presentation = outcome.presentation
    draft_move = presentation.draft_move if presentation is not None else None
    verifier_reasons = [_redact_secrets(item) or item for item in outcome.verifier_reasons]
    return ChatTurnLogEntry(
        event="chat_turn",
        conversation_id=meta.conversation_id,
        user_id=meta.user_id,
        session_id=meta.session_id,
        problem_id=meta.problem_id,
        state_id=meta.state_id,
        solution_index=meta.solution_index,
        history_turns=meta.history_turns,
        raw_message=raw_message,
        normalized_message=outcome.normalized_message,
        message_word_count=len(raw_message.split()),
        message_length_bucket=classify_message_length(raw_message),
        typo_corrections=[[src, dst] for src, dst in outcome.typo_corrections],
        objective_resolutions=[r.model_dump(mode="json") for r in outcome.objective_resolutions],
        ambiguities=list(outcome.ambiguities),
        intent=outcome.intent,
        intent_label=outcome.intent_label,
        intent_check_error=_redact_secrets(outcome.intent_check_error),
        status=outcome.status,
        verified=outcome.status == "verified",
        reason=_redact_secrets(outcome.reason),
        provider_error=outcome.provider_error,
        use_model=meta.use_model,
        cloud_consent=meta.cloud_consent,
        model_profile_id=profile.profile_id if profile is not None else meta.model_profile_id,
        provider=profile.provider if profile is not None else None,
        model_id=profile.model_id if profile is not None else None,
        deployment=profile.deployment if profile is not None else None,
        prompt_version=PROMPT_VERSION,
        explanation_mode=meta.explanation_mode,
        fact_sheet_hash=meta.fact_sheet_hash,
        evidence_count=meta.evidence_count,
        attempts=outcome.attempts,
        verifier_reasons=verifier_reasons,
        cited_evidence_ids=list(outcome.cited_evidence_ids),
        claim_count=len(outcome.answer.claims),
        uncertainty=outcome.answer.uncertainty,
        has_draft_move=draft_move is not None,
        draft_move_tier=draft_move.locality_tier if draft_move is not None else None,
        has_data_table=presentation.data_table is not None if presentation is not None else False,
        needs_clarification=presentation.needs_clarification if presentation is not None else False,
        displayed_answer=outcome.answer.answer,
        follow_up_questions=list(outcome.answer.follow_up_questions),
        raw_model_answers=[answer.model_dump(mode="json") for answer in outcome.model_answers],
        latency_ms=outcome.latency_ms,
        total_turn_ms=meta.total_turn_ms,
        token_usage=dict(outcome.token_usage),
        intent_check_token_usage=dict(outcome.intent_check_token_usage),
        participant_id=_redact_secrets(meta.participant_id),
        study_condition=meta.study_condition,
    )


def build_error_log_entry(
    *,
    raw_message: str,
    http_status: int,
    error_detail: str,
    scope: ChatTurnScope | None = None,
) -> ChatTurnLogEntry:
    """Build a ``ChatTurnLogEntry`` representing a rejected or failed HTTP chat call."""
    meta = scope or ChatTurnScope()
    return ChatTurnLogEntry(
        event="chat_error",
        conversation_id=meta.conversation_id,
        user_id=meta.user_id,
        session_id=meta.session_id,
        problem_id=meta.problem_id,
        state_id=meta.state_id,
        solution_index=meta.solution_index,
        history_turns=meta.history_turns,
        raw_message=raw_message,
        message_word_count=len(raw_message.split()),
        message_length_bucket=classify_message_length(raw_message),
        status="error",
        verified=False,
        use_model=meta.use_model,
        cloud_consent=meta.cloud_consent,
        model_profile_id=meta.model_profile_id,
        prompt_version=PROMPT_VERSION,
        explanation_mode=meta.explanation_mode,
        total_turn_ms=meta.total_turn_ms,
        http_status=http_status,
        error_detail=_redact_secrets(error_detail),
        participant_id=_redact_secrets(meta.participant_id),
        study_condition=meta.study_condition,
    )


def _preview(text: str) -> str:
    flat = " ".join(text.split())
    if len(flat) <= _PREVIEW_CHARS:
        return flat
    return flat[: _PREVIEW_CHARS - 3] + "..."


def log_chat_entry(entry: ChatTurnLogEntry, *, log_path: Path | None = None) -> None:
    """Emit a concise summary log line and append the JSON record to disk if enabled."""
    is_warning = entry.event == "chat_error" or entry.provider_error or entry.status in _WARNING_STATUSES
    level = logging.WARNING if is_warning else logging.INFO
    model = entry.model_id or entry.model_profile_id or "none"
    duration = entry.total_turn_ms if entry.total_turn_ms is not None else entry.latency_ms
    reason = entry.error_detail or entry.reason or "-"
    LOGGER.log(
        level,
        "xnimbus_chat event=%s status=%s intent=%s model=%s duration_ms=%s reason=%r msg=%r",
        entry.event,
        entry.status,
        entry.intent or "-",
        model,
        duration if duration is not None else "-",
        reason,
        _preview(entry.raw_message),
    )

    target = log_path if log_path is not None else configured_log_path()
    if target is None:
        return
    payload = entry.model_dump_json() + "\n"
    try:
        with _LOG_LOCK:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as handle:
                handle.write(payload)
    except OSError as exc:
        LOGGER.warning("Failed to append XNIMBUS chat log entry to %s: %s", target, exc)
