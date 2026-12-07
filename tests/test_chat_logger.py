"""Tests for structured XNIMBUS chat logging, secret redaction, router audit integration, and log analysis."""

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, create_engine, select
from sqlmodel.pool import StaticPool

from desdeo.api.app import app
from desdeo.api.chat_logger import (
    CHAT_LOG_ENV,
    DEFAULT_CHAT_LOG_PATH,
    ChatTurnScope,
    build_turn_log_entry,
    configured_log_path,
    log_chat_entry,
)
from desdeo.api.db import get_session
from desdeo.api.evidence import EvidenceContext, EvidenceFact
from desdeo.api.grounded_chat import GroundedAnswer, GroundedChatService, ModelProfile
from desdeo.api.models import (
    ChatConversation,
    ChatMessage,
    InteractiveSessionDB,
    NIMBUSInitializationRequest,
    ProblemDB,
    User,
    UserRole,
)
from desdeo.api.routers import xnimbus_chat
from desdeo.api.routers.user_authentication import get_password_hash
from desdeo.problem.testproblems import river_pollution_problem
from scripts.xnimbus_eval import analyze_chat_logs


def _sample_context() -> EvidenceContext:
    return EvidenceContext(
        state_id=10,
        user_id=1,
        session_id=1,
        problem_id=1,
        facts=[
            EvidenceFact(
                evidence_id="problem-context",
                kind="problem_context",
                value={
                    "name": "River pollution",
                    "objectives": [
                        {"symbol": "f_1", "name": "WQCity", "maximize": True, "ideal": 6.5, "nadir": 4.0},
                        {"symbol": "f_2", "name": "WQBorder", "maximize": True, "ideal": 4.5, "nadir": 2.0},
                        {"symbol": "f_3", "name": "RFish", "maximize": True, "ideal": 10.0, "nadir": -5.0},
                    ],
                },
                source={"problem_id": 1},
            ),
            EvidenceFact(
                evidence_id="sol-0-obj-f_1",
                kind="objective_value",
                value={"symbol": "f_1", "name": "WQCity", "value": 6.12, "maximize": True},
                source={"state_id": 10, "solution_index": 0},
            ),
            EvidenceFact(
                evidence_id="sol-0-obj-f_2",
                kind="objective_value",
                value={"symbol": "f_2", "name": "WQBorder", "value": 3.45, "maximize": True},
                source={"state_id": 10, "solution_index": 0},
            ),
            EvidenceFact(
                evidence_id="sol-0-obj-f_3",
                kind="objective_value",
                value={"symbol": "f_3", "name": "RFish", "value": 7.80, "maximize": True},
                source={"state_id": 10, "solution_index": 0},
            ),
        ],
    )


def test_chat_outcome_records_normalization_typos_and_ambiguities() -> None:
    """GroundedChatService captures normalized message, typo fixes, and ambiguous phrases on ChatOutcome."""
    context = _sample_context()
    service = GroundedChatService(client=None, mode="prose")

    typo_outcome = service.respond(
        "What is the valeu of fishery?",
        context=context,
        profile=None,
        focus_solution_index=0,
    )
    assert typo_outcome.normalized_message is not None
    assert "RFish" in typo_outcome.normalized_message
    assert ("valeu", "value") in typo_outcome.typo_corrections
    assert typo_outcome.objective_resolutions

    ambig_outcome = service.respond(
        "What is the water quality value?",
        context=context,
        profile=None,
        focus_solution_index=0,
    )
    assert ambig_outcome.reason == "ambiguous_objective_reference"
    assert ambig_outcome.ambiguities == ["water quality"]
    assert ambig_outcome.normalized_message == "What is the water quality value?"
    assert ambig_outcome.presentation is not None
    assert ambig_outcome.presentation.needs_clarification is True


def test_configured_log_path_defaults_and_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """JSONL logging stays disabled in pytest unless explicitly set, and obeys disable flags."""
    monkeypatch.delenv(CHAT_LOG_ENV, raising=False)
    assert configured_log_path() is None

    custom = tmp_path / "custom_chat.jsonl"
    monkeypatch.setenv(CHAT_LOG_ENV, str(custom))
    assert configured_log_path() == custom

    for flag in ("", "0", "off", "false", "NONE"):
        monkeypatch.setenv(CHAT_LOG_ENV, flag)
        assert configured_log_path() is None

    monkeypatch.delenv(CHAT_LOG_ENV, raising=False)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    assert configured_log_path() == DEFAULT_CHAT_LOG_PATH


def test_log_chat_entry_writes_jsonl_redacts_secrets_and_is_thread_safe(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Logger writes valid concurrent JSONL, redacts secrets, and never raises on disk errors."""
    context = _sample_context()
    outcome = GroundedChatService(client=None, mode="prose").respond(
        "What is the value of RFish?",
        context=context,
        profile=None,
        focus_solution_index=0,
    )
    dirty_outcome = outcome.model_copy(
        update={
            "provider_error": True,
            "reason": "Upstream Bearer supersecret.jwt.token and sk-abcdefgh1234567890 with api_key=topsecret",
            "verifier_reasons": ["error header Authorization: my-secret-token"],
            "model_answers": [
                GroundedAnswer(
                    answer="RFish is 7.80.",
                    claims=[],
                    uncertainty="none",
                    follow_up_questions=[],
                )
            ],
        }
    )
    profile = ModelProfile(
        profile_id="local:qwen",
        label="Local · qwen",
        provider="local",
        model_id="qwen3.5-9b",
        deployment="local",
        capabilities=[],
    )
    entry = build_turn_log_entry(
        raw_message="What is the value of RFish?",
        outcome=dirty_outcome,
        profile=profile,
        scope=ChatTurnScope(conversation_id=4, user_id=2, problem_id=1, state_id=10, total_turn_ms=42),
    )
    assert "supersecret" not in (entry.reason or "")
    assert "sk-abcdefgh1234567890" not in (entry.reason or "")
    assert "topsecret" not in (entry.reason or "")
    assert "my-secret-token" not in entry.verifier_reasons[0]

    log_file = tmp_path / "nested" / "turns.jsonl"
    with (
        caplog.at_level(logging.INFO, logger="desdeo.xnimbus.chat"),
        ThreadPoolExecutor(max_workers=6) as pool,
    ):
        list(pool.map(lambda _: log_chat_entry(entry, log_path=log_file), range(20)))

    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 20
    parsed = [json.loads(line) for line in lines]
    assert all(item["event"] == "chat_turn" and item["total_turn_ms"] == 42 for item in parsed)
    assert any("xnimbus_chat event=chat_turn" in rec.message for rec in caplog.records)

    bad_target = tmp_path / "existing_dir"
    bad_target.mkdir()
    with caplog.at_level(logging.WARNING, logger="desdeo.xnimbus.chat"):
        log_chat_entry(entry, log_path=bad_target)
    assert any("Failed to append XNIMBUS chat log entry" in rec.message for rec in caplog.records)


def test_router_chat_writes_jsonl_and_audit_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """POST /method/xnimbus/chat logs both successful turns and HTTP error events to JSONL."""
    log_file = tmp_path / "api_turns.jsonl"
    monkeypatch.setenv(CHAT_LOG_ENV, str(log_file))
    monkeypatch.setenv("XNIMBUS_CHAT_EXPLANATION_MODE", "prose")
    with xnimbus_chat._CHAT_RATE_LOCK:
        xnimbus_chat._CHAT_RATE_EVENTS.clear()

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)

    with Session(engine) as session:
        user = User(
            username="logtester",
            password_hash=get_password_hash("secretpw"),
            role=UserRole.analyst,
            group="test",
        )
        session.add(user)
        session.commit()
        session.refresh(user)

        active_session = InteractiveSessionDB(user_id=user.id, info="Logger test session")
        session.add(active_session)
        session.commit()
        session.refresh(active_session)

        user.active_session_id = active_session.id
        session.add(user)
        session.commit()

        problem = river_pollution_problem(five_objective_variant=False)
        problem_db = ProblemDB.from_problem(problem, user=user)
        session.add(problem_db)
        session.commit()
        session.refresh(problem_db)

        app.dependency_overrides[get_session] = lambda: session
        client = TestClient(app)
        try:
            login_res = client.post(
                "/login",
                data={"username": "logtester", "password": "secretpw"},
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            assert login_res.status_code == status.HTTP_200_OK
            token = login_res.json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}

            init_res = client.post(
                "/method/xnimbus/initialize",
                json=NIMBUSInitializationRequest(problem_id=problem_db.id).model_dump(),
                headers=headers,
            )
            assert init_res.status_code == status.HTTP_200_OK
            state_id = init_res.json()["state_id"]

            chat_res = client.post(
                "/method/xnimbus/chat",
                json={
                    "problem_id": problem_db.id,
                    "state_id": state_id,
                    "solution_index": 0,
                    "message": "What is the valeu of fishery?",
                    "use_model": False,
                },
                headers=headers,
            )
            assert chat_res.status_code == status.HTTP_200_OK

            err_res = client.post(
                "/method/xnimbus/chat",
                json={
                    "problem_id": problem_db.id,
                    "state_id": state_id,
                    "solution_index": 0,
                    "message": "Hello",
                    "use_model": True,
                    "model_profile_id": "missing:model",
                },
                headers=headers,
            )
            assert err_res.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

            assistant_msg = session.exec(select(ChatMessage).where(ChatMessage.role == "assistant")).first()
            assert assistant_msg is not None
            assert assistant_msg.model_answer_json is not None
            audit = assistant_msg.model_answer_json["audit"]
            assert "RFish" in (audit["normalized_message"] or "")
            assert ["valeu", "value"] in audit["typo_corrections"]
            assert isinstance(audit["total_turn_ms"], int)
        finally:
            app.dependency_overrides.clear()
            with xnimbus_chat._CHAT_RATE_LOCK:
                xnimbus_chat._CHAT_RATE_EVENTS.clear()

    records = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    turn_rec, err_rec = records
    assert turn_rec["event"] == "chat_turn"
    assert turn_rec["raw_message"] == "What is the valeu of fishery?"
    assert ["valeu", "value"] in turn_rec["typo_corrections"]
    assert turn_rec["user_id"] is not None
    assert "secretpw" not in json.dumps(records)
    assert err_rec["event"] == "chat_error"
    assert err_rec["http_status"] == status.HTTP_422_UNPROCESSABLE_ENTITY


def test_analyze_chat_logs_jsonl_sqlite_and_export(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Analyzer CLI summarizes both JSONL logs and SQLite chat tables and exports deduplicated review cases."""
    jsonl_path = tmp_path / "sample.jsonl"
    sample_records = [
        {
            "event": "chat_turn",
            "timestamp": "2026-12-07T10:00:00+00:00",
            "conversation_id": 1,
            "problem_id": 1,
            "raw_message": "What is city water quality?",
            "normalized_message": "What is WQCity?",
            "message_length_bucket": "short",
            "objective_resolutions": [{"raw": "city water quality", "canonical": "WQCity"}],
            "intent": "explanation",
            "status": "verified",
            "model_id": "qwen3.5-9b",
            "prompt_version": "xnimbus-grounded-v15",
            "explanation_mode": "prose",
            "latency_ms": 320,
            "total_turn_ms": 340,
            "token_usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
        },
        {
            "event": "chat_turn",
            "timestamp": "2026-12-07T10:01:00+00:00",
            "conversation_id": 1,
            "problem_id": 1,
            "raw_message": "What is the trafeoff?",
            "normalized_message": "What is the tradeoff?",
            "message_length_bucket": "short",
            "typo_corrections": [["trafeoff", "tradeoff"]],
            "intent": "calculation",
            "status": "fallback",
            "reason": "Model reported number not in evidence.",
            "verifier_reasons": ["Number 99.9 not found in evidence"],
            "raw_model_answers": [{"answer": "The tradeoff is 99.9."}],
            "displayed_answer": "Deterministic tradeoff answer.",
            "model_id": "qwen3.5-9b",
            "prompt_version": "xnimbus-grounded-v15",
            "explanation_mode": "prose",
            "latency_ms": 950,
            "total_turn_ms": 980,
        },
        {
            "event": "chat_turn",
            "timestamp": "2026-12-07T10:02:00+00:00",
            "conversation_id": 2,
            "problem_id": 1,
            "raw_message": "Improve WQCity by 0.05",
            "message_length_bucket": "short",
            "intent": "action",
            "status": "blocked",
            "has_draft_move": True,
            "draft_move_tier": "local",
            "total_turn_ms": 18,
        },
        {
            "event": "chat_error",
            "timestamp": "2026-12-07T10:03:00+00:00",
            "http_status": 429,
            "error_detail": "XNIMBUS chat rate limit exceeded.",
            "raw_message": "Too fast",
        },
    ]
    jsonl_content = "\n".join(json.dumps(r) for r in sample_records) + "\n{broken-json-line\n"
    jsonl_path.write_text(jsonl_content, encoding="utf-8")

    # Build a small SQLite DB matching DESDEO chat_conversations + chat_messages tables.
    db_path = tmp_path / "chat.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        user = User(username="dbuser", password_hash=get_password_hash("pw"), role=UserRole.analyst, group="test")
        session.add(user)
        session.commit()
        session.refresh(user)
        problem = river_pollution_problem(five_objective_variant=False)
        problem_db = ProblemDB.from_problem(problem, user=user)
        session.add(problem_db)
        session.commit()
        session.refresh(problem_db)

        conv = ChatConversation(user_id=user.id, problem_id=problem_db.id, session_id=None)
        session.add(conv)
        session.commit()
        session.refresh(conv)

        conv_msg_user = ChatMessage(
            conversation_id=conv.id,
            role="user",
            content="Water quality?",
            state_id=1,
            solution_index=0,
            evidence_json=[],
            verification_status="received",
        )
        conv_msg_bot = ChatMessage(
            conversation_id=conv.id,
            role="assistant",
            content="Which one did you mean?",
            state_id=1,
            solution_index=0,
            evidence_json=[],
            verification_status="abstained",
            intent="explanation",
            rejection_reason="ambiguous_objective_reference",
            model_answer_json={
                "attempts": [],
                "audit": {
                    "prompt_version": "xnimbus-grounded-v15",
                    "explanation_mode": "prose",
                    "ambiguities": ["water quality"],
                    "needs_clarification": True,
                    "total_turn_ms": 12,
                },
            },
        )
        session.add(conv_msg_user)
        session.add(conv_msg_bot)
        session.commit()

    report_out = tmp_path / "report.md"
    cases_out = tmp_path / "cases.json"
    exit_code = analyze_chat_logs.main(
        [
            "--jsonl",
            str(jsonl_path),
            "--db",
            str(db_path),
            "--out",
            str(report_out),
            "--export-cases",
            str(cases_out),
        ]
    )
    assert exit_code == 0

    report = report_out.read_text(encoding="utf-8")
    assert "# XNIMBUS Chat Log Analysis" in report
    assert "Total chat turns: **4**" in report
    assert "Skipped malformed JSONL lines: **1**" in report
    assert "Number 99.9 not found in evidence" in report
    assert "trafeoff -> tradeoff" in report
    assert "city water quality -> WQCity" in report
    assert "ambiguous_objective_reference" in report
    assert "HTTP **429**" in report

    exported = json.loads(cases_out.read_text(encoding="utf-8"))
    exported_questions = {item["question"] for item in exported}
    assert exported_questions == {"What is the trafeoff?", "Improve WQCity by 0.05", "Water quality?"}

    # Verify error exit when default path is missing and no args passed.
    monkeypatch_cwd = tmp_path / "empty_dir"
    monkeypatch_cwd.mkdir()
    res = analyze_chat_logs.main(["--jsonl", str(jsonl_path), "--status", "verified"])
    assert res == 0
    stdout_text = capsys.readouterr().out
    assert "Total chat turns: **1**" in stdout_text
