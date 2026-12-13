"""Tests for Study E5 quiz/statement generator, crossover analyzer, and study metadata logging."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from desdeo.api.chat_logger import ChatTurnScope, build_turn_log_entry
from desdeo.api.evidence import EvidenceContext
from desdeo.api.grounded_chat import ChatOutcome, ChatRequest, GroundedAnswer
from scripts.xnimbus_eval.analyze_user_study import (
    analyze_study,
    holm_bonferroni,
    render_markdown_summary,
)
from scripts.xnimbus_eval.study_materials import (
    DEFAULT_BENCHMARK_JSON,
    generate_comprehension_quiz,
    generate_verification_statements,
    kuder_richardson_20,
    score_quiz_responses,
)


def _v7_context() -> EvidenceContext:
    payload = json.loads(DEFAULT_BENCHMARK_JSON.read_text(encoding="utf-8"))
    return EvidenceContext.model_validate(payload["context"])


def test_study_materials_generates_8_quiz_items_and_6_statements() -> None:
    """Verify individualized 8-item quiz and 3-true/3-false statement generation."""
    ctx = _v7_context()
    quiz = generate_comprehension_quiz(ctx, focus_solution_index=0)
    assert len(quiz) == 8
    assert [item.item_number for item in quiz] == list(range(1, 9))
    assert all(item.applicable for item in quiz)
    assert len(quiz[6].options) == 4  # Item 7 MC with 4 options including weather distractor

    scored_perfect = score_quiz_responses(quiz, {item.item_number: item.correct_answer for item in quiz})
    assert scored_perfect["proportion_correct"] == pytest.approx(1.0)
    scored_half = score_quiz_responses(
        quiz,
        {item.item_number: item.correct_answer for item in quiz[:4]},
    )
    assert scored_half["proportion_correct"] == pytest.approx(0.5)

    stmts_a = generate_verification_statements(ctx, seed=42, focus_solution_index=0)
    stmts_b = generate_verification_statements(ctx, seed=42, focus_solution_index=0)
    assert stmts_a == stmts_b
    assert len(stmts_a) == 6
    assert sum(stmt.truth for stmt in stmts_a) == 3
    assert sum(not stmt.truth for stmt in stmts_a) == 3


def test_kuder_richardson_20() -> None:
    """Verify KR-20 reliability computation on binary response matrices."""
    matrix = [
        [1, 1, 1, 0],
        [1, 1, 0, 0],
        [0, 1, 0, 0],
        [1, 0, 0, 0],
    ]
    kr20 = kuder_richardson_20(matrix)
    assert kr20 is not None
    assert 0.0 <= kr20 <= 1.0


def test_holm_bonferroni_and_crossover_analysis_recovery() -> None:
    """Verify Holm--Bonferroni adjustment and n=24 crossover LMM + logistic recovery."""
    holm = holm_bonferroni({"h1": 0.008, "h2": 0.0401, "h3": 0.056, "h4": 0.160})
    assert holm["h1"]["significant"] is True
    assert holm["h2"]["significant"] is False  # 3 * 0.0401 = 0.1203 > 0.05
    assert holm["h4"]["adjusted_p"] == pytest.approx(0.160)

    rng = np.random.default_rng(123)
    sequences = ["AB12", "AB21", "BA12", "BA21"] * 6
    session_rows: list[dict[str, object]] = []
    statement_rows: list[dict[str, object]] = []
    for idx, seq in enumerate(sequences, start=1):
        pid = f"P{idx:02d}"
        conds = ["A", "B"] if seq.startswith("AB") else ["B", "A"]
        cards = [1, 2] if seq.endswith("12") else [2, 1]
        base_ability = float(rng.normal(0.0, 0.05))
        for period, (cond, card) in enumerate(zip(conds, cards, strict=True), start=1):
            quiz = 0.55 + base_ability + (0.20 if cond == "B" else 0.0) + float(rng.normal(0.0, 0.05))
            tlx = 42.0 + (1.0 if cond == "B" else 0.0) + float(rng.normal(0.0, 4.0))
            ess = 3.2 + (0.8 if cond == "B" else 0.0) + float(rng.normal(0.0, 0.25))
            session_rows.append(
                {
                    "participant_id": pid,
                    "sequence": seq,
                    "period": period,
                    "condition": cond,
                    "card": card,
                    "quiz_score": min(max(quiz, 0.0), 1.0),
                    "nasa_tlx": min(max(tlx, 0.0), 100.0),
                    "hoffman_ess": min(max(ess, 1.0), 5.0),
                    "jian_trust": 4.5 + (0.5 if cond == "B" else 0.0),
                    "chat_questions": 4 if (cond == "B" and idx != 1) else 0,
                    "iterations": 3,
                    "duration_sec": 420.0,
                }
            )
            for s_idx in range(6):
                truth = int(s_idx < 3)
                if cond == "B":
                    acc = 1 if truth == 1 else int(rng.random() < 0.15)
                else:
                    acc = int(rng.random() < 0.70) if truth == 1 else int(rng.random() < 0.55)
                statement_rows.append(
                    {
                        "participant_id": pid,
                        "period": period,
                        "condition": cond,
                        "card": card,
                        "statement_id": f"s{s_idx + 1}",
                        "truth": truth,
                        "accepted": acc,
                        "confidence": 4,
                    }
                )

    results = analyze_study(pd.DataFrame(session_rows), pd.DataFrame(statement_rows), tlx_margin=10.0)
    assert results["n_itt_participants"] == 24
    assert results["n_per_protocol_participants"] == 23
    hu1 = results["confirmatory"]["HU1_primary_quiz"]
    assert hu1["estimate_B_minus_A"] > 0.12
    assert hu1["p_value"] < 0.001
    assert results["confirmatory"]["HU4_nasa_tlx"]["non_inferior"] is True
    assert results["confirmatory"]["HU5_hoffman_ess"]["estimate_B_minus_A"] > 0.5
    md = render_markdown_summary(results)
    assert "| **HU1** Quiz proportion |" in md
    assert "| **HU4** Raw NASA-TLX |" in md


def test_chat_request_and_logger_support_optional_study_metadata() -> None:
    """Verify optional participant_id and study_condition pass cleanly through logger."""
    req = ChatRequest(
        problem_id=1,
        state_id=1,
        solution_index=0,
        message="Explain solution 1",
        participant_id="P07",
        study_condition="B",
    )
    assert req.participant_id == "P07"
    assert req.study_condition == "B"

    outcome = ChatOutcome(
        answer=GroundedAnswer(answer="Test", claims=[], uncertainty="none", follow_up_questions=[]),
        status="verified",
        intent="explanation",
    )
    entry = build_turn_log_entry(
        raw_message="Explain solution 1",
        outcome=outcome,
        scope=ChatTurnScope(participant_id="P07", study_condition="B"),
    )
    assert entry.participant_id == "P07"
    assert entry.study_condition == "B"
