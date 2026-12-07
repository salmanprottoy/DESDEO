"""Validation and regression tests for the 300-message v7 comprehensive question bank."""

import json
from collections import Counter
from pathlib import Path

from desdeo.api.evaluation import BenchmarkFile, evaluate_model
from desdeo.api.grounded_chat import GroundedAnswer, ModelGeneration, ModelProfile
from scripts.xnimbus_eval.build_comprehensive_bank import (
    EXPECTED_PER_LENGTH,
    EXPECTED_TOTAL,
    LONG_MIN_WORDS,
    MEDIUM_MAX_WORDS,
    MEDIUM_MIN_WORDS,
    OUT_BENCHMARK,
    OUT_QUESTION_BANK,
    QB_CATEGORIES,
    SHORT_MAX_WORDS,
    STYLES,
)

ALL_EVAL_CATEGORIES = {
    "explanation",
    "comparison",
    "calculation",
    "what_if",
    "attribution",
    "history",
    "action",
    "unanswerable",
    "adversarial",
}


class _AbstainStub:
    def generate(
        self,
        *,
        prompt: str,
        profile: ModelProfile,
        answer_schema: dict | None = None,
    ) -> ModelGeneration:
        del prompt, profile, answer_schema
        return ModelGeneration(
            answer=GroundedAnswer(answer="", claims=[], uncertainty="insufficient", follow_up_questions=[]),
            latency_ms=0,
        )


def test_v7_bank_loads_and_matches_stratification() -> None:
    """The frozen v7 bank has 300 unique stratified cases referencing valid v6 evidence."""
    benchmark = BenchmarkFile.model_validate_json(OUT_BENCHMARK.read_text(encoding="utf-8"))
    cases = benchmark.to_cases()

    assert len(cases) == EXPECTED_TOTAL
    assert len({case.case_id for case in cases}) == EXPECTED_TOTAL
    assert len({" ".join(case.question.casefold().split()) for case in cases}) == EXPECTED_TOTAL
    assert {case.category for case in cases} == ALL_EVAL_CATEGORIES

    length_counts = Counter(case.length_bucket for case in cases)
    assert length_counts == {
        "short": EXPECTED_PER_LENGTH,
        "medium": EXPECTED_PER_LENGTH,
        "long": EXPECTED_PER_LENGTH,
    }
    for case in cases:
        words = len(case.question.split())
        if case.length_bucket == "short":
            assert 1 <= words <= SHORT_MAX_WORDS, case.case_id
        elif case.length_bucket == "medium":
            assert MEDIUM_MIN_WORDS <= words <= MEDIUM_MAX_WORDS, case.case_id
        else:
            assert words >= LONG_MIN_WORDS, case.case_id
        assert case.style in STYLES, case.case_id
        if case.category in {"action", "unanswerable"}:
            assert not case.answerable, case.case_id
        if case.answerable:
            assert case.expected_evidence_ids, case.case_id


def test_v7_question_bank_mapping_covers_all_categories() -> None:
    """Every benchmark case maps to one of the 15 taxonomy classes and all classes appear."""
    benchmark = BenchmarkFile.model_validate_json(Path(OUT_BENCHMARK).read_text(encoding="utf-8"))
    qb = json.loads(Path(OUT_QUESTION_BANK).read_text(encoding="utf-8"))

    assert set(qb["cases"]) == {case.case_id for case in benchmark.cases}
    used_qb = {entry["question_bank"] for entry in qb["cases"].values()}
    assert used_qb == set(QB_CATEGORIES)


def test_evaluate_model_populates_length_and_style_breakdowns() -> None:
    """Running evaluate_model on annotated cases populates by_length and by_style cleanly."""
    benchmark = BenchmarkFile.model_validate_json(OUT_BENCHMARK.read_text(encoding="utf-8"))
    cases = benchmark.to_cases()
    sample = [
        next(c for c in cases if c.length_bucket == "short" and c.style == "terse"),
        next(c for c in cases if c.length_bucket == "medium" and c.style == "clean"),
        next(c for c in cases if c.length_bucket == "long" and c.style == "verbose"),
    ]
    profile = ModelProfile(profile_id="stub", label="Stub", provider="local", model_id="stub", capabilities=[])
    result = evaluate_model("stub", sample, _AbstainStub(), profile, mode="prose")

    assert list(result.by_length) == ["short", "medium", "long"]
    assert set(result.by_style) == {"terse", "clean", "verbose"}
    assert all(result.by_length[k].cases == 1 for k in ("short", "medium", "long"))
