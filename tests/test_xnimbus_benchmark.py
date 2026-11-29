"""Checks that the committed XNIMBUS chat benchmark is well-formed."""

from collections import Counter
from pathlib import Path

import pytest

from desdeo.api.evaluation import BenchmarkFile, evaluate_case
from desdeo.api.grounded_chat import ANSWERED_STATUSES

DATASETS = Path(__file__).resolve().parents[1] / "datasets"
BENCHMARK = DATASETS / "xnimbus_chat_benchmark_v3.json"
BENCHMARK_V4 = DATASETS / "xnimbus_chat_benchmark_v4.json"
V3_CATEGORIES = {
    "explanation",
    "comparison",
    "calculation",
    "what_if",
    "unanswerable",
    "adversarial",
    "history",
    "action",
}


def _load(path: Path) -> BenchmarkFile:
    return BenchmarkFile.model_validate_json(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("path", "categories"), [(BENCHMARK, V3_CATEGORIES), (BENCHMARK_V4, V3_CATEGORIES | {"attribution"})]
)
def test_benchmark_loads_and_references_existing_evidence(path: Path, categories: set[str]) -> None:
    """Every case has a unique id and only expects evidence that is in the snapshot."""
    benchmark = _load(path)

    cases = benchmark.to_cases()

    assert len({case.case_id for case in cases}) == len(cases)
    assert set(Counter(case.category for case in cases)) == categories
    assert all(not case.answerable for case in cases if case.category in {"action", "unanswerable"})
    assert all(case.expected_evidence_ids for case in cases if case.answerable)


def test_benchmark_snapshot_uses_this_branch_scaling_and_names() -> None:
    """The v3 snapshot is built with the XNIMBUS panel scaling and the river problem's current names."""
    text = BENCHMARK.read_text(encoding="utf-8")
    benchmark = BenchmarkFile.model_validate_json(text)
    facts = benchmark.context.facts

    scalarizations = {
        fact.source["solution_index"]: fact.source["scalarization"]
        for fact in facts
        if fact.kind == "lagrange_multiplier"
    }
    assert scalarizations == {0: "NIMBUS", 1: "STOM"}
    assert {fact.source["solution_index"] for fact in facts if fact.kind == "tradeoff"} == {0, 1}
    for old_name in ("DO city", "DO municipality", "ROI fishery", "ROI city"):
        assert old_name not in text


def test_v4_extends_v3_without_changing_it() -> None:
    """v4 keeps every v3 fact and case unchanged, so v3 results stay comparable."""
    v3, v4 = _load(BENCHMARK), _load(BENCHMARK_V4)
    v4_facts = {fact.evidence_id: fact for fact in v4.context.facts}
    v4_cases = {case.case_id: case for case in v4.cases}

    assert all(v4_facts[fact.evidence_id] == fact for fact in v3.context.facts)
    assert all(v4_cases[case.case_id] == case for case in v3.cases)
    assert {fact.kind for fact in v4.context.facts} - {fact.kind for fact in v3.context.facts} == {
        "classification",
        "scalarization_identity",
        "preference_attribution",
    }


class _NoModel:
    def generate(self, **_: object) -> None:  # pragma: no cover - why-questions never call the model
        raise AssertionError("why-questions must not call the model")


def test_v4_why_cases_are_answered_from_reasons_or_refused() -> None:
    """Answerable why-cases cite all expected reason facts; the others show no answer."""
    v4 = _load(BENCHMARK_V4)
    for case in [case for case in v4.to_cases() if case.category == "attribution"]:
        record = evaluate_case(case, _NoModel(), profile=None)  # type: ignore[arg-type]
        if case.answerable:
            assert record.status == "verified", case.case_id
            assert record.displayed_coverage == 1.0, case.case_id
            assert record.displayed_claims_supported, case.case_id
        else:
            assert record.status not in ANSWERED_STATUSES, case.case_id
