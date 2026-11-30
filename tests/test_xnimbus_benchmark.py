"""Checks that the committed XNIMBUS chat benchmark is well-formed."""

from collections import Counter
from pathlib import Path

import pytest

from desdeo.api.evaluation import BenchmarkFile, evaluate_case
from desdeo.api.grounded_chat import ANSWERED_STATUSES

DATASETS = Path(__file__).resolve().parents[1] / "datasets"
BENCHMARK = DATASETS / "xnimbus_chat_benchmark_v3.json"
BENCHMARK_V4 = DATASETS / "xnimbus_chat_benchmark_v4.json"
BENCHMARK_V5 = DATASETS / "xnimbus_chat_benchmark_v5.json"
BENCHMARK_V6 = DATASETS / "xnimbus_chat_benchmark_v6.json"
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
    ("path", "categories"),
    [
        (BENCHMARK, V3_CATEGORIES),
        (BENCHMARK_V4, V3_CATEGORIES | {"attribution"}),
        (BENCHMARK_V5, V3_CATEGORIES | {"attribution"}),
        (BENCHMARK_V6, V3_CATEGORIES | {"attribution"}),
    ],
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


@pytest.mark.parametrize("path", [BENCHMARK_V4, BENCHMARK_V5, BENCHMARK_V6])
def test_why_cases_are_answered_from_reasons_or_refused(path: Path) -> None:
    """Answerable why-cases cite all expected reason facts; the others show no answer."""
    benchmark = _load(path)
    for case in [case for case in benchmark.to_cases() if case.category == "attribution"]:
        record = evaluate_case(case, _NoModel(), profile=None)  # type: ignore[arg-type]
        if case.answerable:
            assert record.status == "verified", case.case_id
            assert record.displayed_coverage == 1.0, case.case_id
            assert record.displayed_claims_supported, case.case_id
        else:
            assert record.status not in ANSWERED_STATUSES, case.case_id


def test_v5_extends_v4_with_phase_3_reasons() -> None:
    """v5 keeps every v4 fact and every v4 case except why-10, which the new history reasons answer."""
    v4, v5 = _load(BENCHMARK_V4), _load(BENCHMARK_V5)
    v5_facts = {fact.evidence_id: fact for fact in v5.context.facts}
    v5_cases = {case.case_id: case for case in v5.cases}

    assert all(v5_facts[fact.evidence_id] == fact for fact in v4.context.facts)
    assert [case.case_id for case in v4.cases if v5_cases[case.case_id] != case] == ["why-10"]
    assert v5_cases["why-10"].answerable
    assert {fact.kind for fact in v5.context.facts} - {fact.kind for fact in v4.context.facts} == {
        "binding_bound",
        "pareto_property",
        "preference_change",
    }
    assert set(v5_cases) - set(v4_cases := {case.case_id for case in v4.cases}) == {
        "why-13",
        "why-14",
        "why-15",
        "why-16",
    }, v4_cases


def test_v6_only_corrects_the_tradeoff_orientation() -> None:
    """v6 = v5 with each trade-off value replaced by its reciprocal (-lambda_row / lambda_column)."""
    v5, v6 = _load(BENCHMARK_V5), _load(BENCHMARK_V6)
    assert [case.model_dump() for case in v5.cases] == [case.model_dump() for case in v6.cases]
    old = {fact.evidence_id: fact for fact in v5.context.facts}
    new = {fact.evidence_id: fact for fact in v6.context.facts}
    assert set(old) == set(new)
    changed = [key for key in old if old[key] != new[key]]
    assert changed and all(new[key].kind == "tradeoff" for key in changed)
    for key in changed:
        assert new[key].value["value"] == pytest.approx(1 / old[key].value["value"])
        assert new[key].value["formula"] == "-lambda_row/lambda_column"
