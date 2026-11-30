"""Independent checks of displayed chat sentences: audit sheet, agreement and the second checker (I4)."""

import csv
import json
from pathlib import Path

import pytest

from desdeo.api.claim_audit import (
    AUDIT_COLUMNS,
    LABELS,
    checker_pairs,
    claim_support,
    cohen_kappa,
    displayed_sentences,
    evidence_text,
    sample_for_audit,
    score_audit,
    split_sentences,
    write_audit_sheet,
)
from desdeo.api.evaluation import BenchmarkFile

_DATA = Path(__file__).resolve().parents[1] / "datasets"
_KNOWN = json.loads((_DATA / "xnimbus_claim_check_known_v1.json").read_text(encoding="utf-8"))
_CONTEXTS = {
    name: BenchmarkFile.model_validate_json((_DATA / f"xnimbus_chat_benchmark_{name}.json").read_text()).context
    for name in ("v5", "v6")
}
TRADEOFF = "state-1-solution-0-tradeoff-row-f_1-column-f_3"


def test_known_items_cite_facts_of_their_benchmark() -> None:
    """Every labelled sentence can be checked: its facts exist, and both labels are represented."""
    for item in _KNOWN["items"]:
        ids = {fact.evidence_id for fact in _CONTEXTS[item["benchmark"]].facts}
        assert set(item["evidence_ids"]) <= ids, item["id"]
        assert item["label"] in {"wrong", "correct"}
    labels = [item["label"] for item in _KNOWN["items"]]
    assert labels.count("wrong") >= 20 and labels.count("correct") >= 20


def test_evidence_text_renders_cited_facts_and_the_problem() -> None:
    """The checker's document names the objectives and states the cited trade-off as the panel does."""
    text = evidence_text([TRADEOFF], _CONTEXTS["v6"])

    assert "CityTax" in text  # from the problem description, so a sentence naming it can be judged
    assert "improving WQCity by one unit makes RFish worse by about 20.69 units" in text


def test_evidence_text_lists_facts_without_a_sentence_template() -> None:
    """Reason facts have no template; they are listed field by field with objective names."""
    text = evidence_text(["state-1-solution-0-attribution-f_3"], _CONTEXTS["v6"])

    assert "Preference attribution:" in text
    assert "RFish" in text and "impair until" in text


def test_checker_pairs_split_claims_and_the_lowest_sentence_decides() -> None:
    """Each sentence of a claim is checked against the same document; one unsupported sentence fails it."""
    pairs = checker_pairs("WQCity is 6.25. RFish got worse.", [TRADEOFF], _CONTEXTS["v6"])

    assert [pair["sentence"] for pair in pairs] == ["WQCity is 6.25.", "RFish got worse."]
    assert pairs[0]["document"] == pairs[1]["document"] == evidence_text([TRADEOFF], _CONTEXTS["v6"])
    assert claim_support([0.9, 0.2, 0.8]) == 0.2


def test_split_sentences_keeps_decimals() -> None:
    """Numbers like 6.25 do not split a sentence."""
    assert split_sentences("WQCity is 6.25. RFish got worse.") == ["WQCity is 6.25.", "RFish got worse."]


def test_cohen_kappa() -> None:
    """Perfect agreement is 1; agreement at chance level is 0; one label throughout is undefined."""
    assert cohen_kappa(["correct", "wrong"], ["correct", "wrong"]) == 1
    assert cohen_kappa(["correct", "wrong", "correct", "wrong"], ["correct", "correct", "wrong", "wrong"]) == 0
    assert cohen_kappa(["correct"] * 3, ["correct"] * 3) is None
    with pytest.raises(ValueError, match="same"):
        cohen_kappa(["correct"], [])


def _report() -> dict:
    def record(case_id: str, text: str) -> dict:
        return {
            "case_id": case_id,
            "category": "calculation",
            "question": f"Question {case_id}?",
            "status": "verified",
            "displayed_claims": [{"text": text, "role": "fact", "evidence_ids": [TRADEOFF]}],
        }

    records = [record("cal-01", "Sentence one."), record("cal-01", "Sentence one."), record("cal-02", "Two.")]
    return {"models": [{"profile": {"model_id": "m"}, "records": records}]}


def test_sample_is_distinct_reproducible_and_counts_occurrences() -> None:
    """Repeated sentences are audited once, with how often they were shown."""
    rows = displayed_sentences(_report())
    first = sample_for_audit(rows, per_model=5, seed=1)

    assert len(rows) == 3
    assert [(item["sentence"], item["occurrences"]) for item in first] == [("Sentence one.", 2), ("Two.", 1)]
    assert sample_for_audit(rows, per_model=1, seed=7) == sample_for_audit(rows, per_model=1, seed=7)


def test_audit_sheet_round_trip(tmp_path: Path) -> None:
    """Two annotators fill the sheet; the score reports kappa, disagreements and weighted problem rates."""
    sheet = tmp_path / "audit.csv"
    write_audit_sheet(sample_for_audit(displayed_sentences(_report()), 5, 1), _CONTEXTS["v6"], sheet)
    with sheet.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert tuple(rows[0]) == AUDIT_COLUMNS
    assert "20.69" in rows[0]["evidence_text"]

    rows[0].update(label_a="wrong", label_b="wrong")  # shown twice
    rows[1].update(label_a="correct", label_b="unsupported")
    with sheet.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    result = score_audit(sheet)
    assert result["labelled_by_both"] == 2
    assert result["disagreements"] == ["A002"]
    assert result["by_model"]["m"]["problem_rate_items"] == 0.5
    assert result["by_model"]["m"]["problem_rate_displayed"] == pytest.approx(2 / 3)


def test_score_rejects_unknown_labels(tmp_path: Path) -> None:
    """A typo in a label is an error, not a silent fourth class."""
    sheet = tmp_path / "audit.csv"
    with sheet.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_COLUMNS)
        writer.writeheader()
        writer.writerow(dict.fromkeys(AUDIT_COLUMNS, "") | {"item_id": "A001", "label_a": "wrnog"})
    with pytest.raises(ValueError, match="wrnog"):
        score_audit(sheet)
    assert "wrong" in LABELS
