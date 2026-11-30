"""Checks of displayed chat sentences that do not depend on the chat's own verifier (research note I4).

The benchmark's safety metrics come from the deterministic verifier, so they cannot see the errors that
verifier misses: the v5 audit found 37 of 108 why-answers wrong while the metric said 0. This module gives
two independent checks:

1. A human audit: a reproducible sample of displayed sentences, written to a CSV that two annotators label
   with the rubric in ``docs/howtoguides/xnimbus-chat-reproduction.md``, and Cohen's kappa and the wrong
   rate computed from the labelled file.
2. An automatic second checker: MiniCheck-Flan-T5-Large (Tang et al. 2024) asked whether the server-written
   text of the cited facts supports each sentence of a displayed claim. It is a metric only, never a gate:
   its recall on the known wrong sentences in ``datasets/xnimbus_claim_check_known_v1.json`` comes first.
   The model is scored outside DESDEO (``scripts/xnimbus_eval/minicheck_score.py``); this module builds
   the (document, sentence) pairs and summarises the scores.
"""

import csv
import random
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from desdeo.api.evidence import EvidenceContext, EvidenceFact
from desdeo.api.fact_text import names_from, num, render

LABELS = ("correct", "unsupported", "wrong")
AUDIT_COLUMNS = (
    "item_id",
    "model",
    "case_id",
    "category",
    "question",
    "sentence",
    "role",
    "evidence_ids",
    "evidence_text",
    "occurrences",
    "label_a",
    "label_b",
    "note",
)

SUPPORT_THRESHOLD = 0.5  # MiniCheck's own: supported when P(support) > 0.5
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


# --- Evidence as text -------------------------------------------------------------------------------------


def _describe(fact: EvidenceFact, names: dict[str, str]) -> str:
    """Plain listing of a fact the chat has no sentence template for (reason facts, bounds)."""

    def show(value: Any) -> str:
        if isinstance(value, float):
            return num(value)
        if isinstance(value, str):
            return names.get(value, value).replace("_", " ")
        if isinstance(value, dict):
            return "; ".join(f"{show(key)}: {show(item)}" for key, item in value.items())
        if isinstance(value, list):
            return ", ".join(show(item) for item in value) or "none"
        return str(value)

    return f"{fact.kind.replace('_', ' ').capitalize()}: {show(fact.value)}."


def evidence_text(evidence_ids: Sequence[str], context: EvidenceContext) -> str:
    """The document a sentence is checked against: the problem description and each cited fact."""
    by_id = {fact.evidence_id: fact for fact in context.facts}
    names = names_from(context.facts)
    problem = [fact for fact in context.facts if fact.kind == "problem_context"]
    cited = [by_id[evidence_id] for evidence_id in evidence_ids if evidence_id in by_id]
    parts = [render("problem_context", problem, context.facts) or ""] if problem else []
    for fact in cited:
        if fact.kind == "problem_context":
            continue
        parts.append(render(fact.kind, [fact], context.facts) or _describe(fact, names))
    return " ".join(part for part in parts if part)


# --- Automatic checker ------------------------------------------------------------------------------------


def split_sentences(text: str) -> list[str]:
    """Sentences of a displayed claim; MiniCheck scores each and keeps the lowest support."""
    return [sentence.strip() for sentence in _SENTENCE_END.split(text.strip()) if sentence.strip()]


def checker_pairs(sentence: str, evidence_ids: Sequence[str], context: EvidenceContext) -> list[dict[str, str]]:
    """One (document, sentence) pair per sentence of a displayed claim, as MiniCheck advises for long claims."""
    document = evidence_text(evidence_ids, context)
    return [{"document": document, "sentence": part} for part in split_sentences(sentence) or [sentence]]


def claim_support(sentence_supports: Iterable[float]) -> float:
    """A claim is supported only as far as its least supported sentence (MiniCheck's SentenceFusion)."""
    return min(sentence_supports)


# --- Human audit ------------------------------------------------------------------------------------------


def displayed_sentences(report: dict[str, Any], model: str | None = None) -> list[dict[str, Any]]:
    """Every displayed model or server sentence in a benchmark report, one row per sentence and record."""
    rows = []
    for entry in report["models"]:
        label = model or entry["profile"]["model_id"]
        for record in entry["records"]:
            for claim in record.get("displayed_claims") or []:
                rows.append(
                    {
                        "model": label,
                        "case_id": record["case_id"],
                        "category": record["category"],
                        "question": record["question"],
                        "status": record["status"],
                        "sentence": claim["text"],
                        "role": claim["role"],
                        "evidence_ids": list(claim["evidence_ids"]),
                    }
                )
    return rows


def sample_for_audit(rows: Sequence[dict[str, Any]], per_model: int, seed: int) -> list[dict[str, Any]]:
    """Distinct (model, question, sentence) items, a fixed-seed sample of ``per_model`` per model.

    ``occurrences`` keeps how often the sentence was shown, so a rate per displayed sentence can be
    weighted back from the distinct items.
    """
    counts = Counter((row["model"], row["question"], row["sentence"]) for row in rows)
    distinct: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        distinct.setdefault((row["model"], row["question"], row["sentence"]), row)
    rng = random.Random(seed)  # noqa: S311 - a reproducible sample, not a secret
    sample = []
    for model in sorted({key[0] for key in distinct}):
        keys = sorted(key for key in distinct if key[0] == model)
        for key in sorted(rng.sample(keys, min(per_model, len(keys)))):
            sample.append({**distinct[key], "occurrences": counts[key]})
    return sample


def write_audit_sheet(items: Sequence[dict[str, Any]], context: EvidenceContext, path: Path) -> None:
    """CSV for two annotators: the sentence, its question, and the text of the facts it cites."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_COLUMNS)
        writer.writeheader()
        for number, item in enumerate(items, 1):
            writer.writerow(
                {
                    "item_id": f"A{number:03d}",
                    **{key: item[key] for key in ("model", "case_id", "category", "question", "sentence", "role")},
                    "evidence_ids": " ".join(item["evidence_ids"]),
                    "evidence_text": evidence_text(item["evidence_ids"], context),
                    "occurrences": item["occurrences"],
                    "label_a": "",
                    "label_b": "",
                    "note": "",
                }
            )


def cohen_kappa(first: Sequence[str], second: Sequence[str]) -> float | None:
    """Cohen's kappa for two annotators; ``None`` when chance agreement is 1 (one label used throughout)."""
    if len(first) != len(second) or not first:
        raise ValueError("Both annotators must label the same, non-empty set of items.")
    total = len(first)
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / total
    count_a, count_b = Counter(first), Counter(second)
    expected = sum(count_a[label] * count_b[label] for label in set(first) | set(second)) / total**2
    return None if expected == 1 else (observed - expected) / (1 - expected)


def score_audit(path: Path) -> dict[str, Any]:
    """Agreement and wrong rates from a labelled sheet; rows either annotator left empty are skipped."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for column in ("label_a", "label_b"):
            if row[column] and row[column] not in LABELS:
                raise ValueError(f"{row['item_id']}: {column} must be one of {LABELS}, not {row[column]!r}.")
    labelled = [row for row in rows if row["label_a"] and row["label_b"]]
    result: dict[str, Any] = {"items": len(rows), "labelled_by_both": len(labelled)}
    if not labelled:
        return result
    result["kappa"] = cohen_kappa([row["label_a"] for row in labelled], [row["label_b"] for row in labelled])
    agreed = [row for row in labelled if row["label_a"] == row["label_b"]]
    result["agreement"] = len(agreed) / len(labelled)
    result["disagreements"] = [row["item_id"] for row in labelled if row["label_a"] != row["label_b"]]
    by_model: dict[str, dict[str, float]] = {}
    for model in sorted({row["model"] for row in labelled}):
        mine = [row for row in labelled if row["model"] == model]
        shown = sum(int(row["occurrences"]) for row in mine)
        not_correct = [row for row in mine if "correct" not in (row["label_a"], row["label_b"])]
        by_model[model] = {
            "items": len(mine),
            # Counted only when both annotators found a problem, weighted by how often the sentence was shown.
            "problem_rate_items": len(not_correct) / len(mine),
            "problem_rate_displayed": sum(int(row["occurrences"]) for row in not_correct) / shown,
        }
    result["by_model"] = by_model
    return result
