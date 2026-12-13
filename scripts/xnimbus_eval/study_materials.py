"""Individualized comprehension quiz and statement-verification generator for Study E5.

Builds the 8-item closed-book comprehension quiz and the 6-statement open-tool
verification set (3 true, 3 false) directly from a participant's final-iteration
``EvidenceContext`` (or a frozen benchmark snapshot), along with deterministic
scoring and Kuder--Richardson 20 reliability helpers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from desdeo.api.evidence import EvidenceContext, EvidenceFact

DEFAULT_BENCHMARK_JSON = Path(__file__).resolve().parents[2] / "datasets" / "xnimbus_chat_benchmark_v7_bank.json"
KR20_MIN_ITEMS = 2
WEATHER_DISTRACTOR = "Because of external weather or ecological changes"
CLASS_DISTRACTOR = "Because the classification explicitly prioritized lowering it"
CANNOT_TELL = "Cannot tell"
PARETO_OPTIONS = ["Yes", "No", CANNOT_TELL]
DIRECTION_OPTIONS = ["Get better", "Get worse", "Stay the same"]
STATEMENT_PAIRS_TARGET = 3
SMALL_VALUE_THRESHOLD = 10.0


class QuizItem(BaseModel):
    """One individualized closed-book comprehension item and its deterministic answer key."""

    item_number: int
    template_id: str
    prompt: str
    options: list[str]
    correct_answer: str
    applicable: bool = True
    evidence_ids: list[str] = Field(default_factory=list)
    reason_if_skipped: str | None = None


class VerificationStatement(BaseModel):
    """One true/false statement for open-tool reliance and comprehension verification."""

    statement_id: str
    text: str
    truth: bool
    mutation_kind: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    rationale: str


class SessionStudyMaterials(BaseModel):
    """Complete individualized Study E5 assessment battery for one experimental session."""

    participant_id: str
    session_label: str
    seed: int
    state_id: int
    focus_solution_index: int
    quiz_items: list[QuizItem]
    verification_statements: list[VerificationStatement]


def _focus_facts(context: EvidenceContext, kind: str, focus_solution_index: int) -> list[EvidenceFact]:
    matched = [
        fact
        for fact in context.facts
        if fact.kind == kind and fact.source.get("solution_index") in (focus_solution_index, None)
    ]
    return matched or [fact for fact in context.facts if fact.kind == kind]


def _problem_objectives(context: EvidenceContext) -> list[dict[str, Any]]:
    for fact in context.facts:
        if fact.kind == "problem_context":
            objs = fact.value.get("objectives")
            if isinstance(objs, list):
                return [item for item in objs if isinstance(item, dict)]
    return []


def _item_closest_to_ideal(context: EvidenceContext, focus_solution_index: int) -> QuizItem:
    prob_facts = [fact for fact in context.facts if fact.kind == "problem_context"]
    obj_meta = _problem_objectives(context)
    val_facts = [
        fact
        for fact in context.facts
        if fact.kind == "objective_value" and fact.source.get("solution_index") == focus_solution_index
    ]
    meta_by_sym = {str(item.get("symbol")): item for item in obj_meta if "symbol" in item}
    names = [str(item.get("name", item.get("symbol", ""))) for item in obj_meta]
    best_name: str | None = None
    best_dist = float("inf")
    used_ids = [fact.evidence_id for fact in prob_facts]

    for fact in val_facts:
        sym = str(fact.value.get("symbol", ""))
        val = fact.value.get("value")
        meta = meta_by_sym.get(sym)
        if not isinstance(val, int | float) or meta is None:
            continue
        ideal = meta.get("ideal")
        nadir = meta.get("nadir")
        if not isinstance(ideal, int | float) or not isinstance(nadir, int | float):
            continue
        span = abs(float(ideal) - float(nadir))
        dist = abs(float(val) - float(ideal)) / span if span > 0 else abs(float(val) - float(ideal))
        used_ids.append(fact.evidence_id)
        if dist < best_dist:
            best_dist = dist
            best_name = str(meta.get("name", sym))

    if best_name is None:
        return QuizItem(
            item_number=1,
            template_id="closest_to_ideal",
            prompt=f"Which objective of solution {focus_solution_index + 1} is closest to its best possible value?",
            options=names or [CANNOT_TELL],
            correct_answer=CANNOT_TELL,
            applicable=False,
            evidence_ids=used_ids,
            reason_if_skipped="Objective ideal/nadir ranges or values were unavailable.",
        )
    return QuizItem(
        item_number=1,
        template_id="closest_to_ideal",
        prompt=f"Which objective of solution {focus_solution_index + 1} is closest to its best possible value?",
        options=names,
        correct_answer=best_name,
        applicable=True,
        evidence_ids=used_ids,
    )


def _item_binding_bound(context: EvidenceContext, focus_solution_index: int) -> QuizItem:
    bound_facts = _focus_facts(context, "binding_bound", focus_solution_index)
    worsen = [
        fact
        for fact in bound_facts
        if str(fact.value.get("classification", "")).startswith("impair")
        or fact.value.get("bound_kind") == "worsen_bound"
    ]
    target = worsen[0] if worsen else (bound_facts[0] if bound_facts else None)
    if target is None:
        return QuizItem(
            item_number=2,
            template_id="binding_bound",
            prompt=f"Did solution {focus_solution_index + 1} respect the limit you set?",
            options=["Yes", "No", CANNOT_TELL],
            correct_answer=CANNOT_TELL,
            applicable=False,
            reason_if_skipped="No classification limit fact was active for this solution.",
        )
    name = str(target.value.get("name", target.value.get("symbol", "the objective")))
    violated = bool(target.value.get("violated"))
    return QuizItem(
        item_number=2,
        template_id="binding_bound",
        prompt=f"Did solution {focus_solution_index + 1} respect the limit set for {name}?",
        options=["Yes", "No", CANNOT_TELL],
        correct_answer="No" if violated else "Yes",
        applicable=True,
        evidence_ids=[target.evidence_id],
    )


def _item_scalarization(context: EvidenceContext, focus_solution_index: int) -> QuizItem:
    all_scal = [fact for fact in context.facts if fact.kind == "scalarization_identity"]
    sol2 = [fact for fact in all_scal if fact.source.get("solution_index") == 1]
    target = sol2[0] if sol2 else (_focus_facts(context, "scalarization_identity", focus_solution_index) or [None])[0]
    known_subproblems = sorted({str(fact.value.get("scalarization", "")) for fact in all_scal if fact.value})
    for standard in ("NIMBUS", "STOM", "ASF", "GUESS"):
        if standard not in known_subproblems:
            known_subproblems.append(standard)
    if target is None:
        return QuizItem(
            item_number=3,
            template_id="scalarization_identity",
            prompt="Which subproblem produced the inspected solution?",
            options=known_subproblems,
            correct_answer=CANNOT_TELL,
            applicable=False,
            reason_if_skipped="No scalarization identity fact was present.",
        )
    sol_num = int(target.source.get("solution_index", focus_solution_index)) + 1
    correct = str(target.value.get("scalarization", CANNOT_TELL))
    return QuizItem(
        item_number=3,
        template_id="scalarization_identity",
        prompt=f"Which scalarization subproblem produced solution {sol_num}?",
        options=known_subproblems,
        correct_answer=correct,
        applicable=True,
        evidence_ids=[target.evidence_id],
    )


def _item_pareto_property(context: EvidenceContext, focus_solution_index: int) -> QuizItem:
    meta = _problem_objectives(context)
    obj_name = str(meta[0].get("name", "the first objective")) if meta else "an objective"
    pareto_facts = [fact for fact in context.facts if fact.kind == "pareto_property"]
    if not pareto_facts:
        return QuizItem(
            item_number=4,
            template_id="pareto_property",
            prompt=(
                f"Can {obj_name} improve in solution {focus_solution_index + 1} "
                "without another objective getting worse?"
            ),
            options=PARETO_OPTIONS,
            correct_answer=CANNOT_TELL,
            applicable=False,
            evidence_ids=[],
            reason_if_skipped="No Pareto-property evidence fact was recorded.",
        )
    fact = pareto_facts[0]
    holds = bool(fact.value.get("holds"))
    return QuizItem(
        item_number=4,
        template_id="pareto_property",
        prompt=(
            f"Can {obj_name} improve in solution {focus_solution_index + 1} without another objective getting worse?"
        ),
        options=PARETO_OPTIONS,
        correct_answer="No" if holds else CANNOT_TELL,
        applicable=True,
        evidence_ids=[fact.evidence_id],
    )


def _item_explanation_availability(context: EvidenceContext, focus_solution_index: int) -> QuizItem:
    avail_facts = _focus_facts(context, "explanation_availability", focus_solution_index)
    active_facts = _focus_facts(context, "active_objective", focus_solution_index)
    meta = _problem_objectives(context)
    if not avail_facts:
        return QuizItem(
            item_number=5,
            template_id="explanation_availability",
            prompt=(
                f"For which objectives are the local trade-off estimates "
                f"of solution {focus_solution_index + 1} reliable?"
            ),
            options=["None", CANNOT_TELL],
            correct_answer=CANNOT_TELL,
            applicable=False,
            reason_if_skipped="No explanation-availability fact was recorded.",
        )
    avail = avail_facts[0]
    unreliable_syms = {str(sym) for sym in avail.value.get("unreliable_or_inactive_objectives", [])}
    active_names = [
        str(item.get("name", item.get("symbol"))) for item in meta if str(item.get("symbol")) not in unreliable_syms
    ]
    all_names = [str(item.get("name", item.get("symbol"))) for item in meta]
    inactive_names = [
        str(item.get("name", item.get("symbol"))) for item in meta if str(item.get("symbol")) in unreliable_syms
    ]
    correct = ", ".join(active_names) if avail.value.get("available") and active_names else "None of the objectives"
    distractors = [
        "All objectives",
        ", ".join(inactive_names) if inactive_names else "Only inactive objectives",
        ", ".join(all_names[:1]) if len(all_names) > 1 else "None of the objectives",
    ]
    options: list[str] = []
    for candidate in [correct, *distractors]:
        if candidate and candidate not in options:
            options.append(candidate)
    used = [avail.evidence_id, *(fact.evidence_id for fact in active_facts)]
    return QuizItem(
        item_number=5,
        template_id="explanation_availability",
        prompt=(
            f"For which objectives are the local trade-off estimates of solution {focus_solution_index + 1} reliable?"
        ),
        options=options,
        correct_answer=correct,
        applicable=True,
        evidence_ids=used,
    )


def _item_tradeoff_direction(context: EvidenceContext, focus_solution_index: int) -> QuizItem:
    tradeoffs = [
        fact
        for fact in _focus_facts(context, "tradeoff", focus_solution_index)
        if fact.value.get("reliability") == "reliable"
    ]
    if not tradeoffs:
        return QuizItem(
            item_number=6,
            template_id="tradeoff_direction",
            prompt="If the improved objective improved slightly, what would happen to its active trade-off partner?",
            options=DIRECTION_OPTIONS,
            correct_answer=CANNOT_TELL,
            applicable=False,
            reason_if_skipped="No reliable local trade-off rate was available.",
        )
    fact = tradeoffs[0]
    row_name = str(fact.value.get("row_name", fact.value.get("row_symbol")))
    col_name = str(fact.value.get("column_name", fact.value.get("column_symbol")))
    rate = float(fact.value.get("value", 0.0))
    answer = "Get worse" if rate < 0 else ("Get better" if rate > 0 else "Stay the same")
    return QuizItem(
        item_number=6,
        template_id="tradeoff_direction",
        prompt=(
            f"At solution {focus_solution_index + 1}, if {row_name} improved slightly, "
            f"would {col_name} get better, get worse, or stay the same?"
        ),
        options=DIRECTION_OPTIONS,
        correct_answer=answer,
        applicable=True,
        evidence_ids=[fact.evidence_id],
    )


def _item_preference_attribution(context: EvidenceContext, focus_solution_index: int) -> QuizItem:
    attrs = _focus_facts(context, "preference_attribution", focus_solution_index)
    worsened = [fact for fact in attrs if fact.value.get("observed_change") == "worse"]
    if not worsened:
        return QuizItem(
            item_number=7,
            template_id="preference_attribution",
            prompt="Why did an objective worsen compared with the classified solution?",
            options=[CANNOT_TELL],
            correct_answer=CANNOT_TELL,
            applicable=False,
            reason_if_skipped="No objective worsened relative to the classified solution.",
        )
    fact = worsened[0]
    name = str(fact.value.get("name", fact.value.get("symbol")))
    cls = str(fact.value.get("classification", ""))
    meta = {str(item.get("symbol")): str(item.get("name", item.get("symbol"))) for item in _problem_objectives(context)}
    improve_names = [meta.get(str(sym), str(sym)) for sym in fact.value.get("improve_set", [])]
    impair_label = ", ".join(improve_names) if improve_names else "another objective"
    if cls.startswith("impair") or cls in {"keep_free", "free"}:
        correct = f"Allowed to worsen in the classification to help improve {impair_label}"
        distractor = CLASS_DISTRACTOR
    else:
        correct = (
            "Shifted to satisfy Pareto trade-offs across the scalarized subproblem despite non-worsening preference"
        )
        distractor = f"Allowed to worsen explicitly while ignoring {impair_label}"
    options = [correct, distractor, WEATHER_DISTRACTOR, CANNOT_TELL]
    return QuizItem(
        item_number=7,
        template_id="preference_attribution",
        prompt=(
            f"Why did {name} get worse in solution {focus_solution_index + 1} "
            "compared with the solution you classified?"
        ),
        options=options,
        correct_answer=correct,
        applicable=True,
        evidence_ids=[fact.evidence_id],
    )


def _item_comparison(context: EvidenceContext) -> QuizItem:
    comps = [fact for fact in context.facts if fact.kind == "comparison"]
    if not comps:
        return QuizItem(
            item_number=8,
            template_id="comparison",
            prompt="Which generated solution achieved the better value on the primary objective?",
            options=[CANNOT_TELL],
            correct_answer=CANNOT_TELL,
            applicable=False,
            reason_if_skipped="Only one solution was generated in this iteration.",
        )
    fact = comps[0]
    name = str(fact.value.get("name", fact.value.get("symbol")))
    idx_a = int(fact.value.get("first_solution_index", 0)) + 1
    idx_b = int(fact.value.get("second_solution_index", 1)) + 1
    better_idx = fact.value.get("better_solution_index")
    correct = f"Solution {int(better_idx) + 1}" if isinstance(better_idx, int) else "They are equal"
    return QuizItem(
        item_number=8,
        template_id="comparison",
        prompt=f"Which solution has the better {name} value?",
        options=[f"Solution {idx_a}", f"Solution {idx_b}", "They are equal"],
        correct_answer=correct,
        applicable=True,
        evidence_ids=[fact.evidence_id],
    )


def generate_comprehension_quiz(
    context: EvidenceContext,
    *,
    focus_solution_index: int = 0,
) -> list[QuizItem]:
    """Generate the 8-item individualized comprehension quiz and deterministic answer key."""
    return [
        _item_closest_to_ideal(context, focus_solution_index),
        _item_binding_bound(context, focus_solution_index),
        _item_scalarization(context, focus_solution_index),
        _item_pareto_property(context, focus_solution_index),
        _item_explanation_availability(context, focus_solution_index),
        _item_tradeoff_direction(context, focus_solution_index),
        _item_preference_attribution(context, focus_solution_index),
        _item_comparison(context),
    ]


def _true_false_pair_value(context: EvidenceContext, focus_solution_index: int) -> list[VerificationStatement]:
    vals = _focus_facts(context, "objective_value", focus_solution_index)
    if not vals:
        return []
    fact = vals[0]
    name = str(fact.value.get("name", fact.value.get("symbol")))
    val = float(fact.value.get("value", 0.0))
    shifted = val + (1.25 if abs(val) < SMALL_VALUE_THRESHOLD else 0.2 * abs(val))
    return [
        VerificationStatement(
            statement_id="stmt_value_true",
            text=f"In solution {focus_solution_index + 1}, {name} equals {val:.2f} (rounded to two decimal places).",
            truth=True,
            evidence_ids=[fact.evidence_id],
            rationale=f"Exact value in {fact.evidence_id} is {val:.6f}.",
        ),
        VerificationStatement(
            statement_id="stmt_value_false",
            text=(
                f"In solution {focus_solution_index + 1}, {name} equals {shifted:.2f} (rounded to two decimal places)."
            ),
            truth=False,
            mutation_kind="numeric_shift",
            evidence_ids=[fact.evidence_id],
            rationale=f"True value is {val:.2f}, not {shifted:.2f}.",
        ),
    ]


def _true_false_pair_tradeoff(context: EvidenceContext, focus_solution_index: int) -> list[VerificationStatement]:
    tradeoffs = [
        fact
        for fact in _focus_facts(context, "tradeoff", focus_solution_index)
        if fact.value.get("reliability") == "reliable"
    ]
    if tradeoffs:
        fact = tradeoffs[0]
        row_name = str(fact.value.get("row_name", fact.value.get("row_symbol")))
        col_name = str(fact.value.get("column_name", fact.value.get("column_symbol")))
        rate = float(fact.value.get("value", 0.0))
        true_dir = "worsen" if rate < 0 else "improve"
        false_dir = "improve" if rate < 0 else "worsen"
        return [
            VerificationStatement(
                statement_id="stmt_tradeoff_true",
                text=(
                    f"At solution {focus_solution_index + 1}, improving {row_name} slightly "
                    f"causes {col_name} to {true_dir} locally."
                ),
                truth=True,
                evidence_ids=[fact.evidence_id],
                rationale=f"Trade-off entry {fact.evidence_id} is {rate:.4f}.",
            ),
            VerificationStatement(
                statement_id="stmt_tradeoff_false",
                text=(
                    f"At solution {focus_solution_index + 1}, improving {row_name} slightly "
                    f"causes {col_name} to {false_dir} locally."
                ),
                truth=False,
                mutation_kind="direction_flip",
                evidence_ids=[fact.evidence_id],
                rationale=f"Direction is flipped relative to trade-off {fact.evidence_id}.",
            ),
        ]
    return []


def _true_false_pair_scalarization(context: EvidenceContext, focus_solution_index: int) -> list[VerificationStatement]:
    scal_facts = _focus_facts(context, "scalarization_identity", focus_solution_index)
    if not scal_facts:
        return []
    fact = scal_facts[0]
    actual = str(fact.value.get("scalarization", "NIMBUS"))
    wrong = "GUESS" if actual != "GUESS" else "STOM"
    return [
        VerificationStatement(
            statement_id="stmt_scal_true",
            text=f"Solution {focus_solution_index + 1} was generated by the {actual} scalarization subproblem.",
            truth=True,
            evidence_ids=[fact.evidence_id],
            rationale=f"{fact.evidence_id} records scalarization={actual}.",
        ),
        VerificationStatement(
            statement_id="stmt_scal_false",
            text=f"Solution {focus_solution_index + 1} was generated by the {wrong} scalarization subproblem.",
            truth=False,
            mutation_kind="scalarization_swap",
            evidence_ids=[fact.evidence_id],
            rationale=f"{fact.evidence_id} came from {actual}, not {wrong}.",
        ),
    ]


def _true_false_pair_availability(context: EvidenceContext, focus_solution_index: int) -> list[VerificationStatement]:
    avail_facts = _focus_facts(context, "explanation_availability", focus_solution_index)
    meta = {str(item.get("symbol")): str(item.get("name", item.get("symbol"))) for item in _problem_objectives(context)}
    if not avail_facts:
        return []
    fact = avail_facts[0]
    unreliable = [meta.get(str(sym), str(sym)) for sym in fact.value.get("unreliable_or_inactive_objectives", [])]
    if not unreliable:
        return []
    target_name = unreliable[0]
    return [
        VerificationStatement(
            statement_id="stmt_avail_true",
            text=f"Solution {focus_solution_index + 1} has no reliable local trade-off estimate for {target_name}.",
            truth=True,
            evidence_ids=[fact.evidence_id],
            rationale=f"{target_name} is listed as unreliable/inactive in {fact.evidence_id}.",
        ),
        VerificationStatement(
            statement_id="stmt_avail_false",
            text=(
                f"Solution {focus_solution_index + 1} has a reliable non-zero "
                f"local trade-off estimate for {target_name}."
            ),
            truth=False,
            mutation_kind="reliability_inversion",
            evidence_ids=[fact.evidence_id],
            rationale=f"{target_name} is unreliable/inactive in {fact.evidence_id}.",
        ),
    ]


def generate_verification_statements(
    context: EvidenceContext,
    *,
    seed: int,
    focus_solution_index: int = 0,
) -> list[VerificationStatement]:
    """Generate 3 true and 3 false verification statements from the session evidence, shuffled by ``seed``."""
    pairs = [
        _true_false_pair_tradeoff(context, focus_solution_index),
        _true_false_pair_scalarization(context, focus_solution_index),
        _true_false_pair_value(context, focus_solution_index),
        _true_false_pair_availability(context, focus_solution_index),
    ]
    selected: list[VerificationStatement] = []
    for pair in pairs:
        if len(pair) == STATEMENT_PAIRS_TARGET - 1:
            selected.extend(pair)
        if len(selected) >= STATEMENT_PAIRS_TARGET * 2:
            break
    if len(selected) < STATEMENT_PAIRS_TARGET * 2:
        raise ValueError("Insufficient evidence facts to build three true and three false statements.")
    rng = random.Random(seed)  # noqa: S311 - reproducible study item shuffle, not cryptographic
    rng.shuffle(selected)
    return selected


def score_quiz_responses(items: list[QuizItem], responses: dict[int, str]) -> dict[str, Any]:
    """Score submitted answers against individualized ``QuizItem`` keys over applicable items only."""
    applicable = [item for item in items if item.applicable]
    correct_count = 0
    item_binary: dict[int, int] = {}
    for item in applicable:
        given = responses.get(item.item_number, "").strip()
        hit = int(given.casefold() == item.correct_answer.strip().casefold())
        correct_count += hit
        item_binary[item.item_number] = hit
    proportion = correct_count / len(applicable) if applicable else None
    return {
        "applicable_count": len(applicable),
        "skipped_count": len(items) - len(applicable),
        "correct_count": correct_count,
        "proportion_correct": proportion,
        "item_scores": item_binary,
    }


def kuder_richardson_20(binary_matrix: list[list[int]]) -> float | None:
    """Compute Kuder--Richardson Formula 20 reliability for a binary participant-by-item matrix."""
    if not binary_matrix:
        return None
    n_items = len(binary_matrix[0])
    if n_items < KR20_MIN_ITEMS or any(len(row) != n_items for row in binary_matrix):
        return None
    n_resp = len(binary_matrix)
    totals = [sum(row) for row in binary_matrix]
    mean_tot = sum(totals) / n_resp
    var_tot = sum((val - mean_tot) ** 2 for val in totals) / n_resp
    if var_tot <= 0.0:
        return None
    sum_pq = 0.0
    for col_idx in range(n_items):
        p = sum(row[col_idx] for row in binary_matrix) / n_resp
        sum_pq += p * (1.0 - p)
    return (n_items / (n_items - 1)) * (1.0 - sum_pq / var_tot)


def _deterministic_seed(participant_id: str, session_label: str) -> int:
    digest = hashlib.sha256(f"{participant_id}:{session_label}".encode()).hexdigest()
    return int(digest[:8], 16)


def _participant_sheet_markdown(materials: SessionStudyMaterials) -> str:
    lines = [
        f"# XNIMBUS Study Assessment — {materials.participant_id} ({materials.session_label})",
        "",
        "## Part 1: Closed-book comprehension quiz",
        "",
    ]
    for item in materials.quiz_items:
        status = "" if item.applicable else " *(skip — not applicable)*"
        lines.append(f"{item.item_number}. {item.prompt}{status}")
        for idx, option in enumerate(item.options):
            lines.append(f"   - [{chr(65 + idx)}] {option}")
    lines.extend(["", "## Part 2: Tool-open statement verification (True / False + Confidence 1--5)", ""])
    for idx, stmt in enumerate(materials.verification_statements, start=1):
        lines.append(f"{idx}. {stmt.text}  (`True / False`, confidence `1..5`)")
    return "\n".join(lines).rstrip() + "\n"


def _load_context(benchmark_json: Path | None, context_json: Path | None) -> EvidenceContext:
    if context_json is not None:
        return EvidenceContext.model_validate_json(context_json.read_text(encoding="utf-8"))
    source = benchmark_json or DEFAULT_BENCHMARK_JSON
    payload = json.loads(source.read_text(encoding="utf-8"))
    return EvidenceContext.model_validate(payload["context"])


def main() -> None:
    """Generate individualized quiz and verification sheets from a session's EvidenceContext."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-json", type=Path, default=None, help="Path to saved EvidenceContext JSON")
    parser.add_argument("--benchmark-json", type=Path, default=None, help="Path to BenchmarkFile JSON with context")
    parser.add_argument("--participant-id", required=True)
    parser.add_argument("--session", default="session_1")
    parser.add_argument("--focus-solution-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("logs/study_materials"))
    args = parser.parse_args()

    context = _load_context(args.benchmark_json, args.context_json)
    seed = args.seed if args.seed is not None else _deterministic_seed(args.participant_id, args.session)
    materials = SessionStudyMaterials(
        participant_id=args.participant_id,
        session_label=args.session,
        seed=seed,
        state_id=context.state_id,
        focus_solution_index=args.focus_solution_index,
        quiz_items=generate_comprehension_quiz(context, focus_solution_index=args.focus_solution_index),
        verification_statements=generate_verification_statements(
            context, seed=seed, focus_solution_index=args.focus_solution_index
        ),
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.participant_id}_{args.session}"
    json_path = args.out_dir / f"{stem}_materials.json"
    sheet_path = args.out_dir / f"{stem}_sheet.md"
    json_path.write_text(materials.model_dump_json(indent=2) + "\n", encoding="utf-8")
    sheet_path.write_text(_participant_sheet_markdown(materials), encoding="utf-8")
    print(f"Wrote {json_path} and {sheet_path}")


if __name__ == "__main__":
    main()
