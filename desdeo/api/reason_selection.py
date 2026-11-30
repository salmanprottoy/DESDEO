"""Why-answers where the model chooses among server-written reasons (research note I2).

Model-written reasons were wrong in 37, then 15, of 108 audited why-answers (v5 Roihu runs). The errors were
in the wording (a wrong reference, a limit read backwards, a wrong direction) while the facts the model chose
were right. Here the model only chooses: the server writes every reason it can give for this iteration, the
model returns the ids of the ones that answer the question, in order, and the server shows its own sentences.
A choice that does not cover the objective the question names is not shown.
"""

from collections.abc import Sequence
from typing import Any

from desdeo.api.attribution import (
    attribution_facts,
    objective_names,
    render_objective_reason,
    render_solution_difference,
)
from desdeo.api.attribution_bounds import render_bound_reason, render_pareto_reason
from desdeo.api.attribution_verifier import asked_objective, reason_is_about
from desdeo.api.evidence import EvidenceContext, EvidenceFact

MAX_SELECTED = 3
_PAIR = 2


def _claim(text: str, claim_type: str, facts: Sequence[EvidenceFact]) -> dict[str, Any]:
    return {
        "text": text,
        "claim_type": claim_type,
        "role": "attribution",
        "evidence_ids": [fact.evidence_id for fact in facts],
    }


def reason_candidates(context: EvidenceContext, focus_solution_index: int | None) -> list[dict[str, Any]]:
    """Every server-written reason for this iteration, as claim dictionaries (text, type, role, ids)."""
    names = objective_names(context)
    identities = attribution_facts(context, "scalarization_identity")
    indexes = sorted(
        {fact.source["solution_index"] for fact in identities if isinstance(fact.source.get("solution_index"), int)}
    )
    candidates: list[dict[str, Any]] = []
    for index in indexes:
        for fact in attribution_facts(context, "preference_attribution", index):
            text = f"In solution {index + 1}, " + render_objective_reason(fact)
            candidates.append(_claim(text, "preference_attribution", [fact]))
        bounds = attribution_facts(context, "binding_bound", index)
        for fact in bounds:
            others = (
                [o for o in bounds if o.value["binding"] and o.value["symbol"] != fact.value["symbol"]]
                if fact.value.get("aspiration_reached") is False
                else []
            )
            text = f"In solution {index + 1}, " + render_bound_reason(fact, others)
            candidates.append(_claim(text, "binding_bound", [fact, *others]))
    if len(identities) >= _PAIR:
        candidates.append(_claim(render_solution_difference(identities, names), "scalarization_identity", identities))
    pareto = attribution_facts(context, "pareto_property")
    if pareto and pareto[0].value.get("holds"):
        classification = attribution_facts(context, "classification")[:1]
        for name in names.values():
            text = render_pareto_reason(pareto[0], name, focus_solution_index)
            candidates.append(_claim(text, "pareto_property", [pareto[0], *classification]))
    unique: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        unique.setdefault(candidate["text"], candidate)
    return list(unique.values())


def candidate_ids(candidates: Sequence[dict[str, Any]]) -> list[str]:
    """Stable ids the model cites: ``reason-1``, ``reason-2``, ..."""
    return [f"reason-{number}" for number in range(1, len(candidates) + 1)]


def selection_prompt(question: str, candidates: Sequence[dict[str, Any]]) -> str:
    """Ask for the ids of the reasons that answer the question; the model writes no reason text."""
    listed = "\n".join(
        f"{reason_id}: {candidate['text']}"
        for reason_id, candidate in zip(candidate_ids(candidates), candidates, strict=True)
    )
    return (
        "You help a decision maker using the XNIMBUS interactive multiobjective optimization method. The server "
        "has written every reason it can give for the current solutions. Choose the reasons that directly answer "
        f"the question, at most {MAX_SELECTED}, most relevant first. Do not write reasons yourself.\n"
        'Reply with JSON: "answer" an empty string; "claims" one entry per chosen reason, each with "text" an '
        'empty string, "claim_type" "preference_attribution", "role" "attribution" and "evidence_ids" a list '
        'holding only that reason\'s id; "uncertainty" "none", or "insufficient" with an empty claims list when '
        'no reason answers the question; "follow_up_questions" an empty list.\n\n'
        f"Question: {question}\n\nReasons:\n{listed}\n"
    )


def selection_schema(candidates: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """JSON schema that only admits the candidate ids, one per claim."""
    ids = candidate_ids(candidates)
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "answer": {"type": "string"},
            "claims": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "text": {"type": "string"},
                        "claim_type": {"const": "preference_attribution"},
                        "role": {"const": "attribution"},
                        "evidence_ids": {"type": "array", "minItems": 1, "items": {"enum": ids}},
                    },
                    "required": ["text", "claim_type", "role", "evidence_ids"],
                },
            },
            "uncertainty": {"enum": ["none", "partial", "insufficient"]},
            "follow_up_questions": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["answer", "claims", "uncertainty", "follow_up_questions"],
    }


def chosen_reasons(cited: Sequence[Sequence[str]], candidates: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The candidates the model cited, in its order, without repeats or unknown ids, at most MAX_SELECTED."""
    by_id = dict(zip(candidate_ids(candidates), candidates, strict=True))
    chosen: list[str] = []
    for ids in cited:
        for reason_id in ids:
            if reason_id in by_id and reason_id not in chosen:
                chosen.append(reason_id)
    return [by_id[reason_id] for reason_id in chosen[:MAX_SELECTED]]


def selection_error(question: str, chosen: Sequence[dict[str, Any]], context: EvidenceContext) -> str | None:
    """Why a choice is not shown, or ``None``: it must exist and cover the objective the question names."""
    if not chosen:
        return "The model chose no reason."
    asked = asked_objective(question, context.facts)
    if asked is None:
        return None
    by_id = {fact.evidence_id: fact for fact in context.facts}
    for reason in chosen:
        cited = [by_id[evidence_id] for evidence_id in reason["evidence_ids"]]
        if reason_is_about(reason["text"], cited, context.facts, asked):
            return None
    return "No chosen reason is about the objective the question asks about."
