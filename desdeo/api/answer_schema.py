"""Per-turn JSON schema for model answers, enforced by the provider's constrained decoding.

The static ``GroundedAnswer`` schema lets a model cite any string as an evidence id and pair any claim type with
any fact. In the v5 Roihu runs the most common reason a claim was removed was exactly that: a claim type that does
not match the cited facts, then unknown ids and attribution claims where the server writes the reasons. This
schema rules those out before generation: a fact claim must name one evidence kind that is in the prompt and cite
only ids of that kind; other roles may combine ids, but only ids that are in the prompt. The verifier still checks
every claim, so the schema only removes avoidable rejections.

Uses ``anyOf``, ``enum`` and ``const``, which vLLM's xgrammar backend supports, plus ``minItems`` as in the static
schema. A non-fact claim's type is not tied to its ids: "at least one id of this kind" needs ``contains``, so the
verifier still removes such claims (Llama 24 and Qwen 6 in job 3565907).
"""

from collections.abc import Sequence
from typing import Any

from desdeo.api.evidence import EvidenceFact

_ANSWER_DESCRIPTIONS = {
    "uncertainty": (
        "Use none when the claims answer the question, partial when they answer part of it, and insufficient "
        "only with an empty claims list when the evidence cannot answer."
    ),
}


def _claim(claim_type: dict[str, Any], role: dict[str, Any], ids: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "text": {"type": "string"},
            "claim_type": claim_type,
            "role": role,
            # minItems as in the static schema: without it Gemma emitted empty lists (job 3565907).
            "evidence_ids": {"type": "array", "minItems": 1, "items": {"type": "string", "enum": ids}},
        },
        "required": ["text", "claim_type", "role", "evidence_ids"],
    }


def answer_schema(facts: Sequence[EvidenceFact], *, allow_attribution: bool = False) -> dict[str, Any] | None:
    """Schema for one turn, or ``None`` when the prompt has no evidence (the static schema is used then)."""
    by_kind: dict[str, list[str]] = {}
    for fact in facts:
        by_kind.setdefault(fact.kind, []).append(fact.evidence_id)
    if not by_kind:
        return None
    every_id = [evidence_id for ids in by_kind.values() for evidence_id in ids]
    other_roles = ["interpretation", "guidance"] + (["attribution"] if allow_attribution else [])
    variants = [_claim({"const": kind}, {"const": "fact"}, ids) for kind, ids in by_kind.items()]
    variants.append(_claim({"enum": list(by_kind)}, {"enum": other_roles}, every_id))
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "answer": {"type": "string"},
            "claims": {"type": "array", "items": {"anyOf": variants}},
            "uncertainty": {
                "type": "string",
                "enum": ["none", "partial", "insufficient"],
                "description": _ANSWER_DESCRIPTIONS["uncertainty"],
            },
            "follow_up_questions": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["answer", "claims", "uncertainty", "follow_up_questions"],
    }
