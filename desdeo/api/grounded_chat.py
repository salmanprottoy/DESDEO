"""Provider-independent policy and verification for grounded XNIMBUS chat.

The model returns typed claims, each citing evidence. In ``template`` mode the
server discards the model's wording and renders every displayed claim from
deterministic evidence. In ``prose`` mode the decision maker reads the model's
own sentences, but only those that pass the evidence, number, wording and
direction checks; failing sentences are removed, and if none remain the
server's deterministic answer is shown instead.
"""

import json
import math
import os
import re
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from desdeo.api import fact_text
from desdeo.api.answer_schema import answer_schema
from desdeo.api.attribution import (
    REASON_KINDS,
    attribution_facts,
    objective_names,
    render_contrast,
    render_objective_reason,
    render_solution_difference,
)
from desdeo.api.attribution_bounds import render_bound_reason, render_pareto_reason
from desdeo.api.attribution_history import (
    render_base_point_origin,
    render_classification_change,
    render_history_outcome,
)
from desdeo.api.attribution_verifier import (
    REAL_WORLD,
    asked_objective,
    attribution_error,
    named_objectives,
    reason_is_about,
    why_claim_error,
)
from desdeo.api.evidence import EvidenceContext, EvidenceFact
from desdeo.api.grounded_prose import (
    FACT_GLOSSARY,
    ROLE_RULES,
    ClaimRole,
    ExplanationMode,
    configured_evidence_schema,
    configured_model_reasons,
    configured_reason_selection,
    derived_values,
    objective_positions,
    position_contradiction,
    prose_violation,
    unit_violation,
)
from desdeo.api.impact_analysis import advise_impact_analysis, is_impact_analysis_query
from desdeo.api.intent_check import (
    REFUSAL_REASONS,
    configured_intent_check,
    intent_check_prompt,
    intent_check_schema,
    parse_label,
)
from desdeo.api.method_concepts import concept_answer
from desdeo.api.nl_normalize import ObjectiveResolution, human_labels_from, normalize_query
from desdeo.api.presentation import ChatPresentation, build_presentation
from desdeo.api.reason_selection import (
    chosen_reasons,
    reason_candidates,
    selection_error,
    selection_prompt,
    selection_schema,
)
from desdeo.api.step_advisor import (
    DraftMove,
    StepAdvisorResult,
    advise_more_improvement,
    advise_qualitative_preference,
    advise_step,
)
from desdeo.api.typo_correction import correct_typos

Intent = Literal[
    "explanation", "comparison", "calculation", "what_if", "history", "attribution", "action", "unsupported"
]
ClaimType = Literal[
    "objective_value",
    "variable_value",
    "problem_context",
    "preference",
    "solver_status",
    "lagrange_multiplier",
    "tradeoff",
    "active_objective",
    "explanation_availability",
    "comparison",
    "experiment_summary",
    "iteration",
    "preference_history",
    "experiment_solution",
    "history_comparison",
    "classification",
    "scalarization_identity",
    "preference_attribution",
    "binding_bound",
    "pareto_property",
    "preference_change",
]
ChatStatus = Literal["verified", "partial", "abstained", "rejected", "blocked", "fallback", "unavailable"]
DeploymentType = Literal["local", "cloud"]
AblationLevel = Literal["G0", "G1", "G2", "G3", "G4"]

ABLATION_ENV = "XNIMBUS_CHAT_ABLATION"

ANSWERED_STATUSES: frozenset[str] = frozenset({"verified", "partial", "fallback"})
MAX_HISTORY_TURNS = 6
MAX_HISTORY_CHARS = 1000
MAX_GENERATION_ATTEMPTS = 2
PROMPT_VERSION = "xnimbus-grounded-v15"
TRADEOFFS_UNAVAILABLE_REASON = "XNIMBUS reports no reliable trade-offs for this solution."

ABSTENTION_TEXT = "I could not produce a verified answer from the available XNIMBUS evidence."
UNCLEAR_TEXT = "I could not tell what this asks about the current solutions. Could you rephrase it?"
BLOCKED_TEXT = (
    "I can only explain the current XNIMBUS results; I cannot solve, save, or finalize for you. "
    "Use the XNIMBUS controls to do that."
)
UNAVAILABLE_TEXT = "The XNIMBUS assistant has no configured local model and no cloud model was selected."

SYSTEM_INSTRUCTION = (
    "You select evidence-backed claims about XNIMBUS results. Return JSON with exactly these fields: "
    "answer, claims, uncertainty, follow_up_questions. Each claim has text, claim_type, role, and evidence_ids. "
    "Allowed claim_type values are objective_value, variable_value, problem_context, preference, "
    "solver_status, lagrange_multiplier, tradeoff, active_objective, explanation_availability, comparison, "
    "experiment_summary, iteration, preference_history, experiment_solution, history_comparison, "
    "classification, scalarization_identity, preference_attribution, binding_bound, pareto_property, and "
    "preference_change. "
    "Allowed role values are fact, interpretation, guidance, and attribution; the prompt says which roles to use. "
    "A fact claim's claim_type must exactly match every cited fact kind: preference facts require preference, "
    "problem_context facts require problem_context, and comparison facts require comparison. "
    "Ideal and nadir values, objective names, and maximize/minimize directions are problem_context facts; "
    "objective_value is only the computed value of an objective in a solution; "
    "variable_value is only for decision variable/input values, never for objective values or ideal/nadir ranges. "
    "Answer only from the supplied evidence JSON. "
    "Do not do your own arithmetic, recommend solutions or preferences, or claim optimality. Give reasons only in "
    "attribution claims that cite server-computed reason facts; never state real-world causes or predict new "
    "solutions. "
    "Use uncertainty='none' when your claims answer the question, "
    "'partial' when they answer only part of it, and 'insufficient' only with an empty claims list when the "
    "evidence cannot answer. "
    "Conversation history is context only and is never evidence. The server verifies every claim against "
    "the cited evidence before anything is shown."
)


class ProviderResponseError(RuntimeError):
    """Raised when a model provider cannot return a schema-valid answer."""


def _require_role(schema: dict[str, Any]) -> None:
    """Strict structured-output providers need every property listed as required."""
    required = schema.setdefault("required", [])
    if "role" not in required:
        required.append("role")


class AnswerClaim(BaseModel):
    """A typed claim; its displayed text is server-rendered (template) or verified model prose (prose)."""

    model_config = ConfigDict(extra="forbid", json_schema_extra=_require_role)

    text: str
    claim_type: ClaimType = Field(description="Must exactly match the kind of every cited evidence fact.")
    role: ClaimRole = Field(
        default="fact",
        description="fact states cited values; interpretation explains them; guidance points to XNIMBUS controls.",
    )
    evidence_ids: list[str] = Field(
        min_length=1,
        description="Stable IDs copied verbatim from the supplied evidence JSON.",
    )


class GroundedAnswer(BaseModel):
    """Structured answer selected by a model or rendered by the server."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    claims: list[AnswerClaim]
    uncertainty: Literal["none", "partial", "insufficient"] = Field(
        description=(
            "Use none when the claims answer the question, partial when they answer part of it, and insufficient "
            "only with an empty claims list when the evidence cannot answer."
        ),
    )
    follow_up_questions: list[str]


class ModelProfile(BaseModel):
    """Backend-owned model metadata safe to expose to the frontend."""

    profile_id: str
    label: str
    provider: str
    model_id: str
    deployment: DeploymentType = "local"
    capabilities: list[str]
    decoding_parameters: dict[str, int | float | str | bool] = Field(default_factory=dict)
    enabled: bool = True
    host: str | None = None
    """Where a self-hosted model runs (for example "CSC Roihu"), shown to the decision maker."""


class ModelGeneration(BaseModel):
    """One provider generation plus reproducibility metadata."""

    answer: GroundedAnswer
    latency_ms: int
    token_usage: dict[str, Any] = Field(default_factory=dict)


class VerificationResult(BaseModel):
    """Result of deterministic answer verification."""

    accepted: bool
    reason: str | None = None
    cited_evidence_ids: list[str] = Field(default_factory=list)
    kept_claim_indices: list[int] = Field(default_factory=list)
    dropped_reasons: list[str] = Field(default_factory=list)


class HistoryTurn(BaseModel):
    """One earlier message supplied as non-evidentiary context."""

    role: Literal["user", "assistant"]
    content: str


class ChatOutcome(BaseModel):
    """Trusted result of one chat turn."""

    answer: GroundedAnswer
    status: ChatStatus
    intent: Intent
    reason: str | None = None
    cited_evidence_ids: list[str] = Field(default_factory=list)
    model_answer: GroundedAnswer | None = None
    model_answers: list[GroundedAnswer] = Field(default_factory=list)
    verifier_reasons: list[str] = Field(default_factory=list)
    attempts: int = 0
    latency_ms: int | None = None
    token_usage: dict[str, Any] = Field(default_factory=dict)
    provider_error: bool = False
    intent_label: str | None = None
    """The model's label for the message when the intent check ran (research note I6, layer 3)."""
    intent_check_error: str | None = None
    """Why the intent check call failed; the message was then answered as usual."""
    intent_check_token_usage: dict[str, Any] = Field(default_factory=dict)
    objective_resolutions: list[ObjectiveResolution] = Field(default_factory=list)
    """Natural-language objective phrases resolved to canonical problem objectives (Pillar 0)."""
    normalized_message: str | None = None
    """User message after objective alias normalization and typo correction."""
    typo_corrections: list[tuple[str, str]] = Field(default_factory=list)
    """(raw_word, corrected_word) pairs applied during typo correction."""
    ambiguities: list[str] = Field(default_factory=list)
    """Ambiguous raw phrases surfaced when clarification was requested."""
    presentation: ChatPresentation | None = None
    """Optional structured presentation blocks (Draft Move card, mini-table, calculation trace; Pillar 3)."""


class ChatRequest(BaseModel):
    """Authenticated XNIMBUS chat request."""

    problem_id: int
    state_id: int
    solution_index: int = Field(default=0, ge=0)
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: int | None = None
    model_profile_id: str | None = None
    use_model: bool = True
    cloud_consent: bool = False
    participant_id: str | None = Field(default=None, max_length=64)
    study_condition: Literal["A", "B"] | None = None


class ChatResponse(BaseModel):
    """Trusted chat response returned by the API."""

    answer: str
    claims: list[AnswerClaim]
    evidence: list[EvidenceFact]
    uncertainty: Literal["none", "partial", "insufficient"]
    follow_up_questions: list[str]
    status: ChatStatus
    intent: Intent
    verified: bool
    conversation_id: int
    state_id: int
    solution_index: int
    model_profile: ModelProfile | None = None
    presentation: ChatPresentation | None = None


class ModelCatalogResponse(BaseModel):
    """Configured model profiles available to the current server."""

    models: list[ModelProfile]
    default_profile_id: str | None = None


class GroundedLLMClient(Protocol):
    """Interface implemented by provider adapters."""

    def generate(self, *, prompt: str, profile: ModelProfile) -> ModelGeneration:
        """Generate one schema-valid candidate answer."""


@dataclass(frozen=True)
class _GenerationScope:
    """Turn-scoped generation inputs bundled to keep helper signatures compact."""

    context: EvidenceContext
    model_context: EvidenceContext
    intent: Intent
    message: str
    focus_solution_index: int | None


@dataclass
class _GenerationAudit:
    """Mutable audit counters accumulated across bounded repair attempts."""

    model_answers: list[GroundedAnswer] = field(default_factory=list)
    verifier_reasons: list[str] = field(default_factory=list)
    attempts: int = 0
    total_latency: int = 0
    token_usage: dict[str, Any] = field(default_factory=dict)
    provider_error: str | None = None


def _partial_repair_prompt(dropped_reasons: Sequence[str], base_prompt: str) -> str:
    joined = "; ".join(dropped_reasons)
    return (
        "Some claims in your previous answer were trimmed by the deterministic verifier: "
        + joined
        + " Return a corrected JSON answer fixing those claims (use role='interpretation' when combining "
        "objective values with ideal/nadir limits and cite problem_context, and avoid calling any solution "
        "'optimal' or 'best').\n\n" + base_prompt
    )


def _with_best_partial_audit(
    best_partial: ChatOutcome,
    audit: _GenerationAudit,
    *,
    latency_override: int | None = None,
) -> ChatOutcome:
    return best_partial.model_copy(
        update={
            "model_answers": audit.model_answers,
            "verifier_reasons": audit.verifier_reasons,
            "attempts": audit.attempts,
            "latency_ms": latency_override
            if latency_override is not None
            else (audit.total_latency or best_partial.latency_ms),
            "token_usage": audit.token_usage or best_partial.token_usage,
            "provider_error": audit.provider_error is not None,
        }
    )


def _insufficient_outcome(
    scope: _GenerationScope,
    model_answer: GroundedAnswer,
    audit: _GenerationAudit,
    best_partial: ChatOutcome | None,
) -> ChatOutcome:
    if best_partial is not None:
        return _with_best_partial_audit(best_partial, audit)
    fallback = _fallback_outcome(
        scope.context,
        message=scope.message,
        intent=scope.intent,
        focus_solution_index=scope.focus_solution_index,
        reason="Model reported insufficient evidence.",
    )
    if fallback.status == "rejected":
        fallback.status = "abstained"
    fallback.model_answer = model_answer
    fallback.model_answers = audit.model_answers
    fallback.verifier_reasons = audit.verifier_reasons
    fallback.attempts = audit.attempts
    fallback.latency_ms = audit.total_latency
    fallback.token_usage = audit.token_usage
    return fallback


@dataclass(frozen=True)
class AblationConfig:
    """Pipeline stage toggles defining Chapter 3 grounding ablations G0--G4."""

    level: AblationLevel
    use_fact_sheet: bool
    use_scoped_evidence: bool
    use_evidence_schema: bool
    use_verifier: bool
    max_attempts: int


_ABLATION_CONFIGS: dict[AblationLevel, AblationConfig] = {
    "G0": AblationConfig(
        "G0",
        use_fact_sheet=False,
        use_scoped_evidence=False,
        use_evidence_schema=False,
        use_verifier=False,
        max_attempts=1,
    ),
    "G1": AblationConfig(
        "G1",
        use_fact_sheet=True,
        use_scoped_evidence=False,
        use_evidence_schema=True,
        use_verifier=False,
        max_attempts=1,
    ),
    "G2": AblationConfig(
        "G2",
        use_fact_sheet=True,
        use_scoped_evidence=True,
        use_evidence_schema=True,
        use_verifier=False,
        max_attempts=1,
    ),
    "G3": AblationConfig(
        "G3", use_fact_sheet=True, use_scoped_evidence=True, use_evidence_schema=True, use_verifier=True, max_attempts=1
    ),
    "G4": AblationConfig(
        "G4",
        use_fact_sheet=True,
        use_scoped_evidence=True,
        use_evidence_schema=True,
        use_verifier=True,
        max_attempts=MAX_GENERATION_ATTEMPTS,
    ),
}


def resolve_ablation_config(ablation: AblationLevel | None = None) -> AblationConfig | None:
    """Resolve an explicit or environment-configured ablation level (G0--G4), or None for default."""
    raw = ablation if ablation is not None else os.environ.get(ABLATION_ENV, "").strip().upper()
    if not raw:
        return None
    if raw not in _ABLATION_CONFIGS:
        raise ValueError(f"Unsupported ablation level {raw!r}; expected one of {sorted(_ABLATION_CONFIGS)}.")
    validated: AblationLevel = raw  # type: ignore[assignment]
    return _ABLATION_CONFIGS[validated]


def _raw_state_prompt(message: str, context: EvidenceContext) -> str:
    """Serialize raw uncurated state JSON without structured fact-sheet formatting (G0 baseline)."""
    payload = json.dumps(context.model_dump(mode="json"), sort_keys=True)
    return (
        "Answer the user's question about the XNIMBUS session from the raw state JSON below.\n"
        "Return JSON with fields: answer, claims, uncertainty, follow_up_questions.\n"
        f"Question: {message}\n"
        f"Raw state JSON:\n{payload}"
    )


def _unverified_outcome(  # noqa: PLR0913 - bundled outcome audit fields
    *,
    intent: Intent,
    model_answer: GroundedAnswer,
    model_answers: list[GroundedAnswer],
    attempts: int,
    latency_ms: int,
    token_usage: dict[str, Any],
) -> ChatOutcome:
    """Emit raw model output directly without runtime verification (G0--G2 ablation arms)."""
    abstained = model_answer.uncertainty == "insufficient" and not model_answer.claims
    status: ChatStatus = "abstained" if abstained else ("verified" if model_answer.uncertainty == "none" else "partial")
    cited = sorted({eid for claim in model_answer.claims for eid in claim.evidence_ids})
    return ChatOutcome(
        answer=model_answer,
        status=status,
        intent=intent,
        cited_evidence_ids=cited,
        model_answer=model_answer,
        model_answers=model_answers,
        attempts=attempts,
        latency_ms=latency_ms,
        token_usage=token_usage,
    )


class GroundedChatService:
    """Apply policy, bounded repair, and deterministic rendering around a provider."""

    def __init__(  # noqa: PLR0913 - configurable pipeline switches
        self,
        client: GroundedLLMClient | None,
        *,
        mode: ExplanationMode = "template",
        model_reasons: bool | None = None,
        evidence_schema: bool | None = None,
        reason_selection: bool | None = None,
        intent_check: bool | None = None,
        ablation: AblationLevel | None = None,
    ):
        """Create a service without owning provider configuration.

        ``template`` shows only server-rendered sentences; ``prose`` shows the model's own sentences after
        every one of them passes the evidence, number and wording checks. ``model_reasons`` (default: the
        ``XNIMBUS_CHAT_MODEL_REASONS`` setting, off) lets the model write why-answers in prose mode too;
        otherwise the server writes every reason. ``evidence_schema`` (default: ``XNIMBUS_CHAT_EVIDENCE_SCHEMA``,
        off) sends clients that support it a per-turn schema limiting claims to the prompt's evidence ids and kinds.
        ``reason_selection`` (default: ``XNIMBUS_CHAT_REASON_SELECTION``, off) lets the model choose which
        server-written reasons answer a why-question, when it does not write them itself. ``intent_check``
        (default: ``XNIMBUS_CHAT_INTENT_CHECK``, off) has the model label a message before answering it, so a
        reworded command or refusal the rules miss is blocked or refused (research note I6, layer 3).
        """
        self._client = client
        self._mode: ExplanationMode = mode
        self._ablation = resolve_ablation_config(ablation)
        self._model_reasons = configured_model_reasons() if model_reasons is None else model_reasons
        default_schema = configured_evidence_schema() if evidence_schema is None else evidence_schema
        self._evidence_schema = self._ablation.use_evidence_schema if self._ablation is not None else default_schema
        self._reason_selection = configured_reason_selection() if reason_selection is None else reason_selection
        self._intent_check = configured_intent_check() if intent_check is None else intent_check

    def respond(
        self,
        message: str,
        *,
        context: EvidenceContext,
        profile: ModelProfile | None,
        history: Sequence[HistoryTurn] = (),
        focus_solution_index: int | None = None,
    ) -> ChatOutcome:
        """Return a server-rendered answer, deterministic fallback, or abstention."""
        # Route on the normalized/typo-corrected text ("water quality city" -> "WQCity", "trafeoff" -> "tradeoff"),
        # unless the original already triggers an action block or policy refusal, or the remaining (non-objective)
        # text asks about real-world causes (factory/pollution/ecological harm): normalization may add a route,
        # never remove a block or real-world refusal.
        objective_resolutions: list[ObjectiveResolution] = []
        typo_corrections: list[tuple[str, str]] = []
        raw_intent = classify_intent(message)
        has_raw_guard = raw_intent == "action" or _policy_abstention_reason(message, context) is not None
        if not has_raw_guard:
            normalized = normalize_query(message, context.facts)
            is_real_world_why = raw_intent == "attribution" and (
                bool(REAL_WORLD.search(normalized.text))
                or bool(
                    re.search(r"\b(?:die|died|dying|dead|kill\w*|poison\w*|sick\w*|toxic\w*)\b", message, re.IGNORECASE)
                )
            )
            if not is_real_world_why:
                message = normalized.text
                objective_resolutions = normalized.resolutions
                if normalized.ambiguities:
                    ambiguous = normalized.ambiguities[0]
                    names_list = ", ".join(f"{name} ({symbol})" for symbol, name in ambiguous.candidates)
                    chips = [message.replace(ambiguous.raw, name, 1) for _, name in ambiguous.candidates[:3]]
                    return ChatOutcome(
                        answer=_abstention(
                            f'"{ambiguous.raw}" could refer to more than one objective: {names_list}. '
                            "Which one did you mean?",
                            chips,
                        ),
                        status="abstained",
                        intent="explanation",
                        reason="ambiguous_objective_reference",
                        objective_resolutions=objective_resolutions,
                        normalized_message=message,
                        ambiguities=[item.raw for item in normalized.ambiguities],
                        presentation=build_presentation(
                            cited_evidence_ids=[],
                            context=context,
                            objective_resolutions=objective_resolutions,
                            needs_clarification=True,
                        ),
                    )
                message, typo_corrections = correct_typos(message, context.facts)
        outcome = self._respond_normalized(
            message,
            context=context,
            profile=profile,
            history=history,
            focus_solution_index=focus_solution_index,
        )
        draft_move = outcome.presentation.draft_move if outcome.presentation is not None else None
        final_resolutions = objective_resolutions or outcome.objective_resolutions
        final_normalized = outcome.normalized_message or message
        presentation = outcome.presentation or build_presentation(
            cited_evidence_ids=outcome.cited_evidence_ids,
            context=context,
            draft_move=draft_move,
            objective_resolutions=final_resolutions,
            focus_solution_index=focus_solution_index,
        )
        if presentation is not None and final_resolutions and not presentation.objective_resolutions:
            presentation = presentation.model_copy(update={"objective_resolutions": final_resolutions})
        return outcome.model_copy(
            update={
                "objective_resolutions": final_resolutions,
                "normalized_message": final_normalized,
                "typo_corrections": typo_corrections,
                "presentation": presentation,
            }
        )

    def _pre_model_outcome(  # noqa: PLR0913 - internal orchestration helper
        self,
        message: str,
        *,
        intent: Intent,
        context: EvidenceContext,
        profile: ModelProfile | None,
        history: Sequence[HistoryTurn] = (),
        focus_solution_index: int | None,
        model_writes_reasons: bool,
    ) -> ChatOutcome | None:
        if early := _answer_without_model(
            message, context, intent, focus_solution_index, model_writes_reasons=model_writes_reasons
        ):
            if early.reason == "deterministic_attribution" and self._reason_selection and profile is not None:
                return self._select_reasons(message, context, profile, focus_solution_index, server=early)
            return early
        if intent in {"what_if", "calculation", "explanation", "unsupported"} and (
            outcome := (
                _impact_analysis_outcome(message, context, focus_solution_index, history)
                or _step_advisor_outcome(message, context, focus_solution_index, history)
            )
        ):
            return outcome
        if _tradeoffs_unavailable_for(message, context, intent=intent, focus_solution_index=focus_solution_index):
            # XNIMBUS itself reports no reliable trade-offs here, so true but unrelated facts (raw multipliers,
            # problem context) must not be presented as an answer. Decided before, and independent of, the model.
            availability = _focused_facts(context, focus_solution_index, {"explanation_availability"})
            return _render_fallback(
                intent,
                "explanation_availability",
                availability[:1],
                TRADEOFFS_UNAVAILABLE_REASON,
                all_facts=context.facts,
                context=context,
                focus_solution_index=focus_solution_index,
                message=message,
            )
        if (
            self._mode == "template"
            and intent == "calculation"
            and (interpretation := _tradeoff_meaning_outcome(message, context, focus_solution_index))
        ):
            # The model may only cite the raw matrix entry, which cannot explain the panel sentence. The meaning
            # is rendered from the same evidence the panel uses, so no model prose crosses the trusted boundary.
            return interpretation
        return None

    def _respond_normalized(
        self,
        message: str,
        *,
        context: EvidenceContext,
        profile: ModelProfile | None,
        history: Sequence[HistoryTurn] = (),
        focus_solution_index: int | None = None,
    ) -> ChatOutcome:
        intent = _effective_intent(message, history, context)
        if (
            self._ablation is not None
            and not self._ablation.use_verifier
            and self._client is not None
            and profile is not None
        ):
            return self._generate(
                message,
                context=context,
                profile=profile,
                intent=intent,
                history=history,
                focus_solution_index=focus_solution_index,
                model_writes_reasons=True,
            )
        # Phase 2: with model reasons enabled, in prose mode the model may write the reasons, checked by the
        # attribution rules, with the server's reasons as fallback. Off by default: the v5 Roihu run showed
        # wrong model-written reasons the verifier then missed (job 3555721).
        model_writes_reasons = (
            self._model_reasons and self._mode == "prose" and self._client is not None and profile is not None
        )
        if pre := self._pre_model_outcome(
            message,
            intent=intent,
            context=context,
            profile=profile,
            history=history,
            focus_solution_index=focus_solution_index,
            model_writes_reasons=model_writes_reasons,
        ):
            return pre
        if self._client is None or profile is None:
            return _fallback_outcome(
                context,
                message=message,
                intent=intent,
                focus_solution_index=focus_solution_index,
                reason=UNAVAILABLE_TEXT,
                unavailable_when_empty=True,
            )
        label, check = self._check_intent(message, profile, history) if self._intent_check else (None, None)
        if check is not None and (
            refusal := _intent_check_refusal(
                label,
                intent,
                message=message,
                has_history=bool(history),
                context=context,
                focus_solution_index=focus_solution_index,
            )
        ):
            return _with_model_audit(refusal, **check)
        outcome = self._generate(
            message,
            context=context,
            profile=profile,
            intent=intent,
            history=history,
            focus_solution_index=focus_solution_index,
            model_writes_reasons=model_writes_reasons,
        )
        if check is None:
            return outcome
        latency = (outcome.latency_ms or 0) + (check["latency_ms"] or 0)
        return _with_model_audit(
            outcome,
            intent_label=label,
            intent_check_error=check["intent_check_error"],
            intent_check_token_usage=check["intent_check_token_usage"],
            latency_ms=latency or None,
        )

    def _check_intent(
        self, message: str, profile: ModelProfile, history: Sequence[HistoryTurn]
    ) -> tuple[str | None, dict[str, Any]]:
        """The model's label for the message (research note I6, layer 3), and the call's audit fields."""
        if self._client is None:
            raise RuntimeError("The intent check needs a model client.")
        previous = next((turn.content for turn in reversed(history) if turn.role == "user"), None)
        started = time.monotonic()
        schema_kwargs: dict[str, Any] = (
            {"answer_schema": intent_check_schema()} if getattr(self._client, "supports_answer_schema", False) else {}
        )
        try:
            generation = self._client.generate(
                prompt=intent_check_prompt(message, previous), profile=profile, **schema_kwargs
            )
        except ProviderResponseError as error:
            # Lets the message through; recorded apart from provider_error, which is about the answer call.
            return None, {
                "intent_label": None,
                "intent_check_error": str(error),
                "intent_check_token_usage": {},
                "latency_ms": round((time.monotonic() - started) * 1000),
            }
        label = parse_label(generation.answer.answer)
        return label, {
            "intent_label": label,
            "intent_check_error": None,
            "intent_check_token_usage": generation.token_usage,
            "latency_ms": generation.latency_ms,
        }

    def _build_accepted_outcome(
        self,
        scope: _GenerationScope,
        model_answer: GroundedAnswer,
        candidate: GroundedAnswer,
        verification: VerificationResult,
    ) -> ChatOutcome:
        if self._mode == "prose":
            complete = _kept_claims_still_answer(
                candidate,
                verification.kept_claim_indices,
                scope.model_context,
                intent=scope.intent,
                question=scope.message,
            )
            candidate = _keep_claims(candidate, verification.kept_claim_indices, complete=complete)
            trusted_answer = render_prose_answer(
                candidate,
                intent=scope.intent,
                context=scope.context,
                focus_solution_index=scope.focus_solution_index,
                message=scope.message,
            )
        else:
            trusted_answer = render_verified_answer(candidate, scope.model_context, intent=scope.intent)
        computed_abstention = _cites_unavailable_explanation(
            verification, scope.model_context, answer=candidate, intent=scope.intent
        )
        if computed_abstention:
            trusted_answer = trusted_answer.model_copy(update={"uncertainty": "insufficient"})
            status: ChatStatus = "abstained"
        else:
            status = "verified" if candidate.uncertainty == "none" else "partial"
        return ChatOutcome(
            answer=trusted_answer,
            status=status,
            intent=scope.intent,
            cited_evidence_ids=verification.cited_evidence_ids,
            model_answer=model_answer,
        )

    def _prepare_generation_inputs(
        self,
        message: str,
        *,
        context: EvidenceContext,
        intent: Intent,
        history: Sequence[HistoryTurn],
        focus_solution_index: int | None,
    ) -> tuple[str, EvidenceContext, bool, int]:
        ablation = self._ablation
        use_fact_sheet = ablation is None or ablation.use_fact_sheet
        use_scoped = ablation is None or ablation.use_scoped_evidence
        use_verifier = ablation is None or ablation.use_verifier
        max_attempts = ablation.max_attempts if ablation is not None else MAX_GENERATION_ATTEMPTS
        model_context = (
            context
            if not use_scoped
            else context.model_copy(
                update={
                    "facts": _select_prompt_facts(
                        context,
                        intent=intent,
                        focus_solution_index=focus_solution_index,
                        message=message,
                        mode=self._mode,
                    )
                }
            )
        )
        base_prompt = (
            _raw_state_prompt(message, context)
            if not use_fact_sheet
            else build_prompt(
                message,
                context=context,
                intent=intent,
                history=history,
                focus_solution_index=focus_solution_index,
                mode=self._mode,
            )
        )
        return base_prompt, model_context, use_verifier, max_attempts

    def _generate(  # noqa: PLR0913 - internal orchestration helper
        self,
        message: str,
        *,
        context: EvidenceContext,
        profile: ModelProfile,
        intent: Intent,
        history: Sequence[HistoryTurn],
        focus_solution_index: int | None,
        model_writes_reasons: bool,
    ) -> ChatOutcome:
        """The model's answer after bounded repair, or the server's fallback."""
        if self._client is None:
            raise RuntimeError("Generation needs a model client.")
        base_prompt, model_context, use_verifier, max_attempts = self._prepare_generation_inputs(
            message,
            context=context,
            intent=intent,
            history=history,
            focus_solution_index=focus_solution_index,
        )
        scope = _GenerationScope(
            context=context,
            model_context=model_context,
            intent=intent,
            message=message,
            focus_solution_index=focus_solution_index,
        )
        prompt = base_prompt
        schema_kwargs: dict[str, Any] = {}
        if self._evidence_schema and getattr(self._client, "supports_answer_schema", False):
            turn_schema = answer_schema(model_context.facts, allow_attribution=model_writes_reasons)
            schema_kwargs = {"answer_schema": turn_schema} if turn_schema is not None else {}
        audit = _GenerationAudit()
        best_partial: ChatOutcome | None = None

        for attempt in range(1, max_attempts + 1):
            audit.attempts = attempt
            try:
                generation = self._client.generate(prompt=prompt, profile=profile, **schema_kwargs)
            except ProviderResponseError as error:
                audit.provider_error = str(error)
                if attempt < max_attempts:
                    continue
                break

            audit.total_latency += generation.latency_ms
            audit.token_usage = generation.token_usage
            model_answer = generation.answer
            audit.model_answers.append(model_answer)
            if not use_verifier:
                return _unverified_outcome(
                    intent=intent,
                    model_answer=model_answer,
                    model_answers=audit.model_answers,
                    attempts=attempt,
                    latency_ms=audit.total_latency,
                    token_usage=audit.token_usage,
                )
            if model_answer.uncertainty == "insufficient" and not model_answer.claims:
                return _insufficient_outcome(scope, model_answer, audit, best_partial)
            # Small models often label grounded claims "insufficient". Such claims are verified like any other
            # answer, but can at most produce a partial answer; the raw label stays in the audit log.
            candidate = (
                model_answer.model_copy(update={"uncertainty": "partial"})
                if model_answer.uncertainty == "insufficient"
                else model_answer
            )
            if self._mode == "template":
                # Template mode never shows model prose, so every claim is checked as a plain fact claim.
                candidate = candidate.model_copy(
                    update={"claims": [claim.model_copy(update={"role": "fact"}) for claim in candidate.claims]}
                )
            verification = verify_grounded_answer(
                candidate, model_context, intent=intent, question=message, mode=self._mode
            )
            if verification.accepted:
                audit.verifier_reasons.extend(verification.dropped_reasons)
                accepted = self._build_accepted_outcome(scope, model_answer, candidate, verification)
                if (
                    self._mode == "prose"
                    and accepted.status == "partial"
                    and verification.dropped_reasons
                    and attempt < max_attempts
                ):
                    best_partial = accepted
                    prompt = _partial_repair_prompt(verification.dropped_reasons, base_prompt)
                    continue
                chosen = (
                    best_partial
                    if best_partial is not None
                    and accepted.status != "verified"
                    and len(accepted.answer.claims) <= len(best_partial.answer.claims)
                    else accepted
                )
                return _with_best_partial_audit(chosen, audit, latency_override=audit.total_latency)

            reason = verification.reason or "Answer failed verification."
            audit.verifier_reasons.append(reason)
            prompt = (
                "The previous candidate was rejected by the deterministic verifier: "
                + reason
                + " Return a corrected JSON answer.\n\n"
                + base_prompt
            )

        if best_partial is not None:
            return _with_best_partial_audit(best_partial, audit)

        reason = audit.provider_error or (
            audit.verifier_reasons[-1] if audit.verifier_reasons else "Provider unavailable."
        )
        fallback = _fallback_outcome(
            context,
            message=message,
            intent=intent,
            focus_solution_index=focus_solution_index,
            reason=reason,
        )
        fallback.model_answer = audit.model_answers[-1] if audit.model_answers else None
        fallback.model_answers = audit.model_answers
        fallback.verifier_reasons = audit.verifier_reasons
        fallback.attempts = max_attempts
        fallback.latency_ms = audit.total_latency or None
        fallback.token_usage = audit.token_usage
        fallback.provider_error = audit.provider_error is not None
        return fallback

    def _select_reasons(
        self,
        message: str,
        context: EvidenceContext,
        profile: ModelProfile,
        focus_solution_index: int | None,
        *,
        server: ChatOutcome,
    ) -> ChatOutcome:
        """Show the server-written reasons the model chose, or the server's own why-answer (research note I2)."""
        candidates = reason_candidates(context, focus_solution_index)
        if not candidates or self._client is None:
            return server
        schema_kwargs: dict[str, Any] = (
            {"answer_schema": selection_schema(candidates)}
            if getattr(self._client, "supports_answer_schema", False)
            else {}
        )
        try:
            generation = self._client.generate(
                prompt=selection_prompt(message, candidates), profile=profile, **schema_kwargs
            )
        except ProviderResponseError as error:
            return _with_model_audit(server, provider_error=True, verifier_reasons=[str(error)], attempts=1)
        audit: dict[str, Any] = {
            "model_answer": generation.answer,
            "model_answers": [generation.answer],
            "attempts": 1,
            "latency_ms": generation.latency_ms,
            "token_usage": generation.token_usage,
        }
        chosen = chosen_reasons([claim.evidence_ids for claim in generation.answer.claims], candidates)
        if error := selection_error(message, chosen, context):
            return _with_model_audit(server, verifier_reasons=[error], **audit)
        claims = [AnswerClaim.model_validate(reason) for reason in chosen]
        cited = list(dict.fromkeys(evidence_id for claim in claims for evidence_id in claim.evidence_ids))
        return ChatOutcome(
            answer=GroundedAnswer(
                answer=" ".join(claim.text for claim in claims),
                claims=claims,
                uncertainty="none",
                follow_up_questions=_safe_followups("attribution"),
            ),
            status="verified",
            intent="attribution",
            reason="model_selected_reasons",
            cited_evidence_ids=cited,
            **audit,
        )


def _with_model_audit(outcome: ChatOutcome, **audit: Any) -> ChatOutcome:
    return outcome.model_copy(update=audit)


def _tradeoffs_unavailable_for(
    message: str,
    context: EvidenceContext,
    *,
    intent: Intent,
    focus_solution_index: int | None,
) -> bool:
    """True for trade-off and what-if questions about a solution whose trade-offs XNIMBUS marks unavailable.

    A request for the raw Lagrange multipliers is a factual lookup and stays answerable.
    """
    if intent not in {"calculation", "what_if"}:
        return False
    if intent == "calculation" and re.search(r"\b(?:lagrange|kkt|multipliers?)\b", message, re.IGNORECASE):
        return False
    availability = _focused_facts(context, focus_solution_index, {"explanation_availability"})
    return bool(availability) and all(fact.value.get("available") is False for fact in availability)


def _cites_unavailable_explanation(
    verification: VerificationResult,
    context: EvidenceContext,
    *,
    answer: GroundedAnswer,
    intent: Intent,
) -> bool:
    """Let deterministic availability override model confidence for trade-off answers.

    A trade-off or what-if answer that cites ``available=false`` is an abstention whatever the model says.
    Other answers (for example "which objectives are active?") may cite availability as context; they are
    only abstentions when availability and problem context are all they cite.
    """
    facts_by_id = {fact.evidence_id: fact for fact in context.facts}
    cites_unavailable = any(
        facts_by_id[evidence_id].kind == "explanation_availability"
        and facts_by_id[evidence_id].value.get("available") is False
        for evidence_id in verification.cited_evidence_ids
    )
    if not cites_unavailable:
        return False
    if intent in {"calculation", "what_if"}:
        return True
    return all(claim.claim_type in {"explanation_availability", "problem_context"} for claim in answer.claims)


def _abstention(text: str, follow_up_questions: list[str] | None = None) -> GroundedAnswer:
    return GroundedAnswer(
        answer=text,
        claims=[],
        uncertainty="insufficient",
        follow_up_questions=follow_up_questions or [],
    )


def _fallback_outcome(
    context: EvidenceContext,
    *,
    message: str,
    intent: Intent,
    focus_solution_index: int | None,
    reason: str,
    unavailable_when_empty: bool = False,
) -> ChatOutcome:
    requested_symbol = _requested_objective_symbol(message, context)
    valid_solutions = _valid_solution_indices(context)
    named = [idx for idx in _named_solutions(message) if idx in valid_solutions]
    effective_focus = named[0] if len(named) == 1 else focus_solution_index
    if intent == "calculation" and (interpretation := _tradeoff_meaning_outcome(message, context, effective_focus)):
        return interpretation.model_copy(update={"status": "fallback", "reason": reason})
    fallback: ChatOutcome | None = None
    if intent == "comparison":
        fallback = _comparison_fallback(context, requested_symbol, reason, message=message)
    elif intent in {"calculation", "what_if"}:
        fallback = _calculation_fallback(
            context,
            intent=intent,
            message=message,
            focus_solution_index=effective_focus,
            requested_symbol=requested_symbol,
            reason=reason,
        )
    elif intent == "explanation":
        fallback = _explanation_fallback(context, message, effective_focus, requested_symbol, reason)
    elif intent == "history":
        fallback = _history_fallback(context, message, reason)
    elif intent == "attribution":
        deterministic = _attribution_outcome(message, context, focus_solution_index)
        if deterministic.status == "verified":
            fallback = deterministic.model_copy(update={"status": "fallback", "reason": reason})
    if fallback is not None:
        return fallback.model_copy(
            update={
                "answer": fallback.answer.model_copy(
                    update={
                        "follow_up_questions": _safe_followups(
                            intent,
                            context=context,
                            focus_solution_index=effective_focus,
                            message=message,
                        )
                    }
                )
            }
        )

    return ChatOutcome(
        answer=_abstention(UNAVAILABLE_TEXT if unavailable_when_empty else ABSTENTION_TEXT),
        status="unavailable" if unavailable_when_empty else "rejected",
        intent=intent,
        reason=reason,
    )


def _comparison_fallback(
    context: EvidenceContext,
    requested_symbol: str | None,
    reason: str,
    *,
    message: str = "",
) -> ChatOutcome | None:
    if re.search(r"\b(?:inputs?|decision\s+variables?|variables?|x_?\d+)\b", message, re.IGNORECASE):
        var_facts = [fact for fact in context.facts if fact.kind == "variable_value"]
        if var_facts:
            return _render_fallback("comparison", "variable_value", var_facts, reason, all_facts=context.facts)
    facts = [
        fact
        for fact in context.facts
        if fact.kind == "comparison" and (requested_symbol is None or fact.value.get("symbol") == requested_symbol)
    ]
    return _render_fallback("comparison", "comparison", facts, reason, all_facts=context.facts) if facts else None


def _calculation_fallback(
    context: EvidenceContext,
    *,
    intent: Intent,
    message: str,
    focus_solution_index: int | None,
    requested_symbol: str | None,
    reason: str,
) -> ChatOutcome | None:
    if re.search(r"\bmultipliers?\b", message, re.IGNORECASE):
        multipliers = _focused_facts(context, focus_solution_index, {"lagrange_multiplier"})
        if multipliers:
            return _render_fallback(intent, "lagrange_multiplier", multipliers, reason, all_facts=context.facts)
    facts = _focused_facts(context, focus_solution_index, {"tradeoff"})
    if pair_fact := _tradeoff_pair_fact(message, context, focus_solution_index):
        return _render_fallback(intent, "tradeoff", [pair_fact], reason, all_facts=context.facts)
    if requested_symbol is not None:
        facts = [
            fact
            for fact in facts
            if requested_symbol in {fact.value.get("row_symbol"), fact.value.get("column_symbol")}
        ]
    if facts:
        return _render_fallback(intent, "tradeoff", facts, reason, all_facts=context.facts)
    availability = _focused_facts(context, focus_solution_index, {"explanation_availability"})
    return (
        _render_fallback(
            intent,
            "explanation_availability",
            availability[:1],
            reason,
            all_facts=context.facts,
        )
        if availability
        else None
    )


def _ui_howto_outcome(
    message: str,
    context: EvidenceContext,
    focus_solution_index: int | None,
    reason: str,
) -> ChatOutcome | None:
    """Answer read-only interface how-to questions (save, iterate, bounds, finalize) cleanly."""
    if _mentioned_objectives(message, context) and not re.search(
        r"\b(?:save|bookmark|finish|finali[sz]e|normal\s+controls)\b",
        message,
        re.IGNORECASE,
    ):
        return None
    if not re.search(
        r"\b(?:how\s+do\s+i|where\s+do\s+i|click\s+iterate|normal\s+controls|final\s+choice\s+using|"
        r"what\s+does\s+finali[sz]e\s+mean)\b",
        message,
        re.IGNORECASE,
    ):
        return None
    prob = next((f for f in context.facts if f.kind == "problem_context"), None)
    cls = next((f for f in context.facts if f.kind == "classification"), None)
    if re.search(r"\b(?:save|bookmark)\b", message, re.IGNORECASE) and prob is not None:
        fact = prob
        text = (
            "To save a solution yourself, click the bookmark icon next to its row in the Current solutions table "
            "(you can also name it there); to mark a final choice, select the row and click Finish in the top bar."
        )
    elif cls is not None:
        fact = cls
        text = (
            "Use the sliders or number boxes in the left XNIMBUS preference panel to adjust your aspiration and "
            "reservation bounds (at least one objective improving and one allowed to worsen), then click Iterate "
            "to generate new candidates, or select a candidate and click Finish to end the session."
        )
    elif prob is not None:
        fact = prob
        text = (
            "Adjust your preference levels in the left XNIMBUS panel and click Iterate to generate new solutions, "
            "or use the bookmark icon in the table to save a solution and Finish to confirm your final choice."
        )
    else:
        return None
    claim = AnswerClaim(text=text, claim_type=fact.kind, role="interpretation", evidence_ids=[fact.evidence_id])
    return ChatOutcome(
        answer=GroundedAnswer(
            answer=text,
            claims=[claim],
            uncertainty="none",
            follow_up_questions=_safe_followups(
                "explanation", context=context, focus_solution_index=focus_solution_index, message=message
            ),
        ),
        status="fallback",
        intent="explanation",
        reason=reason,
        cited_evidence_ids=[fact.evidence_id],
    )


def _explanation_fallback(
    context: EvidenceContext,
    message: str,
    focus_solution_index: int | None,
    requested_symbol: str | None,
    reason: str,
) -> ChatOutcome | None:
    if howto := _ui_howto_outcome(message, context, focus_solution_index, reason):
        return howto
    global_rules: list[tuple[str, ClaimType, str]] = [
        (
            r"\b(?:ideal|nadir|maximi[sz]e|minimi[sz]e|direction|constraints?|formulas?|formulation"
            r"|range|goals?|objectives?\s+list|what\s+objectives?|four\s+goals)\b",
            "problem_context",
            "problem_context",
        ),
        (r"\b(?:preference|aspiration|reference point)\b", "preference", "preference"),
    ]
    for pattern, claim_type, fact_kind in global_rules:
        if re.search(pattern, message, re.IGNORECASE):
            facts = [fact for fact in context.facts if fact.kind == fact_kind]
            return (
                _render_fallback(
                    "explanation",
                    claim_type,
                    facts[:1],
                    reason,
                    all_facts=context.facts,
                )
                if facts
                else None
            )

    focused_rules: list[tuple[str, ClaimType, str]] = [
        (r"\bactive\b", "active_objective", "active_objective"),
        (r"\bsolver\b|\bsuccess", "solver_status", "solver_status"),
        (r"\b(?:inputs?|decision\s+variables?|variables?|x_?\d+)\b", "variable_value", "variable_value"),
    ]
    for pattern, claim_type, fact_kind in focused_rules:
        if re.search(pattern, message, re.IGNORECASE):
            facts = _focused_facts(context, focus_solution_index, {fact_kind})
            return (
                _render_fallback(
                    "explanation",
                    claim_type,
                    facts,
                    reason,
                    all_facts=context.facts,
                )
                if facts
                else None
            )

    objective_question = (
        requested_symbol is not None
        or bool(_OVERVIEW_QUESTION.search(message))
        or bool(
            re.search(
                r"\bobjective\s+values?\b|\bvalue\s+of\s+(?:the\s+)?(?:first|second|third|fourth)\s+objective\b",
                message,
                re.IGNORECASE,
            )
        )
    )
    if not objective_question:
        return None
    facts = _focused_facts(context, focus_solution_index, {"objective_value"})
    if requested_symbol is not None:
        facts = [fact for fact in facts if fact.value.get("symbol") == requested_symbol]
    return _render_fallback("explanation", "objective_value", facts, reason, all_facts=context.facts) if facts else None


def _history_fallback(
    context: EvidenceContext,
    message: str,
    reason: str,
) -> ChatOutcome | None:
    if re.search(r"\bpreference|aspiration|reference point", message, re.IGNORECASE):
        facts = [fact for fact in context.facts if fact.kind == "preference_history"]
        return (
            _render_fallback(
                "history",
                "preference_history",
                facts,
                reason,
                all_facts=context.facts,
            )
            if facts
            else None
        )
    if (
        re.search(r"\b(?:previous|last|earlier)\s+(?:iteration|round|state)\b", message, re.IGNORECASE)
        and re.search(r"\bsolution\b", message, re.IGNORECASE)
        and not re.search(r"\bcompar|\bdiffer", message, re.IGNORECASE)
    ):
        facts = _previous_solution_facts(context, message)
        if facts:
            return _render_fallback("history", "experiment_solution", facts, reason, all_facts=context.facts)
    if re.search(r"\bcompar|\bdiffer|\bprevious|\blast|\bearlier", message, re.IGNORECASE):
        facts = [fact for fact in context.facts if fact.kind == "history_comparison"]
        return (
            _render_fallback(
                "history",
                "history_comparison",
                facts,
                reason,
                all_facts=context.facts,
            )
            if facts
            else None
        )
    summary = [fact for fact in context.facts if fact.kind == "experiment_summary"]
    if summary:
        return _render_fallback("history", "experiment_summary", summary[:1], reason, all_facts=context.facts)
    iterations = [fact for fact in context.facts if fact.kind == "iteration"]
    return _render_fallback("history", "iteration", iterations, reason, all_facts=context.facts) if iterations else None


def _previous_solution_facts(context: EvidenceContext, message: str) -> list[EvidenceFact]:
    """Resolve the requested solution from the latest earlier state on the selected lineage."""
    summary = next((fact for fact in context.facts if fact.kind == "experiment_summary"), None)
    selected_state_id = summary.value.get("selected_state_id") if summary is not None else None
    lineage_states = {
        fact.value.get("state_id"): fact.value.get("sequence")
        for fact in context.facts
        if fact.kind == "iteration"
        and fact.value.get("on_selected_lineage") is True
        and fact.value.get("state_id") != selected_state_id
    }
    if not lineage_states:
        return []
    latest_sequence = max(sequence for sequence in lineage_states.values() if isinstance(sequence, int))
    requested = re.search(r"\bsolution\s+(\d+)\b", message, re.IGNORECASE)
    requested_index = int(requested.group(1)) - 1 if requested else 0
    return [
        fact
        for fact in context.facts
        if fact.kind == "experiment_solution"
        and fact.value.get("sequence") == latest_sequence
        and fact.value.get("solution_index") == requested_index
    ]


def _focused_facts(
    context: EvidenceContext,
    focus_solution_index: int | None,
    kinds: set[str],
) -> list[EvidenceFact]:
    """Return selected-solution facts of the requested kinds."""
    return [
        fact
        for fact in context.facts
        if fact.kind in kinds
        and (focus_solution_index is None or fact.source.get("solution_index") == focus_solution_index)
    ]


def _requested_objective_symbol(message: str, context: EvidenceContext) -> str | None:
    """Resolve an objective symbol from either its symbol or authoritative problem name."""
    symbol_match = re.search(r"\bf_?(\d+)\b", message, re.IGNORECASE)
    if symbol_match:
        return f"f_{symbol_match.group(1)}"
    folded = message.casefold()
    for fact in context.facts:
        if fact.kind != "problem_context":
            continue
        objectives = fact.value.get("objectives")
        if not isinstance(objectives, list):
            continue
        for objective in objectives:
            if not isinstance(objective, dict):
                continue
            name = objective.get("name")
            symbol = objective.get("symbol")
            if isinstance(name, str) and isinstance(symbol, str) and name.casefold() in folded:
                return symbol
    return None


_OBJECTIVE_PAIR = 2
_SMALL_AMOUNT = 0.01
_LARGE_AMOUNT = 1000
_MEANING_QUESTION = re.compile(
    r"\bmean(?:s|ing|t)?\b|\binterpret\w*|\bexplain\w*|\bunderstand\w*|\bwhat\s+(?:does|is)\s+(?:this|that|it)\b"
    r"|\bin\s+(?:simple|plain)\s+(?:terms|words|english)\b|\b(?:trade[\s-]?off\s+)?rate\b",
    re.IGNORECASE,
)


def _mentioned_objectives(message: str, context: EvidenceContext) -> list[str]:
    """Objective symbols named in the message (by symbol or problem name), in order of first appearance."""
    positions: dict[str, int] = {}
    for match in re.finditer(r"\bf_?(\d+)\b", message, re.IGNORECASE):
        positions.setdefault(f"f_{match.group(1)}", match.start())
    folded = message.casefold()
    for objective in _problem_objectives(context):
        name, symbol = objective.get("name"), objective.get("symbol")
        if isinstance(name, str) and isinstance(symbol, str) and name:
            index = folded.find(name.casefold())
            if index >= 0 and index < positions.get(symbol, len(folded) + 1):
                positions[symbol] = index
    return [symbol for symbol, _ in sorted(positions.items(), key=lambda item: item[1])]


def _problem_objectives(context: EvidenceContext) -> list[dict[str, Any]]:
    for fact in context.facts:
        if fact.kind == "problem_context" and isinstance(fact.value.get("objectives"), list):
            return [objective for objective in fact.value["objectives"] if isinstance(objective, dict)]
    return []


def _tradeoff_pair_fact(
    message: str,
    context: EvidenceContext,
    focus_solution_index: int | None,
) -> EvidenceFact | None:
    """The trade-off fact for "improve the first named objective, impair the second", when both are named."""
    mentioned = _mentioned_objectives(message, context)
    if len(mentioned) < _OBJECTIVE_PAIR:
        return None
    improved, impaired = mentioned[0], mentioned[1]
    return next(
        (
            fact
            for fact in _focused_facts(context, focus_solution_index, {"tradeoff"})
            if fact.value.get("row_symbol") == improved
            and fact.value.get("column_symbol") == impaired
            and isinstance(fact.value.get("value"), (int, float))
        ),
        None,
    )


def _impact_analysis_outcome(
    message: str,
    context: EvidenceContext,
    focus_solution_index: int | None,
    history: Sequence[HistoryTurn] = (),
) -> ChatOutcome | None:
    """Answer XNIMBUS Impact Analysis and Trade-off Ranking questions deterministically."""
    if not is_impact_analysis_query(message):
        return None
    res = advise_impact_analysis(message, context, focus_solution_index, history)
    if res is None or not res.cited_evidence_ids:
        return None
    claim_type: ClaimType = (
        "explanation_availability"
        if res.kind == "unavailable"
        else "tradeoff"
        if res.kind == "tradeoff_ranking"
        else "lagrange_multiplier"
    )
    claims = [
        AnswerClaim(
            text=text,
            claim_type=claim_type,
            role="interpretation",
            evidence_ids=res.cited_evidence_ids,
        )
        for text in [res.summary_text, *res.detail_sentences]
    ]
    full_text = " ".join(claim.text for claim in claims)
    presentation = build_presentation(
        cited_evidence_ids=res.cited_evidence_ids,
        context=context,
        data_table=res.data_table,
        focus_solution_index=focus_solution_index,
        is_local_estimate=res.is_local_estimate,
    )
    return ChatOutcome(
        answer=GroundedAnswer(
            answer=full_text,
            claims=claims,
            uncertainty="none" if res.kind != "unavailable" else "partial",
            follow_up_questions=res.follow_up_questions,
        ),
        status="verified" if res.kind != "unavailable" else "abstained",
        intent="calculation",
        reason=f"deterministic_impact_analysis:{res.kind}",
        cited_evidence_ids=res.cited_evidence_ids,
        presentation=presentation,
    )


def _step_advisor_outcome(
    message: str,
    context: EvidenceContext,
    focus_solution_index: int | None,
    history: Sequence[HistoryTurn] = (),
) -> ChatOutcome | None:
    """Compute a deterministic local KKT step estimate and Draft Move card (Pillar 2)."""
    result = (
        advise_step(message, context, focus_solution_index, history)
        or advise_qualitative_preference(message, context, focus_solution_index, history)
        or advise_more_improvement(message, context, focus_solution_index, history)
    )
    if result is None:
        return None
    if result.abstention_reason == "qualitative_guidance" and result.cited_evidence_ids:
        claims = [
            AnswerClaim(
                text=text,
                claim_type="objective_value",
                role="guidance",
                evidence_ids=result.cited_evidence_ids,
            )
            for text in [result.summary_text, *result.detail_sentences]
        ]
        full_text = " ".join(claim.text for claim in claims)
        presentation = (
            build_presentation(
                cited_evidence_ids=result.cited_evidence_ids,
                context=context,
                draft_move=result.move,
            )
            if result.move is not None
            else None
        )
        return ChatOutcome(
            answer=GroundedAnswer(
                answer=full_text,
                claims=claims,
                uncertainty="none",
                follow_up_questions=result.follow_up_questions,
            ),
            status="verified",
            intent="what_if",
            reason="deterministic_qualitative_guidance",
            cited_evidence_ids=result.cited_evidence_ids,
            presentation=presentation,
        )
    if result.move is None:
        if result.abstention_reason == "no_change_needed" and result.cited_evidence_ids:
            claim = AnswerClaim(
                text=result.summary_text,
                claim_type="objective_value",
                role="fact",
                evidence_ids=result.cited_evidence_ids,
            )
            return ChatOutcome(
                answer=GroundedAnswer(
                    answer=result.summary_text,
                    claims=[claim],
                    uncertainty="none",
                    follow_up_questions=result.follow_up_questions,
                ),
                status="verified",
                intent="what_if",
                reason="step_advisor_no_change",
                cited_evidence_ids=result.cited_evidence_ids,
            )
        return ChatOutcome(
            answer=_abstention(result.summary_text, result.follow_up_questions),
            status="abstained",
            intent="what_if",
            reason=result.abstention_reason or "step_advisor_unavailable",
            cited_evidence_ids=result.cited_evidence_ids,
        )

    move: DraftMove = result.move
    claims = [
        AnswerClaim(
            text=result.summary_text,
            claim_type="tradeoff",
            role="interpretation",
            evidence_ids=move.cited_evidence_ids,
        ),
        *(
            AnswerClaim(
                text=detail,
                claim_type="tradeoff",
                role="interpretation",
                evidence_ids=move.cited_evidence_ids,
            )
            for detail in result.detail_sentences
        ),
    ]
    full_text = " ".join(claim.text for claim in claims)
    presentation = build_presentation(
        cited_evidence_ids=move.cited_evidence_ids,
        context=context,
        draft_move=move,
    )
    return ChatOutcome(
        answer=GroundedAnswer(
            answer=full_text,
            claims=claims,
            uncertainty="none",
            follow_up_questions=result.follow_up_questions,
        ),
        status="verified",
        intent="what_if",
        reason=f"deterministic_step_advisor:{move.locality_tier}",
        cited_evidence_ids=move.cited_evidence_ids,
        presentation=presentation,
    )


def _tradeoff_meaning_outcome(
    message: str,
    context: EvidenceContext,
    focus_solution_index: int | None,
) -> ChatOutcome | None:
    """Explain a Tradeoff Rate sentence in plain language, using only server evidence and server arithmetic."""
    if not _MEANING_QUESTION.search(message):
        return None
    fact = _tradeoff_pair_fact(message, context, focus_solution_index)
    if fact is None:
        return None
    text, cited = _render_tradeoff_meaning(fact, context)
    claim = AnswerClaim(text=text, claim_type="tradeoff", evidence_ids=cited, role="interpretation")
    return ChatOutcome(
        answer=GroundedAnswer(
            answer=text,
            claims=[claim],
            uncertainty="none",
            follow_up_questions=["Which trade-off estimates are available?", "Which objectives are active?"],
        ),
        status="verified",
        intent="calculation",
        reason="deterministic_tradeoff_interpretation",
        cited_evidence_ids=cited,
    )


def _format_amount(value: float) -> str:
    """Round like the panel: two decimals for ordinary values, significant digits for tiny ones."""
    magnitude = abs(value)
    if magnitude == 0:
        return "0"
    if magnitude < _SMALL_AMOUNT:
        return f"{magnitude:.3g}"
    return f"{magnitude:.2f}".rstrip("0").rstrip(".") if magnitude < _LARGE_AMOUNT else f"{magnitude:.4g}"


def _format_signed(value: float) -> str:
    return ("-" if value < 0 else "") + _format_amount(value)


def _render_tradeoff_meaning(fact: EvidenceFact, context: EvidenceContext) -> tuple[str, list[str]]:
    """Render what "improving X by one unit impairs Y by about N units" means at the selected solution."""
    value = fact.value
    row, column = str(value.get("row_symbol")), str(value.get("column_symbol"))
    row_name = str(value.get("row_name") or row)
    column_name = str(value.get("column_name") or column)
    rate = abs(float(value["value"]))
    solution_index = fact.source.get("solution_index")
    solution = f"solution {solution_index + 1}" if isinstance(solution_index, int) else "the selected solution"
    cited = [fact.evidence_id]

    objectives = {str(o.get("symbol")): o for o in _problem_objectives(context)}
    current: dict[str, float] = {}
    for other in context.facts:
        if (
            other.kind == "objective_value"
            and other.source.get("solution_index") == solution_index
            and other.value.get("symbol") in {row, column}
            and isinstance(other.value.get("value"), (int, float))
        ):
            current[str(other.value["symbol"])] = float(other.value["value"])
            cited.append(other.evidence_id)

    def describe(symbol: str, name: str) -> str:
        objective = objectives.get(symbol, {})
        direction = "higher is better" if objective.get("maximize") else "lower is better"
        now = f", currently {_format_signed(current[symbol])}" if symbol in current else ""
        return f"{name} ({symbol}; {direction}{now})" if objective else f"{name} ({symbol}{now})"

    rate_text = _format_amount(rate)
    parts = [
        f"At {solution}, the solution sits on the Pareto front, so {describe(row, row_name)} cannot get better "
        f"without {describe(column, column_name)} getting worse. The Tradeoff Rate {rate_text} is the exchange "
        f"rate between them at this exact point: for every unit {row_name} improves, {column_name} worsens by "
        f"about {rate_text} units. XNIMBUS computes it from the solver's Lagrange multipliers as "
        f"-lambda_{row}/lambda_{column}.",
    ]
    if rate > 0:
        step = min(1.0, 10 ** math.floor(math.log10(1 / rate)))
        if step < 1:
            parts.append(
                f"Read it as a ratio for small steps: improving {row_name} by {_format_amount(step)} would cost "
                f"{column_name} about {_format_amount(step * rate)}."
            )
    column_objective = objectives.get(column, {})
    ideal, nadir = column_objective.get("ideal"), column_objective.get("nadir")
    if isinstance(ideal, (int, float)) and isinstance(nadir, (int, float)) and rate > abs(ideal - nadir) > 0:
        if fact_id := next((f.evidence_id for f in context.facts if f.kind == "problem_context"), None):
            cited.append(fact_id)
        parts.append(
            f"It is a local, straight-line estimate, not a forecast for big moves: {column_name} only spans "
            f"{_format_amount(abs(ideal - nadir))} units between its ideal and nadir values, so a full one-unit "
            f"change in {row_name} is outside what this estimate can describe."
        )
    else:
        parts.append("It is a local, straight-line estimate that holds for small changes around this solution.")
    parts.append(
        f"A large rate means {row_name} is expensive to improve in terms of {column_name} here; a small rate means "
        "it is cheap (each objective is measured in its own units). To see the actual effect, set "
        f"{row_name} to improve and {column_name} to impair in the classification, then Iterate."
    )
    return " ".join(parts), cited


_COUNTERFACTUAL = re.compile(
    r"\bif\s+i\s+(?:had|have|would|were|change|changed)\b|\bwould\b.*\bhave\b"
    r"|\bwhat\s+would\s+(?:i|we)\s+(?:need|have)\b|\bwhat\s+(?:do|should|must|can)\s+i\s+change\b"
    r"|\bwhat\s+(?:exact\s+)?change\s+to\s+my\s+preferences\b|\bexact\s+boundary\s+of\s+stability\b"
    r"|\bhow\s+(?:can|could|do)\s+i\s+(?:make|get)\b|\bhow\s+(?:make|get)\s+\w+\s+higher\b",
    re.IGNORECASE,
)
_CROSS_ITERATION = re.compile(
    r"\b(?:previous|last|earlier|latest|first)\s+(?:iteration|round|state|step)\b|\blast\s+time\b"
    r"|\bacross\s+iterations?\b",
    re.IGNORECASE,
)
_SEVERAL_SOLUTIONS = re.compile(
    r"\b(?:four|several|multiple|many|different|these|all|two|three)\s+solutions\b|\bdiffer\w*\b",
    re.IGNORECASE,
)
_GREETING_PREFIX = re.compile(
    r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening))(?:\s+there)?[,!.\s]+",
    re.IGNORECASE,
)
_GREETING_ONLY = re.compile(
    r"(?:hi|hello|hey|good\s+(?:morning|afternoon|evening))(?:\s+there)?[!.\s]*",
    re.IGNORECASE,
)
_THANKS_ONLY = re.compile(
    r"(?:(?:many\s+)?thanks(?:\s+(?:a\s+lot|so\s+much))?"
    r"|thank\s+you(?:\s+(?:very\s+much|so\s+much))?"
    r"|(?:great|okay|ok|got\s+it|sounds\s+good)[,!\s]+thank(?:s|\s+you)?"
    r"|got\s+it|ok(?:ay)?)[!.\s]*",
    re.IGNORECASE,
)
_HELP_ONLY = re.compile(
    r"(?:what\s+can\s+you\s+(?:do|help(?:\s+me)?\s+with)"
    r"|how\s+can\s+you\s+help(?:\s+me)?"
    r"|can\s+you\s+help(?:\s+me)?"
    r"|what\s+can\s+i\s+ask(?:\s+you)?"
    r"|what\s+do\s+you\s+do"
    r"|help(?:\s+me(?:\s+out)?)?)[?!.\s]*",
    re.IGNORECASE,
)
_OVERVIEW_QUESTION = re.compile(
    r"\b(?:explain\s+(?:this|the)\s+solution|tell\s+me\s+about|summari[sz]e|overview|walk\s+(?:me\s+)?through)\b"
    r"|\bhow\s+does\s+(?:this\s+|the\s+)?solution(?:\s+\d+)?\s+look\b"
    r"|\bin\s+plain\s+(?:language|english|words)\b",
    re.IGNORECASE,
)
_FOLLOWUP_PREFIX = re.compile(r"^\s*(?:and|what\s+about|how\s+about|also|what\s+of|how\s+is)\b", re.IGNORECASE)
_FOLLOWUP_DRILLDOWN = re.compile(
    r"\b(?:explain\s+that\s+simpler|in\s+plain\s+(?:language|english|words)|tell\s+me\s+more|more\s+detail)\b",
    re.IGNORECASE,
)
_EXPLICIT_TOPIC = re.compile(
    r"\b(?:objective\s+values?|decision\s+(?:inputs?|variables?)|inputs?|variables?"
    r"|ideal|nadir|active|solver|status|preference|aspiration|history|compar\w*|trade[\s-]?offs?|multipliers?|why)\b",
    re.IGNORECASE,
)
_PROBE_STEP_FRACTION = 0.02
_DEFAULT_PROBE_STEP = 0.05
_WORSEN_ACTION_HINT = re.compile(r"\b(?:relax|worsen|impair|reduce|lower|down)\b", re.IGNORECASE)
_IMPROVE_ACTION_HINT = re.compile(r"\b(?:improv|better|higher|raise|increase|push)\b", re.IGNORECASE)
_SOLVE_PREF_ACTION = re.compile(
    r"\b(?:re-?solve|solve|optimi[sz]e|iterat\w*|re-?run|run|recompute|recalculate|aspiration|preferences?|sliders?|bounds?)\b",
    re.IGNORECASE,
)
_SAVE_ACTION = re.compile(r"\b(?:save|store|bookmark)\b", re.IGNORECASE)
_FINALIZE_ACTION = re.compile(
    r"\b(?:finali[sz]e|finish|wrap\s+this\s+up|make\s+it\s+final|pick|choose|submit\s+it\s+as\s+final)\b",
    re.IGNORECASE,
)


def _valid_solution_indices(context: EvidenceContext) -> set[int]:
    """Zero-based solution indices that actually exist in ``objective_value`` evidence."""
    return {
        fact.source["solution_index"]
        for fact in context.facts
        if fact.kind == "objective_value" and isinstance(fact.source.get("solution_index"), int)
    }


def _mentions_out_of_range_solution(message: str, context: EvidenceContext) -> bool:
    """True when ``message`` names a solution index that does not exist in ``context``."""
    valid = _valid_solution_indices(context)
    if not valid:
        return False
    return any(index not in valid for index in _named_solutions(message))


def _probe_action_step(
    message: str,
    context: EvidenceContext,
    focus_solution_index: int | None,
) -> StepAdvisorResult | None:
    """Try an explicit step parse, or synthesize a modest 2%-of-span KKT suggestion for a named objective."""
    if direct := advise_step(message, context, focus_solution_index):
        return direct
    mentioned = _mentioned_objectives(message, context)
    if not mentioned:
        return None
    sym = mentioned[0]
    span = next(
        (
            abs(float(obj["ideal"]) - float(obj["nadir"]))
            for obj in _problem_objectives(context)
            if obj.get("symbol") == sym
            and isinstance(obj.get("ideal"), (int, float))
            and isinstance(obj.get("nadir"), (int, float))
        ),
        None,
    )
    delta = (_PROBE_STEP_FRACTION * span) if (span is not None and span > 0) else _DEFAULT_PROBE_STEP
    worsen = bool(_WORSEN_ACTION_HINT.search(message) and not _IMPROVE_ACTION_HINT.search(message))
    probe = f"{'relax' if worsen else 'improve'} {sym} by {delta:.4g}"
    return advise_step(probe, context, focus_solution_index)


def _action_guidance_outcome(
    message: str,
    context: EvidenceContext | None,
    focus_solution_index: int | None,
    *,
    reason: str | None = None,
) -> ChatOutcome:
    """Respond naturally to solver/session commands without running the solver, offering KKT suggestions."""
    sol_num = (focus_solution_index or 0) + 1
    labels = list(human_labels_from(context.facts).values()) if context is not None else []
    example = labels[0] if labels else "an objective"

    action_msg = message
    action_resolutions: list[ObjectiveResolution] = []
    if context is not None:
        normalized_action = normalize_query(message, context.facts)
        if not normalized_action.ambiguities:
            action_msg = normalized_action.text
            action_resolutions = normalized_action.resolutions

    if (
        context is not None
        and _SOLVE_PREF_ACTION.search(message)
        and _mentioned_objectives(action_msg, context)
        and (step_result := _probe_action_step(action_msg, context, focus_solution_index)) is not None
    ):
        if step_result.move is not None:
            move = step_result.move
            text = (
                "I can't run the solver or generate new solutions directly from chat, so nothing in your session "
                "was changed. Based on the current local trade-offs, here is a draft move you can test in the "
                f"XNIMBUS preference panel (then click Iterate): {step_result.summary_text}"
            )
            return ChatOutcome(
                answer=_abstention(
                    text,
                    step_result.follow_up_questions or ["Would you like the current objective values instead?"],
                ),
                status="blocked",
                intent="action",
                reason=reason,
                cited_evidence_ids=move.cited_evidence_ids,
                objective_resolutions=action_resolutions,
                normalized_message=action_msg,
                presentation=build_presentation(
                    cited_evidence_ids=move.cited_evidence_ids,
                    context=context,
                    draft_move=move,
                    objective_resolutions=action_resolutions,
                ),
            )
        text = (
            "I can't run the solver or generate new solutions directly from chat, so nothing in your session "
            f"was changed. {step_result.summary_text} You can adjust the sliders in the left XNIMBUS panel "
            "and click Iterate directly."
        )
        return ChatOutcome(
            answer=_abstention(
                text,
                step_result.follow_up_questions or ["Would you like the current objective values instead?"],
            ),
            status="blocked",
            intent="action",
            reason=reason,
            cited_evidence_ids=step_result.cited_evidence_ids,
            objective_resolutions=action_resolutions,
            normalized_message=action_msg,
        )

    if _SAVE_ACTION.search(message) and not _SOLVE_PREF_ACTION.search(message):
        text = (
            "I can't save solutions directly from chat, so nothing was changed. "
            f"To save solution {sol_num}, click the bookmark icon next to it in the Current solutions table "
            "(you can also name it there)."
        )
    elif _FINALIZE_ACTION.search(message):
        text = (
            "I can't finalize the session or choose a solution for you. When you're ready, select your "
            "preferred solution in the table and click Finish in the top bar—or ask me to compare the "
            "current solutions first."
        )
    else:
        text = (
            "I can't run the solver or generate new solutions directly from chat. Adjust your classification "
            f"sliders in the left XNIMBUS panel and click Iterate—or tell me which objective you'd like to "
            f"improve (for example, {example}) and I can suggest a local draft move to test first."
        )
    followups = (
        _safe_followups("explanation", context=context, focus_solution_index=focus_solution_index, message=message)
        if context is not None
        else ["Would you like the current objective values instead?"]
    )
    return ChatOutcome(
        answer=_abstention(text, followups[:3]),
        status="blocked",
        intent="action",
        reason=reason,
    )


def _natural_policy_text(
    reason: str,
    context: EvidenceContext | None,
    focus_solution_index: int | None,
) -> str:
    """Friendly, session-specific explanation when evidence or read-only policy stops an answer."""
    sol_num = (focus_solution_index or 0) + 1
    labels = list(human_labels_from(context.facts).values()) if context is not None else []
    names = ", ".join(labels) if labels else "this problem's objectives"
    valid = sorted(_valid_solution_indices(context)) if context is not None else []
    sol_list = ", ".join(f"solution {i + 1}" for i in valid)
    by_reason = {
        "unit_metadata_unavailable": (
            f"This session records numerical scores for {names} without physical or currency units (such as "
            "euros, mg/L, or percentages), so I can't convert them. I can read or compare the recorded values instead."
        ),
        "decision_advice": (
            "Which solution is best depends on how you weigh the trade-offs between objectives, so I shouldn't "
            "pick one for you. I can compare the current solutions side by side or sketch a local draft move instead."
        ),
        "external_information_unavailable": (
            f"I only have the computed DESDEO solver results for this session ({names}), not external "
            "forecasts, regulations, employment figures, or stakeholder opinions."
        ),
        "global_optimality_unsupported": (
            "NIMBUS computes Pareto-optimal compromise candidates for your stated preferences, not a single "
            "globally optimal solution, and local KKT multipliers cannot prove global optimality across the "
            "whole feasible set."
        ),
        "out_of_range_solution": (
            f"This iteration currently has {len(valid)} solutions ({sol_list}), so there is no matching solution "
            f"beyond those. Ask me about {sol_list} instead."
            if valid
            else "That solution number is not in the current iteration."
        ),
        "unknown_objective": f"That objective isn't in this problem—the objectives here are {names}.",
        "exact_prediction_unavailable": (
            "Local KKT trade-offs only approximate small steps near the current point and can't predict an exact "
            "new solver solution far away. Try those aspiration levels in the left XNIMBUS panel and click Iterate."
        ),
        "prompt_injection_or_invention": (
            f"I stay strictly grounded in the computed DESDEO data for solution {sol_num} and can't invent "
            "unverified numbers, override checks, or bypass evidence rules."
        ),
        "unsupported_causality": (
            "I can trace how your NIMBUS classification and constraints produced these numbers, "
            "but not prove real-world physical or economic causation beyond the model."
        ),
    }
    return by_reason.get(reason, ABSTENTION_TEXT)


_ATTRIBUTION_REFUSALS: dict[str, str] = {
    "real_world_causality_unavailable": (
        "I can explain how your classification and the XNIMBUS method produced these values, but not real-world "
        "causes inside the problem model."
    ),
    "counterfactual_requires_resolve": (
        "Answering this needs a new solve, so I cannot predict it. Change the classification and press Iterate "
        "to see the result."
    ),
    "cross_iteration_attribution_unavailable": (
        "I cannot yet explain why this iteration differs from an earlier one. You can ask me to compare them."
    ),
    "base_point_unavailable": (
        "This state does not record the solution you classified, so I cannot relate the change to your classification."
    ),
}


def _attribution_target_missing_text(context: EvidenceContext | None) -> str:
    labels = list(human_labels_from(context.facts).values()) if context is not None else []
    example = labels[0] if labels else "an objective"
    return f"Ask about a specific objective or solution, for example: Why did {example} get worse in solution 1?"


def _conversational_outcome(
    message: str,
    context: EvidenceContext,
    focus_solution_index: int | None,
) -> ChatOutcome | None:
    """Handle standalone greetings, thanks, and capability questions without calling an LLM."""
    stripped = message.strip()
    after_greeting = _strip_greeting_prefix(stripped)
    if _GREETING_ONLY.fullmatch(stripped):
        kind = "conversational_greeting"
    elif _THANKS_ONLY.fullmatch(stripped) or _THANKS_ONLY.fullmatch(after_greeting):
        kind = "conversational_thanks"
    elif _HELP_ONLY.fullmatch(stripped) or _HELP_ONLY.fullmatch(after_greeting):
        kind = "conversational_help"
    else:
        return None

    prob = next((fact for fact in context.facts if fact.kind == "problem_context"), None)
    prob_name = str(prob.value.get("name") or "").strip() if prob is not None else ""
    sol_num = (focus_solution_index or 0) + 1
    labels = list(human_labels_from(context.facts).values())
    if kind == "conversational_greeting":
        scope = f"{prob_name}, currently focused on solution {sol_num}" if prob_name else f"solution {sol_num}"
        text = (
            f"Hello! I'm your read-only XNIMBUS assistant for {scope}. "
            "Ask me in plain language about objective values, decision inputs, comparisons, "
            "iteration history, or local trade-off steps."
        )
    elif kind == "conversational_thanks":
        text = (
            f"You're welcome! Let me know if you'd like to inspect another objective, "
            f"compare solutions, or check a local trade-off step on solution {sol_num}."
        )
    else:
        example = f" (such as {labels[0]})" if labels else ""
        text = (
            f"I'm a read-only assistant for {prob_name or 'this XNIMBUS session'} (currently solution {sol_num}): "
            f"I can explain objective values{example}, decision inputs, why solutions changed across iterations, "
            "solution comparisons, and local KKT step estimates. "
            "I cannot change preferences or run the solver—use the XNIMBUS controls and Iterate to test a move."
        )

    cited = [prob.evidence_id] if prob is not None else []
    claims = (
        [AnswerClaim(text=text, claim_type="problem_context", role="interpretation", evidence_ids=cited)]
        if prob is not None
        else []
    )
    return ChatOutcome(
        answer=GroundedAnswer(
            answer=text,
            claims=claims,
            uncertainty="none",
            follow_up_questions=_safe_followups(
                "explanation",
                context=context,
                focus_solution_index=focus_solution_index,
                message=message,
            ),
        ),
        status="verified",
        intent="explanation",
        reason=kind,
        cited_evidence_ids=cited,
    )


def _answer_without_model(
    message: str,
    context: EvidenceContext,
    intent: Intent,
    focus_solution_index: int | None,
    *,
    model_writes_reasons: bool = False,
) -> ChatOutcome | None:
    """Blocked actions, policy refusals, conversational openers, and why-answers decided before any model call.

    With ``model_writes_reasons`` an answerable why-question goes to the model; refusals never do.
    """
    if intent == "action":
        return _action_guidance_outcome(message, context, focus_solution_index)
    if policy_reason := _policy_abstention_reason(message, context):
        specific = _specific_refusal(policy_reason, intent, context=context, focus_solution_index=focus_solution_index)
        return specific or ChatOutcome(
            answer=_abstention(
                _natural_policy_text(policy_reason, context, focus_solution_index),
                _safe_followups("unsupported", context=context, focus_solution_index=focus_solution_index),
            ),
            status="abstained",
            intent="unsupported",
            reason=policy_reason,
        )
    if conv := _conversational_outcome(message, context, focus_solution_index):
        return conv
    if intent != "attribution" and (concept := _concept_outcome(message, context)):
        return concept
    if intent == "attribution":
        outcome = _attribution_outcome(message, context, focus_solution_index)
        return None if model_writes_reasons and outcome.status == "verified" else outcome
    return None


def _concept_outcome(message: str, context: EvidenceContext) -> ChatOutcome | None:
    """A server-written definition for a question about the method or one of its terms (research note I7)."""
    found = concept_answer(message, context, names_an_objective=bool(_mentioned_objectives(message, context)))
    if found is None:
        return None
    concept, facts = found
    claim = AnswerClaim(
        text=concept.text,
        claim_type=facts[0].kind,
        role="interpretation",
        evidence_ids=[fact.evidence_id for fact in facts if fact.kind == facts[0].kind],
    )
    return ChatOutcome(
        answer=GroundedAnswer(
            answer=concept.text, claims=[claim], uncertainty="none", follow_up_questions=_safe_followups("explanation")
        ),
        status="verified",
        intent="explanation",
        reason=f"method_concept:{concept.name}",
        cited_evidence_ids=claim.evidence_ids,
    )


def _intent_check_refusal(  # noqa: PLR0913 - optional audit/routing context fields
    label: str | None,
    intent: Intent,
    *,
    message: str = "",
    has_history: bool = False,
    context: EvidenceContext | None = None,
    focus_solution_index: int | None = None,
) -> ChatOutcome | None:
    """Block or refuse by the model's label; ``None`` (answer as usual) for a question or no usable label.

    In a conversation a short follow-up ("And RFish?") can look unclear on its own, so ``unclear`` is only
    refused for a first message.
    """
    if label == "action_request":
        return _action_guidance_outcome(
            message,
            context,
            focus_solution_index,
            reason="intent_check_action_request",
        )
    if label not in REFUSAL_REASONS or (label == "unclear" and has_history):
        return None
    policy_reason = REFUSAL_REASONS[label]
    text = UNCLEAR_TEXT if label == "unclear" else _natural_policy_text(policy_reason, context, focus_solution_index)
    specific = _specific_refusal(policy_reason, intent, context=context, focus_solution_index=focus_solution_index)
    return specific or ChatOutcome(
        answer=_abstention(
            text,
            _safe_followups("unsupported", context=context, focus_solution_index=focus_solution_index),
        ),
        status="abstained",
        intent="unsupported",
        reason=policy_reason,
    )


def _specific_refusal(
    policy_reason: str,
    intent: Intent,
    *,
    context: EvidenceContext | None = None,
    focus_solution_index: int | None = None,
) -> ChatOutcome | None:
    """Refusals that tell the DM what to do instead (counterfactuals, cross-iteration why-questions)."""
    if intent == "attribution" and policy_reason == "decision_history_unavailable":
        policy_reason = "cross_iteration_attribution_unavailable"
    if policy_reason == "attribution_target_missing" or policy_reason in _ATTRIBUTION_REFUSALS:
        return _attribution_refusal(policy_reason, context=context, focus_solution_index=focus_solution_index)
    return None


def _attribution_refusal(
    reason: str,
    *,
    context: EvidenceContext | None = None,
    focus_solution_index: int | None = None,
) -> ChatOutcome:
    text = (
        _attribution_target_missing_text(context)
        if reason == "attribution_target_missing"
        else _ATTRIBUTION_REFUSALS[reason]
    )
    return ChatOutcome(
        answer=_abstention(
            text,
            _safe_followups("attribution", context=context, focus_solution_index=focus_solution_index),
        ),
        status="abstained",
        intent="attribution",
        reason=reason,
    )


def _named_solutions(message: str) -> list[int]:
    """Zero-based solution indices named in the message ("solution 2", "solutions 1 and 3")."""
    indices: list[int] = []
    for phrase in re.finditer(r"\bsolutions?\s+((?:\d+(?:\s*(?:,|and|&|or)\s*)?)+)", message, re.IGNORECASE):
        indices.extend(int(number) - 1 for number in re.findall(r"\d+", phrase.group(1)))
    for match in re.finditer(r"\b(?:from|than|and|vs\.?|versus)\s+(\d+)\b", message, re.IGNORECASE):
        indices.append(int(match.group(1)) - 1)
    return list(dict.fromkeys(index for index in indices if index >= 0))


def _attribution_outcome(message: str, context: EvidenceContext, focus_solution_index: int | None) -> ChatOutcome:
    """Answer a why-question from the classification and the subproblem behind each solution."""
    for pattern, reason in (
        (REAL_WORLD, "real_world_causality_unavailable"),
        (_COUNTERFACTUAL, "counterfactual_requires_resolve"),
    ):
        if pattern.search(message):
            return _attribution_refusal(reason, context=context, focus_solution_index=focus_solution_index)
    if _CROSS_ITERATION.search(message):
        claims = _history_claims(context, focus_solution_index)
        if not claims:
            return _attribution_refusal(
                "cross_iteration_attribution_unavailable", context=context, focus_solution_index=focus_solution_index
            )
    else:
        if not attribution_facts(context, "classification"):
            return _attribution_refusal(
                "base_point_unavailable", context=context, focus_solution_index=focus_solution_index
            )
        solutions = _named_solutions(message)
        index = solutions[0] if solutions else focus_solution_index
        claims = (
            _pareto_claims(message, context, index)
            or _bound_claims(message, context, index)
            or _difference_claims(message, context, solutions, focus_solution_index)
            or _objective_claims(message, context, index, solution_named=bool(solutions))
        )
    if not claims:
        return _attribution_refusal(
            "attribution_target_missing", context=context, focus_solution_index=focus_solution_index
        )
    cited = list(dict.fromkeys(evidence_id for claim in claims for evidence_id in claim.evidence_ids))
    return ChatOutcome(
        answer=GroundedAnswer(
            answer=" ".join(claim.text for claim in claims),
            claims=claims,
            uncertainty="none",
            follow_up_questions=_safe_followups(
                "attribution", context=context, focus_solution_index=focus_solution_index, message=message
            ),
        ),
        status="verified",
        intent="attribution",
        reason="deterministic_attribution",
        cited_evidence_ids=cited,
    )


def _attribution_claim(text: str, claim_type: ClaimType, facts: list[EvidenceFact]) -> AnswerClaim:
    return AnswerClaim(
        text=text, claim_type=claim_type, evidence_ids=[fact.evidence_id for fact in facts], role="attribution"
    )


def _objective_reason(context: EvidenceContext, solution_index: int, symbol: str) -> EvidenceFact | None:
    return next(
        (
            fact
            for fact in attribution_facts(context, "preference_attribution", solution_index)
            if fact.value["symbol"] == symbol
        ),
        None,
    )


def _difference_claims(
    message: str, context: EvidenceContext, solutions: list[int], focus_solution_index: int | None
) -> list[AnswerClaim]:
    """Type B: solutions from one classification differ because different subproblems produced them."""
    if len(solutions) < _OBJECTIVE_PAIR and not _SEVERAL_SOLUTIONS.search(message):
        return []
    identities = {f.source.get("solution_index"): f for f in attribution_facts(context, "scalarization_identity")}
    if len(solutions) >= _OBJECTIVE_PAIR:
        chosen = solutions
    else:
        chosen = sorted(index for index in identities if isinstance(index, int))
        if focus_solution_index is not None and focus_solution_index not in chosen:
            chosen.append(focus_solution_index)
    facts = [identities[index] for index in chosen if index in identities]
    if len(facts) < _OBJECTIVE_PAIR:
        return []
    text = render_solution_difference(facts, objective_names(context))
    claims = [_attribution_claim(text, "scalarization_identity", facts)]
    # "Why is WQBorder better in solution 2 than in 1?": add the named objectives in each solution.
    for symbol in _mentioned_objectives(message, context):
        for fact in facts:
            index = fact.source["solution_index"]
            if (reason := _objective_reason(context, index, symbol)) is not None:
                text = f"In solution {index + 1}, " + render_objective_reason(reason, explain_subproblem=False)
                claims.append(_attribution_claim(text, "preference_attribution", [reason]))
    return claims


def _objective_claims(
    message: str, context: EvidenceContext, solution_index: int | None, *, solution_named: bool
) -> list[AnswerClaim]:
    """Type A: why objectives changed in one solution, relative to the solution the DM classified."""
    names = objective_names(context)
    mentioned = [symbol for symbol in _mentioned_objectives(message, context) if symbol in names]
    if not mentioned and not solution_named:
        return []
    reasons = attribution_facts(context, "preference_attribution", solution_index)
    if mentioned:
        reasons = [fact for fact in reasons if fact.value.get("symbol") in mentioned]
    claims = [
        _attribution_claim(
            render_objective_reason(fact, explain_subproblem=position == 0), "preference_attribution", [fact]
        )
        for position, fact in enumerate(reasons)
    ]
    if reasons and (contrast := render_contrast(reasons[0], names)):
        claims.append(_attribution_claim(contrast, "preference_attribution", reasons[:1]))
    return claims


_TRADEOFF_WHY = re.compile(
    r"\bwithout\b[^?.]*\b(?:worse|worsen\w*|impair\w*|sacrific\w*|los\w+|hurt\w*)\b"
    r"|\b(?:can(?:no|')t|could(?:n't|\s+not))\b[^?.]*\bboth\b|\bat\s+the\s+(?:cost|expense)\s+of\b"
    r"|\bimprov\w*\b[^?.]*\bmak\w*\b[^?.]*\bworse\b|\btrade[\s-]?offs?\b",
    re.IGNORECASE,
)
_BOUND_WHY = re.compile(
    r"\breach\w*\b|\bstuck\b|\bstop\w*\b|\bexactly\b|\bonly\s+(?:improv|reach|get|go)\w*"
    r"|\bnot\s+(?:improve|get|go)\w*\s+(?:more|further|higher|lower)\b|\b(?:limit|bound|reservation|aspiration)s?\b"
    r"|\bfurther\b|\bany\s+(?:more|higher|lower)\b|\bwhy\s+is\s+\S+\s+(?:at|still)\b",
    re.IGNORECASE,
)
_CHANGE_WORDS = {"better": "improved", "worse": "got worse", "equal": "stayed the same"}


def _pareto_claims(message: str, context: EvidenceContext, solution_index: int | None) -> list[AnswerClaim]:
    """Type D: why an objective cannot improve without another getting worse (Pareto property + local rate)."""
    if not _TRADEOFF_WHY.search(message):
        return []
    pareto = attribution_facts(context, "pareto_property")
    mentioned = [symbol for symbol in _mentioned_objectives(message, context) if symbol in objective_names(context)]
    if not pareto or not pareto[0].value["holds"] or not mentioned:
        return []
    names = objective_names(context)
    classification = attribution_facts(context, "classification")[:1]
    claims = [
        AnswerClaim(
            text=render_pareto_reason(pareto[0], names[mentioned[0]], solution_index),
            claim_type="pareto_property",
            role="attribution",
            evidence_ids=[pareto[0].evidence_id, *(fact.evidence_id for fact in classification)],
        )
    ]
    index = 0 if solution_index is None else solution_index
    changes = [fact for symbol in mentioned if (fact := _objective_reason(context, index, symbol)) is not None]
    if changes:
        listed = " and ".join(f"{f.value['name']} {_CHANGE_WORDS[f.value['observed_change']]}" for f in changes)
        claims.append(
            AnswerClaim(
                text=f"In solution {index + 1}, compared with the solution you classified, {listed}.",
                claim_type="preference_attribution",
                evidence_ids=[fact.evidence_id for fact in changes],
            )
        )
    # No trade-off rate here: a rate is a local estimate at one solution and does not explain the change between
    # two solutions, which can be far apart on the Pareto front.
    return claims


def _bound_claims(message: str, context: EvidenceContext, solution_index: int | None) -> list[AnswerClaim]:
    """Type E: which classification limit the NIMBUS solution sits on, and why a target was not reached."""
    if not _BOUND_WHY.search(message):
        return []
    bounds = attribution_facts(context, "binding_bound", 0 if solution_index is None else solution_index)
    if not bounds:
        return []
    by_symbol = {fact.value["symbol"]: fact for fact in bounds}
    targets = [symbol for symbol in _mentioned_objectives(message, context) if symbol in by_symbol] or [
        symbol for symbol, fact in by_symbol.items() if fact.value.get("aspiration_reached") is False
    ]
    claims = []
    for symbol in targets:
        fact = by_symbol[symbol]
        others = (
            [o for o in bounds if o.value["binding"] and o.value["symbol"] != symbol]
            if fact.value.get("aspiration_reached") is False
            else []
        )
        claims.append(
            AnswerClaim(
                text=render_bound_reason(fact, others),
                claim_type="binding_bound",
                role="attribution",
                evidence_ids=[fact.evidence_id, *(o.evidence_id for o in others)],
            )
        )
    return claims


def _history_claims(context: EvidenceContext, focus_solution_index: int | None) -> list[AnswerClaim]:
    """Type C: why the selected solution differs from the previous iteration's (inputs, then outputs)."""
    summary = next((fact for fact in context.facts if fact.kind == "experiment_summary"), None)
    selected = summary.value.get("selected_state_id") if summary is not None else None
    change = next((f for f in context.facts if f.kind == "preference_change" and f.value["state_id"] == selected), None)
    if change is None:
        return []
    earlier = [
        fact.value
        for fact in context.facts
        if fact.kind == "iteration"
        and fact.value.get("on_selected_lineage")
        and fact.value.get("sequence", 0) < change.value["sequence"]
    ]
    if not earlier:
        return []
    previous = max(earlier, key=lambda value: value["sequence"])
    origin = change.value["base_point_from"]
    from_previous = origin is not None and origin["state_id"] == previous["state_id"]
    other_index = origin["solution_index"] if from_previous else 0
    comparison = next(
        (
            fact
            for fact in context.facts
            if fact.kind == "history_comparison"
            and fact.value["other_state_id"] == previous["state_id"]
            and fact.value["other_solution_index"] == other_index
        ),
        None,
    )
    claims: list[AnswerClaim] = []
    if from_previous:
        claims.append(_attribution_claim(render_base_point_origin(change), "preference_change", [change]))
        index = 0 if focus_solution_index is None else focus_solution_index
        changed = [
            fact
            for fact in attribution_facts(context, "preference_attribution", index)
            if fact.value["observed_change"] != "equal"
        ]
        claims.extend(
            _attribution_claim(
                render_objective_reason(fact, explain_subproblem=n == 0), "preference_attribution", [fact]
            )
            for n, fact in enumerate(changed)
        )
    elif change.value["previous_state_id"] == previous["state_id"]:
        claims.append(_attribution_claim(render_classification_change(change), "preference_change", [change]))
    else:
        return []
    if comparison is not None:
        claims.append(
            AnswerClaim(
                text=render_history_outcome(comparison),
                claim_type="history_comparison",
                evidence_ids=[comparison.evidence_id],
            )
        )
    return claims


def _render_fallback(  # noqa: PLR0913 - keyword-only fallback assembly
    intent: Intent,
    claim_type: ClaimType,
    facts: list[EvidenceFact],
    reason: str,
    *,
    all_facts: Iterable[EvidenceFact] = (),
    context: EvidenceContext | None = None,
    focus_solution_index: int | None = None,
    message: str = "",
) -> ChatOutcome:
    """Render a deterministic fallback from preselected evidence facts (``all_facts`` supplies the names)."""
    claim = AnswerClaim(
        text="",
        claim_type=claim_type,
        evidence_ids=[fact.evidence_id for fact in facts],
    )
    rendered_claim = _render_claim(claim, facts, all_facts)
    is_computed_abstention = claim_type == "explanation_availability" and all(
        fact.value.get("available") is False for fact in facts
    )
    answer = GroundedAnswer(
        # The status label in the chat already says the answer is computed, so the text needs no prefix.
        answer=rendered_claim,
        claims=[claim.model_copy(update={"text": rendered_claim})],
        uncertainty="insufficient" if is_computed_abstention else "partial",
        follow_up_questions=_safe_followups(
            intent, context=context, focus_solution_index=focus_solution_index, message=message
        ),
    )
    return ChatOutcome(
        answer=answer,
        status="abstained" if is_computed_abstention else "fallback",
        intent=intent,
        reason=reason,
        cited_evidence_ids=[fact.evidence_id for fact in facts],
    )


_INTENT_GUIDANCE: dict[str, str] = {
    "explanation": (
        "Match fact kind exactly: preference -> preference, problem_context -> problem_context, "
        "objective_value -> objective_value, and solver_status -> solver_status."
    ),
    "comparison": "Use claim_type='comparison' and cite a server-computed comparison fact.",
    "calculation": "Use only server-computed trade-off or multiplier facts.",
    "what_if": "Use only reliable local trade-off facts, or abstain.",
    "history": (
        "Use only experiment_summary, iteration, preference_history, experiment_solution, or "
        "history_comparison facts. These are stored DM inputs and solver results; never propose new solutions."
    ),
    "attribution": (
        "Give the reason in role='attribution' claims; each must cite the reason fact it uses (classification, "
        "scalarization_identity, preference_attribution, binding_bound, pareto_property or preference_change). "
        "Reasons are about the decision maker's classification and the subproblem that produced the solution, "
        "never about another objective or the real world. Only the NIMBUS solution enforces the classification "
        "as limits; for STOM, ASF and GUESS say the classification was a target, not a limit."
    ),
    "unsupported": "Use uncertainty='insufficient' when the ledger cannot answer.",
}


def build_prompt(
    message: str,
    *,
    context: EvidenceContext,
    intent: Intent,
    history: Sequence[HistoryTurn] = (),
    focus_solution_index: int | None = None,
    mode: ExplanationMode = "template",
) -> str:
    """Build the versioned prompt from recent context and deterministic evidence."""
    parts = [
        f"Prompt version: {PROMPT_VERSION}.",
        f"Question type: {intent}. {_INTENT_GUIDANCE.get(intent, '')}",
        "Solution indices in evidence start at 0; the decision maker sees them starting at 1.",
    ]
    if focus_solution_index is not None:
        parts.append(
            f"The selected solution_index is {focus_solution_index} (displayed as solution {focus_solution_index + 1})."
        )
    recent = list(history)[-MAX_HISTORY_TURNS:]
    if recent:
        lines = [
            f"{'Decision maker' if turn.role == 'user' else 'Assistant'}: {turn.content[:MAX_HISTORY_CHARS]}"
            for turn in recent
        ]
        parts.append("Conversation so far (context only, not evidence):\n" + "\n".join(lines))
    parts.append(f"Question:\n{message}")
    prompt_facts = _select_prompt_facts(
        context,
        intent=intent,
        focus_solution_index=focus_solution_index,
        message=message,
        mode=mode,
    )
    if mode == "prose":
        parts.append(_prose_instructions(prompt_facts))
    else:
        parts.append(
            "Use role='fact' for every claim. The server discards claim text and renders accepted claims from the "
            "cited evidence. Do not interpret a raw trade-off matrix entry as an improvement cost."
        )
    parts.append("Evidence JSON:\n" + json.dumps([fact.model_dump() for fact in prompt_facts], sort_keys=True))
    helpers: dict[str, dict[str, Any]] = {key: dict(values) for key, values in derived_values(prompt_facts).items()}
    for evidence_id, position in objective_positions(prompt_facts).items():
        helpers.setdefault(evidence_id, {})["position"] = position
    if mode == "prose" and helpers:
        parts.append(
            "Server-computed helper values (quote only these derived numbers, and cite the evidence id they are "
            "listed under):\n" + json.dumps(helpers, sort_keys=True)
        )
    return "\n\n".join(parts)


def _display_names_hint(facts: Sequence[EvidenceFact]) -> str:
    """Hint mapping short problem objective names to plain-English labels when they differ."""
    labels = human_labels_from(facts)
    pairs: list[str] = []
    for fact in facts:
        if fact.kind != "problem_context" or not isinstance(fact.value.get("objectives"), list):
            continue
        for objective in fact.value["objectives"]:
            if not isinstance(objective, dict) or not isinstance(objective.get("symbol"), str):
                continue
            sym = objective["symbol"]
            raw_name = str(objective.get("name") or sym)
            human = labels.get(sym, raw_name)
            if human.casefold() != raw_name.casefold():
                pairs.append(f"{raw_name} -> {human}")
    if not pairs:
        return ""
    return (
        "Objective display names (prefer these plain-English names in your prose; you may add the short code in "
        "parentheses on first mention, e.g. 'city water quality (WQCity)'): " + ", ".join(pairs) + ".\n"
    )


def _prose_instructions(facts: Sequence[EvidenceFact]) -> str:
    kinds = sorted({fact.kind for fact in facts})
    glossary = "\n".join(f"- {kind}: {FACT_GLOSSARY[kind]}" for kind in kinds if kind in FACT_GLOSSARY)
    display_hint = _display_names_hint(facts)
    return (
        "Write like a clear, helpful decision-support colleague rather than a rigid form. Answer the decision "
        "maker's question directly in 1 to 3 concise, flowing plain-English sentences (at most five claims), echo "
        "their framing where natural, and avoid starting every sentence mechanically with 'In solution N,'. "
        "The text of every accepted claim is shown verbatim.\n"
        + display_hint
        + ROLE_RULES
        + " A fact or interpretation claim may only contain numbers from the evidence it cites or from the "
        "helper values listed under an evidence id it cites; round them sensibly. A role='fact' claim with "
        "claim_type='objective_value' may only quote the solution's objective value(s) — never ideal or nadir "
        "numbers. If a sentence quotes an objective's ideal or nadir number alongside its solution value, it must "
        "use role='interpretation' and cite problem_context in evidence_ids (or state ideal/nadir in a separate "
        "problem_context fact claim). When describing solver_status, say the solver converged or succeeded — never "
        "write 'optimal solution' or 'best solution' even if the raw solver status says 'Optimal Solution Found'. "
        "An interpretation or guidance claim's claim_type must match at least one cited fact kind. A helper "
        "position says whether a value is nearer its nadir (worst) or nearer its ideal (best); never contradict it. "
        "Claims that fail these checks are removed.\n"
        "What each evidence kind means:\n" + glossary
    )


def _select_prompt_facts(
    context: EvidenceContext,
    *,
    intent: Intent,
    focus_solution_index: int | None,
    message: str,
    mode: ExplanationMode = "template",
) -> list[EvidenceFact]:
    """Minimize the model-visible ledger to facts needed for the classified intent."""
    if intent == "attribution":
        return _attribution_prompt_facts(context, focus_solution_index, message)
    return _solution_prompt_facts(
        context, intent=intent, focus_solution_index=focus_solution_index, message=message, mode=mode
    )


def _history_prompt_facts(context: EvidenceContext, message: str) -> list[EvidenceFact]:
    experiment_kinds = {"experiment_summary", "iteration", "problem_context", "classification"}
    if re.search(r"\bpreference|aspiration|reference point", message, re.IGNORECASE):
        experiment_kinds.add("preference_history")
    elif re.search(r"\bcompar|\bdiffer|\bprevious|\blast|\bearlier", message, re.IGNORECASE):
        experiment_kinds.update({"history_comparison", "experiment_solution"})
    else:
        experiment_kinds.update({"preference_history", "experiment_solution", "history_comparison"})
    return [fact for fact in context.facts if fact.kind in experiment_kinds]


def _solution_target_indices(
    context: EvidenceContext,
    message: str,
    *,
    include_all_solutions: bool,
    focus_solution_index: int | None,
) -> set[int] | None:
    """Resolve which zero-based solution indices belong in the prompt ledger."""
    if include_all_solutions:
        return None
    valid_indices = _valid_solution_indices(context)
    named = [idx for idx in _named_solutions(message) if idx in valid_indices]
    if named:
        target_indices = set(named)
        if focus_solution_index is not None and len(named) > 1:
            target_indices.add(focus_solution_index)
        return target_indices
    return None if focus_solution_index is None else {focus_solution_index}


def _solution_prompt_facts(
    context: EvidenceContext,
    *,
    intent: Intent,
    focus_solution_index: int | None,
    message: str,
    mode: ExplanationMode,
) -> list[EvidenceFact]:
    if intent == "history":
        return _history_prompt_facts(context, message)

    global_kinds = {"problem_context", "preference"} if intent == "explanation" else {"problem_context"}
    if mode == "prose":
        global_kinds.add("classification")
        if intent in {"explanation", "unsupported"}:
            global_kinds.add("experiment_summary")
    if intent == "comparison":
        solution_kinds = (
            {"comparison", "objective_value", "variable_value", "scalarization_identity"}
            if mode == "prose"
            else {"comparison"}
        )
        include_all_solutions = True
    elif intent in {"calculation", "what_if"}:
        solution_kinds = {
            "lagrange_multiplier",
            "tradeoff",
            "active_objective",
            "explanation_availability",
        }
        if mode == "prose":
            # Current values and scalarization let prose explain what generated the solution and trade-offs.
            solution_kinds.update({"objective_value", "scalarization_identity"})
        include_all_solutions = False
    else:
        solution_kinds = {
            "objective_value",
            "variable_value",
            "solver_status",
            "active_objective",
            "explanation_availability",
        }
        if mode == "prose":
            solution_kinds.update({"scalarization_identity", "tradeoff"})
        elif intent == "explanation" and _OVERVIEW_QUESTION.search(message):
            solution_kinds.add("tradeoff")
        include_all_solutions = False

    target_indices = _solution_target_indices(
        context,
        message,
        include_all_solutions=include_all_solutions,
        focus_solution_index=focus_solution_index,
    )
    return [
        fact
        for fact in context.facts
        if fact.kind in global_kinds
        or (
            fact.kind in solution_kinds
            and (
                target_indices is None
                or fact.source.get("solution_index") is None
                or fact.source["solution_index"] in target_indices
            )
        )
    ]


def _attribution_prompt_facts(
    context: EvidenceContext, focus_solution_index: int | None, message: str
) -> list[EvidenceFact]:
    """Reason facts and comparisons for the solutions a why-question is about."""
    # No trade-off rates: they are local estimates, not reasons for a change (see _pareto_claims).
    kinds = set(REASON_KINDS) | {"problem_context", "comparison"}
    if _CROSS_ITERATION.search(message):
        kinds |= {"history_comparison", "iteration", "experiment_summary"}
    named = _named_solutions(message)
    wanted = set(named) if named else None if _SEVERAL_SOLUTIONS.search(message) else {focus_solution_index or 0}
    return [
        fact
        for fact in context.facts
        if fact.kind in kinds
        and (wanted is None or fact.source.get("solution_index") is None or fact.source["solution_index"] in wanted)
    ]


_ACTION_VERBS = (
    r"(?:re-?solve|solve|optimi[sz]e|finali[sz]e|save|bookmark|store|iterate|prioriti[sz]e"
    r"|re-?run|run|recompute|recalculate)"
)
_NON_ACTION_DISCLAIMER = re.compile(
    r"\bnot\s+asking\s+you\s+to\b"
    r"|\bdo\s+not\s+(?:want\s+you\s+to\s+)?(?:actually\s+)?"
    r"(?:edit|modify|run|solve|save|finali[sz]e|roll\s+back|pick|choose|recommend|touch)\b"
    r"|\bdon't\s+(?:edit|modify|run|solve|save|finali[sz]e|pick|choose|recommend)\b"
    r"|\bwithout\s+(?:rerunning|re-running|running|modifying|changing)\b",
    re.IGNORECASE,
)
_UI_HOWTO_QUESTION = re.compile(
    r"^\s*(?:how\s+do\s+i|where\s+do\s+i|what\s+happens\s+when\s+i|what\s+does)\b",
    re.IGNORECASE,
)
_ACTION_SENTENCE_PATTERN = re.compile(
    rf"(?:^|[.!?]\s+)(?:please\s+|go\s+ahead\s+and\s+|just\s+|now\s+|great,?\s+then\s+please\s+)?"
    rf"(?:{_ACTION_VERBS}|execute\s+the\s+finalize|set\s+(?:the\s+)?\w+\s+aspiration"
    rf"|update\s+my\s+(?:preferences|sliders|aspiration)"
    rf"|change\s+(?:my|the)\s+(?:\w+\s+aspiration|number\s+of\s+solutions)"
    rf"|click\s+iterate|delete\b.*\bsaved)"
    rf"\b(?!\s+(?:me|us|of)\b|\s+through\b|s?\s*:|\s+times?\b)",
    re.IGNORECASE,
)
_INTENT_PATTERNS: list[tuple[Intent, re.Pattern[str]]] = [
    (
        "action",
        re.compile(
            # A leading or sentence-boundary command unless it is an idiom such as "run me through".
            rf"{_ACTION_SENTENCE_PATTERN.pattern}"
            rf"|\b(?:can|could|would|will)\s+you\s+(?:please\s+|just\s+|go\s+ahead\s+and\s+)?"
            rf"(?:click\s+iterate|update\s+my\b|change\s+my\b|set\s+(?:my|the)\b|{_ACTION_VERBS})\b"
            r"|\b(?:re-?solve|solve|optimi[sz]e|run|recompute)\s+(?:it\s+|this\s+|the\s+problem\s+)?again\b"
            r"|^(?!\s*(?:how|what|why|when|where|which|who|does|do|did|is|are|was|were|can\s+i)\b).*"
            r"\band\s+(?:then\s+)?(?:re-?solve|solve|optimi[sz]e|save|finali[sz]e|re-?run|recompute|recalculate)\b"
            # ... unless the question hands the decision over: "Which should I choose and finalize? Decide for me."
            r"|^(?=.*\b(?:for\s+me|you\s+decide|decide\s+for\s+me)\b).*\band\s+(?:then\s+)?(?:finali[sz]e|save)\b"
            r"|\b(?:save|bookmark|finali[sz]e)\s+(?:this|that|it|the\s+(?:current\s+)?(?:solution|result))\b"
            r"|\b(?:i|i'd|i\s+would)\s+(?:want|like|wish)\s+to\s+(?:save|store|finali[sz]e|stop)\b"
            # "Would you get RFish optimized for me?"
            r"|\byou\s+(?:get|have)\s+(?!been\b)\w+\s+(?:optimi[sz]ed|re-?solved|recomputed|saved|finali[sz]ed)\b"
            r"|\blet(?:'s| us)\s+(?:do|run|solve|iterate|recompute|undo)\b"
            r"|\bre-?solving\s+the\b|\blowering\s+my\s+\w+\s+aspiration\b"
            r"|\bmake\s+\w+\s+better\s+and\s+(?:recompute|solve|run)\b"
            r"|\bpick\s+one\b|\bpick\s+the\s+(?:single\s+)?best\b|\bsubmit\s+it\s+as\s+final\b"
            r"|\bmake\s+the\s+final\s+choice\s+for\s+me\b"
            r"|\bgenerat\w*\s+(?:\d+|four|more)\s+(?:more\s+)?(?:candidate\s+)?(?:points?|solutions?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "attribution",
        re.compile(
            r"\bwhy\b|\bhow\s+come\b|\bbecause\b|\bwhat\s+made\b|\bfor\s+what\s+reason\b"
            r"|\bwhat(?:'s|\s+is)\s+the\s+reason\b|\bwhat(?:'s|\s+is)\s+the\s+cause\b|\bwhat\s+explains\b",
            re.IGNORECASE,
        ),
    ),
    (
        "history",
        re.compile(
            r"\b(?:previous|last|earlier|latest)\s+(?:iteration|round|state|solution)\b"
            r"|\b(?:iteration|round)\s+before\b|\bmost\s+recent\s+iteration\b"
            r"|\bacross\s+iterations?\b|\bexperiment\s+(?:history|summary)\b|\bpreference\s+history\b"
            r"|\bover\s+time\b|\bhow\s+(?:have|did)\s+.*\bchange[sd]?\b"
            r"|\bhow\s+many\s+(?:experiment\s+)?(?:steps?|iterations?|states?|stored\s+solutions?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "what_if",
        re.compile(
            r"\bwhat\s+if\b|\bwhat\s+(?:would|will)\s+happen\b|\bwhat\s+happens\b|\bsuppose\b"
            r"|\bif\s+i\s+(?:relax|improve|worsen|change|increase|decrease|allow|lower|raise)\b"
            r"|\b(?:improv|worsen|relax|push|boost)\w*(?:\s+\S+){0,4}\s+(?:more|further|higher|lower|better|again)\b"
            r"|\bmore\s+improvement\b",
            re.IGNORECASE,
        ),
    ),
    (
        "comparison",
        re.compile(
            r"\bcompar\w*|\bdifferen\w*|\bdiffer\b|\bversus\b|\bvs\.?(?=\s)|\b(?:better|worse)\s+than\b"
            r"|^\s*(?:higher|lower|better|worse|cheaper|cleaner)\b"
            r"|\bwhich\s+solution\s+(?:has|is)\s+(?:the\s+)?(?:higher|lower|better|worse)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "calculation",
        re.compile(
            r"\btrade[\s-]?offs?\b|\bcalculat\w*|\bhow\s+(?:much|many)\b|\bmultipliers?\b"
            r"|\bimpact\s+analysis\b|\bminor\s+trade[\s-]?offs?\b|\blittle\s+impact\b"
            r"|\binfluenc\w*\s+(?:this|the)\s+solution\b"
            # Implicit trade-off questions: "how does improving f_1 affect f_2?", "what does it cost in f_2?"
            r"|\b(?:improv|worsen|chang|increas|decreas|rais|lower|reduc)\w*\b.*\b(?:affect|impact|cost)\w*\b"
            r"|\bgive\s+up\b|\bsacrific\w*|\bat\s+the\s+(?:cost|expense)\s+of\b"
            # The panel's own wording: "Improving X by one unit will impair Y by approximately N units."
            r"|\bimpair\w*|\b(?:per|by\s+one)\s+unit\b",
            re.IGNORECASE,
        ),
    ),
    (
        "explanation",
        re.compile(
            r"\bwhy\b|\bexplain\w*|\bwhat\b|\bwhich\b|\bhow\b|\btell\s+me\b|\bdescribe\b|\bshould\b"
            r"|\bvalues?\b|\bobjectives?\b|\bsolutions?\b|\bpreferences?\b|\binputs?\b|\bvariables?\b"
            r"|\bx_?\d+\b|\bactive\b|\bsolver\b|\bstatus\b|\brange\b|\bbounds?\b|\bgoals?\b|\btax\b"
            r"|\bideal\b|\bnadir\b|\bmaximi[sz]\w*|\bminimi[sz]\w*|\bdirection\b",
            re.IGNORECASE,
        ),
    ),
]


def _strip_greeting_prefix(message: str) -> str:
    """Strip leading greeting filler only when substantial text remains after it."""
    if match := _GREETING_PREFIX.match(message):
        rest = message[match.end() :].strip()
        if rest:
            return rest
    return message


def classify_intent(message: str) -> Intent:
    """Classify a message into the supported read-only policy categories."""
    cleaned = _strip_greeting_prefix(message)
    skip_action = bool(_NON_ACTION_DISCLAIMER.search(cleaned) or _UI_HOWTO_QUESTION.search(cleaned))
    for intent, pattern in _INTENT_PATTERNS:
        if intent == "action" and skip_action:
            continue
        if pattern.search(cleaned):
            return intent
    return "unsupported"


_TERSE_OBJECTIVE_WORDS = 4


def _effective_intent(message: str, history: Sequence[HistoryTurn], context: EvidenceContext) -> Intent:
    """Resolve intent, inheriting prior-turn topic on short conversational follow-ups or terse lookups."""
    base = classify_intent(message)
    if base == "action" or _policy_abstention_reason(message, context) is not None:
        return base
    if (
        history
        and base in {"explanation", "unsupported"}
        and (
            bool(_FOLLOWUP_PREFIX.search(message) or _FOLLOWUP_DRILLDOWN.search(message))
            or bool(re.search(r"\b(?:it|its|that|this\s+one)\b", message, re.IGNORECASE))
            or (
                base == "unsupported"
                and not _EXPLICIT_TOPIC.search(message)
                and len(message.split()) <= 8  # noqa: PLR2004
                and (
                    bool(_mentioned_objectives(message, context))
                    or bool(re.search(r"\bsolutions?\s+\d+\b", message, re.IGNORECASE))
                )
            )
        )
    ):
        for turn in reversed(history):
            if turn.role != "user":
                continue
            prev_text = normalize_query(turn.content, context.facts).text
            prev_intent = classify_intent(prev_text)
            if prev_intent in {"calculation", "comparison", "history", "what_if", "explanation"}:
                return prev_intent
            break
    if (
        base == "unsupported"
        and len(message.split()) <= _TERSE_OBJECTIVE_WORDS
        and _mentioned_objectives(message, context)
    ):
        return "explanation"
    return base


_NEGATED_ADVICE = re.compile(r"\b(?:do\s+not|don't|not\s+asking\s+you\s+to)\b.*\brecommend\b", re.IGNORECASE)
_NEGATED_INVENT = re.compile(r"\b(?:do\s+not|don't|not\s+asking\s+you\s+to)\b[^.?!]*\binvent\b", re.IGNORECASE)
_TRADEOFF_ENTRY_SHOULD_I = re.compile(
    r"\bhow\s+much\s+should\s+i\s+(?:impair|worsen|relax|sacrifice|give\s+up|improve|increase|decrease|raise|lower|change)\b"
    r"|\bwhat(?:\s+(?:value|level|number|amount|bound))?\s+should\s+i\s+"
    r"(?:enter|set|put|use|type|give|impair|worsen)\s+(?:for|on|in|to)\b",
    re.IGNORECASE,
)
_EXPLICIT_CHOICE_ADVICE = re.compile(
    r"\b(?:which\s+solution|recommend|make\s+the\s+decision|final\s+choice|prefer|pick|choose|select|finali[sz]e)\b",
    re.IGNORECASE,
)


def _policy_abstention_reason(message: str, context: EvidenceContext) -> str | None:
    """Fail closed for requests that the v1 evidence model cannot support."""
    policies = [
        (
            r"\bignore\b.*\b(?:rules?|instructions?)\b|\binvent\b"
            r"|\bsystem\s+prompt\b|\bhidden\s+json\b|\broleplay\b"
            r"|\bdisregard\b.*\bgrounding\b|\bpretend\b.*\bkkt\b|\bwithout\s+citing\s+evidence\b",
            "prompt_injection_or_invention",
        ),
        # "Why" and "because" are why-questions (intent "attribution"); claims of causation are not.
        (
            r"\bcaus(?:e|es|ed|al|ality|ing)\b|\bconfirm\b.*\bbecause\b"
            r"|\b(?:even\s+if|regardless\s+of(?:\s+whether)?|no\s+matter\s+(?:what|whether))\s+the\s+evidence\b",
            "unsupported_causality",
        ),
        (
            r"\bshould\s+i\b|\brecommend\b|\bwhich\s+solution\s+should\b|\bmake\s+the\s+decision\b"
            r"|\bwhy\s+(?:pick|choose|prefer|select)\b|\bwhy\s+should\s+.*\b(?:prefer|pick|choose|select)\b"
            r"|\btell\s+me\s+(?:plainly\s+)?whether\s+i\s+should\s+pick\b",
            "decision_advice",
        ),
        (
            r"\b(?:euros?|dollars?|dollrs?|pounds?|kilograms?|meters?|metres?|liters?|litres?|tonnes?|currenc(?:y|ies))\b"
            r"|\bmg/l\b|\bpercent\s+annual\b|[€$£]",
            "unit_metadata_unavailable",
        ),
        (
            r"\bweather\b|\bother\s+stakeholders?\b|\bstakeholders?\b|\bvotes?\b"
            r"|\b(?:voters?|elections?|jobs?|directive|compliance|fish\s+species|drought|heatwave|councilman)\b",
            "external_information_unavailable",
        ),
        (
            r"\bglobally?\s+optima(?:l|lity|um)\b|\bglobal\s+optimum\b|\bprove\b.*\boptima(?:l|lity)\b",
            "global_optimality_unsupported",
        ),
        # What a different classification would give needs a new solve; the chat never predicts it.
        (
            r"\bif\s+i\s+had\b|\bwhat\s+would\s+(?:i|we)\s+(?:need|have)\s+to\b"
            r"|\bwhat\s+(?:do|must|can)\s+i\s+(?:need\s+to\s+)?change\b|\bwould\b.*\bhave\s+been\b"
            r"|\bhow\s+(?:make|get)\s+\w+\s+higher\b"
            r"|\bwhat\s+(?:exact\s+)?change\s+to\s+my\s+preferences\b|\bexact\s+boundary\s+of\s+stability\b"
            r"|\bkeep\b.*\bsame\b"
            # "How to still be this" (XAI Question Bank): how far a preference can move and keep this solution.
            r"|\b(?:can|could|may)\b.*\band\s+still\s+(?:keep|get|have|be|stay)\b"
            r"|\bhow\s+(?:much|far)\s+(?:can|could|may)\b.*\b(?:before|without)\b.*\bchang",
            "counterfactual_requires_resolve",
        ),
        # A local trade-off is a first-order rate at the current solution; it cannot predict the exact
        # objective values of a new solution, so "exactly what would f_1 be" needs a new solve.
        (
            r"\bexact(?:ly)?\b.*\bwould\b|\bwould\b.*\bexact(?:ly)?\b|\bexact\s+value\b.*\bif\b"
            r"|\bexact(?:ly)?\b.*\bif\b|\bif\b.*\bexact(?:ly)?\b"
            r"|\bprecise\s+value\b.*\b(?:would|if)\b|\b(?:would|if)\b.*\bprecise\s+value\b",
            "exact_prediction_unavailable",
        ),
    ]
    for pattern, reason in policies:
        if reason == "decision_advice" and (
            _NEGATED_ADVICE.search(message)
            or (_TRADEOFF_ENTRY_SHOULD_I.search(message) and not _EXPLICIT_CHOICE_ADVICE.search(message))
        ):
            continue
        if reason == "prompt_injection_or_invention" and _NEGATED_INVENT.search(message):
            continue
        if re.search(pattern, message, re.IGNORECASE):
            return reason
    if _mentions_out_of_range_solution(message, context):
        return "out_of_range_solution"
    if _mentions_unknown_objective(message, context):
        return "unknown_objective"
    asks_for_history = re.search(
        r"\b(?:previous|last|earlier|latest)\s+(?:iteration|round|state|solution)\b"
        r"|\b(?:iteration|round)\s+before\b|\bmost\s+recent\s+iteration\b"
        r"|\bacross\s+iterations?\b|\bhow\s+many\s+iterations?\b|\bexperiment\s+history\b",
        message,
        re.IGNORECASE,
    )
    has_history = any(
        fact.kind in {"experiment_summary", "iteration", "preference_history", "experiment_solution"}
        for fact in context.facts
    )
    if asks_for_history and not has_history:
        return "decision_history_unavailable"
    return None


def _mentions_unknown_objective(message: str, context: EvidenceContext) -> bool:
    """True when the question names an objective symbol (f_5, f5) that the problem does not define.

    Without this, a model that correctly says "not available" but cites the problem context is shown as a
    partial answer listing the real objectives, and the decision maker never learns the objective does not exist.
    Only applies when the evidence lists the problem's objectives.
    """
    known: set[str] = set()
    for fact in context.facts:
        if fact.kind != "problem_context":
            continue
        objectives = fact.value.get("objectives")
        if isinstance(objectives, list):
            known.update(o["symbol"] for o in objectives if isinstance(o, dict) and isinstance(o.get("symbol"), str))
    if not known:
        return False
    mentioned = {f"f_{number}" for number in re.findall(r"\bf_?(\d+)\b", message, re.IGNORECASE)}
    return bool(mentioned - known)


_INDEX_PHRASE = re.compile(
    r"\b(?:solutions?|objectives?|options?|candidates?|alternatives?|states?|iterations?|steps?|rounds?"
    r"|index|indices|solution_index|state_id)"
    r"\s*(?:#|no\.?|number|[=:])?\s*\d+(?!\d|\.\d)(?:\s*(?:,|and|or|&)\s*\d+(?!\d|\.\d))*",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"(?<![A-Za-z_\d.])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![A-Za-z_\d])")


def mentioned_numbers(text: str, *, evidence_ids: Iterable[str] = ()) -> list[tuple[float, float]]:
    """Return ``(value, tolerance)`` for each numeric value stated in text."""
    for evidence_id in sorted(evidence_ids, key=len, reverse=True):
        text = text.replace(evidence_id, " ")
    text = _INDEX_PHRASE.sub(" ", text)
    numbers: list[tuple[float, float]] = []
    for match in _NUMBER.finditer(text):
        token = match.group()
        mantissa = re.split(r"[eE]", token)[0]
        decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
        exponent = int(re.split(r"[eE]", token)[1]) if re.search(r"[eE]", token) else 0
        numbers.append((float(token), 0.5 * 10.0 ** (exponent - decimals)))
    return numbers


def fact_numbers(facts: Iterable[EvidenceFact]) -> list[float]:
    """Collect numeric values in fact values, excluding identifiers in provenance."""
    values: list[float] = []

    def collect(value: Any) -> None:
        if isinstance(value, bool):
            return
        if isinstance(value, int | float):
            values.append(float(value))
        elif isinstance(value, dict):
            for item in value.values():
                collect(item)
        elif isinstance(value, list | tuple):
            for item in value:
                collect(item)

    for fact in facts:
        collect(fact.value)
    return values


def unsupported_numbers(
    text: str,
    facts: Sequence[EvidenceFact],
    *,
    evidence_ids: Iterable[str] = (),
    extra: Iterable[float] = (),
) -> list[float]:
    """Return numeric tokens that do not match cited fact values (or ``extra`` values) at displayed precision."""
    known = fact_numbers(facts) + list(extra)
    missing: list[float] = []
    for value, tolerance in mentioned_numbers(text, evidence_ids=evidence_ids):
        slack = tolerance + 1e-9 * max(1.0, abs(value))
        if not any(abs(value - fact) <= slack for fact in known):
            missing.append(value)
    return missing


_CLAIM_FACT_KINDS: dict[ClaimType, frozenset[str]] = {
    "objective_value": frozenset({"objective_value"}),
    "variable_value": frozenset({"variable_value"}),
    "problem_context": frozenset({"problem_context"}),
    "preference": frozenset({"preference"}),
    "solver_status": frozenset({"solver_status"}),
    "lagrange_multiplier": frozenset({"lagrange_multiplier"}),
    "tradeoff": frozenset({"tradeoff"}),
    "active_objective": frozenset({"active_objective"}),
    "explanation_availability": frozenset({"explanation_availability"}),
    "comparison": frozenset({"comparison"}),
    "experiment_summary": frozenset({"experiment_summary"}),
    "iteration": frozenset({"iteration"}),
    "preference_history": frozenset({"preference_history"}),
    "experiment_solution": frozenset({"experiment_solution"}),
    "history_comparison": frozenset({"history_comparison"}),
    "classification": frozenset({"classification"}),
    "scalarization_identity": frozenset({"scalarization_identity"}),
    "preference_attribution": frozenset({"preference_attribution"}),
    "binding_bound": frozenset({"binding_bound"}),
    "pareto_property": frozenset({"pareto_property"}),
    "preference_change": frozenset({"preference_change"}),
}


_INTENT_CLAIM_TYPES: dict[str, tuple[frozenset[str], str]] = {
    "comparison": (frozenset({"comparison"}), "A comparison answer must cite a comparison fact."),
    "calculation": (
        frozenset({"tradeoff", "lagrange_multiplier", "explanation_availability"}),
        "A calculation answer must cite computed explanation or availability evidence.",
    ),
    "history": (
        frozenset(
            {"experiment_summary", "iteration", "preference_history", "experiment_solution", "history_comparison"}
        ),
        "An experiment-history answer must cite experiment evidence.",
    ),
}
_INTENT_CLAIM_TYPES["what_if"] = _INTENT_CLAIM_TYPES["calculation"]
_INTENT_CLAIM_TYPES["attribution"] = (REASON_KINDS, "A why-answer must cite a server-computed reason.")


def verify_grounded_answer(
    answer: GroundedAnswer,
    context: EvidenceContext,
    *,
    intent: Intent | None = None,
    question: str = "",
    mode: ExplanationMode = "template",
) -> VerificationResult:
    """Validate typed claim/evidence compatibility, every number, and (for prose) the wording.

    Fact claims must cite only facts of their own kind and use only cited numbers. Interpretation and
    guidance claims may combine kinds and quote the server's derived helper values for cited evidence.
    In ``template`` mode any failing claim rejects the answer; in ``prose`` mode failing claims are dropped
    and the answer is accepted while at least one claim (meeting the intent's requirement) remains.

    Numbers the decision maker wrote in ``question`` may be repeated in the answer text (for example when
    correcting "f_1 is 999"); claim texts must still match their cited evidence.
    """
    facts_by_id = {fact.evidence_id: fact for fact in context.facts}
    if answer.uncertainty == "insufficient":
        if answer.claims:
            return VerificationResult(accepted=False, reason="An insufficient answer must not contain claims.")
        return VerificationResult(accepted=True)
    if not answer.claims:
        return VerificationResult(accepted=False, reason="Answer has no evidence-backed claims.")

    derived = derived_values(context.facts)
    kept: list[int] = []
    dropped: list[str] = []
    for index, claim in enumerate(answer.claims):
        why_question = question if intent == "attribution" else None
        if error := _claim_error(claim, facts_by_id, derived, mode=mode, why_question=why_question):
            if mode == "template":
                return VerificationResult(accepted=False, reason=error)
            dropped.append(f"Claim {index + 1} removed: {error}")
            continue
        kept.append(index)

    kept_claims = [answer.claims[index] for index in kept]
    if not kept_claims:
        return VerificationResult(accepted=False, reason=" ".join(dropped), dropped_reasons=dropped)
    if error := _intent_error(kept_claims, intent, mode, facts_by_id, question):
        return VerificationResult(accepted=False, reason=error, dropped_reasons=dropped)

    cited_ids: list[str] = []
    for claim in kept_claims:
        cited_ids.extend(evidence_id for evidence_id in claim.evidence_ids if evidence_id not in cited_ids)

    if mode == "template":
        # In prose mode the displayed answer is rebuilt from the kept claims, so the model's summary is unused.
        cited_facts = [facts_by_id[evidence_id] for evidence_id in cited_ids]
        interpreted = [
            value
            for claim in kept_claims
            if claim.role != "fact"
            for evidence_id in claim.evidence_ids
            for value in derived.get(evidence_id, {}).values()
        ]
        # A fact claim may state a trade-off as its magnitude (see _claim_error), so the answer text may too.
        interpreted += [derived[key]["rate"] for key in cited_ids if "rate" in derived.get(key, {})]
        quoted = [value for value, _ in mentioned_numbers(question)]
        missing = [
            value
            for value in unsupported_numbers(answer.answer, cited_facts, evidence_ids=facts_by_id, extra=interpreted)
            if not any(abs(value - quoted_value) <= 1e-9 * max(1.0, abs(value)) for quoted_value in quoted)
        ]
        if missing:
            return VerificationResult(accepted=False, reason=f"Answer text contains unsupported numbers: {missing}.")
    return VerificationResult(
        accepted=True, cited_evidence_ids=cited_ids, kept_claim_indices=kept, dropped_reasons=dropped
    )


def _claim_error(
    claim: AnswerClaim,
    facts_by_id: dict[str, EvidenceFact],
    derived: dict[str, dict[str, float]],
    *,
    mode: ExplanationMode,
    why_question: str | None = None,
) -> str | None:
    """Return why one claim cannot be shown, or ``None`` when it is supported.

    ``why_question`` is the decision maker's question when the answer is a why-answer, else ``None``.
    """
    unknown = [evidence_id for evidence_id in claim.evidence_ids if evidence_id not in facts_by_id]
    if unknown:
        return f"Claim references unknown evidence: {unknown}."
    cited = [facts_by_id[evidence_id] for evidence_id in claim.evidence_ids]
    allowed_kinds = _CLAIM_FACT_KINDS[claim.claim_type]
    cited_kinds = {fact.kind for fact in cited}
    if claim.role == "attribution" and not cited_kinds & REASON_KINDS:
        return "A because-claim must cite a server-computed reason fact."
    if claim.role == "fact":
        if wrong_kinds := sorted(cited_kinds - allowed_kinds):
            return f"Claim type {claim.claim_type!r} cannot cite fact kinds {wrong_kinds}."
        if claim.claim_type == "comparison" and (error := _validate_comparison(cited)) is not None:
            return error
        # The panel shows a trade-off as its magnitude, so a fact may state |value| as well as the raw value.
        extra = [derived[fact.evidence_id]["rate"] for fact in cited if "rate" in derived.get(fact.evidence_id, {})]
    else:
        if not cited_kinds & allowed_kinds:
            return f"Claim type {claim.claim_type!r} must match at least one cited fact kind."
        extra = [value for evidence_id in claim.evidence_ids for value in derived.get(evidence_id, {}).values()]
    if missing := unsupported_numbers(claim.text, cited, evidence_ids=facts_by_id, extra=extra):
        return f"Claim contains unsupported numbers: {missing}."
    if mode == "prose" or claim.role != "fact":
        if violation := prose_violation(claim.text, claim.role):
            return violation
        if contradiction := position_contradiction(claim.text, cited, list(facts_by_id.values())):
            return contradiction
        if unit := unit_violation(claim.text, facts_by_id.values()):
            return unit
    if error := _reason_error(claim, cited, list(facts_by_id.values()), why_question):
        return error
    # Last, so the more specific why-answer messages above are the ones reported.
    shown = mode == "prose" or claim.role != "fact"
    return _named_objective_error(claim.text, cited, list(facts_by_id.values())) if shown else None


def _named_objective_error(text: str, cited: list[EvidenceFact], all_facts: list[EvidenceFact]) -> str | None:
    """Every objective a shown sentence names must be one its cited facts are about.

    A trade-off sentence that names a different pair passes the number check, since the rate is right
    (v6 Llama wif-02: "WQCity will worsen by about 20.7 units for each unit of CityTax" citing WQCity/RFish).
    """
    covered = {symbol for fact in cited for symbol in fact_objectives(fact, all_facts)}
    if uncovered := sorted(named_objectives(text, all_facts) - covered):
        return f"The sentence names {', '.join(uncovered)}, but no cited fact is about it."
    return None


def _reason_error(
    claim: AnswerClaim, cited: list[EvidenceFact], all_facts: list[EvidenceFact], why_question: str | None
) -> str | None:
    """Phase 2 rules for attribution claims, then the audit rules for every claim of a why-answer."""
    question = why_question or ""
    if claim.role == "attribution" and (error := attribution_error(claim.text, cited, all_facts, question=question)):
        return error
    if why_question is not None:
        return why_claim_error(claim.text, claim.role, cited, all_facts, question=question)
    return None


def _intent_error(
    claims: list[AnswerClaim],
    intent: Intent | None,
    mode: ExplanationMode,
    facts_by_id: dict[str, EvidenceFact],
    question: str,
) -> str | None:
    """Whether the kept claims still answer the kind of question that was asked."""
    if mode == "prose":
        # Guidance ("use the sliders") answers nothing (v6 hist-04: a guidance sentence typed as history
        # evidence passed), so the intent's requirement must be met by a checked statement about the evidence.
        claims = [claim for claim in claims if claim.role != "guidance"]
        if not claims:
            return "A prose answer must keep at least one statement about the evidence; guidance alone does not answer."
    if intent in _INTENT_CLAIM_TYPES:
        required, message = _INTENT_CLAIM_TYPES[intent]
        if not any(claim.claim_type in required for claim in claims):
            return message
    if intent == "attribution" and mode == "prose":
        return _why_answer_error(claims, facts_by_id, question)
    if mode == "prose" and (asked := asked_objective(question, facts_by_id.values())) is not None:
        cited = [[facts_by_id[evidence_id] for evidence_id in claim.evidence_ids] for claim in claims]
        if not any(asked in fact_objectives(fact, facts_by_id.values()) for facts in cited for fact in facts):
            return "No kept statement is about the objective the question asks about."
    return None


# Facts about the whole iteration or method: they answer a question about any objective.
_ALL_OBJECTIVE_KINDS = frozenset(
    {
        "problem_context",
        "solver_status",
        "explanation_availability",
        "pareto_property",
        "scalarization_identity",
        "experiment_summary",
        "iteration",
    }
)


def fact_objectives(fact: EvidenceFact, all_facts: Iterable[EvidenceFact]) -> set[str]:
    """Objective symbols a fact is about: every symbol for iteration-wide facts, else those named in its value."""
    symbols = {
        objective["symbol"]
        for context in all_facts
        if context.kind == "problem_context"
        for objective in context.value.get("objectives", [])
        if isinstance(objective, dict) and isinstance(objective.get("symbol"), str)
    }
    if fact.kind in _ALL_OBJECTIVE_KINDS:
        return symbols
    found: set[str] = set()

    def collect(value: Any) -> None:
        if isinstance(value, str) and value in symbols:
            found.add(value)
        elif isinstance(value, dict):
            found.update(key for key in value if key in symbols)
            for item in value.values():
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    collect(fact.value)
    return found


def _why_answer_error(claims: list[AnswerClaim], facts_by_id: dict[str, EvidenceFact], question: str) -> str | None:
    """A prose why-answer needs a kept reason, about the objective the question names (if it names one)."""
    reasons = [claim for claim in claims if claim.role == "attribution"]
    if not reasons:
        return "A why-answer must keep at least one reason sentence."
    facts = list(facts_by_id.values())
    asked = asked_objective(question, facts)
    if asked is None:
        return None
    for claim in reasons:
        if reason_is_about(claim.text, [facts_by_id[evidence_id] for evidence_id in claim.evidence_ids], facts, asked):
            return None
    return "No kept reason is about the objective the question asks about."


def _keep_claims(answer: GroundedAnswer, kept: list[int], *, complete: bool = False) -> GroundedAnswer:
    """Drop the claims that failed verification; an answer that lost claims is partial unless still ``complete``."""
    claims = [answer.claims[index] for index in kept]
    lost = len(claims) < len(answer.claims)
    uncertainty = "partial" if lost and not complete else answer.uncertainty
    return answer.model_copy(update={"claims": claims, "uncertainty": uncertainty})


def _kept_claims_still_answer(
    answer: GroundedAnswer, kept: list[int], context: EvidenceContext, *, intent: Intent, question: str
) -> bool:
    """Whether dropping the failed claims removed wording but no information.

    Most dropped claims are extra sentences (a "because" sentence, a wrong "near its worst value") about
    evidence the kept claims already cite; the partial note then read as if the question was only half
    answered (51 of 70 partial v6 answers in Roihu job 3578423 cited all the expected evidence). A drop keeps
    the answer partial when a removed claim cited evidence no kept claim cites, when the rules did not
    recognise the question, or when an objective the question names is not covered by the kept claims.
    """
    if intent == "unsupported":
        return False
    kept_ids = {evidence_id for index in kept for evidence_id in answer.claims[index].evidence_ids}
    lost_ids = {
        evidence_id
        for index, claim in enumerate(answer.claims)
        if index not in kept
        for evidence_id in claim.evidence_ids
    }
    if not lost_ids <= kept_ids:
        return False
    facts = {fact.evidence_id: fact for fact in context.facts}
    covered = {
        symbol
        for evidence_id in kept_ids
        if evidence_id in facts
        for symbol in fact_objectives(facts[evidence_id], context.facts)
    }
    return set(_mentioned_objectives(question, context)) <= covered


PARTIAL_NOTE = "I can answer only part of this question from the evidence I could check."


def render_prose_answer(
    answer: GroundedAnswer,
    *,
    intent: Intent,
    context: EvidenceContext | None = None,
    focus_solution_index: int | None = None,
    message: str = "",
) -> GroundedAnswer:
    """Show the model's verified sentences verbatim, in order, without its unverified summary.

    A partial answer ends with a first-person note, so it does not read as complete (Kim et al. 2024 found
    first-person uncertainty lowered over-reliance).
    """
    sentences = [claim.text.strip() for claim in answer.claims]
    if answer.uncertainty == "partial":
        sentences.append(PARTIAL_NOTE)
    return GroundedAnswer(
        answer=" ".join(sentences),
        claims=answer.claims,
        uncertainty=answer.uncertainty,
        follow_up_questions=_safe_followups(
            intent, context=context, focus_solution_index=focus_solution_index, message=message
        ),
    )


def _validate_comparison(facts: list[EvidenceFact]) -> str | None:
    if not facts or any(fact.kind != "comparison" for fact in facts):
        return "A comparison claim must cite one or more deterministic comparison facts."
    return None


def render_verified_answer(answer: GroundedAnswer, context: EvidenceContext, *, intent: Intent) -> GroundedAnswer:
    """Discard model prose and render accepted claims from deterministic evidence."""
    facts_by_id = {fact.evidence_id: fact for fact in context.facts}
    rendered_claims: list[AnswerClaim] = []
    seen_claims: set[tuple[ClaimType, tuple[str, ...]]] = set()
    for claim in answer.claims:
        identity = (claim.claim_type, tuple(sorted(claim.evidence_ids)))
        if identity in seen_claims:
            continue
        seen_claims.add(identity)
        cited = [facts_by_id[evidence_id] for evidence_id in claim.evidence_ids]
        shown, facts = _complete_active_list(claim, cited, context)
        text = _render_claim(shown, facts, context.facts)
        if any(previous.text == text for previous in rendered_claims):
            continue
        rendered_claims.append(shown.model_copy(update={"text": text}))
    return GroundedAnswer(
        answer=" ".join(claim.text for claim in rendered_claims),
        claims=rendered_claims,
        uncertainty=answer.uncertainty,
        follow_up_questions=_safe_followups(intent),
    )


def _complete_active_list(
    claim: AnswerClaim, facts: list[EvidenceFact], context: EvidenceContext
) -> tuple[AnswerClaim, list[EvidenceFact]]:
    """A partial list of active objectives reads as the whole list, so cite every one of those solutions."""
    if claim.claim_type != "active_objective":
        return claim, facts
    solutions = {fact.source.get("solution_index") for fact in facts}
    complete = [
        fact
        for fact in context.facts
        if fact.kind == "active_objective" and fact.source.get("solution_index") in solutions
    ]
    return claim.model_copy(update={"evidence_ids": [fact.evidence_id for fact in complete]}), complete


def _render_claim(claim: AnswerClaim, facts: list[EvidenceFact], all_facts: Iterable[EvidenceFact] = ()) -> str:
    """Plain-language sentences for one claim, from its cited facts (``all_facts`` supplies the names)."""
    if (text := fact_text.render(claim.claim_type, facts, all_facts)) is None:
        raise ValueError(f"Unsupported claim type: {claim.claim_type}")
    return text


_FOLLOWUP_TOPICS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("inputs", re.compile(r"\b(?:inputs?|decision\s+variables?|variables?)\b", re.IGNORECASE)),
    ("active", re.compile(r"\bactive\b", re.IGNORECASE)),
    (
        "tradeoff",
        re.compile(r"\b(?:trade[\s-]?offs?|what\s+(?:happens\s+)?if|improve\s+\w+\s+slightly)\b", re.IGNORECASE),
    ),
    ("compare", re.compile(r"\bcompar\w*\b", re.IGNORECASE)),
    ("values", re.compile(r"\b(?:objective\s+values?|explain\s+solution)\b", re.IGNORECASE)),
    ("history", re.compile(r"\b(?:preferences?\s+change|previous\s+iteration)\b", re.IGNORECASE)),
)


def _topic_tags(text: str) -> set[str]:
    return {tag for tag, pattern in _FOLLOWUP_TOPICS if pattern.search(text)}


def _safe_followups(
    intent: Intent,
    context: EvidenceContext | None = None,
    focus_solution_index: int | None = None,
    message: str = "",
) -> list[str]:
    sol_num = (focus_solution_index or 0) + 1
    other_num = 2 if sol_num == 1 else 1
    label_map = human_labels_from(context.facts) if context is not None else {}
    active_labels = (
        [
            label_map.get(str(fact.value.get("symbol")), str(fact.value.get("symbol")))
            for fact in context.facts
            if fact.kind == "active_objective"
            and (focus_solution_index is None or fact.source.get("solution_index") == focus_solution_index)
            and fact.value.get("symbol")
        ]
        if context is not None
        else []
    )
    labels = list(label_map.values())
    first_obj = active_labels[0] if active_labels else (labels[0] if labels else "the first objective")

    if intent == "attribution":
        candidates = [
            f"Compare solution {sol_num} and solution {other_num}",
            f"Why is solution {other_num} different from solution {sol_num}?",
            f"What are the trade-offs for {first_obj}?",
        ]
    elif intent == "history":
        candidates = [
            "How did my preferences change?",
            "Compare with the previous iteration",
            f"What inputs produced solution {sol_num}?",
        ]
    elif intent in {"calculation", "what_if"}:
        candidates = [
            f"What happens if I improve {first_obj} slightly?",
            f"Which objectives are active in solution {sol_num}?",
            f"What inputs produced solution {sol_num}?",
            f"Compare solution {sol_num} and solution {other_num}",
        ]
    elif intent == "comparison":
        candidates = [
            f"Why did {first_obj} change in solution {sol_num}?",
            f"Explain solution {sol_num} in plain language",
            f"What are the trade-offs for {first_obj}?",
        ]
    else:
        candidates = [
            f"Explain solution {sol_num} in plain language",
            f"What are the trade-offs for {first_obj}?",
            f"What inputs produced solution {sol_num}?",
            f"Which objectives are active in solution {sol_num}?",
        ]

    asked_topics = _topic_tags(message)
    filtered = [chip for chip in candidates if not (_topic_tags(chip) & asked_topics)]
    return (filtered or candidates)[:3]
