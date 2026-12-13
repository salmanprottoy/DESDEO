"""Grounded, read-only conversational explanations for XNIMBUS."""

import hashlib
import json
from collections import defaultdict, deque
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from threading import Lock
from time import monotonic
from typing import Annotated, cast

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlmodel import Session, col, select

from desdeo.api.chat_logger import (
    ChatTurnScope,
    build_error_log_entry,
    build_turn_log_entry,
    log_chat_entry,
)
from desdeo.api.db import get_session
from desdeo.api.evidence import EvidenceContext, build_evidence_context
from desdeo.api.experiment_context import ExperimentStateSnapshot, build_experiment_facts
from desdeo.api.grounded_chat import (
    MAX_HISTORY_TURNS,
    PROMPT_VERSION,
    ChatOutcome,
    ChatRequest,
    ChatResponse,
    GroundedChatService,
    HistoryTurn,
    ModelCatalogResponse,
    ModelProfile,
)
from desdeo.api.grounded_prose import configured_explanation_mode
from desdeo.api.llm_config import (
    CloudConsentRequiredError,
    UnknownProviderError,
    available_model_profiles,
    default_profile_id,
    get_llm_configuration,
)
from desdeo.api.model_residency import ModelSwitchError, configured_residency
from desdeo.api.models import ChatConversation, ChatMessage, ProblemDB, StateDB, User
from desdeo.api.models.generic_states import StateKind
from desdeo.api.models.state import ResultInterface
from desdeo.api.routers.problem import check_solver
from desdeo.api.routers.user_authentication import get_current_user
from desdeo.problem import Problem
from desdeo.tools import SolverResults
from desdeo.tools.utils import available_solvers, guess_best_solver

from .utils import fetch_user_problem

router = APIRouter(prefix="/method/xnimbus")

HISTORY_STATUSES = {"received", "verified", "partial", "abstained", "rejected", "blocked", "fallback"}
CHAT_RATE_LIMIT = 10
CHAT_RATE_WINDOW_SECONDS = 60
_CHAT_RATE_EVENTS: dict[int, deque[float]] = defaultdict(deque)
_CHAT_RATE_LOCK = Lock()


@dataclass(frozen=True)
class SessionContext:
    """The user, database session and owned problem a chat request runs in."""

    user: User
    db_session: Session
    problem_db: ProblemDB | None = None


def resolve_actual_solver(actual_state: object, problem_db: ProblemDB, problem: Problem) -> str | None:
    """Name of the solver that produced the state's results, chosen the way ``/method/xnimbus/solve`` chooses it.

    The state's own ``solver`` wins; otherwise the problem's solver metadata (``check_solver``), otherwise
    ``guess_best_solver``, which ``solve_sub_problems`` falls back to. ``None`` when the class is not registered.
    """
    stored = getattr(actual_state, "solver", None)
    if isinstance(stored, str) and stored in available_solvers:
        return stored
    constructor = check_solver(problem_db=problem_db)
    if constructor is None:
        try:
            constructor = guess_best_solver(problem)
        except Exception:  # no usable solver means no trade-off evidence, not an error
            return None
    return next((name for name, entry in available_solvers.items() if entry["constructor"] is constructor), None)


def get_solver_results_at(actual_state: object, index: int) -> SolverResults:
    """Return the solver results at ``index`` for every XNIMBUS state shape.

    - ``list[SolverResults]`` (classification, intermediate): indexed normally.
    - a single ``SolverResults`` (initialization, final): the index is ignored.
    - no ``solver_results`` (save states): rebuilt from the stored objective and variable values.
    """
    if not hasattr(actual_state, "solver_results"):
        saved = actual_state.solutions[index]  # type: ignore[attr-defined]
        return SolverResults(
            optimal_objectives=saved.objective_values,
            optimal_variables=saved.variable_values,
            success=True,
            message="Saved solution",
        )
    results = actual_state.solver_results  # type: ignore[attr-defined]
    return results[index] if isinstance(results, list) else results


def _get_or_create_conversation(request: ChatRequest, context: SessionContext) -> ChatConversation:
    db: Session = context.db_session
    problem_db = context.problem_db
    if problem_db is None or problem_db.id is None or context.user.id is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Chat context is incomplete.")
    if request.conversation_id is None:
        conversation = ChatConversation(
            user_id=context.user.id,
            problem_id=problem_db.id,
            session_id=context.user.active_session_id,
        )
        db.add(conversation)
        db.commit()
        db.refresh(conversation)
        return conversation

    existing = db.exec(
        select(ChatConversation).where(
            ChatConversation.id == request.conversation_id,
            ChatConversation.user_id == context.user.id,
            ChatConversation.problem_id == problem_db.id,
            ChatConversation.session_id == context.user.active_session_id,
        )
    ).first()
    if existing is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat conversation not found.")
    return existing


def _history(db: Session, conversation_id: int) -> list[HistoryTurn]:
    messages = list(
        reversed(
            db.exec(
                select(ChatMessage)
                .where(
                    ChatMessage.conversation_id == conversation_id,
                    col(ChatMessage.verification_status).in_(HISTORY_STATUSES),
                )
                .order_by(col(ChatMessage.id).desc())
                .limit(MAX_HISTORY_TURNS)
            ).all()
        )
    )
    return [
        HistoryTurn(role="user" if message.role == "user" else "assistant", content=message.content)
        for message in messages
    ]


def _enforce_chat_rate_limit(user_id: int) -> None:
    """Limit model-backed chat traffic per authenticated user in this API process."""
    now = monotonic()
    cutoff = now - CHAT_RATE_WINDOW_SECONDS
    with _CHAT_RATE_LOCK:
        events = _CHAT_RATE_EVENTS[user_id]
        while events and events[0] <= cutoff:
            events.popleft()
        if len(events) >= CHAT_RATE_LIMIT:
            retry_after = max(1, round(events[0] + CHAT_RATE_WINDOW_SECONDS - now))
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="XNIMBUS chat rate limit exceeded.",
                headers={"Retry-After": str(retry_after)},
            )
        events.append(now)


def _is_xnimbus_state(state_row: StateDB) -> bool:
    """Accept XNIMBUS states and generic intermediate descendants of one."""
    current: StateDB | None = state_row
    while current is not None and current.base_state is not None:
        kind = current.base_state.kind
        if kind in {
            StateKind.XNIMBUS_INIT,
            StateKind.XNIMBUS_SOLVE,
            StateKind.XNIMBUS_SAVE,
            StateKind.XNIMBUS_FINAL,
        }:
            return True
        if kind != StateKind.GENERIC_INTERMEDIATE:
            return False
        current = current.parent
    return False


def _fact_sheet_hash(evidence: EvidenceContext) -> str:
    canonical = json.dumps(evidence.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _selected_lineage_ids(state_row: StateDB) -> set[int]:
    """Return same-session/problem ancestors of the selected state, including itself."""
    lineage: set[int] = set()
    current: StateDB | None = state_row
    while current is not None and current.id is not None and current.id not in lineage:
        if current.session_id != state_row.session_id or current.problem_id != state_row.problem_id:
            break
        lineage.add(current.id)
        current = current.parent
    return lineage


def _experiment_snapshots(db: Session, selected_state: StateDB) -> list[ExperimentStateSnapshot]:
    """Extract read-only XNIMBUS snapshots inside the selected authorized experiment scope."""
    rows = db.exec(
        select(StateDB)
        .where(
            StateDB.problem_id == selected_state.problem_id,
            StateDB.session_id == selected_state.session_id,
        )
        .order_by(col(StateDB.id))
    ).all()
    lineage_ids = _selected_lineage_ids(selected_state)
    snapshots: list[ExperimentStateSnapshot] = []
    for row in rows:
        if row.id is None or row.state is None or not _is_xnimbus_state(row):
            continue
        actual_state = cast(ResultInterface, row.state)
        results = []
        for solution_index in range(actual_state.num_solutions):
            try:
                results.append(get_solver_results_at(actual_state, solution_index))
            except (AttributeError, IndexError):
                continue
        preference = getattr(actual_state, "preferences", None)
        if preference is None:
            preference = getattr(actual_state, "reference_point", None)
        if preference is None:
            preference = getattr(actual_state, "previous_preferences", None)
        if isinstance(preference, BaseModel):
            preference = preference.model_dump()
        snapshots.append(
            ExperimentStateSnapshot(
                state_id=row.id,
                parent_state_id=row.parent_id,
                kind=row.base_state.kind.value if row.base_state is not None else "unknown",
                sequence=len(snapshots) + 1,
                on_selected_lineage=row.id in lineage_ids,
                preference=preference if isinstance(preference, dict) else None,
                current_objectives=getattr(actual_state, "current_objectives", None) or None,
                solver_results=results,
            )
        )
    return snapshots


@router.get("/chat/models", response_model=ModelCatalogResponse)
def chat_models(
    user: Annotated[User, Depends(get_current_user)],
) -> ModelCatalogResponse:
    """List configured server-owned model profiles without exposing credentials."""
    del user
    profiles = available_model_profiles()
    return ModelCatalogResponse(models=profiles, default_profile_id=default_profile_id(profiles))


class ModelActivationRequest(BaseModel):
    """The model the decision maker just selected."""

    model_profile_id: str


class ModelActivationResponse(BaseModel):
    """Whether the selected model is ready on its server."""

    profile_id: str
    loaded: bool
    on_demand: bool
    """True when selecting the model moved it into GPU memory (other self-hosted models were unloaded)."""


@router.post("/chat/models/activate", response_model=ModelActivationResponse)
def activate_chat_model(
    request: ModelActivationRequest,
    user: Annotated[User, Depends(get_current_user)],
) -> ModelActivationResponse:
    """Load the selected self-hosted model into GPU memory and unload the others (CSC Roihu).

    Cloud models and servers without on-demand loading need nothing, so this returns at once.
    """
    del user
    profile = next((p for p in available_model_profiles() if p.profile_id == request.model_profile_id), None)
    if profile is None:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Unknown model profile.")
    residency = configured_residency()
    if profile.provider != "local" or residency is None or profile.model_id not in residency.models:
        return ModelActivationResponse(profile_id=profile.profile_id, loaded=True, on_demand=False)
    try:
        residency.activate(profile.model_id)
    except ModelSwitchError as error:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)) from error
    return ModelActivationResponse(profile_id=profile.profile_id, loaded=True, on_demand=True)


def _resident(profile: ModelProfile | None) -> AbstractContextManager[None]:
    """Keep the profile's model on the GPU for one chat turn when models are loaded on demand."""
    residency = configured_residency()
    if profile is None or profile.provider != "local" or residency is None or profile.model_id not in residency.models:
        return nullcontext()
    return residency.use(profile.model_id)


def _elapsed_ms(started: float) -> int:
    return round((monotonic() - started) * 1000)


def _log_chat_http_error(
    context: SessionContext,
    *,
    request: ChatRequest,
    http_status: int,
    detail: str,
    started: float,
) -> None:
    scope = ChatTurnScope(
        conversation_id=request.conversation_id,
        user_id=context.user.id,
        session_id=context.user.active_session_id,
        problem_id=request.problem_id,
        state_id=request.state_id,
        solution_index=request.solution_index,
        use_model=request.use_model,
        cloud_consent=request.cloud_consent,
        model_profile_id=request.model_profile_id,
        explanation_mode=configured_explanation_mode(),
        total_turn_ms=_elapsed_ms(started),
    )
    log_chat_entry(
        build_error_log_entry(
            raw_message=request.message,
            http_status=http_status,
            error_detail=detail,
            scope=scope,
        )
    )


def _build_model_answer_json(
    request: ChatRequest,
    *,
    scope: ChatTurnScope,
    outcome: ChatOutcome,
    profile: ModelProfile | None,
) -> dict[str, object]:
    presentation = outcome.presentation
    draft_move = presentation.draft_move if presentation is not None else None
    return {
        "attempts": [answer.model_dump(mode="json") for answer in outcome.model_answers],
        "audit": {
            "provider": profile.provider if profile is not None else None,
            "model_id": profile.model_id if profile is not None else None,
            "prompt_version": PROMPT_VERSION,
            "explanation_mode": scope.explanation_mode,
            "decoding_parameters": profile.decoding_parameters if profile is not None else None,
            "fact_sheet_hash": scope.fact_sheet_hash,
            "cited_evidence_ids": outcome.cited_evidence_ids,
            "verifier_reasons": outcome.verifier_reasons,
            "tool_trace": [],
            "generation_attempts": outcome.attempts,
            "latency_ms": outcome.latency_ms,
            "total_turn_ms": scope.total_turn_ms,
            "token_usage": outcome.token_usage,
            "intent_label": outcome.intent_label,
            "intent_check_error": outcome.intent_check_error,
            "intent_check_token_usage": outcome.intent_check_token_usage,
            "normalized_message": outcome.normalized_message,
            "typo_corrections": [[src, dst] for src, dst in outcome.typo_corrections],
            "ambiguities": outcome.ambiguities,
            "objective_resolutions": [r.model_dump(mode="json") for r in outcome.objective_resolutions],
            "has_draft_move": draft_move is not None,
            "draft_move_tier": draft_move.locality_tier if draft_move is not None else None,
            "needs_clarification": presentation.needs_clarification if presentation is not None else False,
            "use_model": request.use_model,
            "cloud_consent": request.cloud_consent,
        },
    }


@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    user: Annotated[User, Depends(get_current_user)],
    db_session: Annotated[Session, Depends(get_session)],
) -> ChatResponse:
    """Answer from the explicitly selected XNIMBUS state and solution."""
    turn_started = monotonic()
    context = SessionContext(
        user=user,
        db_session=db_session,
        problem_db=fetch_user_problem(user, request, db_session),
    )
    db: Session = context.db_session
    problem_db = context.problem_db
    if problem_db is None or problem_db.id is None or context.user.id is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Chat context is incomplete.")
    try:
        _enforce_chat_rate_limit(context.user.id)
    except HTTPException as error:
        _log_chat_http_error(
            context,
            request=request,
            http_status=error.status_code,
            detail=str(error.detail),
            started=turn_started,
        )
        raise

    state_row = db.exec(
        select(StateDB).where(
            StateDB.id == request.state_id,
            StateDB.problem_id == problem_db.id,
            StateDB.session_id == context.user.active_session_id,
        )
    ).first()
    if state_row is None or state_row.state is None or not _is_xnimbus_state(state_row):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="XNIMBUS state not found.")

    actual_state = cast(ResultInterface, state_row.state)
    num_solutions = actual_state.num_solutions
    if request.solution_index >= num_solutions:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Solution {request.solution_index} is not available in the selected state.",
        )
    try:
        solver_results = [get_solver_results_at(actual_state, index) for index in range(num_solutions)]
    except (AttributeError, IndexError) as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="The selected state does not contain a readable solution.",
        ) from error

    if request.use_model:
        try:
            client, profile = get_llm_configuration(
                request.model_profile_id,
                cloud_consent=request.cloud_consent,
            )
        except CloudConsentRequiredError as error:
            _log_chat_http_error(
                context,
                request=request,
                http_status=status.HTTP_400_BAD_REQUEST,
                detail=str(error),
                started=turn_started,
            )
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error
        except UnknownProviderError as error:
            _log_chat_http_error(
                context,
                request=request,
                http_status=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(error),
                started=turn_started,
            )
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)) from error
    else:
        client, profile = None, None

    conversation = _get_or_create_conversation(request, context)
    if conversation.id is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Conversation could not be created.",
        )
    history = _history(db, conversation.id)

    preference = getattr(actual_state, "preferences", None)
    if preference is None:
        preference = getattr(actual_state, "previous_preferences", None)
    problem = Problem.from_problemdb(problem_db)
    evidence = build_evidence_context(
        state_id=request.state_id,
        user_id=context.user.id,
        session_id=context.user.active_session_id,
        problem_id=problem_db.id,
        problem=problem,
        solver_results=solver_results,
        solution_indices=list(range(num_solutions)),
        actual_solver=resolve_actual_solver(actual_state, problem_db, problem),
        preference=preference.model_dump() if preference is not None else None,
        reference_point=getattr(preference, "aspiration_levels", None),
        # The solution the DM classified: needed to reconstruct the classification for why-questions.
        current_objectives=getattr(actual_state, "current_objectives", None) or None,
    )
    evidence.facts.extend(
        build_experiment_facts(
            problem=problem,
            session_id=context.user.active_session_id,
            problem_id=problem_db.id,
            selected_state_id=request.state_id,
            selected_solution_index=request.solution_index,
            snapshots=_experiment_snapshots(db, state_row),
        )
    )
    evidence_hash = _fact_sheet_hash(evidence)

    db.add(
        ChatMessage(
            conversation_id=conversation.id,
            role="user",
            content=request.message,
            state_id=request.state_id,
            solution_index=request.solution_index,
            evidence_json=[],
            verification_status="received",
            model_profile_id=profile.profile_id if profile is not None else request.model_profile_id,
        )
    )
    conversation.updated_at = datetime.now(UTC)
    db.add(conversation)

    explanation_mode = configured_explanation_mode()
    try:
        with _resident(profile):
            outcome = GroundedChatService(client=client, mode=explanation_mode).respond(
                request.message,
                context=evidence,
                profile=profile,
                history=history,
                focus_solution_index=request.solution_index,
            )
    except ModelSwitchError as error:
        db.rollback()
        _log_chat_http_error(
            context,
            request=request,
            http_status=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
            started=turn_started,
        )
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)) from error

    scope = ChatTurnScope(
        conversation_id=conversation.id,
        user_id=context.user.id,
        session_id=context.user.active_session_id,
        problem_id=problem_db.id,
        state_id=request.state_id,
        solution_index=request.solution_index,
        history_turns=len(history),
        use_model=request.use_model,
        cloud_consent=request.cloud_consent,
        model_profile_id=profile.profile_id if profile is not None else request.model_profile_id,
        explanation_mode=explanation_mode,
        fact_sheet_hash=evidence_hash,
        evidence_count=len(evidence.facts),
        total_turn_ms=_elapsed_ms(turn_started),
        participant_id=request.participant_id,
        study_condition=request.study_condition,
    )
    facts_by_id = {fact.evidence_id: fact for fact in evidence.facts}
    cited_evidence = [facts_by_id[evidence_id] for evidence_id in outcome.cited_evidence_ids]
    db.add(
        ChatMessage(
            conversation_id=conversation.id,
            role="assistant",
            content=outcome.answer.answer,
            state_id=request.state_id,
            solution_index=request.solution_index,
            evidence_json=[fact.model_dump(mode="json") for fact in evidence.facts],
            verification_status=outcome.status,
            intent=outcome.intent,
            rejection_reason=outcome.reason,
            model_profile_id=profile.profile_id if profile is not None else None,
            model_answer_json=_build_model_answer_json(request, scope=scope, outcome=outcome, profile=profile),
        )
    )
    db.commit()
    log_chat_entry(build_turn_log_entry(raw_message=request.message, outcome=outcome, profile=profile, scope=scope))

    return ChatResponse(
        answer=outcome.answer.answer,
        claims=outcome.answer.claims,
        evidence=cited_evidence,
        uncertainty=outcome.answer.uncertainty,
        follow_up_questions=outcome.answer.follow_up_questions,
        status=outcome.status,
        intent=outcome.intent,
        verified=outcome.status == "verified",
        conversation_id=conversation.id,
        state_id=request.state_id,
        solution_index=request.solution_index,
        model_profile=profile,
        presentation=outcome.presentation,
    )
