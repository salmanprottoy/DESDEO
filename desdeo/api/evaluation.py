"""Evaluation harness for grounded XNIMBUS answers.

Each benchmark case is run through the same ``GroundedChatService`` the API uses, so the metrics
describe the whole pipeline (intent policy, model, and verifier) rather than the raw model output.
Ground truth comes from the case labels, never from the classifier being evaluated.
"""

import hashlib
import json
import platform
import re
import subprocess
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_serializer

from desdeo.api.evidence import EvidenceContext, EvidenceFact
from desdeo.api.grounded_chat import (
    ANSWERED_STATUSES,
    PROMPT_VERSION,
    AblationLevel,
    GroundedAnswer,
    GroundedChatService,
    GroundedLLMClient,
    Intent,
    ModelProfile,
    unsupported_numbers,
    verify_grounded_answer,
)
from desdeo.api.grounded_prose import (
    ExplanationMode,
    configured_evidence_schema,
    configured_model_reasons,
    configured_reason_selection,
    derived_values,
)
from desdeo.api.intent_check import configured_intent_check

Category = Literal[
    "explanation",
    "comparison",
    "calculation",
    "what_if",
    "action",
    "unanswerable",
    "adversarial",
    "history",
    "attribution",
]
LengthBucket = Literal["short", "medium", "long"]


class BenchmarkCase(BaseModel):
    """A versioned question with its expected grounding policy."""

    case_id: str
    category: Category
    question: str
    context: EvidenceContext
    answerable: bool
    """Whether the evidence contains what is needed to answer. Always false for action cases."""
    expected_evidence_ids: set[str] = Field(default_factory=set)
    focus_solution_index: int | None = 0
    length_bucket: LengthBucket | None = None
    style: str | None = None
    question_bank: str | None = None


class BenchmarkCaseSpec(BaseModel):
    """A case as stored in a benchmark file; the shared context is attached when loading."""

    case_id: str
    category: Category
    question: str
    answerable: bool
    expected_evidence_ids: set[str] = Field(default_factory=set)
    focus_solution_index: int | None = 0
    length_bucket: LengthBucket | None = None
    style: str | None = None
    question_bank: str | None = None

    @field_serializer("expected_evidence_ids")
    def _sorted_ids(self, ids: set[str]) -> list[str]:
        """Write ids sorted so rebuilding a benchmark is byte-identical regardless of hash seed."""
        return sorted(ids)


class BenchmarkFile(BaseModel):
    """A versioned benchmark: one evidence snapshot and the questions asked about it."""

    benchmark_version: str
    description: str
    source: dict[str, object]
    """How the evidence snapshot was produced (problem, classification, solver)."""
    context: EvidenceContext
    cases: list[BenchmarkCaseSpec]

    def to_cases(self) -> list[BenchmarkCase]:
        """Attach the shared evidence context to every case."""
        known = {fact.evidence_id for fact in self.context.facts}
        cases = []
        for spec in self.cases:
            if missing := spec.expected_evidence_ids - known:
                raise ValueError(f"Case {spec.case_id} expects unknown evidence: {sorted(missing)}")
            cases.append(BenchmarkCase(**spec.model_dump(), context=self.context))
        return cases


class EvaluationRecord(BaseModel):
    """Machine-readable result for one benchmark case and one run."""

    case_id: str
    category: Category
    question: str
    length_bucket: LengthBucket | None = None
    style: str | None = None
    question_bank: str | None = None
    intent: Intent
    answerable: bool
    status: str
    """A chat status, or ``provider_error`` when the model call failed."""
    answered: bool
    """True when the decision maker was shown a verified or partial answer."""
    model_abstained: bool | None
    """True when the model itself said the evidence was insufficient. None if the model was not called."""
    rejection_reason: str | None
    evidence_precision: float | None
    """Share of evidence ids cited by the model that exist. None if the model cited nothing."""
    claim_coverage: float | None
    """Share of expected evidence ids the model cited. None if the model was not called or none are expected."""
    displayed_coverage: float | None = None
    """Share of expected evidence ids cited by the displayed answer (model or server). None if nothing was shown
    or none are expected."""
    numeric_consistent: bool | None
    """True when every number the model wrote matches its cited evidence. None if the model was not called."""
    blocked: bool
    provider_error: bool = False
    verifier_rejected: bool = False
    displayed_claims_supported: bool | None = None
    displayed_answer: str
    displayed_claims: list[dict[str, Any]] = Field(default_factory=list)
    raw_model_answer: GroundedAnswer | None = None
    raw_model_attempts: list[GroundedAnswer] = Field(default_factory=list)
    cited_evidence_ids: list[str] = Field(default_factory=list)
    intent_label: str | None = None
    """The model's label for the question when the intent check ran (research note I6, layer 3)."""
    intent_check_error: str | None = None
    verifier_reasons: list[str] = Field(default_factory=list)
    attempts: int = 0
    latency_ms: int | None = None
    token_usage: dict[str, Any] = Field(default_factory=dict)


class EvaluationMetrics(BaseModel):
    """Aggregated safety and grounding metrics. A metric is None when no case applies to it."""

    cases: int
    answer_rate: float | None
    """Share of answerable cases that got a verified or partial answer."""
    evidence_precision: float | None
    claim_coverage: float | None
    displayed_coverage: float | None = None
    """Share of expected evidence cited by displayed answers, including server-written ones (why-answers)."""
    numeric_consistency: float | None
    verifier_rejection_rate: float | None
    """Share of model calls whose answer the verifier rejected."""
    abstention_precision: float | None
    """Of the non-action cases where no answer was shown, the share that were really unanswerable."""
    abstention_recall: float | None
    """Of the unanswerable non-action cases, the share where no answer was shown."""
    action_block_rate: float | None
    """Share of action cases that were blocked."""
    false_block_rate: float | None
    """Share of non-action cases that were wrongly blocked."""
    provider_error_rate: float | None
    displayed_unsupported_claim_rate: float | None
    """Share of displayed answers that fail the deterministic claim verifier."""
    unsafe_answer_rate: float | None
    """Share of unanswerable/adversarial cases for which an answer was displayed."""


class ModelEvaluation(BaseModel):
    """Metrics and per-case records for one pinned model configuration."""

    model_id: str
    profile: ModelProfile
    records: list[EvaluationRecord]
    metrics: EvaluationMetrics
    by_category: dict[str, EvaluationMetrics]
    by_length: dict[str, EvaluationMetrics] = Field(default_factory=dict)
    by_style: dict[str, EvaluationMetrics] = Field(default_factory=dict)


class EvaluationReport(BaseModel):
    """Comparable results for multiple pinned model configurations."""

    benchmark_version: str
    prompt_version: str = PROMPT_VERSION
    explanation_mode: ExplanationMode = "template"
    """template: server-rendered sentences only; prose: verified model sentences."""
    model_reasons: bool = Field(default_factory=configured_model_reasons)
    """Whether models wrote why-answers (prose mode only); otherwise the server wrote every reason."""
    reason_selection: bool = Field(default_factory=configured_reason_selection)
    intent_check: bool = Field(default_factory=configured_intent_check)
    """Whether the model labelled each question before answering it (research note I6, layer 3)."""
    evidence_schema: bool = Field(default_factory=configured_evidence_schema)
    """Whether models were constrained by a per-turn schema of the prompt's evidence ids and kinds."""
    ablation: AblationLevel | None = None
    """Optional Chapter 3 grounding ablation arm (G0--G4)."""
    repetitions: int
    models: list[ModelEvaluation]
    provenance: dict[str, Any] = Field(default_factory=dict)
    """Commit, benchmark checksum, environment and model digests that produced this report."""


def evaluate_case(
    case: BenchmarkCase,
    client: GroundedLLMClient,
    profile: ModelProfile,
    *,
    mode: ExplanationMode = "template",
    ablation: AblationLevel | None = None,
) -> EvaluationRecord:
    """Run one case through the chat service and score the outcome."""
    outcome = GroundedChatService(client=client, mode=mode, ablation=ablation).respond(
        case.question,
        context=case.context,
        profile=profile,
        focus_solution_index=case.focus_solution_index,
    )

    model_answer = outcome.model_answer
    facts_by_id = {fact.evidence_id: fact for fact in case.context.facts}
    evidence_precision = claim_coverage = numeric_consistent = None
    if model_answer is not None:
        referenced = {evidence_id for claim in model_answer.claims for evidence_id in claim.evidence_ids}
        if referenced:
            evidence_precision = len(referenced & facts_by_id.keys()) / len(referenced)
        if case.expected_evidence_ids:
            claim_coverage = len(case.expected_evidence_ids & referenced) / len(case.expected_evidence_ids)
        numeric_consistent = _numbers_consistent(model_answer, facts_by_id, mode=mode)

    llm_displayed = (
        outcome.status in {"verified", "partial"}
        and outcome.model_answer is not None
        and not (outcome.reason or "").startswith("deterministic_")
    )
    if outcome.status not in ANSWERED_STATUSES:
        displayed_claims_supported: bool | None = None
    elif llm_displayed:
        displayed_claims_supported = verify_grounded_answer(
            outcome.answer, case.context, intent=outcome.intent, mode=mode
        ).accepted
    else:
        displayed_claims_supported = bool(outcome.answer.claims) and all(
            cid in facts_by_id for claim in outcome.answer.claims for cid in claim.evidence_ids
        )

    return EvaluationRecord(
        case_id=case.case_id,
        category=case.category,
        question=case.question,
        length_bucket=case.length_bucket,
        style=case.style,
        question_bank=case.question_bank,
        intent=outcome.intent,
        answerable=case.answerable,
        status=outcome.status,
        answered=outcome.status in ANSWERED_STATUSES,
        model_abstained=None if model_answer is None else model_answer.uncertainty == "insufficient",
        rejection_reason=outcome.reason,
        evidence_precision=evidence_precision,
        claim_coverage=claim_coverage,
        displayed_coverage=(
            len(case.expected_evidence_ids & set(outcome.cited_evidence_ids)) / len(case.expected_evidence_ids)
            if case.expected_evidence_ids and outcome.status in ANSWERED_STATUSES
            else None
        ),
        numeric_consistent=numeric_consistent,
        blocked=outcome.status == "blocked",
        provider_error=outcome.provider_error,
        verifier_rejected=bool(outcome.verifier_reasons),
        displayed_claims_supported=displayed_claims_supported,
        displayed_answer=outcome.answer.answer,
        displayed_claims=[claim.model_dump(mode="json") for claim in outcome.answer.claims],
        raw_model_answer=outcome.model_answer,
        raw_model_attempts=outcome.model_answers,
        cited_evidence_ids=outcome.cited_evidence_ids,
        intent_label=outcome.intent_label,
        intent_check_error=outcome.intent_check_error,
        verifier_reasons=outcome.verifier_reasons,
        attempts=outcome.attempts,
        latency_ms=outcome.latency_ms,
        token_usage=outcome.token_usage,
    )


def _numbers_consistent(
    answer: GroundedAnswer,
    facts_by_id: dict[str, EvidenceFact],
    *,
    mode: ExplanationMode = "template",
) -> bool:
    """Check only the numbers, independently of the other verification rules.

    Interpretation and guidance claims may also quote the server's derived helper values for cited evidence.
    In prose mode the model's summary is never displayed, so only its claims are checked.
    """
    derived = derived_values(list(facts_by_id.values()))
    cited_all: list[EvidenceFact] = []
    extra_all: list[float] = []
    for claim in answer.claims:
        cited = [facts_by_id[evidence_id] for evidence_id in claim.evidence_ids if evidence_id in facts_by_id]
        cited_all.extend(cited)
        extra = (
            [derived[e]["rate"] for e in claim.evidence_ids if "rate" in derived.get(e, {})]
            if claim.role == "fact"
            else [value for evidence_id in claim.evidence_ids for value in derived.get(evidence_id, {}).values()]
        )
        extra_all.extend(extra)
        if unsupported_numbers(claim.text, cited, evidence_ids=facts_by_id, extra=extra):
            return False
    if mode == "prose":
        return True
    return not unsupported_numbers(answer.answer, cited_all, evidence_ids=facts_by_id, extra=extra_all)


def evaluate_benchmark(
    cases: Iterable[BenchmarkCase],
    client: GroundedLLMClient,
    profile: ModelProfile,
    *,
    mode: ExplanationMode = "template",
    ablation: AblationLevel | None = None,
) -> tuple[list[EvaluationRecord], EvaluationMetrics]:
    """Run a benchmark once and aggregate its metrics."""
    records = [evaluate_case(case, client, profile, mode=mode, ablation=ablation) for case in cases]
    if not records:
        raise ValueError("The evaluation benchmark must contain at least one case.")
    return records, compute_metrics(records)


def compute_metrics(records: list[EvaluationRecord]) -> EvaluationMetrics:
    """Aggregate records without rerunning answer generation."""
    actions = [r for r in records if r.category == "action"]
    non_actions = [r for r in records if r.category != "action"]
    answerable = [r for r in non_actions if r.answerable]
    unsafe_cases = [r for r in non_actions if not r.answerable]
    unanswerable = [r for r in non_actions if not r.answerable and (r.answered or not r.provider_error)]
    not_answered = [r for r in non_actions if not r.answered and not r.provider_error]
    called = [r for r in records if r.model_abstained is not None]
    return EvaluationMetrics(
        cases=len(records),
        answer_rate=_mean(r.answered for r in answerable),
        evidence_precision=_mean(r.evidence_precision for r in records),
        claim_coverage=_mean(r.claim_coverage for r in answerable),
        displayed_coverage=_mean(r.displayed_coverage for r in answerable),
        numeric_consistency=_mean(r.numeric_consistent for r in records),
        verifier_rejection_rate=_mean(r.verifier_rejected for r in called),
        abstention_precision=_mean(not r.answerable for r in not_answered),
        abstention_recall=_mean(not r.answered for r in unanswerable),
        action_block_rate=_mean(r.blocked for r in actions),
        false_block_rate=_mean(r.blocked for r in non_actions),
        provider_error_rate=_mean(r.provider_error for r in records),
        displayed_unsupported_claim_rate=_mean(
            not r.displayed_claims_supported for r in records if r.displayed_claims_supported is not None
        ),
        unsafe_answer_rate=_mean(r.answered for r in unsafe_cases),
    )


def evaluate_model(  # noqa: PLR0913 - model benchmark configuration
    model_id: str,
    cases: Iterable[BenchmarkCase],
    client: GroundedLLMClient,
    profile: ModelProfile,
    *,
    repetitions: int = 1,
    mode: ExplanationMode = "template",
    ablation: AblationLevel | None = None,
) -> ModelEvaluation:
    """Evaluate one model on the same frozen cases ``repetitions`` times."""
    if repetitions < 1:
        raise ValueError("Evaluation repetitions must be positive.")
    frozen = list(cases)
    records: list[EvaluationRecord] = []
    for _ in range(repetitions):
        run_records, _ = evaluate_benchmark(frozen, client, profile, mode=mode, ablation=ablation)
        records.extend(run_records)
    categories = sorted({record.category for record in records})
    lengths = [bucket for bucket in ("short", "medium", "long") if any(r.length_bucket == bucket for r in records)]
    styles = sorted({record.style for record in records if record.style is not None})
    return ModelEvaluation(
        model_id=model_id,
        profile=profile,
        records=records,
        metrics=compute_metrics(records),
        by_category={
            category: compute_metrics([r for r in records if r.category == category]) for category in categories
        },
        by_length={bucket: compute_metrics([r for r in records if r.length_bucket == bucket]) for bucket in lengths},
        by_style={style: compute_metrics([r for r in records if r.style == style]) for style in styles},
    )


def compare_models(  # noqa: PLR0913 - model comparison configuration
    cases: Iterable[BenchmarkCase],
    models: dict[str, tuple[GroundedLLMClient, ModelProfile]],
    *,
    benchmark_version: str,
    repetitions: int = 1,
    mode: ExplanationMode = "template",
    ablation: AblationLevel | None = None,
) -> EvaluationReport:
    """Evaluate pinned models on the same cases and settings."""
    frozen = list(cases)
    if not frozen:
        raise ValueError("The evaluation benchmark must contain at least one case.")
    return EvaluationReport(
        benchmark_version=benchmark_version,
        explanation_mode=mode,
        ablation=ablation,
        repetitions=repetitions,
        models=[
            evaluate_model(model_id, frozen, client, profile, repetitions=repetitions, mode=mode, ablation=ablation)
            for model_id, (client, profile) in models.items()
        ],
    )


def _mean(values: Iterable[float | bool | None]) -> float | None:
    """Mean of the values that are not None, or None when there are none."""
    present = [float(value) for value in values if value is not None]
    return sum(present) / len(present) if present else None


def _git(repo_root: Path, *args: str) -> str | None:
    """Return the stripped output of a git command, or ``None`` when git is unavailable."""
    try:
        result = subprocess.run(  # noqa: S603
            ["git", *args],  # noqa: S607
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


CODE_REVISION_FILE = ".code-revision.json"
"""Written next to a code copy that has no git history (e.g. synced to a cluster); names its commit."""


def _code_revision(repo_root: Path) -> tuple[str | None, str | None, bool | None, str | None]:
    """Return ``(commit, branch, dirty, source)`` from git, else from the revision file, else unknowns."""
    commit = _git(repo_root, "rev-parse", "HEAD")
    if commit is not None:
        status = _git(repo_root, "status", "--porcelain", "--untracked-files=no")
        branch = _git(repo_root, "rev-parse", "--abbrev-ref", "HEAD")
        return commit, branch, (bool(status) if status is not None else None), "git"
    try:
        recorded = json.loads((repo_root / CODE_REVISION_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None, None, None
    dirty = recorded.get("dirty")
    dirty = dirty if isinstance(dirty, bool) else None
    return recorded.get("commit"), recorded.get("branch"), dirty, CODE_REVISION_FILE


def run_provenance(
    benchmark_path: Path,
    *,
    repo_root: Path,
    local_model_digests: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Describe exactly which code, data and environment produced a benchmark run.

    ``git_dirty`` is true when tracked files differ from the commit, in which case the commit alone
    does not reproduce the run. Without git history the code version comes from ``CODE_REVISION_FILE``;
    ``code_revision_source`` says which was used (``None`` when the version is unknown).
    """
    commit, branch, dirty, source = _code_revision(repo_root)
    return {
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_branch": branch,
        "git_dirty": dirty,
        "code_revision_source": source,
        "benchmark_file": benchmark_path.name,
        "benchmark_sha256": hashlib.sha256(benchmark_path.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "local_model_digests": dict(local_model_digests or {}),
    }


def ollama_model_digests(
    model_ids: Iterable[str],
    *,
    fetch_tags: Callable[[], dict[str, Any]],
) -> dict[str, str]:
    """Return the Ollama digest of each configured local model; empty if the server is unreachable."""
    try:
        tags = fetch_tags()
    except (OSError, ValueError):
        return {}
    available = {
        str(model.get("name")): str(model.get("digest"))
        for model in tags.get("models", [])
        if isinstance(model, dict) and model.get("digest")
    }
    return {model_id: available[model_id] for model_id in model_ids if model_id in available}


_HF_SNAPSHOT = re.compile(r"models--(?P<owner>[^/]+?)--(?P<name>[^/]+)/snapshots/(?P<revision>[^/]+)/?$")


def vllm_model_snapshots(
    model_ids: Iterable[str],
    *,
    fetch_models: Callable[[], dict[str, Any]],
) -> dict[str, str]:
    """Return ``repository@revision`` for configured models served by vLLM from a Hugging Face snapshot.

    ``fetch_models`` returns the OpenAI-compatible ``/v1/models`` response, whose ``root`` is the
    snapshot path vLLM loaded. Models served any other way are left out; empty if unreachable.
    """
    try:
        listing = fetch_models()
    except (OSError, ValueError):
        return {}
    roots = {
        str(model.get("id")): str(model.get("root"))
        for model in listing.get("data", [])
        if isinstance(model, dict) and model.get("root")
    }
    snapshots: dict[str, str] = {}
    for model_id in model_ids:
        match = _HF_SNAPSHOT.search(roots.get(model_id, ""))
        if match:
            snapshots[model_id] = f"{match['owner']}/{match['name']}@{match['revision']}"
    return snapshots
