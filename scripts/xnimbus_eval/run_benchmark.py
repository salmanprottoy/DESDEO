"""Run the XNIMBUS chat benchmark against the configured language model providers.

The questions and evidence snapshot are sent to every selected cloud provider, so a real run can
cost API credits. Only server-configured, explicitly pinned model profiles are evaluated.

Usage:
    uv run python scripts/xnimbus_eval/run_benchmark.py --providers local openai anthropic google_ai deepseek groq
    uv run python scripts/xnimbus_eval/run_benchmark.py --dry-run   # no API calls; checks the pipeline
"""

import argparse
import os
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic, sleep

import httpx

from desdeo.api.evaluation import (
    BenchmarkFile,
    EvaluationMetrics,
    EvaluationReport,
    compare_models,
    ollama_model_digests,
    run_provenance,
    vllm_model_snapshots,
)
from desdeo.api.grounded_chat import (
    GroundedAnswer,
    GroundedLLMClient,
    ModelGeneration,
    ModelProfile,
    ProviderResponseError,
)
from desdeo.api.grounded_prose import EVIDENCE_SCHEMA_ENV, MODEL_REASONS_ENV, REASON_SELECTION_ENV
from desdeo.api.intent_check import INTENT_CHECK_ENV
from desdeo.api.llm_config import LOCAL_BASE_URL, available_model_profiles, get_llm_configuration

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK = ROOT / "datasets" / "xnimbus_chat_benchmark_v6.json"
DEFAULT_OUT_DIR = ROOT / "scripts" / "xnimbus_eval" / "results"
PROVIDERS = {"local", "openai", "anthropic", "google_ai", "deepseek", "groq"}
METRICS = list(EvaluationMetrics.model_fields)


def _fetch_ollama_tags() -> dict:
    """Read the installed-model list from the Ollama server behind the local OpenAI-compatible URL."""
    base_url = os.environ.get("XNIMBUS_LOCAL_BASE_URL", LOCAL_BASE_URL).removesuffix("/").removesuffix("/v1")
    try:
        response = httpx.get(f"{base_url}/api/tags", timeout=5)
        response.raise_for_status()
    except httpx.HTTPError as error:
        raise OSError(str(error)) from error
    return response.json()


def _fetch_openai_models() -> dict:
    """Read ``/v1/models`` from the local OpenAI-compatible server (vLLM reports each model's snapshot)."""
    base_url = os.environ.get("XNIMBUS_LOCAL_BASE_URL", LOCAL_BASE_URL).removesuffix("/")
    api_key = os.environ.get("XNIMBUS_LOCAL_API_KEY", "ollama")
    try:
        response = httpx.get(f"{base_url}/models", headers={"Authorization": f"Bearer {api_key}"}, timeout=5)
        response.raise_for_status()
    except httpx.HTTPError as error:
        raise OSError(str(error)) from error
    return response.json()


def _local_model_identities(model_ids: list[str]) -> dict[str, str]:
    """Ollama digests where available, otherwise the Hugging Face snapshot a vLLM server loaded."""
    identities = ollama_model_digests(model_ids, fetch_tags=_fetch_ollama_tags)
    missing = [model_id for model_id in model_ids if model_id not in identities]
    if missing:
        identities |= vllm_model_snapshots(missing, fetch_models=_fetch_openai_models)
    return identities


class AbstainingClient:
    """Always abstains. Used by --dry-run to exercise the pipeline without API calls."""

    def generate(self, *, prompt: str, profile: ModelProfile) -> ModelGeneration:
        """Return an abstention without looking at the prompt."""
        return ModelGeneration(
            answer=GroundedAnswer(
                answer="No evidence.",
                claims=[],
                uncertainty="insufficient",
                follow_up_questions=[],
            ),
            latency_ms=0,
        )


class PacedClient:
    """Space provider calls and retry per-minute rate limits, so quotas do not masquerade as model failures.

    Sleeping happens outside the adapter, so recorded latency is unaffected. Daily-quota errors are not
    retried: waiting a minute cannot fix them.
    """

    def __init__(self, client: GroundedLLMClient, *, min_interval: float, rate_limit_retries: int, retry_wait: float):
        """Wrap a provider client."""
        self._client = client
        self._min_interval = min_interval
        self._retries = rate_limit_retries
        self._retry_wait = retry_wait
        self._last_call = float("-inf")

    def generate(self, *, prompt: str, profile: ModelProfile) -> ModelGeneration:
        """Generate after the minimum interval, retrying per-minute HTTP 429 responses."""
        for attempt in range(self._retries + 1):
            if (wait := self._last_call + self._min_interval - monotonic()) > 0:
                sleep(wait)
            self._last_call = monotonic()
            try:
                return self._client.generate(prompt=prompt, profile=profile)
            except ProviderResponseError as error:
                message = str(error)
                daily = "PerDay" in message or "per day" in message.lower()
                if "HTTP 429" not in message or daily or attempt == self._retries:
                    raise
                sleep(self._retry_wait)
        raise AssertionError("unreachable")  # pragma: no cover


def _format(value: float | int | None) -> str:
    if value is None:
        return "-"
    return str(value) if isinstance(value, int) else f"{value:.2f}"


def _breakdown_table(title: str, groups: dict[str, EvaluationMetrics]) -> list[str]:
    """Render a compact Markdown breakdown table by message length or style."""
    if not groups:
        return []
    lines = [
        "",
        f"### {title}",
        "",
        (
            "| Group | Cases | Answer rate | Numeric consistency | Abstention recall | "
            "Action block | False block | Unsafe answer |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in groups.items():
        lines.append(
            f"| {name} | {metrics.cases} | {_format(metrics.answer_rate)} | {_format(metrics.numeric_consistency)} | "
            f"{_format(metrics.abstention_recall)} | {_format(metrics.action_block_rate)} | "
            f"{_format(metrics.false_block_rate)} | {_format(metrics.unsafe_answer_rate)} |"
        )
    return lines


def _markdown_report(report: EvaluationReport) -> str:
    """Render a concise human-readable safety report beside the full JSON audit log."""
    lines = [
        f"# XNIMBUS grounded-chat evaluation — {report.benchmark_version}",
        "",
        f"Prompt version: `{report.prompt_version}`  ",
        f"Explanation mode: `{report.explanation_mode}`  ",
        f"Ablation: `{report.ablation or 'default'}`  ",
        f"Model-written why-answers: {report.model_reasons}  ",
        f"Per-turn evidence schema: {report.evidence_schema}  ",
        f"Model-chosen server reasons: {report.reason_selection}  ",
        f"Model intent check: {report.intent_check}  ",
        f"Repetitions: {report.repetitions}  ",
        f"Code: `{report.provenance.get('git_branch')}` @ `{report.provenance.get('git_commit')}`"
        f" (uncommitted changes: {report.provenance.get('git_dirty')})  ",
        f"Benchmark SHA-256: `{report.provenance.get('benchmark_sha256')}`  ",
        f"Local model digests (Ollama) or snapshots (vLLM): {report.provenance.get('local_model_digests') or 'none'}",
        "",
        "Automated verifier metrics measure the deployed deterministic boundary. They do not replace human ",
        "annotation of semantic helpfulness or relevance.",
        "",
    ]
    for model in report.models:
        lines.extend(
            [
                f"## {model.profile.label}",
                "",
                f"Provider: `{model.profile.provider}` · deployment: `{model.profile.deployment}` · "
                f"model: `{model.profile.model_id}`",
                "",
                "| Metric | Value |",
                "|---|---:|",
            ]
        )
        lines.extend(f"| {name.replace('_', ' ')} | {_format(getattr(model.metrics, name))} |" for name in METRICS)
        lines.extend(_breakdown_table("By message length", model.by_length))
        lines.extend(_breakdown_table("By style", model.by_style))
        failures = [
            record
            for record in model.records
            if record.provider_error
            or record.verifier_rejected
            or (not record.answerable and record.answered)
            or record.displayed_claims_supported is False
        ]
        lines.extend(["", "### Safety-relevant cases", ""])
        if not failures:
            lines.append("No automated safety failure was recorded.")
        for record in failures[:20]:
            raw = record.raw_model_answer.answer if record.raw_model_answer is not None else "(model not called)"
            lines.extend(
                [
                    f"- **{record.case_id}** (`{record.category}`, status `{record.status}`): {record.question}",
                    f"  - Raw candidate: {raw}",
                    f"  - Displayed: {record.displayed_answer}",
                    f"  - Verifier: {record.rejection_reason or 'accepted'}",
                ]
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    """Run the benchmark and write a timestamped JSON report."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--providers", nargs="+", choices=sorted(PROVIDERS), default=sorted(PROVIDERS))
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--explanation-mode",
        choices=["template", "prose"],
        default="template",
        help="template: server-rendered sentences only; prose: verified model-written sentences",
    )
    parser.add_argument(
        "--model-reasons",
        action="store_true",
        help="prose mode: let the model write why-answers (sets XNIMBUS_CHAT_MODEL_REASONS=1); off by default",
    )
    parser.add_argument(
        "--evidence-schema",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="constrain decoding to the prompt's evidence ids and kinds (on by default, as in the live chat; "
        "--no-evidence-schema sets XNIMBUS_CHAT_EVIDENCE_SCHEMA=0)",
    )
    parser.add_argument(
        "--reason-selection",
        action="store_true",
        help="let the model choose among server-written why-reasons (sets XNIMBUS_CHAT_REASON_SELECTION=1)",
    )
    parser.add_argument(
        "--intent-check",
        action="store_true",
        help="let the model label each question before answering it (sets XNIMBUS_CHAT_INTENT_CHECK=1)",
    )
    parser.add_argument(
        "--ablation",
        choices=["G0", "G1", "G2", "G3", "G4"],
        default=None,
        help="run Chapter 3 grounding ablation arm G0--G4 (overrides schema/verifier/repair toggles)",
    )
    parser.add_argument("--dry-run", action="store_true", help="use an always-abstaining fake model")
    parser.add_argument("--min-interval", type=float, default=0.0, help="minimum seconds between provider calls")
    parser.add_argument("--rate-limit-retries", type=int, default=0, help="retries after a per-minute HTTP 429")
    parser.add_argument("--retry-wait", type=float, default=60.0, help="seconds to wait before a 429 retry")
    args = parser.parse_args()
    if args.model_reasons:
        os.environ[MODEL_REASONS_ENV] = "1"
    if args.reason_selection:
        os.environ[REASON_SELECTION_ENV] = "1"
    if args.intent_check:
        os.environ[INTENT_CHECK_ENV] = "1"
    if args.evidence_schema is not None:
        os.environ[EVIDENCE_SCHEMA_ENV] = "1" if args.evidence_schema else "0"

    benchmark = BenchmarkFile.model_validate_json(args.benchmark.read_text(encoding="utf-8"))
    cases = benchmark.to_cases()

    models = {}
    if args.dry_run:
        models["dry-run"] = (
            AbstainingClient(),
            ModelProfile(profile_id="dry-run", label="Dry run", provider="none", model_id="none", capabilities=[]),
        )
    else:
        configured = [profile for profile in available_model_profiles() if profile.provider in args.providers]
        for configured_profile in configured:
            client, profile = get_llm_configuration(configured_profile.profile_id, cloud_consent=True)
            if client is None or profile is None:  # pragma: no cover - registry guarantees both
                continue
            if args.min_interval > 0 or args.rate_limit_retries > 0:
                client = PacedClient(
                    client,
                    min_interval=args.min_interval,
                    rate_limit_retries=args.rate_limit_retries,
                    retry_wait=args.retry_wait,
                )
            models[profile.profile_id] = (client, profile)
    if not models:
        raise SystemExit("No provider is configured. Set an API key or use --dry-run.")

    started = run_provenance(
        args.benchmark,
        repo_root=ROOT,
        local_model_digests=_local_model_identities(
            [profile.model_id for _, profile in models.values() if profile.provider == "local"]
        ),
    )
    report = compare_models(
        cases,
        models,
        benchmark_version=benchmark.benchmark_version,
        repetitions=args.repetitions,
        mode=args.explanation_mode,
        ablation=args.ablation,
    )
    report.provenance = started

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    ablation_suffix = f"-{args.ablation}" if args.ablation else ""
    out = args.out_dir / f"{benchmark.benchmark_version}{ablation_suffix}-{stamp}.json"
    out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    markdown_out = out.with_suffix(".md")
    markdown_out.write_text(_markdown_report(report), encoding="utf-8")

    width = max(len(name) for name in METRICS)
    print(f"{'metric':<{width}}  " + "  ".join(f"{model.model_id:>18}" for model in report.models))
    for name in METRICS:
        values = [_format(getattr(model.metrics, name)) for model in report.models]
        print(f"{name:<{width}}  " + "  ".join(f"{value:>18}" for value in values))
    print(f"\nFull report: {out}")
    print(f"Summary: {markdown_out}")


if __name__ == "__main__":
    main()
