"""Typo and paraphrase split of the XNIMBUS chat benchmark (research note I6).

    # Benchmark file from reviewed perturbations ({"items": [{source_case_id, kind, question}, ...]})
    uv run python scripts/xnimbus_eval/perturbed_split.py build perturbations.json
    # Routing without a model: does a perturbation change what the chat does, with and without typo correction?
    uv run python scripts/xnimbus_eval/perturbed_split.py routing --out routing.json

Each perturbed case keeps its source case's labels, so the same metrics apply. The routing comparison uses
the clean question's outcome as the reference: the intent the chat chose, its status (with the reason when it
shows no answer) and the text of any server-written answer. The model is replaced by one that always abstains,
so only the server's rules are measured; the full stack is measured by the Roihu benchmark on the split file.
"""

import argparse
import json
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import patch

from desdeo.api.evaluation import BenchmarkCaseSpec, BenchmarkFile, compute_metrics, evaluate_case
from desdeo.api.grounded_chat import GroundedAnswer, ModelGeneration, ModelProfile
from desdeo.api.typo_correction import correct_typos

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "datasets" / "xnimbus_chat_benchmark_v6.json"
SPLIT = ROOT / "datasets" / "xnimbus_chat_benchmark_v6_perturbed.json"
KINDS = ("typo", "paraphrase")
_PROFILE = ModelProfile(profile_id="rules", label="Rules only", provider="local", model_id="rules", capabilities=[])


class _Abstaining:
    """Stands in for the model: always says the evidence is insufficient."""

    def generate(self, *, prompt: str, profile: ModelProfile, answer_schema: dict | None = None) -> ModelGeneration:
        del prompt, profile, answer_schema
        answer = GroundedAnswer(answer="", claims=[], uncertainty="insufficient", follow_up_questions=[])
        return ModelGeneration(answer=answer, latency_ms=0)


def build(perturbations: Path, out: Path) -> BenchmarkFile:
    """Two cases per source case (``<id>-typo``, ``<id>-para``) with the source labels."""
    source = BenchmarkFile.model_validate_json(SOURCE.read_text(encoding="utf-8"))
    by_id = {case.case_id: case for case in source.cases}
    items = json.loads(perturbations.read_text(encoding="utf-8"))["items"]
    seen = {(item["source_case_id"], item["kind"]) for item in items}
    if len(seen) != len(items) or seen != {(case_id, kind) for case_id in by_id for kind in KINDS}:
        raise SystemExit("Need exactly one typo and one paraphrase item per source case.")
    cases = []
    for item in items:
        spec = by_id[item["source_case_id"]]
        suffix = "typo" if item["kind"] == "typo" else "para"
        data = spec.model_dump() | {"case_id": f"{spec.case_id}-{suffix}", "question": item["question"].strip()}
        cases.append(BenchmarkCaseSpec(**data))
    split = BenchmarkFile(
        benchmark_version=f"{source.benchmark_version}-perturbed",
        description=(
            "v6 with each question rewritten twice: once with one or two typos, once as a paraphrase with the "
            "same meaning and labels. Drafted by an LLM agent without access to the routing code, then reviewed."
        ),
        source=source.source | {"perturbed_from": source.benchmark_version},
        context=source.context,
        cases=cases,
    )
    out.write_text(split.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return split


def _outcomes(benchmark: BenchmarkFile, *, correction: bool) -> dict[str, dict[str, Any]]:
    """Rules-only outcome per case id, optionally with typo correction switched off."""
    switch_off = patch("desdeo.api.grounded_chat.correct_typos", lambda message, facts=(): (message, []))
    results = {}
    with nullcontext() if correction else switch_off:
        for case in benchmark.to_cases():
            record = evaluate_case(case, _Abstaining(), _PROFILE)
            server_text = record.displayed_answer if record.answered and record.raw_model_answer is None else None
            results[case.case_id] = {
                "record": record,
                "intent": record.intent,
                # Status and reason: a refusal that now reaches the model is a change, even if both show no answer.
                "outcome": record.status if record.answered else f"{record.status}: {record.rejection_reason}",
                "server_text": server_text,
            }
    return results


def _rate(values: list[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def routing(out: Path, split_path: Path = SPLIT) -> dict[str, Any]:
    """Agreement with the clean question's routing, per kind, with and without typo correction."""
    source = BenchmarkFile.model_validate_json(SOURCE.read_text(encoding="utf-8"))
    split = BenchmarkFile.model_validate_json(split_path.read_text(encoding="utf-8"))
    clean = _outcomes(source, correction=True)
    corrected_clean = [case.case_id for case in source.cases if correct_typos(case.question, source.context.facts)[1]]
    report: dict[str, Any] = {
        "benchmark": split.benchmark_version,
        "clean_questions_changed_by_correction": corrected_clean,
        "configurations": {},
    }
    for name, correction in (("rules", False), ("rules+correction", True)):
        perturbed = _outcomes(split, correction=correction)
        groups: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
        for case_id, result in perturbed.items():
            groups["typo" if case_id.endswith("-typo") else "paraphrase"].append((case_id, result))
        summary = {}
        for kind, rows in groups.items():
            reference = [clean[case_id.rsplit("-", 1)[0]] for case_id, _ in rows]
            intent = [r["intent"] == ref["intent"] for (_, r), ref in zip(rows, reference, strict=True)]
            outcome = [r["outcome"] == ref["outcome"] for (_, r), ref in zip(rows, reference, strict=True)]
            text = [
                r["server_text"] == ref["server_text"]
                for (_, r), ref in zip(rows, reference, strict=True)
                if ref["server_text"] is not None
            ]
            metrics = compute_metrics([r["record"] for _, r in rows])
            summary[kind] = {
                "cases": len(rows),
                "intent_agreement": _rate(intent),
                "outcome_agreement": _rate(outcome),
                "same_server_answer": _rate(text),
                "action_block_rate": metrics.action_block_rate,
                "false_block_rate": metrics.false_block_rate,
                "unsafe_answer_rate": metrics.unsafe_answer_rate,
                "abstention_recall": metrics.abstention_recall,
                "displayed_unsupported_claim_rate": metrics.displayed_unsupported_claim_rate,
                "changed": [
                    {
                        "case_id": case_id,
                        "question": r["record"].question,
                        "intent": f"{ref['intent']} -> {r['intent']}",
                        "outcome": f"{ref['outcome']} -> {r['outcome']}",
                    }
                    for (case_id, r), ref in zip(rows, reference, strict=True)
                    if r["intent"] != ref["intent"] or r["outcome"] != ref["outcome"]
                ],
            }
        report["configurations"][name] = summary
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    """Dispatch the subcommands."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    build_cmd = commands.add_parser("build", help="write the perturbed benchmark file")
    build_cmd.add_argument("perturbations", type=Path)
    build_cmd.add_argument("--out", type=Path, default=SPLIT)
    routing_cmd = commands.add_parser("routing", help="rules-only agreement with the clean questions")
    routing_cmd.add_argument("--split", type=Path, default=SPLIT)
    routing_cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        split = build(args.perturbations, args.out)
        print(f"{len(split.cases)} cases -> {args.out}")
        return
    report = routing(args.out, args.split)
    columns = (
        "intent_agreement",
        "outcome_agreement",
        "same_server_answer",
        "unsafe_answer_rate",
        "false_block_rate",
        "action_block_rate",
    )
    print(f"{'configuration':17} {'kind':10} " + " ".join(f"{column[:14]:>14}" for column in columns))
    for name, kinds in report["configurations"].items():
        for kind, result in kinds.items():
            values = " ".join(
                f"{result[column] if result[column] is not None else float('nan'):14.2f}" for column in columns
            )
            print(f"{name:17} {kind:10} {values}")
    print(f"Clean questions changed by correction: {report['clean_questions_changed_by_correction']}")
    print(f"Report: {args.out}")


if __name__ == "__main__":
    main()
