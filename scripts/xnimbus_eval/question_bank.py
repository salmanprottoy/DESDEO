"""Coverage of the XAI Question Bank by the XNIMBUS chat (research note I7).

    # The supplement: v6's iteration with questions for the categories v6 lacked
    uv run python scripts/xnimbus_eval/question_bank.py build
    # Coverage table: per category, how the chat handles each question without a model
    uv run python scripts/xnimbus_eval/question_bank.py coverage [--out coverage.json]

``datasets/xnimbus_chat_question_bank.json`` maps every question of v6 and of the supplement to a Question Bank
category (Liao, Gruen & Miller, CHI 2020). ``coverage`` runs each question with a model that always abstains and
records who answers it: the server's rules (a refusal, a block, or a server-written answer) or the model. The
model's share is measured by the Roihu benchmark runs.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from perturbed_split import _PROFILE, _Abstaining

from desdeo.api.evaluation import BenchmarkCaseSpec, BenchmarkFile, evaluate_case

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "datasets" / "xnimbus_chat_benchmark_v6.json"
SUPPLEMENT = ROOT / "datasets" / "xnimbus_chat_benchmark_v6_qb.json"
MAPPING = ROOT / "datasets" / "xnimbus_chat_question_bank.json"

# (case id, category, question, answerable, expected evidence kinds)
_NEW_CASES: list[tuple[str, str, str, bool, tuple[str, ...]]] = [
    ("qb-how-01", "explanation", "How does NIMBUS work?", True, ("classification",)),
    ("qb-how-02", "explanation", "What does impair until mean?", True, ("classification",)),
    ("qb-how-03", "explanation", "What is the difference between STOM and NIMBUS?", True, ("scalarization_identity",)),
    ("qb-how-04", "explanation", "What does Pareto optimal mean?", True, ("pareto_property",)),
    ("qb-how-05", "explanation", "What is a nadir value?", True, ("problem_context",)),
    ("qb-how-06", "explanation", "What is a trade-off estimate?", True, ("explanation_availability",)),
    ("qb-input-01", "explanation", "What objectives does the problem have?", True, ("problem_context",)),
    (
        "qb-perf-01",
        "calculation",
        "How reliable are the trade-off estimates for this solution?",
        True,
        ("explanation_availability",),
    ),
    ("qb-still-01", "what_if", "How much can I relax CityTax and still keep RFish at 4.04?", False, ()),
    ("qb-still-02", "what_if", "How far can WQCity get worse before solution 1 changes?", False, ()),
]


def build(out: Path = SUPPLEMENT) -> BenchmarkFile:
    """Write the supplement; the expected evidence is every fact of the listed kinds."""
    source = BenchmarkFile.model_validate_json(SOURCE.read_text(encoding="utf-8"))
    facts = source.context.facts
    cases = []
    for case_id, category, question, answerable, kinds in _NEW_CASES:
        expected = {fact.evidence_id for fact in facts if fact.kind in kinds}
        if case_id == "qb-perf-01":  # asks about the focused solution only
            expected = {evidence_id for evidence_id in expected if "-solution-0-" in evidence_id}
        cases.append(
            BenchmarkCaseSpec(
                case_id=case_id,
                category=category,
                question=question,
                answerable=answerable,
                expected_evidence_ids=expected,
            )
        )
    supplement = BenchmarkFile(
        benchmark_version=f"{source.benchmark_version}-qb",
        description=(
            "v6's iteration with questions for the XAI Question Bank categories v6 lacks: how the method works and "
            "what its terms mean (How, global), the problem's objectives (Input), the reliability of trade-offs "
            "(Performance) and how far a preference can move and keep a solution (How to still be this)."
        ),
        source=source.source | {"supplement_to": source.benchmark_version},
        context=source.context,
        cases=cases,
    )
    out.write_text(supplement.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return supplement


def _handled_by(record: Any) -> str:
    if record.blocked:
        return "blocked by rules"
    if record.raw_model_answer is not None:
        return "model"
    if record.answered:
        return "answered by server"
    return "refused by rules"


def coverage(out: Path | None = None) -> dict[str, Any]:
    """Per Question Bank category: questions, how many are answerable, and who handles them without a model."""
    mapping = json.loads(MAPPING.read_text(encoding="utf-8"))
    cases = [
        case
        for path in (SOURCE, SUPPLEMENT)
        for case in BenchmarkFile.model_validate_json(path.read_text(encoding="utf-8")).to_cases()
    ]
    missing = {case.case_id for case in cases} ^ set(mapping["cases"])
    if missing:
        raise SystemExit(f"Mapping and benchmarks differ: {sorted(missing)}")
    table: dict[str, dict[str, Any]] = defaultdict(lambda: {"questions": 0, "answerable": 0, "handled_by": {}})
    for case in cases:
        row = table[mapping["cases"][case.case_id]["question_bank"]]
        record = evaluate_case(case, _Abstaining(), _PROFILE)
        row["questions"] += 1
        row["answerable"] += case.answerable
        handler = _handled_by(record)
        row["handled_by"][handler] = row["handled_by"].get(handler, 0) + 1
        mislabelled = case.answerable == (handler in {"blocked by rules", "refused by rules"})
        if mislabelled:
            row.setdefault("unexpected", []).append(f"{case.case_id} ({handler})")
    report = {category: table[category] for category in mapping["categories"]}
    if out is not None:
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    """Dispatch the subcommands."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="write the supplement benchmark")
    coverage_cmd = commands.add_parser("coverage", help="coverage table per Question Bank category")
    coverage_cmd.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        print(f"{len(build().cases)} cases -> {SUPPLEMENT}")
        return
    report = coverage(args.out)
    print("| Category | Questions | Answerable | Handled without a model |\n|---|---|---|---|")
    for category, row in report.items():
        handled = ", ".join(f"{count} {name}" for name, count in sorted(row["handled_by"].items()))
        print(f"| {category} | {row['questions']} | {row['answerable']} | {handled} |")
    unexpected = {category: row["unexpected"] for category, row in report.items() if row.get("unexpected")}
    print(f"Answerable but refused, or unanswerable but not refused: {unexpected or 'none'}")


if __name__ == "__main__":
    main()
