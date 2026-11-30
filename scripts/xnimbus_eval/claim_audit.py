"""Independent checks of the sentences the XNIMBUS chat displayed (research note I4).

    # Human audit: a fixed-seed sample of displayed sentences for two annotators, then the agreement
    uv run python scripts/xnimbus_eval/claim_audit.py sample results/roihu/<job> --per-model 40 --out audit.csv
    uv run python scripts/xnimbus_eval/claim_audit.py score audit.csv

    # Second checker: (document, sentence) pairs for the labelled known sentences and the given runs, scored
    # by minicheck_score.py (torch, e.g. on Roihu: roihu/check_claims.sbatch), then summarised
    uv run python scripts/xnimbus_eval/claim_audit.py pairs --results results/roihu/<job> --out pairs.jsonl
    python scripts/xnimbus_eval/minicheck_score.py pairs.jsonl scores.jsonl --model <MiniCheck snapshot>
    uv run python scripts/xnimbus_eval/claim_audit.py report scores.jsonl --out claim-check.json

The checker is a metric, not a gate. Its recall on the known wrong sentences says how much its silence on a
run is worth.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from desdeo.api.claim_audit import (
    SUPPORT_THRESHOLD,
    checker_pairs,
    claim_support,
    displayed_sentences,
    sample_for_audit,
    score_audit,
    write_audit_sheet,
)
from desdeo.api.evaluation import BenchmarkFile, run_provenance

ROOT = Path(__file__).resolve().parents[2]
KNOWN = ROOT / "datasets" / "xnimbus_claim_check_known_v1.json"
BENCHMARKS = {"v5": "xnimbus_chat_benchmark_v5.json", "v6": "xnimbus_chat_benchmark_v6.json"}


def _context(benchmark: str):
    return BenchmarkFile.model_validate_json((ROOT / "datasets" / BENCHMARKS[benchmark]).read_text()).context


def _version(report: dict[str, Any]) -> str:
    return "v6" if report["benchmark_version"].endswith("v6") else "v5"


def _reports(results: Path) -> list[tuple[str, dict[str, Any]]]:
    """(model directory, report) for each model report under a Roihu result directory, or one report file."""
    files = [results] if results.is_file() else sorted(results.glob("*/*.json"))
    return [(path.parent.name, json.loads(path.read_text())) for path in files]


def _pairs(args: argparse.Namespace) -> None:
    """Write one JSON line per sentence; ``claim`` groups the sentences of one displayed claim."""
    contexts = {name: _context(name) for name in BENCHMARKS}
    lines = []
    for item in json.loads(KNOWN.read_text())["items"]:
        for pair in checker_pairs(item["sentence"], item["evidence_ids"], contexts[item["benchmark"]]):
            lines.append({"set": "known", "claim": item["id"], "label": item["label"], **pair})
    for results in args.results:
        for model, report in _reports(results):
            seen: set[tuple[str, str]] = set()
            for row in displayed_sentences(report, model=model):
                key = (row["sentence"], " ".join(row["evidence_ids"]))
                if key in seen:
                    continue
                seen.add(key)
                run = f"{results.name}/{model}"
                for pair in checker_pairs(row["sentence"], row["evidence_ids"], contexts[_version(report)]):
                    lines.append({"set": run, "claim": json.dumps(key), "case_id": row["case_id"], **pair})
    args.out.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    print(f"{len(lines)} pairs -> {args.out}")


def _report(args: argparse.Namespace) -> None:
    """Claim-level support (lowest sentence), recall on known wrong sentences, flag rates per run."""
    scored = [json.loads(line) for line in args.scores.read_text(encoding="utf-8").splitlines() if line.strip()]
    claims: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for line in scored:
        claims[(line["set"], line["claim"])].append(line)
    summary: dict[str, Any] = {
        "checker": "lytang/MiniCheck-Flan-T5-Large",
        "threshold": SUPPORT_THRESHOLD,
        "provenance": run_provenance(KNOWN, repo_root=ROOT),
        "known": {},
        "runs": {},
        "flagged": [],
    }
    by_set: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (name, claim), lines in claims.items():
        support = claim_support(line["support"] for line in lines)
        entry = {
            "set": name,
            "claim": claim,
            "label": lines[0].get("label"),
            "case_id": lines[0].get("case_id"),
            "sentences": [line["sentence"] for line in lines],
            "support": support,
            "flagged": support <= SUPPORT_THRESHOLD,
        }
        by_set[name].append(entry)
        if entry["flagged"]:
            summary["flagged"].append(entry)
    known = by_set.pop("known", [])
    for label in ("wrong", "correct"):
        group = [entry for entry in known if entry["label"] == label]
        if group:
            summary["known"][label] = {
                "claims": len(group),
                "flagged_rate": sum(entry["flagged"] for entry in group) / len(group),
                "missed" if label == "wrong" else "false_alarms": [
                    entry["claim"] for entry in group if entry["flagged"] != (label == "wrong")
                ],
            }
    for name, entries in sorted(by_set.items()):
        summary["runs"][name] = {
            "distinct_claims": len(entries),
            "flagged_rate": sum(entry["flagged"] for entry in entries) / len(entries),
        }
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for label, result in summary["known"].items():
        print(f"known {label}: {result['claims']} claims, flagged {result['flagged_rate']:.2f}")
    for name, result in summary["runs"].items():
        print(f"{name}: {result['distinct_claims']} distinct claims, flagged {result['flagged_rate']:.2f}")
    print(f"Report: {args.out}")


def main() -> None:
    """Dispatch the subcommands."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("sample", help="write an audit sheet for two annotators")
    sample.add_argument("results", type=Path, nargs="+", help="Roihu result directories or report files")
    sample.add_argument("--per-model", type=int, default=40)
    sample.add_argument("--seed", type=int, default=20261130)
    sample.add_argument("--out", type=Path, required=True)
    score = commands.add_parser("score", help="agreement and problem rates from a labelled sheet")
    score.add_argument("sheet", type=Path)
    pairs = commands.add_parser("pairs", help="checker input for the known set and the given runs")
    pairs.add_argument("--results", type=Path, nargs="*", default=[])
    pairs.add_argument("--out", type=Path, required=True)
    report = commands.add_parser("report", help="summarise scored pairs")
    report.add_argument("scores", type=Path)
    report.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "sample":
        reports = [entry for results in args.results for entry in _reports(results)]
        versions = {_version(report) for _, report in reports}
        if len(versions) != 1:
            raise SystemExit(f"Sample one benchmark version at a time, not {sorted(versions)}.")
        rows = [row for model, report in reports for row in displayed_sentences(report, model=model)]
        items = sample_for_audit(rows, args.per_model, args.seed)
        write_audit_sheet(items, _context(versions.pop()), args.out)
        print(f"{len(items)} items from {len(rows)} displayed sentences -> {args.out}")
    elif args.command == "score":
        print(json.dumps(score_audit(args.sheet), indent=2))
    elif args.command == "pairs":
        _pairs(args)
    else:
        _report(args)


if __name__ == "__main__":
    main()
