"""Readability of the chat's server-written answers (research note I9).

    # Current code
    uv run python scripts/xnimbus_eval/readability.py --out readability.json
    # Another checkout of the code (e.g. before the plain-sentence rewrite 4583cc1c), same questions
    uv run python scripts/xnimbus_eval/readability.py --code /path/to/old/checkout --out before.json

Every v6 question (and, where the code supports it, the Question Bank supplement) is answered with a model that
always abstains, so what is measured is the text the server writes: fallbacks, why-answers, definitions and
refusals. Per answer: Flesch reading ease (Flesch 1948; 206.835 - 1.015 words/sentence - 84.6 syllables/word,
higher is easier, 60-70 is plain English), words per sentence, numbers per sentence and method terms per 100
words. Syllables are counted with a vowel-group rule, and a number counts as one word of one syllable, so the
scores compare versions of this text rather than placing it on an absolute scale. A formula only measures
surface length; whether decision makers understand the text is the comprehension quiz of the user study (I10).
"""

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS = ("xnimbus_chat_benchmark_v6.json", "xnimbus_chat_benchmark_v6_qb.json")

# Method terms a decision maker may not know; the web chat explains each on hover (glossary.ts).
JARGON = re.compile(
    r"\blagrange\b|\bmultipliers?\b|\bscalari[sz]ations?\b|\bsub-?problems?\b|\bpareto\b|\bnadir\b"
    r"|\bideal\s+values?\b|\baspiration\b|\breservation\b|\bactive\s+objectives?\b|\btrade-?offs?\b"
    r"|\bstom\b|\basf\b|\bguess\b|\bclassification\b",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")
_NUMBER = re.compile(r"[-\u2212]?\d+(?:[.,]\d+)*%?")
_WORD = re.compile(r"[A-Za-z]+(?:['\u2019-][A-Za-z]+)*")


def syllables(word: str) -> int:
    """Vowel groups, minus a silent final e; at least one."""
    word = word.lower()
    count = len(re.findall(r"[aeiouy]+", word))
    if word.endswith("e") and not word.endswith(("le", "ee")) and count > 1:
        count -= 1
    return max(count, 1)


def measure(text: str) -> dict[str, float]:
    """Flesch reading ease, words and numbers per sentence and method terms per 100 words of one text."""
    sentences = [part for part in _SENTENCE_END.split(text.strip()) if part]
    numbers = _NUMBER.findall(text)
    words = _WORD.findall(_NUMBER.sub(" ", text))
    total = len(words) + len(numbers)
    syllable_count = sum(syllables(word) for word in words) + len(numbers)
    per_sentence = total / len(sentences)
    return {
        "flesch": 206.835 - 1.015 * per_sentence - 84.6 * syllable_count / total,
        "words_per_sentence": per_sentence,
        "numbers_per_sentence": len(numbers) / len(sentences),
        "jargon_per_100_words": 100 * len(JARGON.findall(text)) / total,
    }


def answers(code: Path) -> list[dict[str, Any]]:
    """The server's displayed answer to each benchmark question, using the code at ``code``."""
    sys.path.insert(0, str(code))
    from desdeo.api.evaluation import BenchmarkFile, evaluate_case  # noqa: PLC0415 - import from ``code``
    from desdeo.api.grounded_chat import GroundedAnswer, ModelGeneration, ModelProfile  # noqa: PLC0415

    class Abstaining:
        def generate(self, *, prompt: str, profile: ModelProfile, answer_schema: dict | None = None):
            del prompt, profile, answer_schema
            empty = GroundedAnswer(answer="", claims=[], uncertainty="insufficient", follow_up_questions=[])
            return ModelGeneration(answer=empty, latency_ms=0)

    profile = ModelProfile(profile_id="rules", label="Rules", provider="local", model_id="rules", capabilities=[])
    rows = []
    for name in BENCHMARKS:
        path = ROOT / "datasets" / name
        try:
            cases = BenchmarkFile.model_validate_json(path.read_text(encoding="utf-8")).to_cases()
        except ValueError as error:  # an older checkout may not read a newer file
            print(f"Skipped {name}: {error}", file=sys.stderr)
            continue
        for case in cases:
            record = evaluate_case(case, Abstaining(), profile)
            if record.displayed_answer.strip():
                rows.append(
                    {
                        "case_id": case.case_id,
                        "category": case.category,
                        "status": record.status,
                        "text": record.displayed_answer,
                        **measure(record.displayed_answer),
                    }
                )
    return rows


def summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Mean of each measure, overall and per question category."""
    keys = ("flesch", "words_per_sentence", "numbers_per_sentence", "jargon_per_100_words")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups["all"].append(row)
        groups[row["category"]].append(row)
    return {
        group: {"answers": len(items), **{key: statistics.mean(row[key] for row in items) for key in keys}}
        for group, items in groups.items()
    }


def main() -> None:
    """Measure, print a table and write the per-answer report."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code", type=Path, default=ROOT, help="checkout whose desdeo package writes the answers")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = answers(args.code.resolve())
    table = summary(rows)
    args.out.write_text(json.dumps({"summary": table, "answers": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"{'group':14} {'n':>3} {'flesch':>7} {'words/s':>8} {'nums/s':>7} {'jargon%':>8}")
    for group, row in sorted(table.items(), key=lambda item: (item[0] != "all", item[0])):
        print(
            f"{group:14} {row['answers']:3d} {row['flesch']:7.1f} {row['words_per_sentence']:8.1f} "
            f"{row['numbers_per_sentence']:7.2f} {row['jargon_per_100_words']:8.1f}"
        )


if __name__ == "__main__":
    main()
