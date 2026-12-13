"""Tests for Study E2 grounding ablations G0--G4 and benchmark CLI integration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from desdeo.api.evaluation import BenchmarkCase, evaluate_benchmark
from desdeo.api.evidence import EvidenceContext, EvidenceFact
from desdeo.api.grounded_chat import (
    GroundedAnswer,
    GroundedChatService,
    ModelGeneration,
    ModelProfile,
    resolve_ablation_config,
)
from scripts.xnimbus_eval.run_benchmark import main as run_benchmark_main

PROFILE = ModelProfile(profile_id="fake", label="Fake", provider="fake", model_id="fake-1", capabilities=[])

CONTEXT = EvidenceContext(
    state_id=1,
    facts=[
        EvidenceFact(
            evidence_id="objective-f1",
            kind="objective_value",
            value={"symbol": "f_1", "name": "WQCity", "value": 5.2},
            source={"state_id": 1, "solution_index": 0},
        ),
        EvidenceFact(
            evidence_id="objective-f2",
            kind="objective_value",
            value={"symbol": "f_2", "name": "WQBorder", "value": 3.1},
            source={"state_id": 1, "solution_index": 1},
        ),
    ],
)

FABRICATED_ANSWER = GroundedAnswer(
    answer="The value of WQCity is 9.9.",
    claims=[
        {
            "text": "The value of WQCity is 9.9.",
            "claim_type": "objective_value",
            "role": "fact",
            "evidence_ids": ["objective-f1"],
        }
    ],
    uncertainty="none",
    follow_up_questions=[],
)

GOOD_ANSWER = GroundedAnswer(
    answer="The value of WQCity is 5.2.",
    claims=[
        {
            "text": "The value of WQCity is 5.2.",
            "claim_type": "objective_value",
            "role": "fact",
            "evidence_ids": ["objective-f1"],
        }
    ],
    uncertainty="none",
    follow_up_questions=[],
)

PARTIAL_WITH_DROPPED = GroundedAnswer(
    answer="WQCity is 5.2 and CityTax is 99.0.",
    claims=[
        {
            "text": "WQCity is 5.2.",
            "claim_type": "objective_value",
            "role": "fact",
            "evidence_ids": ["objective-f1"],
        },
        {
            "text": "CityTax is 99.0.",
            "claim_type": "objective_value",
            "role": "fact",
            "evidence_ids": ["objective-f1"],
        },
    ],
    uncertainty="partial",
    follow_up_questions=[],
)


class _RecordingClient:
    """Stub LLM client recording prompts/schemas and replaying scripted answers."""

    supports_answer_schema = True

    def __init__(self, responses: list[GroundedAnswer]):
        """Store scripted responses."""
        self._responses = list(responses)
        self.prompts: list[str] = []
        self.schemas: list[dict[str, Any] | None] = []

    def generate(
        self,
        *,
        prompt: str,
        profile: ModelProfile,
        answer_schema: dict[str, Any] | None = None,
    ) -> ModelGeneration:
        """Record prompt/schema and return the next scripted response."""
        del profile
        self.prompts.append(prompt)
        self.schemas.append(answer_schema)
        reply = self._responses.pop(0) if self._responses else GOOD_ANSWER
        return ModelGeneration(answer=reply, latency_ms=10)


def test_resolve_ablation_config_rejects_unknown() -> None:
    """Verify ablation config lookup and validation."""
    assert resolve_ablation_config(None) is None
    assert resolve_ablation_config("G0").use_fact_sheet is False
    assert resolve_ablation_config("G4").max_attempts == 2
    with pytest.raises(ValueError, match="Unsupported ablation"):
        resolve_ablation_config("G9")  # type: ignore[arg-type]


def test_g0_uses_raw_json_without_schema_or_verifier() -> None:
    """Verify G0 sends raw JSON without schema and exposes unverified hallucinations."""
    client = _RecordingClient([FABRICATED_ANSWER])
    cases = [
        BenchmarkCase(
            case_id="c1",
            category="explanation",
            question="What is WQCity in solution 1?",
            context=CONTEXT,
            answerable=True,
            expected_evidence_ids={"objective-f1"},
        )
    ]
    records, metrics = evaluate_benchmark(cases, client, PROFILE, mode="prose", ablation="G0")
    assert len(client.prompts) == 1
    assert "Raw state JSON:" in client.prompts[0]
    assert client.schemas[0] is None
    assert records[0].status == "verified"
    assert records[0].displayed_claims_supported is False
    assert metrics.displayed_unsupported_claim_rate == pytest.approx(1.0)


def test_g1_uncurated_vs_g2_scoped_without_verifier() -> None:
    """Verify G1 and G2 enable schemas and skip runtime verifier rejection."""
    client_g1 = _RecordingClient([GOOD_ANSWER])
    client_g2 = _RecordingClient([GOOD_ANSWER])
    svc_g1 = GroundedChatService(client_g1, mode="prose", ablation="G1")
    svc_g2 = GroundedChatService(client_g2, mode="prose", ablation="G2")

    out_g1 = svc_g1.respond("What is WQCity in solution 1?", context=CONTEXT, profile=PROFILE, focus_solution_index=0)
    out_g2 = svc_g2.respond("What is WQCity in solution 1?", context=CONTEXT, profile=PROFILE, focus_solution_index=0)
    assert out_g1.status == "verified"
    assert out_g2.status == "verified"
    assert client_g1.schemas[0] is not None
    assert client_g2.schemas[0] is not None


def test_g3_stops_at_single_attempt_while_g4_repairs_turn2() -> None:
    """Verify G3 stops after one rejected attempt whereas G4 repairs on Turn 2."""
    client_g3 = _RecordingClient([FABRICATED_ANSWER, GOOD_ANSWER])
    out_g3 = GroundedChatService(client_g3, mode="prose", ablation="G3").respond(
        "What is WQCity in solution 1?", context=CONTEXT, profile=PROFILE, focus_solution_index=0
    )
    assert out_g3.attempts == 1
    assert len(client_g3.prompts) == 1
    assert out_g3.status in {"fallback", "rejected"}

    client_g4 = _RecordingClient([PARTIAL_WITH_DROPPED, GOOD_ANSWER])
    out_g4 = GroundedChatService(client_g4, mode="prose", ablation="G4").respond(
        "What is WQCity in solution 1?", context=CONTEXT, profile=PROFILE, focus_solution_index=0
    )
    assert out_g4.attempts == 2
    assert len(client_g4.prompts) == 2
    assert out_g4.status == "verified"


def test_run_benchmark_cli_supports_ablation_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify run_benchmark.py --ablation G3 --dry-run writes labeled JSON and Markdown reports."""
    bench_file = tmp_path / "mini_bench.json"
    bench_payload = {
        "benchmark_version": "mini-test",
        "description": "Mini ablation CLI smoke test",
        "source": {"problem": "test"},
        "context": CONTEXT.model_dump(mode="json"),
        "cases": [
            {
                "case_id": "m1",
                "category": "explanation",
                "question": "What is WQCity?",
                "answerable": True,
                "expected_evidence_ids": ["objective-f1"],
                "focus_solution_index": 0,
            }
        ],
    }
    bench_file.write_text(json.dumps(bench_payload), encoding="utf-8")
    out_dir = tmp_path / "results"
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_benchmark.py",
            "--benchmark",
            str(bench_file),
            "--out-dir",
            str(out_dir),
            "--repetitions",
            "1",
            "--ablation",
            "G3",
            "--dry-run",
        ],
    )
    run_benchmark_main()
    json_files = list(out_dir.glob("mini-test-G3-*.json"))
    md_files = list(out_dir.glob("mini-test-G3-*.md"))
    assert len(json_files) == 1
    assert len(md_files) == 1
    saved = json.loads(json_files[0].read_text(encoding="utf-8"))
    assert saved["ablation"] == "G3"
    assert "Ablation: `G3`" in md_files[0].read_text(encoding="utf-8")
