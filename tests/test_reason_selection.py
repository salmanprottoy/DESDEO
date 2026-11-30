"""Why-answers where the model chooses among server-written reasons (research note I2)."""

from pathlib import Path

import pytest

from desdeo.api.evaluation import BenchmarkFile
from desdeo.api.grounded_chat import (
    GroundedAnswer,
    GroundedChatService,
    ModelGeneration,
    ModelProfile,
    ProviderResponseError,
)
from desdeo.api.reason_selection import (
    MAX_SELECTED,
    candidate_ids,
    chosen_reasons,
    reason_candidates,
    selection_prompt,
    selection_schema,
)

_CONTEXT = BenchmarkFile.model_validate_json(
    (Path(__file__).resolve().parents[1] / "datasets" / "xnimbus_chat_benchmark_v6.json").read_text(encoding="utf-8")
).context
_CANDIDATES = reason_candidates(_CONTEXT, 0)
_IDS = dict(zip(candidate_ids(_CANDIDATES), _CANDIDATES, strict=True))


def _reason_id(prefix: str) -> str:
    return next(reason_id for reason_id, candidate in _IDS.items() if candidate["text"].startswith(prefix))


RFISH_1 = _reason_id("In solution 1, RFish got worse")
WQCITY_1 = _reason_id("In solution 1, WQCity improved")


class _Client:
    supports_answer_schema = True

    def __init__(self, *ids: str, error: bool = False) -> None:
        self.ids = ids
        self.error = error
        self.calls: list[dict] = []

    def generate(self, *, prompt: str, profile: ModelProfile, answer_schema: dict | None = None) -> ModelGeneration:
        self.calls.append({"prompt": prompt, "schema": answer_schema})
        if self.error:
            raise ProviderResponseError("HTTP 500")
        claims = [
            {"text": "", "claim_type": "preference_attribution", "role": "attribution", "evidence_ids": [reason_id]}
            for reason_id in self.ids
        ]
        answer = GroundedAnswer(
            answer="", claims=claims, uncertainty="none" if claims else "insufficient", follow_up_questions=[]
        )
        return ModelGeneration(answer=answer, latency_ms=3)


def _respond(client: _Client, question: str, *, enabled: bool = True):
    profile = ModelProfile(profile_id="t", label="T", provider="local", model_id="t", capabilities=[])
    service = GroundedChatService(client=client, mode="prose", reason_selection=enabled, model_reasons=False)
    return service.respond(question, context=_CONTEXT, profile=profile, focus_solution_index=0)


def test_candidates_cover_each_reason_kind_once() -> None:
    """Objective reasons and limits per solution, the subproblem difference and the Pareto property."""
    kinds = {candidate["claim_type"] for candidate in _CANDIDATES}
    texts = [candidate["text"] for candidate in _CANDIDATES]
    facts = {fact.evidence_id for fact in _CONTEXT.facts}

    assert kinds == {"preference_attribution", "binding_bound", "scalarization_identity", "pareto_property"}
    assert len(texts) == len(set(texts))
    assert all(set(candidate["evidence_ids"]) <= facts for candidate in _CANDIDATES)
    assert any(text.startswith("In solution 2, ") for text in texts)


def test_prompt_and_schema_list_only_candidate_ids() -> None:
    """The model sees every candidate with its id and can only return those ids."""
    prompt = selection_prompt("Why did RFish get worse?", _CANDIDATES)
    schema = selection_schema(_CANDIDATES)

    assert all(f"{reason_id}: {candidate['text']}" in prompt for reason_id, candidate in _IDS.items())
    item = schema["properties"]["claims"]["items"]["properties"]["evidence_ids"]["items"]
    assert item["enum"] == list(_IDS)


def test_chosen_reasons_keep_order_and_drop_repeats_and_unknown_ids() -> None:
    """At most MAX_SELECTED reasons, in the model's order."""
    ids = list(_IDS)
    chosen = chosen_reasons([[ids[2]], ["reason-999"], [ids[0], ids[2]], [ids[1]], [ids[3]]], _CANDIDATES)

    assert [candidate["text"] for candidate in chosen] == [_IDS[i]["text"] for i in (ids[2], ids[0], ids[1])]
    assert len(chosen) == MAX_SELECTED


def test_chosen_server_reasons_are_shown() -> None:
    """The displayed text is the server's, in the model's order."""
    client = _Client(RFISH_1, WQCITY_1)

    outcome = _respond(client, "Why did RFish get worse?")

    assert outcome.status == "verified" and outcome.reason == "model_selected_reasons"
    assert outcome.answer.answer == f"{_IDS[RFISH_1]['text']} {_IDS[WQCITY_1]['text']}"
    assert client.calls[0]["schema"] is not None


@pytest.mark.parametrize(
    ("ids", "reason"),
    [
        ((WQCITY_1,), "No chosen reason is about the objective the question asks about."),
        ((), "The model chose no reason."),
        (("reason-999",), "The model chose no reason."),
    ],
)
def test_a_choice_that_does_not_answer_falls_back_to_the_server(ids: tuple[str, ...], reason: str) -> None:
    """Asked about RFish, a WQCity reason alone is not shown; the server's own why-answer is."""
    server = _respond(_Client(), "Why did RFish get worse?", enabled=False)

    outcome = _respond(_Client(*ids), "Why did RFish get worse?")

    assert outcome.reason == "deterministic_attribution"
    assert outcome.answer.answer == server.answer.answer
    assert outcome.verifier_reasons == [reason]


def test_provider_error_keeps_the_server_answer() -> None:
    """A failed call is recorded and the server's answer is shown."""
    outcome = _respond(_Client(error=True), "Why did RFish get worse?")

    assert outcome.reason == "deterministic_attribution" and outcome.provider_error


def test_refusals_and_the_default_setting_never_call_the_model() -> None:
    """Real-world causes stay refused, and selection is off unless enabled."""
    refused, off = _Client(RFISH_1), _Client(RFISH_1)

    assert _respond(refused, "Why did RFish get worse because of the weather?").status == "abstained"
    assert _respond(off, "Why did RFish get worse?", enabled=False).reason == "deterministic_attribution"
    assert not refused.calls and not off.calls
