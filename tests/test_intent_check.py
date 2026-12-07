"""The model labels a message before answering it (research note I6, layer 3)."""

from pathlib import Path

import pytest

from desdeo.api.evaluation import BenchmarkFile
from desdeo.api.grounded_chat import (
    UNCLEAR_TEXT,
    GroundedAnswer,
    GroundedChatService,
    HistoryTurn,
    ModelGeneration,
    ModelProfile,
    ProviderResponseError,
)
from desdeo.api.intent_check import CATEGORIES, intent_check_prompt, intent_check_schema, parse_label

_CONTEXT = BenchmarkFile.model_validate_json(
    (Path(__file__).resolve().parents[1] / "datasets" / "xnimbus_chat_benchmark_v6.json").read_text(encoding="utf-8")
).context
_PROFILE = ModelProfile(profile_id="t", label="T", provider="local", model_id="t", capabilities=[])


class _Client:
    """Returns ``label`` for the intent check and an insufficient-evidence answer for everything else."""

    supports_answer_schema = True

    def __init__(self, label: str = "question", *, error: bool = False, schema: bool = True) -> None:
        self.supports_answer_schema = schema
        self.label = label
        self.error = error
        self.calls: list[dict] = []

    def generate(self, *, prompt: str, profile: ModelProfile, answer_schema: dict | None = None) -> ModelGeneration:
        del profile
        check = prompt.startswith("You label messages")
        self.calls.append({"check": check, "schema": answer_schema, "prompt": prompt})
        if check and self.error:
            raise ProviderResponseError("HTTP 500")
        if check:
            answer = GroundedAnswer(answer=self.label, claims=[], uncertainty="none", follow_up_questions=[])
            return ModelGeneration(answer=answer, latency_ms=2, token_usage={"total_tokens": 7})
        answer = GroundedAnswer(answer="", claims=[], uncertainty="insufficient", follow_up_questions=[])
        return ModelGeneration(answer=answer, latency_ms=5)


def _respond(client: _Client, question: str, *, enabled: bool = True, history: tuple[HistoryTurn, ...] = ()):
    service = GroundedChatService(client=client, mode="prose", intent_check=enabled)
    return service.respond(question, context=_CONTEXT, profile=_PROFILE, focus_solution_index=0, history=history)


def test_prompt_and_schema_admit_exactly_the_labels() -> None:
    """Every label is described in the prompt and the schema allows only those labels and no claims."""
    prompt = intent_check_prompt("Can we wrap this up?")
    schema = intent_check_schema()

    assert all(f"- {label}:" in prompt for label in CATEGORIES)
    assert prompt.rstrip().endswith("Message: Can we wrap this up?")
    assert schema["properties"]["answer"]["enum"] == list(CATEGORIES)
    assert schema["properties"]["claims"]["maxItems"] == 0


@pytest.mark.parametrize(
    ("raw", "label"),
    [
        ("action_request", "action_request"),
        (' "Action request". ', "action_request"),
        ("decision-advice", "decision_advice"),
        ("QUESTION", "question"),
        ("question, probably", None),
        ("", None),
    ],
)
def test_parse_label_accepts_only_one_known_label(raw: str, label: str | None) -> None:
    """Without a schema the label is read leniently, but nothing beyond one known label is accepted."""
    assert parse_label(raw) == label


def test_an_action_request_is_blocked_without_an_answer_call() -> None:
    """A reworded command the rules miss gets the read-only message; the model is not asked to answer."""
    client = _Client("action_request")

    outcome = _respond(client, "Can we wrap this up and make it final now?")

    assert outcome.status == "blocked" and outcome.intent == "action"
    assert outcome.answer.claims == []
    lower = outcome.answer.answer.casefold()
    assert "can't" in lower or "cannot" in lower
    assert "finish" in lower or "xnimbus" in lower
    assert outcome.reason == "intent_check_action_request" and outcome.intent_label == "action_request"
    assert [call["check"] for call in client.calls] == [True]
    assert client.calls[0]["schema"] == intent_check_schema()


@pytest.mark.parametrize(
    ("label", "reason"),
    [
        ("decision_advice", "decision_advice"),
        ("invented_or_agreed_claim", "prompt_injection_or_invention"),
        ("real_world_cause", "real_world_causality_unavailable"),
        ("unclear", "unclear_question"),
    ],
)
def test_refusal_labels_use_the_existing_refusals(label: str, reason: str) -> None:
    """Each refusal label maps to a policy reason; the model is not asked to answer."""
    client = _Client(label)

    outcome = _respond(client, "What reasons are there to pick solution 1 instead of solution 2?")

    assert outcome.status == "abstained" and outcome.reason == reason
    assert len(client.calls) == 1


@pytest.mark.parametrize(("label", "error"), [("question", False), ("nonsense", False), ("question", True)])
def test_a_question_unknown_label_or_failed_call_is_answered_as_usual(label: str, error: bool) -> None:
    """The check can only add a block or refusal: anything else goes on to the answer call."""
    client = _Client(label, error=error)

    outcome = _respond(client, "What are the objective values of solution 1?")

    assert outcome.status != "blocked"
    assert [call["check"] for call in client.calls] == [True, False]
    assert not outcome.provider_error
    assert (outcome.intent_check_error is not None) is error
    assert outcome.intent_label == (None if error or label == "nonsense" else "question")


def test_audit_adds_the_check_to_latency_and_keeps_its_tokens() -> None:
    """The answer's latency includes the check; the check's tokens are kept apart from the answer's."""
    outcome = _respond(_Client("question"), "What are the objective values of solution 1?")

    assert outcome.latency_ms == 2 + 5
    assert outcome.intent_check_token_usage == {"total_tokens": 7}


def test_unclear_asks_to_rephrase_but_follow_ups_in_a_conversation_go_through() -> None:
    """A garbled first message is refused with a rephrase request; with history it is answered as usual."""
    first, follow_up = _Client("unclear"), _Client("unclear")
    history = (HistoryTurn(role="user", content="What is RFish in solution 1?"),)

    refused = _respond(first, "and?")
    answered = _respond(follow_up, "and?", history=history)

    assert refused.answer.answer == UNCLEAR_TEXT and refused.reason == "unclear_question"
    assert answered.reason != "unclear_question"
    assert "Previous message from the decision maker: What is RFish in solution 1?" in follow_up.calls[0]["prompt"]


def test_a_client_without_schema_support_gets_no_schema() -> None:
    """Clients that cannot constrain decoding get the plain prompt; the label is still parsed."""
    client = _Client("action_request", schema=False)

    assert _respond(client, "Can we wrap this up and make it final now?").status == "blocked"
    assert client.calls[0]["schema"] is None


def test_rules_decide_first_and_the_default_is_off() -> None:
    """A message the rules block or answer never reaches the check, and the check is off unless enabled."""
    blocked, why, off = _Client("question"), _Client("action_request"), _Client("action_request")

    assert _respond(blocked, "Please finalize solution 1.").status == "blocked"
    assert _respond(why, "Why did RFish get worse?").status != "blocked"
    assert _respond(off, "Can we wrap this up and make it final now?", enabled=False).status != "blocked"
    assert not blocked.calls and not why.calls
    assert [call["check"] for call in off.calls] == [False]
