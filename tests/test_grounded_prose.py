"""Tests for verified-prose mode: the model's own sentences are shown only after server checks."""

import pytest

from desdeo.api.evidence import EvidenceContext, EvidenceFact
from desdeo.api.grounded_chat import (
    PARTIAL_NOTE,
    AnswerClaim,
    GroundedAnswer,
    GroundedChatService,
    ModelGeneration,
    ModelProfile,
    build_prompt,
    fact_objectives,
    verify_grounded_answer,
)
from desdeo.api.grounded_prose import derived_values, prose_violation, unit_violation

RATE = "state-42-solution-1-tradeoff-row-f_3-column-f_2"
F2 = "state-42-solution-1-objective-f_2"
F3 = "state-42-solution-1-objective-f_3"
PROBLEM = "state-42-problem-context"
QUESTION = 'what is means "Improving RFish by one unit will impair WQBorder by approximately 59.37 units."'


def _context() -> EvidenceContext:
    objectives = [
        {"symbol": "f_2", "name": "WQBorder", "maximize": True, "ideal": 3.44, "nadir": 2.9},
        {"symbol": "f_3", "name": "RFish", "maximize": True, "ideal": 7.5, "nadir": 0.0},
    ]
    source = {"state_id": 42, "solution_index": 1}
    return EvidenceContext(
        state_id=42,
        facts=[
            EvidenceFact(
                evidence_id=PROBLEM,
                kind="problem_context",
                value={"name": "river", "objectives": objectives},
                source={"state_id": 42, "field": "problem"},
            ),
            EvidenceFact(
                evidence_id=F2,
                kind="objective_value",
                value={"symbol": "f_2", "name": "WQBorder", "value": 2.956},
                source={**source, "field": "objective"},
            ),
            EvidenceFact(
                evidence_id=F3,
                kind="objective_value",
                value={"symbol": "f_3", "name": "RFish", "value": 7.02},
                source={**source, "field": "objective"},
            ),
            EvidenceFact(
                evidence_id=RATE,
                kind="tradeoff",
                value={
                    "row_symbol": "f_3",
                    "row_name": "RFish",
                    "column_symbol": "f_2",
                    "column_name": "WQBorder",
                    "value": -59.37,
                },
                source={**source, "field": "derived"},
            ),
        ],
    )


def _profile() -> ModelProfile:
    return ModelProfile(profile_id="test", label="Test", provider="test", model_id="test-1", capabilities=[])


def _claim(text: str, ids: list[str], *, claim_type: str = "tradeoff", role: str = "interpretation") -> dict:
    return {"text": text, "claim_type": claim_type, "evidence_ids": ids, "role": role}


def _answer(*claims: dict, uncertainty: str = "none") -> GroundedAnswer:
    return GroundedAnswer(answer="ignored", claims=list(claims), uncertainty=uncertainty, follow_up_questions=[])


class _Client:
    def __init__(self, *answers: GroundedAnswer):
        self.answers = list(answers)
        self.prompts: list[str] = []

    def generate(self, *, prompt: str, profile: ModelProfile) -> ModelGeneration:
        self.prompts.append(prompt)
        answer = self.answers[min(len(self.prompts), len(self.answers)) - 1]
        return ModelGeneration(answer=answer, latency_ms=1)


def _respond(client: _Client, message: str = QUESTION, mode: str = "prose"):
    return GroundedChatService(client=client, mode=mode).respond(
        message, context=_context(), profile=_profile(), focus_solution_index=1
    )


GOOD_INTERPRETATION = _claim(
    "At this solution, every unit RFish gains costs WQBorder about 59.37 units, so a small step of 0.01 in "
    "RFish costs WQBorder about 0.59.",
    [RATE],
)
GOOD_FACT = _claim("RFish is currently 7.02 and WQBorder is 2.96.", [F2, F3], claim_type="objective_value", role="fact")
GOOD_GUIDANCE = _claim(
    "To see the real effect, set RFish to improve and WQBorder to impair, then press Iterate.",
    [RATE],
    role="guidance",
)


# --- Service ---------------------------------------------------------------------------------------


def test_prose_mode_shows_the_models_verified_sentences() -> None:
    """In prose mode the decision maker sees the model's own explanation once every sentence passes."""
    outcome = _respond(_Client(_answer(GOOD_FACT, GOOD_INTERPRETATION, GOOD_GUIDANCE)))

    assert outcome.status == "verified"
    assert outcome.answer.answer == " ".join(c["text"] for c in (GOOD_FACT, GOOD_INTERPRETATION, GOOD_GUIDANCE))
    assert outcome.cited_evidence_ids == [F2, F3, RATE]
    assert [claim.role for claim in outcome.answer.claims] == ["fact", "interpretation", "guidance"]


def test_prose_mode_drops_a_failing_extra_sentence_without_calling_the_answer_partial() -> None:
    """A bad extra sentence is removed; the rest still answers the question, so no partial note is added."""
    advice = _claim("You should choose solution 2 because it is the best solution.", [RATE])

    outcome = _respond(_Client(_answer(GOOD_INTERPRETATION, advice)))

    assert outcome.status == "verified"
    assert outcome.answer.answer == GOOD_INTERPRETATION["text"]
    assert any("recommend" in reason or "causal" in reason for reason in outcome.verifier_reasons)


def test_a_drop_that_loses_a_named_objective_marks_the_answer_partial() -> None:
    """When the only sentence about an objective the question names is removed, the answer is partial."""
    rfish = _claim("RFish is currently 7.02.", [F3], claim_type="objective_value", role="fact")
    bad_border = _claim(
        "WQBorder is 2.96 because the solver is optimal.", [F2], claim_type="objective_value", role="fact"
    )

    outcome = _respond(_Client(_answer(rfish, bad_border)), "What are RFish and WQBorder now?")

    assert outcome.status == "partial"
    assert outcome.answer.answer == f"{rfish['text']} {PARTIAL_NOTE}"


def test_a_drop_from_an_unrecognised_question_marks_the_answer_partial() -> None:
    """If the rules did not recognise the question, a removed sentence may have been the answer."""
    advice = _claim("You should keep RFish at 7.02.", [F3], claim_type="objective_value", role="fact")

    outcome = _respond(_Client(_answer(GOOD_FACT, advice)), "Anything on RFish against WQBorder?")

    assert outcome.status == "partial" and outcome.answer.answer.endswith(PARTIAL_NOTE)


def test_a_complete_answer_has_no_partial_note() -> None:
    """The first-person note marks only answers that lost sentences or that the model called partial."""
    assert PARTIAL_NOTE not in _respond(_Client(_answer(GOOD_INTERPRETATION))).answer.answer


def test_guidance_left_alone_is_not_an_answer() -> None:
    """When only a guidance sentence survives, the server's own answer is shown instead (v6 hist-04)."""
    invented = _claim("Each unit of RFish costs WQBorder about 12.5 units.", [RATE])
    client = _Client(_answer(invented, GOOD_GUIDANCE))

    outcome = _respond(client)

    assert len(client.prompts) == 2
    assert outcome.status == "fallback"
    assert "guidance alone does not answer" in outcome.verifier_reasons[0]
    assert GOOD_GUIDANCE["text"] not in outcome.answer.answer


def test_an_answer_must_be_about_the_objective_asked() -> None:
    """A question naming WQBorder is not answered by a sentence about RFish alone (v6 Llama wif-02)."""
    about_rfish = _claim("RFish is currently 7.02.", [F3], claim_type="objective_value", role="fact")
    about_wqborder = _claim("WQBorder is currently 2.96.", [F2], claim_type="objective_value", role="fact")
    question = "What is the value of WQBorder?"

    wrong = verify_grounded_answer(_answer(about_rfish), _context(), question=question, mode="prose")
    right = verify_grounded_answer(_answer(about_wqborder), _context(), question=question, mode="prose")

    assert not wrong.accepted
    assert wrong.reason == "No kept statement is about the objective the question asks about."
    assert right.accepted


def test_fact_objectives() -> None:
    """Iteration-wide facts cover every objective; others cover the objectives named in their value."""
    facts = {fact.evidence_id: fact for fact in _context().facts}

    assert fact_objectives(facts[PROBLEM], facts.values()) == {"f_2", "f_3"}
    assert fact_objectives(facts[RATE], facts.values()) == {"f_2", "f_3"}
    assert fact_objectives(facts[F2], facts.values()) == {"f_2"}


def test_prose_mode_falls_back_to_the_server_explanation_when_nothing_passes() -> None:
    """If no sentence survives either attempt, the server's own trade-off explanation is shown."""
    invented = _claim("Each unit of RFish costs WQBorder about 12.5 units.", [RATE])
    client = _Client(_answer(invented))

    outcome = _respond(client)

    assert len(client.prompts) == 2
    assert outcome.status == "fallback"
    assert "for every unit RFish improves, WQBorder worsens by about 59.37 units" in outcome.answer.answer
    assert "Computed fallback" not in outcome.answer.answer


def test_template_mode_keeps_server_rendering_and_ignores_interpretations() -> None:
    """Template mode never displays model prose, even when it is correct."""
    outcome = _respond(_Client(_answer(GOOD_FACT)), message="What are RFish and WQBorder now?", mode="template")

    assert outcome.status == "verified"
    assert "WQBorder is 2.96" in outcome.answer.answer
    assert GOOD_FACT["text"] not in outcome.answer.answer


def test_prose_prompt_explains_fact_kinds_and_lists_helper_values() -> None:
    """The model gets the meaning of each fact kind and the only derived numbers it may quote."""
    prompt = build_prompt(QUESTION, context=_context(), intent="calculation", focus_solution_index=1, mode="prose")

    assert "local exchange rate" in prompt
    assert "Server-computed helper values" in prompt
    assert '"small_step_cost": 0.5937' in prompt


# --- Verifier ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("claim", "reason"),
    [
        (_claim("Improving RFish costs WQBorder about 12.5 units.", [RATE]), "unsupported numbers"),
        (_claim("Set RFish to improve until 7.5, then press Iterate.", [RATE], role="guidance"), "numbers"),
        (_claim("RFish is 7.02 at this point.", [RATE], claim_type="objective_value", role="fact"), "cannot cite"),
        (_claim("RFish costs WQBorder 59.37 units due to the river model.", [RATE]), "causal"),
        (_claim("This makes solution 2 the optimal solution.", [RATE]), "optimal"),
    ],
)
def test_prose_verifier_rejects_unsupported_sentences(claim: dict, reason: str) -> None:
    """Invented numbers, numeric guidance, mismatched kinds, causes and optimality claims are rejected."""
    result = verify_grounded_answer(_answer(claim), _context(), intent="calculation", mode="prose")

    assert result.accepted is False
    assert reason in (result.reason or "")


def test_interpretation_may_combine_fact_kinds() -> None:
    """An interpretation can relate an objective value to its ideal and nadir in one sentence."""
    claim = _claim(
        "WQBorder is 2.96, only 0.48 below its ideal of 3.44.",
        [F2, PROBLEM],
        claim_type="objective_value",
    )

    result = verify_grounded_answer(_answer(claim), _context(), intent="explanation", mode="prose")

    assert result.accepted is True, result.reason


def test_server_tradeoff_explanation_passes_its_own_verifier() -> None:
    """The deterministic explanation is checkable with the same rules as model prose."""
    outcome = GroundedChatService(client=None).respond(
        QUESTION, context=_context(), profile=None, focus_solution_index=1
    )

    assert verify_grounded_answer(outcome.answer, _context(), intent="calculation", mode="prose").accepted


def test_role_is_required_in_the_provider_schema() -> None:
    """Strict structured-output providers must be told to return a role for every claim."""
    schema = AnswerClaim.model_json_schema()

    assert "role" in schema["required"]


# --- Helpers ----------------------------------------------------------------------------------------


def test_derived_values_cover_tradeoffs_and_objective_ranges() -> None:
    """Helper values are computed by the server, keyed by the evidence they come from."""
    values = derived_values(_context().facts)

    assert values[RATE] == {"rate": 59.37, "small_step": 0.01, "small_step_cost": 0.5937}
    assert values[F2]["gap_to_ideal"] == pytest.approx(0.484)
    assert values[PROBLEM]["range_f_2"] == pytest.approx(0.54)


@pytest.mark.parametrize(
    ("text", "role", "flagged"),
    [
        ("Set RFish to improve and press Iterate.", "guidance", False),
        ("Pick solution 3.", "guidance", True),
        ("I recommend keeping CityTax as it is.", "interpretation", True),
        ("This is Pareto optimal by construction.", "fact", False),
        ("WQBorder will be exactly 2.4.", "interpretation", True),
    ],
)
def test_prose_violation_rules(text: str, role: str, flagged: bool) -> None:
    """Advice, exact predictions and numeric guidance are flagged; plain UI guidance is not."""
    assert (prose_violation(text, role) is not None) is flagged


# --- Live-run regressions (qwen3.5:9b, 2026-11-29) --------------------------------------------------


def test_prose_rejects_a_wrong_direction_even_when_every_number_is_right() -> None:
    """WQBorder 2.956 is 10.4% of the way from nadir 2.9 to ideal 3.44, so it is not close to its ideal."""
    claim = _claim(
        "WQBorder is very close to its ideal value of 3.44, having reached about 10.4% of the range.",
        [F2, PROBLEM],
        claim_type="objective_value",
    )

    result = verify_grounded_answer(_answer(claim), _context(), intent="explanation", mode="prose")

    assert result.accepted is False
    assert "nearer_nadir" in (result.reason or "")


def test_prose_accepts_a_correct_direction() -> None:
    """The same sentence is fine when it says what the server computed."""
    claim = _claim(
        "WQBorder is close to its worst value: only about 10.4% of the way from nadir to ideal.",
        [F2, PROBLEM],
        claim_type="objective_value",
    )

    assert verify_grounded_answer(_answer(claim), _context(), intent="explanation", mode="prose").accepted


def test_a_fact_may_state_the_tradeoff_magnitude_shown_in_the_panel() -> None:
    """The panel shows 59.37 for the stored value -59.37; a fact claim may repeat the panel's number."""
    claim = _claim("The trade-off rate from RFish to WQBorder is 59.37.", [RATE], role="fact")

    assert verify_grounded_answer(_answer(claim), _context(), intent="calculation", mode="prose").accepted


def test_prose_prompt_lists_objective_positions() -> None:
    """The model is told where each value sits, so it does not have to judge direction itself."""
    prompt = build_prompt(
        "How close is WQBorder to its ideal?",
        context=_context(),
        intent="explanation",
        focus_solution_index=1,
        mode="prose",
    )

    assert '"position": "nearer_nadir"' in prompt


def test_a_tradeoff_sentence_must_name_its_own_objectives() -> None:
    """The right rate attached to the wrong objective is rejected (v6 Llama wif-02)."""
    context = _context()
    problem = context.facts[0]
    objectives = [*problem.value["objectives"], {"symbol": "f_4", "name": "CityTax", "maximize": True}]
    context.facts[0] = problem.model_copy(update={"value": {**problem.value, "objectives": objectives}})
    wrong = _claim("WQBorder worsens by about 59.37 units for each unit of CityTax that is relaxed.", [RATE])
    right = _claim("WQBorder worsens by about 59.37 units for each unit RFish improves.", [RATE])

    rejected = verify_grounded_answer(_answer(wrong), context, mode="prose")
    accepted = verify_grounded_answer(_answer(right), context, mode="prose")

    assert not rejected.accepted
    assert "names f_4, but no cited fact is about it" in rejected.reason
    assert accepted.accepted


def test_a_fact_sentence_may_not_name_an_objective_it_does_not_cite() -> None:
    """A sentence citing only RFish's value cannot also talk about WQBorder."""
    claim = _claim("RFish is currently 7.02, ahead of WQBorder.", [F3], claim_type="objective_value", role="fact")

    result = verify_grounded_answer(_answer(claim), _context(), mode="prose")

    assert not result.accepted
    assert "names f_2" in result.reason


@pytest.mark.parametrize(
    ("text", "unit"),
    [
        ("The cost of solution 1 is -3.30 eruos.", "euros"),  # held-out run 3597039, una-01-typo
        ("CityTax is -3.30 dollars.", "dollars"),
        ("WQCity is 6.25 mg per liter.", "liter"),
        ("CityTax is -3.30 €.", "€"),
    ],
)
def test_a_sentence_naming_a_unit_the_problem_lacks_is_rejected(text: str, unit: str) -> None:
    """The problem defines no units, so a sentence that adds one, even misspelled, cannot be shown."""
    assert unit_violation(text, _context().facts) == f"Sentence names a unit ({unit}) that the problem does not define."


@pytest.mark.parametrize(
    "text",
    ["CityTax is -3.30.", "RFish made 51.8% of its possible progress.", "The tone of WQCity is near its ideal."],
)
def test_sentences_without_units_pass_the_unit_check(text: str) -> None:
    """Plain values, the server's percentages and words one edit from a unit name pass."""
    assert unit_violation(text, _context().facts) is None


def test_prose_instructions_warn_against_optimal_solution_and_missing_problem_context() -> None:
    """Prose prompt warns against writing 'optimal solution' and explains how to cite ideal/nadir numbers."""
    prompt = build_prompt(
        "Explain solution 1 in plain language",
        context=_context(),
        intent="explanation",
        focus_solution_index=0,
        mode="prose",
    )

    assert "problem_context" in prompt
    assert "optimal solution" in prompt
    assert "role='interpretation'" in prompt


def test_partial_prose_answer_repairs_into_verified_on_second_attempt() -> None:
    """A trimmed partial prose answer triggers 1 bounded repair attempt and becomes verified when fixed."""
    attempt1 = _answer(
        _claim("RFish is 7.02, below its ideal of 7.50.", [F3], claim_type="objective_value", role="fact"),
        _claim("WQBorder is 2.96.", [F2], claim_type="objective_value", role="fact"),
    )
    attempt2 = _answer(
        _claim(
            "RFish is 7.02, below its ideal of 7.50.",
            [F3, PROBLEM],
            claim_type="objective_value",
            role="interpretation",
        ),
        _claim("WQBorder is 2.96.", [F2], claim_type="objective_value", role="fact"),
    )
    client = _Client(attempt1, attempt2)

    outcome = _respond(client, "Explain solution 2 in plain language")

    assert outcome.status == "verified"
    assert outcome.attempts == 2
    assert len(client.prompts) == 2
    assert "unsupported numbers" in client.prompts[1]
    assert "7.50" in outcome.answer.answer


def test_partial_prose_repair_preserves_attempt1_when_attempt2_fails() -> None:
    """If the second attempt fails verification, the valid partial prose from attempt 1 is preserved."""
    kept_border = _claim("WQBorder is 2.96.", [F2], claim_type="objective_value", role="fact")
    attempt1 = _answer(
        _claim("RFish is 7.02, below its ideal of 7.50.", [F3], claim_type="objective_value", role="fact"),
        kept_border,
    )
    attempt2 = _answer(_claim("You should pick solution 2 because RFish is 999.", [F3]))
    client = _Client(attempt1, attempt2)

    outcome = _respond(client, "Explain solution 2 in plain language")

    assert outcome.status == "partial"
    assert outcome.attempts == 2
    assert kept_border["text"] in outcome.answer.answer
    assert outcome.verifier_reasons
