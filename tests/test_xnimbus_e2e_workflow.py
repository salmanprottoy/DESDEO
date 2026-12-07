"""End-to-end tests of the full authenticated XNIMBUS DM experiment and grounded chat workflow.

Exercises the complete user journey against the real FastAPI app, SQLite persistence, real Ipopt
solver, and grounded prose chat pipeline:
login -> initialize -> adjust preference inputs & solve -> compute KKT multipliers -> multi-turn
natural-language chat (overview, follow-up inheritance, ambiguity clarification, KKT step
suggestion / Draft Move, read-only guard) -> apply suggested inputs to generate new solutions ->
post-iteration history/inputs/why chat & DB audit verification.
"""

import json
import re

import pytest
from fastapi import status
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, create_engine, select
from sqlmodel.pool import StaticPool

from desdeo.api.app import app
from desdeo.api.db import get_session
from desdeo.api.grounded_chat import GroundedAnswer, ModelGeneration, ModelProfile
from desdeo.api.models import (
    ChatConversation,
    ChatMessage,
    InteractiveSessionDB,
    NIMBUSClassificationRequest,
    NIMBUSInitializationRequest,
    ProblemDB,
    ReferencePoint,
    User,
    UserRole,
)
from desdeo.api.models.nimbus import NIMBUSMultiplierRequest
from desdeo.api.routers import xnimbus_chat
from desdeo.api.routers.user_authentication import get_password_hash
from desdeo.problem.testproblems import river_pollution_problem

_E2E_PROFILE = ModelProfile(
    profile_id="local:e2e-prose",
    label="Local · e2e-prose",
    provider="local",
    model_id="e2e-prose",
    deployment="local",
    capabilities=[],
)


class ProseWorkflowClient:
    """Deterministic prose LLM stub grounded in the prompt's real Evidence JSON."""

    def __init__(self, *, fabricate: bool = False):
        """Create a stub that writes natural prose from prompt evidence (or fabricates if requested)."""
        self.fabricate = fabricate
        self.prompts: list[str] = []

    def generate(self, *, prompt: str, profile: ModelProfile) -> ModelGeneration:
        """Return schema-valid prose claims citing real evidence ids from ``prompt``."""
        del profile
        self.prompts.append(prompt)
        facts, _ = json.JSONDecoder().raw_decode(prompt.split("Evidence JSON:\n", 1)[1])
        intent_match = re.search(r"Question type:\s*([a-z_]+)", prompt)
        intent = intent_match.group(1) if intent_match else "explanation"
        question_match = re.search(r"Question:\n(.*?)\n\n", prompt, re.DOTALL)
        question = question_match.group(1) if question_match else ""

        if self.fabricate:
            obj_fact = next(f for f in facts if f["kind"] == "objective_value")
            sym = obj_fact["value"]["symbol"]
            text = f"{sym} is 999.999."
            return ModelGeneration(
                answer=GroundedAnswer(
                    answer=text,
                    claims=[
                        {
                            "text": text,
                            "claim_type": "objective_value",
                            "role": "fact",
                            "evidence_ids": [obj_fact["evidence_id"]],
                        }
                    ],
                    uncertainty="none",
                    follow_up_questions=[],
                ),
                latency_ms=1,
            )

        if intent == "history":
            hist = next(f for f in facts if f["kind"] == "history_comparison")
            deltas = hist["value"]["objective_deltas_selected_minus_other"]
            f1_delta = float(deltas["f_1"])
            text = f"Compared with the previous iteration, city water quality (WQCity) changed by {f1_delta:+.2f}."
            return ModelGeneration(
                answer=GroundedAnswer(
                    answer=text,
                    claims=[
                        {
                            "text": text,
                            "claim_type": "history_comparison",
                            "role": "fact",
                            "evidence_ids": [hist["evidence_id"]],
                        }
                    ],
                    uncertainty="none",
                    follow_up_questions=[],
                ),
                latency_ms=1,
            )

        if re.search(r"\b(?:inputs?|variables?)\b", question, re.IGNORECASE):
            var_facts = [f for f in facts if f["kind"] == "variable_value"]
            first_var = var_facts[0]
            v = first_var["value"]
            text = f"The decision input {v['name']} is {float(v['value']):.2f}."
            return ModelGeneration(
                answer=GroundedAnswer(
                    answer=text,
                    claims=[
                        {
                            "text": text,
                            "claim_type": "variable_value",
                            "role": "fact",
                            "evidence_ids": [first_var["evidence_id"]],
                        }
                    ],
                    uncertainty="none",
                    follow_up_questions=[],
                ),
                latency_ms=1,
            )

        if intent == "calculation":
            tf_facts = [f for f in facts if f["kind"] == "tradeoff"]
            chosen = next(
                (f for f in tf_facts if f["value"]["row_symbol"] == "f_3"),
                tf_facts[0],
            )
            val = chosen["value"]
            rate = abs(float(val["value"]))
            text = (
                f"At this solution, improving {val['row_name']} by one unit worsens "
                f"{val['column_name']} by about {rate:.2f} units."
            )
            return ModelGeneration(
                answer=GroundedAnswer(
                    answer=text,
                    claims=[
                        {
                            "text": text,
                            "claim_type": "tradeoff",
                            "role": "interpretation",
                            "evidence_ids": [chosen["evidence_id"]],
                        }
                    ],
                    uncertainty="none",
                    follow_up_questions=[],
                ),
                latency_ms=1,
            )

        obj_facts = [f for f in facts if f["kind"] == "objective_value"]
        f1 = next(f for f in obj_facts if f["value"]["symbol"] == "f_1")
        f3 = next((f for f in obj_facts if f["value"]["symbol"] == "f_3"), None)
        c1_text = f"In solution 1, city water quality (WQCity) is {float(f1['value']['value']):.2f}."
        claims = [
            {
                "text": c1_text,
                "claim_type": "objective_value",
                "role": "fact",
                "evidence_ids": [f1["evidence_id"]],
            }
        ]
        if f3 is not None:
            c2_text = f"Fishery revenue (RFish) is {float(f3['value']['value']):.2f}."
            claims.append(
                {
                    "text": c2_text,
                    "claim_type": "objective_value",
                    "role": "fact",
                    "evidence_ids": [f3["evidence_id"]],
                }
            )
        return ModelGeneration(
            answer=GroundedAnswer(
                answer=" ".join(c["text"] for c in claims),
                claims=claims,
                uncertainty="none",
                follow_up_questions=[],
            ),
            latency_ms=1,
        )


@pytest.fixture(name="e2e_env")
def e2e_env_fixture(monkeypatch: pytest.MonkeyPatch):
    """Set up an isolated SQLite DB, user, active session, and 4-objective river problem."""
    monkeypatch.setenv("XNIMBUS_CHAT_EXPLANATION_MODE", "prose")
    with xnimbus_chat._CHAT_RATE_LOCK:
        xnimbus_chat._CHAT_RATE_EVENTS.clear()

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)

    with Session(engine) as session:
        user = User(
            username="analyst",
            password_hash=get_password_hash("analyst"),
            role=UserRole.analyst,
            group="test",
        )
        session.add(user)
        session.commit()
        session.refresh(user)

        active_session = InteractiveSessionDB(user_id=user.id, info="E2E workflow session")
        session.add(active_session)
        session.commit()
        session.refresh(active_session)

        user.active_session_id = active_session.id
        session.add(user)
        session.commit()

        problem = river_pollution_problem(five_objective_variant=False)
        problem_db = ProblemDB.from_problem(problem, user=user)
        session.add(problem_db)
        session.commit()
        session.refresh(problem_db)

        def get_session_override():
            return session

        app.dependency_overrides[get_session] = get_session_override
        client = TestClient(app)
        try:
            yield {"client": client, "session": session, "user": user, "problem_id": problem_db.id}
        finally:
            app.dependency_overrides.clear()
            with xnimbus_chat._CHAT_RATE_LOCK:
                xnimbus_chat._CHAT_RATE_EVENTS.clear()


def _login(client: TestClient, username: str = "analyst", password: str = "analyst") -> str:  # noqa: S107
    res = client.post(
        "/login",
        data={"username": username, "password": password},
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert res.status_code == status.HTTP_200_OK, res.text
    token = res.json()["access_token"]
    me = client.get("/user_info", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == status.HTTP_200_OK
    assert me.json()["username"] == username
    return token


def _post_auth(client: TestClient, path: str, payload: dict, token: str):
    return client.post(path, json=payload, headers={"Authorization": f"Bearer {token}"})


def test_full_dm_experiment_login_iterate_chat_suggest_and_reiterate(
    e2e_env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Walk through login, solve, KKT multipliers, multi-turn chat, suggestion, and re-iteration."""
    client: TestClient = e2e_env["client"]
    db: Session = e2e_env["session"]
    problem_id: int = e2e_env["problem_id"]

    llm = ProseWorkflowClient()
    monkeypatch.setattr(xnimbus_chat, "get_llm_configuration", lambda *args, **kwargs: (llm, _E2E_PROFILE))

    # 1. Unauthenticated chat is rejected; login succeeds and returns user info.
    unauth = client.post(
        "/method/xnimbus/chat",
        json={"problem_id": problem_id, "state_id": 1, "solution_index": 0, "message": "Hello!"},
    )
    assert unauth.status_code == status.HTTP_401_UNAUTHORIZED
    token = _login(client)

    # 2. Initialize XNIMBUS experiment on the 4-objective river pollution problem.
    init_res = _post_auth(
        client,
        "/method/xnimbus/initialize",
        NIMBUSInitializationRequest(problem_id=problem_id).model_dump(),
        token,
    )
    assert init_res.status_code == status.HTTP_200_OK, init_res.text
    init_data = init_res.json()
    state_id_0 = init_data["state_id"]
    start_objs = init_data["current_solutions"][0]["objective_values"]
    assert {"f_1", "f_2", "f_3", "f_4"} <= set(start_objs)

    # 3. Iteration 1: user adjusts preference inputs and generates candidate solutions via real Ipopt.
    pref_1 = {
        "f_1": start_objs["f_1"] + 0.10,
        "f_2": start_objs["f_2"],
        "f_3": start_objs["f_3"] - 1.00,
        "f_4": start_objs["f_4"],
    }
    solve_1_req = NIMBUSClassificationRequest(
        problem_id=problem_id,
        parent_state_id=state_id_0,
        preference=ReferencePoint(aspiration_levels=pref_1),
        current_objectives=start_objs,
        num_desired=2,
    )
    solve_1_res = _post_auth(client, "/method/xnimbus/solve", solve_1_req.model_dump(), token)
    assert solve_1_res.status_code == status.HTTP_200_OK, solve_1_res.text
    solve_1_data = solve_1_res.json()
    state_id_1 = solve_1_data["state_id"]
    sol1_iter1 = solve_1_data["current_solutions"][0]["objective_values"]

    mult_1_res = _post_auth(
        client,
        "/method/xnimbus/get-multipliers-info",
        NIMBUSMultiplierRequest(state_id=state_id_1, objective_symbols=["f_1", "f_2", "f_3", "f_4"]).model_dump(),
        token,
    )
    assert mult_1_res.status_code == status.HTTP_200_OK, mult_1_res.text
    mult_1_data = mult_1_res.json()
    assert mult_1_data["lagrange_multipliers"][0] is not None
    assert mult_1_data["tradeoffs_matrix"][0] is not None

    # 4. Multi-turn chat with LLM on Iteration 1 (solution 1).
    def ask(message: str, state_id: int, conversation_id: int | None = None, solution_index: int = 0) -> dict:
        res = _post_auth(
            client,
            "/method/xnimbus/chat",
            {
                "problem_id": problem_id,
                "state_id": state_id,
                "solution_index": solution_index,
                "message": message,
                "conversation_id": conversation_id,
                "model_profile_id": _E2E_PROFILE.profile_id,
                "use_model": True,
            },
            token,
        )
        assert res.status_code == status.HTTP_200_OK, res.text
        return res.json()

    t1 = ask("Hello!", state_id_1)
    assert t1["status"] == "verified"
    assert t1["verified"] is True
    conv_id = t1["conversation_id"]

    t2 = ask("Explain solution 1 in plain language", state_id_1, conv_id)
    assert t2["status"] == "verified"
    assert "WQCity -> city water quality" in llm.prompts[0]
    assert "city water quality" in t2["answer"]

    t3a = ask("What is the trade-off for city water quality?", state_id_1, conv_id)
    assert t3a["intent"] == "calculation"
    assert t3a["status"] == "verified"

    t3b = ask("What about fishery?", state_id_1, conv_id)
    assert t3b["intent"] == "calculation"
    assert t3b["status"] == "verified"
    assert "RFish" in t3b["answer"]

    t4 = ask("What is the water quality?", state_id_1, conv_id)
    assert t4["status"] == "abstained"
    assert t4["presentation"]["needs_clarification"] is True
    assert any("WQCity" in chip for chip in t4["follow_up_questions"])
    assert any("WQBorder" in chip for chip in t4["follow_up_questions"])

    # Turn 5: LLM / step advisor suggests concrete move & classification levels.
    t5 = ask("If I improve city water quality by 0.01, what happens?", state_id_1, conv_id)
    assert t5["status"] == "verified"
    draft_move = t5["presentation"]["draft_move"]
    assert draft_move is not None
    assert draft_move["target_symbol"] == "f_1"
    assert draft_move["projections"]
    assert draft_move["classification"]

    # Turn 6: Read-only guard blocks action commands even with greeting prefix.
    t6 = ask("Hi, solve this for me", state_id_1, conv_id)
    assert t6["status"] == "blocked"
    assert t6["intent"] == "action"

    # 5. Iteration 2: DM applies the suggested target & partner levels from the Draft Move card.
    pref_2 = dict(sol1_iter1)
    for entry in draft_move["classification"]:
        if entry["level"] is not None:
            pref_2[entry["symbol"]] = float(entry["level"])

    solve_2_req = NIMBUSClassificationRequest(
        problem_id=problem_id,
        parent_state_id=state_id_1,
        preference=ReferencePoint(aspiration_levels=pref_2),
        current_objectives=sol1_iter1,
        num_desired=2,
    )
    solve_2_res = _post_auth(client, "/method/xnimbus/solve", solve_2_req.model_dump(), token)
    assert solve_2_res.status_code == status.HTTP_200_OK, solve_2_res.text
    solve_2_data = solve_2_res.json()
    state_id_2 = solve_2_data["state_id"]
    assert state_id_2 != state_id_1
    sol1_iter2 = solve_2_data["current_solutions"][0]["objective_values"]
    assert sol1_iter2["f_1"] > sol1_iter1["f_1"]

    mult_2_res = _post_auth(
        client,
        "/method/xnimbus/get-multipliers-info",
        NIMBUSMultiplierRequest(state_id=state_id_2, objective_symbols=["f_1", "f_2", "f_3", "f_4"]).model_dump(),
        token,
    )
    assert mult_2_res.status_code == status.HTTP_200_OK, mult_2_res.text
    assert mult_2_res.json()["lagrange_multipliers"][0] is not None

    # 6. Post-iteration chat on state_id_2: history comparison, decision inputs, and persistence check.
    t7 = ask("How did solution 1 change compared to the previous iteration?", state_id_2, conv_id)
    assert t7["intent"] == "history"
    assert t7["status"] == "verified"
    assert any(fact["kind"] == "history_comparison" for fact in t7["evidence"])

    t8 = ask("What inputs produced solution 1?", state_id_2, conv_id)
    assert t8["status"] == "verified"
    assert t8["presentation"]["data_table"]["title"] == "Decision inputs"
    assert any(fact["kind"] == "variable_value" for fact in t8["evidence"])

    conversations = db.exec(select(ChatConversation)).all()
    messages = db.exec(select(ChatMessage)).all()
    assert len(conversations) == 1
    assert len(messages) >= 8
    persisted_states = {msg.state_id for msg in messages}
    assert {state_id_1, state_id_2} <= persisted_states
    assistant_msgs = [msg for msg in messages if msg.role == "assistant" and msg.model_answer_json]
    assert any(msg.model_answer_json["audit"]["prompt_version"] == "xnimbus-grounded-v15" for msg in assistant_msgs)


def test_e2e_fabricated_llm_number_falls_back_safely(e2e_env: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """When the LLM fabricates a number during a real solve session, the verifier falls back safely."""
    client: TestClient = e2e_env["client"]
    problem_id: int = e2e_env["problem_id"]

    llm = ProseWorkflowClient(fabricate=True)
    monkeypatch.setattr(xnimbus_chat, "get_llm_configuration", lambda *args, **kwargs: (llm, _E2E_PROFILE))

    token = _login(client)
    init_res = _post_auth(
        client,
        "/method/xnimbus/initialize",
        NIMBUSInitializationRequest(problem_id=problem_id).model_dump(),
        token,
    )
    assert init_res.status_code == status.HTTP_200_OK
    state_id_0 = init_res.json()["state_id"]
    start_objs = init_res.json()["current_solutions"][0]["objective_values"]

    solve_res = _post_auth(
        client,
        "/method/xnimbus/solve",
        NIMBUSClassificationRequest(
            problem_id=problem_id,
            parent_state_id=state_id_0,
            preference=ReferencePoint(
                aspiration_levels={
                    "f_1": start_objs["f_1"] + 0.10,
                    "f_2": start_objs["f_2"],
                    "f_3": start_objs["f_3"] - 1.00,
                    "f_4": start_objs["f_4"],
                }
            ),
            current_objectives=start_objs,
            num_desired=1,
        ).model_dump(),
        token,
    )
    assert solve_res.status_code == status.HTTP_200_OK
    state_id_1 = solve_res.json()["state_id"]

    chat_res = _post_auth(
        client,
        "/method/xnimbus/chat",
        {
            "problem_id": problem_id,
            "state_id": state_id_1,
            "solution_index": 0,
            "message": "What is the city water quality in solution 1?",
            "model_profile_id": _E2E_PROFILE.profile_id,
            "use_model": True,
        },
        token,
    )
    assert chat_res.status_code == status.HTTP_200_OK, chat_res.text
    data = chat_res.json()
    assert data["status"] == "fallback"
    assert "999.999" not in data["answer"]
    assert "WQCity" in data["answer"]
