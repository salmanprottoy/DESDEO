"""Tests for keeping only the selected self-hosted chat model on the GPU."""

import httpx
import pytest

from desdeo.api.model_residency import ModelResidency, ModelSwitchError, configured_residency
from desdeo.api.routers import xnimbus_chat

ENDPOINTS = {
    "qwen3.5-9b": "http://127.0.0.1:9001/v1",
    "gemma4-12b": "http://127.0.0.1:9002/v1",
    "llama3.1-8b": "http://127.0.0.1:9003/v1",
}


class _FakeVLLMServers:
    """Three sleep-mode vLLM servers; records every state-changing call."""

    def __init__(self, awake: str | None = "qwen3.5-9b"):
        self.port_to_model = {int(url.split(":")[2].split("/")[0]): name for name, url in ENDPOINTS.items()}
        self.sleeping = {name: name != awake for name in ENDPOINTS}
        self.calls: list[str] = []
        self.fail_wake = False

    def handle(self, request: httpx.Request) -> httpx.Response:
        model = self.port_to_model[request.url.port]
        assert request.headers["Authorization"] == "Bearer key"
        if request.url.path == "/is_sleeping":
            return httpx.Response(200, json={"is_sleeping": self.sleeping[model]})
        if request.url.path == "/sleep":
            assert request.url.params["level"] == "1"
            self.calls.append(f"sleep {model}")
            self.sleeping[model] = True
            return httpx.Response(200)
        if request.url.path == "/wake_up":
            if self.fail_wake:
                return httpx.Response(500)
            # Waking while another model holds the GPU would run out of memory.
            assert all(self.sleeping[other] for other in ENDPOINTS if other != model), "GPU still occupied"
            self.calls.append(f"wake {model}")
            self.sleeping[model] = False
            return httpx.Response(200)
        return httpx.Response(404)


def _residency(servers: _FakeVLLMServers) -> ModelResidency:
    return ModelResidency(ENDPOINTS, api_key="key", client=httpx.Client(transport=httpx.MockTransport(servers.handle)))


def test_selecting_a_model_unloads_the_others_first_then_loads_it() -> None:
    """Only the selected model is awake afterwards, and the old one was put to sleep before the wake."""
    servers = _FakeVLLMServers(awake="qwen3.5-9b")

    _residency(servers).activate("gemma4-12b")

    assert servers.calls == ["sleep qwen3.5-9b", "wake gemma4-12b"]
    assert [name for name, asleep in servers.sleeping.items() if not asleep] == ["gemma4-12b"]


def test_selecting_the_loaded_model_again_does_nothing() -> None:
    """Re-selecting the active model makes no state change."""
    servers = _FakeVLLMServers(awake="qwen3.5-9b")
    residency = _residency(servers)

    residency.activate("qwen3.5-9b")
    residency.activate("qwen3.5-9b")

    assert servers.calls == []


def test_switching_back_and_forth_keeps_one_model_loaded() -> None:
    """Each switch sleeps the previous model and wakes the new one."""
    servers = _FakeVLLMServers(awake="qwen3.5-9b")
    residency = _residency(servers)

    residency.activate("llama3.1-8b")
    with residency.use("qwen3.5-9b"):
        assert not servers.sleeping["qwen3.5-9b"]

    assert servers.calls == ["sleep qwen3.5-9b", "wake llama3.1-8b", "sleep llama3.1-8b", "wake qwen3.5-9b"]


def test_a_failed_wake_is_reported() -> None:
    """The chat API turns this into a 503 instead of answering with the wrong model."""
    servers = _FakeVLLMServers(awake="qwen3.5-9b")
    servers.fail_wake = True

    with pytest.raises(ModelSwitchError, match="wake up model 'gemma4-12b'"):
        _residency(servers).activate("gemma4-12b")


def test_unknown_model_is_rejected() -> None:
    """Only models served by this job can be activated."""
    with pytest.raises(ModelSwitchError):
        _residency(_FakeVLLMServers()).activate("gpt-oss-120b")


def test_on_demand_loading_is_off_unless_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    """Laptop (Ollama) setups never call sleep endpoints."""
    monkeypatch.setenv("XNIMBUS_LOCAL_ENDPOINTS", ",".join(f"{k}={v}" for k, v in ENDPOINTS.items()))
    monkeypatch.delenv("XNIMBUS_LOCAL_SWAP", raising=False)
    assert configured_residency() is None

    monkeypatch.setenv("XNIMBUS_LOCAL_SWAP", "sleep")
    residency = configured_residency()
    assert residency is not None
    assert residency.models == list(ENDPOINTS)


def test_activate_endpoint_loads_roihu_models_and_ignores_others(monkeypatch: pytest.MonkeyPatch) -> None:
    """Selecting a Roihu model in the UI loads it; laptop and cloud models need no loading."""
    servers = _FakeVLLMServers(awake="qwen3.5-9b")
    residency = _residency(servers)
    monkeypatch.setenv("XNIMBUS_LOCAL_MODELS", ",".join(ENDPOINTS))
    monkeypatch.setattr(xnimbus_chat, "configured_residency", lambda: residency)

    loaded = xnimbus_chat.activate_chat_model(
        xnimbus_chat.ModelActivationRequest(model_profile_id="local:llama3.1-8b"), user=None
    )

    assert loaded.on_demand is True
    assert servers.calls == ["sleep qwen3.5-9b", "wake llama3.1-8b"]

    monkeypatch.setattr(xnimbus_chat, "configured_residency", lambda: None)
    plain = xnimbus_chat.activate_chat_model(
        xnimbus_chat.ModelActivationRequest(model_profile_id="local:qwen3.5-9b"), user=None
    )
    assert (plain.loaded, plain.on_demand) == (True, False)
