"""Keep only the selected self-hosted chat model in GPU memory.

On CSC Roihu each chat model has its own vLLM server, started with ``--enable-sleep-mode``. A sleeping
server keeps its weights in CPU memory and frees the GPU; waking it takes seconds. When the decision
maker selects a model, every other server is put to sleep first and then the selected one is woken, so
the GPU holds one model at a time. Enabled with ``XNIMBUS_LOCAL_SWAP=sleep``.
"""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from threading import RLock

import httpx

from desdeo.api.llm_config import local_endpoints

SLEEP_LEVEL = 1
"""Level 1 offloads weights to CPU memory, so waking does not reload them from disk."""


class ModelSwitchError(RuntimeError):
    """Raised when a model server cannot be put to sleep or woken."""


class ModelResidency:
    """Serialize model switches and generations so one model is resident on the GPU at a time."""

    def __init__(
        self,
        endpoints: dict[str, str],
        *,
        api_key: str,
        timeout_seconds: float = 300.0,
        client: httpx.Client | None = None,
    ):
        """Create a switcher for ``{served model name: OpenAI-compatible base URL}``."""
        self._roots = {name: url.rstrip("/").removesuffix("/v1") for name, url in endpoints.items()}
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._client = client or httpx.Client(timeout=timeout_seconds)
        self._lock = RLock()
        self._active: str | None = None

    @property
    def models(self) -> list[str]:
        """Served model names this switcher manages."""
        return list(self._roots)

    def activate(self, model: str) -> None:
        """Put every other model to sleep, then wake ``model``; a no-op when it is already active."""
        if model not in self._roots:
            raise ModelSwitchError(f"Model {model!r} is not managed by this server.")
        with self._lock:
            if self._active == model and not self._sleeping(model):
                return
            for other in self._roots:
                if other != model and not self._sleeping(other):
                    self._post(other, "/sleep", params={"level": SLEEP_LEVEL})
            if self._sleeping(model):
                self._post(model, "/wake_up")
            self._active = model

    @contextmanager
    def use(self, model: str) -> Iterator[None]:
        """Hold ``model`` on the GPU for one generation; switches wait until it finishes."""
        with self._lock:
            self.activate(model)
            yield

    def _sleeping(self, model: str) -> bool:
        response = self._request("GET", model, "/is_sleeping")
        return bool(response.json().get("is_sleeping"))

    def _post(self, model: str, path: str, params: dict[str, int] | None = None) -> None:
        self._request("POST", model, path, params=params)

    def _request(self, method: str, model: str, path: str, params: dict[str, int] | None = None) -> httpx.Response:
        try:
            response = self._client.request(method, self._roots[model] + path, headers=self._headers, params=params)
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise ModelSwitchError(f"Could not {path.strip('/').replace('_', ' ')} model {model!r}: {error}") from error
        return response


_residency: ModelResidency | None = None
_residency_key: tuple[object, ...] | None = None


def configured_residency() -> ModelResidency | None:
    """The process-wide switcher when ``XNIMBUS_LOCAL_SWAP=sleep``, otherwise ``None``."""
    global _residency, _residency_key  # noqa: PLW0603 - one switcher per configuration, shared by requests
    if os.environ.get("XNIMBUS_LOCAL_SWAP", "").strip().lower() != "sleep":
        return None
    endpoints = local_endpoints()
    key = (*sorted(endpoints.items()), os.environ.get("XNIMBUS_LOCAL_API_KEY", ""))
    if _residency is None or _residency_key != key:
        _residency = ModelResidency(endpoints, api_key=key[-1]) if endpoints else None
        _residency_key = key
    return _residency
