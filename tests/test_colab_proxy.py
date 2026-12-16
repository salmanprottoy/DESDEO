"""Tests for the authenticated Colab Ollama reverse proxy."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from scripts.xnimbus_eval.colab.proxy_server import ProxyConfig, create_server

_TEST_API_KEY = "test-secret-token"
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class _MockOllamaHandler(BaseHTTPRequestHandler):
    """Minimal mock of Ollama endpoints for proxy testing."""

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Suppress HTTP access logs in test output."""

    def do_GET(self) -> None:
        """Return a mock /api/tags payload."""
        if self.path == "/api/tags":
            body = json.dumps({"models": [{"name": "gemma4:12b"}, {"name": "qwen3.5:9b"}]}).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(HTTPStatus.NOT_FOUND)
        self.end_headers()

    def do_POST(self) -> None:
        """Return a mock /v1/chat/completions payload verifying no auth leak."""
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        received = json.loads(raw.decode("utf-8"))
        body = json.dumps(
            {
                "choices": [{"message": {"content": "ready"}}],
                "received_model": received.get("model"),
                "had_auth_header": "Authorization" in self.headers,
            }
        ).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _request(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = dict(headers or {})
    if payload is not None:
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)  # noqa: S310
    try:
        with _OPENER.open(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_colab_proxy_auth_forwarding_and_remote_stop(tmp_path: Path) -> None:
    """Verify unauthenticated rejection, authenticated forwarding, and /_admin/stop cleanup."""
    upstream = HTTPServer(("127.0.0.1", 0), _MockOllamaHandler)
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()

    dummy_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    ollama_pid_file = tmp_path / "ollama.pid"
    ollama_pid_file.write_text(str(dummy_proc.pid), encoding="utf-8")

    proxy = create_server(
        ProxyConfig(
            api_key=_TEST_API_KEY,
            host="127.0.0.1",
            port=0,
            upstream_url=f"http://127.0.0.1:{upstream.server_port}",
            ollama_pid_file=str(ollama_pid_file),
            unassign_on_stop=False,
        )
    )
    proxy_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
    proxy_thread.start()
    base = f"http://127.0.0.1:{proxy.server_port}"
    auth_header = {"Authorization": f"Bearer {_TEST_API_KEY}"}

    try:
        status, body = _request(f"{base}/health")
        assert status == HTTPStatus.OK
        assert body == {"ok": True}

        for path, method in [("/api/tags", "GET"), ("/v1/chat/completions", "POST"), ("/_admin/stop", "POST")]:
            unauth_status, _ = _request(f"{base}{path}", method=method)
            assert unauth_status == HTTPStatus.UNAUTHORIZED
            wrong_status, _ = _request(f"{base}{path}", method=method, headers={"Authorization": "Bearer wrong"})
            assert wrong_status == HTTPStatus.UNAUTHORIZED

        status, tags = _request(f"{base}/api/tags", headers=auth_header)
        assert status == HTTPStatus.OK
        assert [m["name"] for m in tags["models"]] == ["gemma4:12b", "qwen3.5:9b"]

        status, chat = _request(
            f"{base}/v1/chat/completions",
            method="POST",
            headers=auth_header,
            payload={"model": "gemma4:12b", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert status == HTTPStatus.OK
        assert chat["received_model"] == "gemma4:12b"
        assert chat["had_auth_header"] is False

        stop_status, stop_body = _request(f"{base}/_admin/stop", method="POST", headers=auth_header)
        assert stop_status == HTTPStatus.OK
        assert stop_body == {"stopped": True}

        dummy_proc.wait(timeout=5)
        proxy_thread.join(timeout=5)
        assert not proxy_thread.is_alive()
        assert not ollama_pid_file.exists()
    finally:
        if dummy_proc.poll() is None:
            dummy_proc.terminate()
            dummy_proc.wait(timeout=5)
        proxy.shutdown()
        proxy.server_close()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)
