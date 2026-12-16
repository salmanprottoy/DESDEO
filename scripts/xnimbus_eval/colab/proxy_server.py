"""Authenticated reverse proxy for exposing a Colab Ollama server over a tunnel."""

from __future__ import annotations

import contextlib
import hmac
import http.client
import importlib
import json
import os
import signal
import threading
import time
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)
_PROXY_PATHS = ("/v1/", "/api/")
_UPSTREAM_TIMEOUT_SECONDS = 300.0
_STOP_FLUSH_DELAY_SECONDS = 0.3


@dataclass(frozen=True, slots=True)
class ProxyConfig:
    """Configuration for the authenticated Colab Ollama reverse proxy."""

    api_key: str
    host: str = "127.0.0.1"
    port: int = 11435
    upstream_url: str = "http://127.0.0.1:11434"
    ollama_pid_file: str | None = None
    tunnel_pid_file: str | None = None
    unassign_on_stop: bool = False


class ColabProxyServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying the Colab proxy configuration."""

    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], config: ProxyConfig) -> None:
        """Bind the server socket and store proxy configuration."""
        self.config = config
        super().__init__(server_address, AuthenticatedColabProxyHandler)


class AuthenticatedColabProxyHandler(BaseHTTPRequestHandler):
    """Bearer-token-authenticated reverse proxy and remote-stop endpoint."""

    server: ColabProxyServer
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Suppress noisy default HTTP access logs on stderr."""

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _is_authorized(self) -> bool:
        expected = f"Bearer {self.server.config.api_key}"
        provided = self.headers.get("Authorization", "")
        return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))

    def _require_auth(self) -> bool:
        if self._is_authorized():
            return True
        self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
        return False

    def _forward(self, method: str) -> None:
        if not self._require_auth():
            return
        if not self.path.startswith(_PROXY_PATHS):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return

        content_length = int(self.headers.get("Content-Length", "0") or "0")
        request_body = self.rfile.read(content_length) if content_length > 0 else b""
        forward_headers = {
            key: value
            for key, value in self.headers.items()
            if key.lower() not in _HOP_BY_HOP_HEADERS and key.lower() not in {"host", "authorization"}
        }
        if request_body:
            forward_headers["Content-Length"] = str(len(request_body))

        parsed = urlsplit(self.server.config.upstream_url)
        conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        upstream_path = f"{parsed.path.rstrip('/')}{self.path}"

        conn: http.client.HTTPConnection | None = None
        try:
            conn = conn_cls(parsed.hostname or "127.0.0.1", port, timeout=_UPSTREAM_TIMEOUT_SECONDS)
            conn.request(method, upstream_path, body=request_body or None, headers=forward_headers)
            upstream_response = conn.getresponse()
            response_body = b"" if method == "HEAD" else upstream_response.read()
        except (OSError, http.client.HTTPException) as exc:
            self._send_json(HTTPStatus.BAD_GATEWAY, {"error": f"upstream unavailable: {type(exc).__name__}"})
            return
        finally:
            if conn is not None:
                conn.close()

        self.send_response(upstream_response.status, upstream_response.reason)
        for key, value in upstream_response.getheaders():
            if key.lower() in _HOP_BY_HOP_HEADERS or key.lower() == "content-length":
                continue
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(response_body)))
        self.send_header("Connection", "close")
        self.end_headers()
        if response_body:
            self.wfile.write(response_body)

    def do_GET(self) -> None:
        """Serve unauthenticated /health or proxy /v1/ and /api/ GET requests."""
        if self.path == "/health":
            self._send_json(HTTPStatus.OK, {"ok": True})
            return
        self._forward("GET")

    def do_HEAD(self) -> None:
        """Proxy authenticated HEAD requests to Ollama."""
        self._forward("HEAD")

    def do_DELETE(self) -> None:
        """Proxy authenticated DELETE requests to Ollama."""
        self._forward("DELETE")

    def do_POST(self) -> None:
        """Handle authenticated /_admin/stop or proxy /v1/ and /api/ POST requests."""
        if self.path == "/_admin/stop":
            if not self._require_auth():
                return
            self._send_json(HTTPStatus.OK, {"stopped": True})
            threading.Thread(target=_shutdown_worker, args=(self.server,), daemon=True).start()
            return
        self._forward("POST")


def _terminate_pid_file(pid_path: str | None) -> None:
    if not pid_path:
        return
    path = Path(pid_path)
    if not path.is_file():
        return
    try:
        pid = int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return
    with contextlib.suppress(OSError):
        os.kill(pid, signal.SIGTERM)
    with contextlib.suppress(OSError):
        path.unlink()


def _shutdown_worker(server: ColabProxyServer) -> None:
    """Stop tunnel/Ollama PIDs, shut down the proxy, and optionally unassign Colab runtime."""
    time.sleep(_STOP_FLUSH_DELAY_SECONDS)
    _terminate_pid_file(server.config.tunnel_pid_file)
    _terminate_pid_file(server.config.ollama_pid_file)
    server.shutdown()
    if server.config.unassign_on_stop:
        with contextlib.suppress(Exception):
            importlib.import_module("google.colab.runtime").unassign()


def create_server(config: ProxyConfig) -> ColabProxyServer:
    """Create a configured ``ColabProxyServer`` instance."""
    if not config.api_key:
        raise ValueError("COLAB_API_KEY must not be empty.")
    return ColabProxyServer((config.host, config.port), config)


def main() -> None:
    """Run the authenticated Colab proxy server from environment variables."""
    api_key = os.environ.get("COLAB_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("COLAB_API_KEY must be set.")
    config = ProxyConfig(
        api_key=api_key,
        host=os.environ.get("PROXY_HOST", "127.0.0.1"),
        port=int(os.environ.get("PROXY_PORT", "11435")),
        upstream_url=os.environ.get("UPSTREAM_URL", "http://127.0.0.1:11434"),
        ollama_pid_file=os.environ.get("OLLAMA_PID_FILE") or None,
        tunnel_pid_file=os.environ.get("TUNNEL_PID_FILE") or None,
        unassign_on_stop=os.environ.get("UNASSIGN_ON_STOP", "0") == "1",
    )
    with create_server(config) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
