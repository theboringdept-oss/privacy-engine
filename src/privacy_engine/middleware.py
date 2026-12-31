"""Pure-ASGI middleware for FastAPI / Starlette / Litestar (zero external deps)."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
import json

from .engine import PrivacyEngine


class PrivacyASGIMiddleware:
    """Inspect and mask JSON request bodies on configured HTTP paths.

    Compatible with any ASGI 3.0 application (FastAPI, Starlette, Litestar).
    On a withheld payload, responds with HTTP 422 JSON without invoking the
    downstream application. On allowed payloads, replaces the forwarded request
    body with the masked JSON bytes and attaches the ``Protected`` object at
    ``scope["state"]["privacy"]``.
    """

    def __init__(
        self,
        app,
        engine: PrivacyEngine,
        *,
        paths: Iterable[str] = (),
        methods: Iterable[str] = ("POST", "PUT", "PATCH"),
        skip_keys: frozenset[str] | set[str] = frozenset(),
        max_body_bytes: int = 1024 * 1024,
        principal: str = "http",
    ):
        self.app = app
        self.engine = engine
        self.paths = tuple(paths)
        self.methods = frozenset(m.upper() for m in methods)
        self.skip_keys = frozenset(skip_keys)
        self.max_body_bytes = int(max_body_bytes)
        self.principal = principal

    def _matches(self, scope: dict) -> bool:
        if scope.get("type") != "http":
            return False
        if scope.get("method", "").upper() not in self.methods:
            return False
        if not self.paths:
            return True
        path = scope.get("path", "")
        return any(path == p or path.startswith(p.rstrip("/") + "/") for p in self.paths)

    async def _send_json(self, send, status: int, payload: dict) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        await send({
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        })
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send) -> None:
        if not self._matches(scope):
            await self.app(scope, receive, send)
            return

        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        ctype = headers.get(b"content-type", b"").decode("latin-1").lower()
        if "application/json" not in ctype:
            await self.app(scope, receive, send)
            return

        chunks: list[bytes] = []
        total = 0
        while True:
            msg = await receive()
            if msg["type"] != "http.request":
                break
            data = msg.get("body", b"")
            total += len(data)
            if total > self.max_body_bytes:
                await self._send_json(send, 413, {"error": "payload_too_large"})
                return
            chunks.append(data)
            if not msg.get("more_body", False):
                break

        raw = b"".join(chunks)
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception:
            await self._send_json(send, 400, {"error": "invalid_json"})
            return

        protected = await asyncio.to_thread(
            self.engine.protect_dict,
            obj,
            principal=self.principal,
            skip_keys=self.skip_keys,
        )
        if not protected.allowed:
            await self._send_json(
                send,
                422,
                {"error": "privacy_withheld", "reason": protected.audit.reason},
            )
            return

        masked_bytes = protected.require().encode("utf-8")
        state = scope.setdefault("state", {})
        state["privacy"] = protected

        new_headers = [
            (k, v) for k, v in scope.get("headers", []) if k.lower() != b"content-length"
        ]
        new_headers.append((b"content-length", str(len(masked_bytes)).encode("ascii")))
        new_scope = dict(scope)
        new_scope["headers"] = new_headers

        sent = False

        async def new_receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": masked_bytes, "more_body": False}
            return {"type": "http.disconnect"}

        try:
            await self.app(new_scope, new_receive, send)
        finally:
            if protected.session is not None:
                protected.session.close()
