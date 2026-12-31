"""Zero-dependency production demo: protect_batch, AsyncPrivacyEngine, and PrivacyASGIMiddleware."""

import asyncio
import json

from privacy_engine import AsyncPrivacyEngine, PrivacyASGIMiddleware, PrivacyEngine


async def _echo_app(scope, receive, send):
    msg = await receive()
    body = msg.get("body", b"{}")
    payload = json.loads(body.decode("utf-8"))
    out = json.dumps({"received_by_app": payload}).encode("utf-8")
    await send({
        "type": "http.response.start",
        "status": 200,
        "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(out)).encode())],
    })
    await send({"type": "http.response.body", "body": out})


async def main():
    eng = PrivacyEngine()

    # 1. Batch protection
    batch = eng.protect_batch([
        "Email alice@example.invalid",
        "Routine status update: all systems healthy.",
    ])
    print("batch:", [r.require() if r.allowed else f"HOLD:{r.audit.reason}" for r in batch])
    for r in batch:
        if r.session is not None:
            r.session.close()

    # 2. Async facade (bounded thread offload)
    aeng = AsyncPrivacyEngine(eng, max_concurrency=2)
    res = await aeng.protect("Contact bob@example.invalid about ticket #42.")
    print("async:", res.require())
    res.session.close()

    # 3. Pure-ASGI middleware (compatible with FastAPI / Starlette / Litestar)
    wrapped = PrivacyASGIMiddleware(_echo_app, eng, paths=["/api/chat"])
    events = []
    req_body = json.dumps({"prompt": "My email is carol@example.invalid"}).encode("utf-8")
    sent_flag = {"done": False}

    async def receive():
        if not sent_flag["done"]:
            sent_flag["done"] = True
            return {"type": "http.request", "body": req_body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(ev):
        events.append(ev)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/chat",
        "headers": [(b"content-type", b"application/json")],
    }
    await wrapped(scope, receive, send)
    print("asgi status:", events[0]["status"], "body:", events[1]["body"].decode("utf-8"))


if __name__ == "__main__":
    asyncio.run(main())
