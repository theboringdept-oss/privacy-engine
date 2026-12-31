"""Tests for model hub verification, batch/async APIs, ASGI middleware, and concurrency stress."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest

from privacy_engine import (
    MODEL_ALIASES,
    MODEL_REGISTRY,
    AsyncLLMGuard,
    AsyncPrivacyEngine,
    ModelSpec,
    ModelUnavailable,
    Policy,
    PrivacyASGIMiddleware,
    PrivacyEngine,
    download_model,
    resolve_model,
    resolve_model_name,
)


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002
        pass


class TestModelHub(unittest.TestCase):
    def test_registry_and_offline_fail_closed(self):
        for key in ("nano-v2-i8", "base-electra-i8", "base-ettin-17m-i8"):
            self.assertIn(key, MODEL_REGISTRY)
        phase5_keys = (
            "nano-v3-i8",
            "base-electra-v2-i8",
            "base-ettin-17m-v2-i8",
            "base-ettin-17m-v2-fp32",
            "base-ettin-32m-i8",
            "base-ettin-32m-fp32",
        )
        hex64 = set("0123456789abcdef")
        for key in phase5_keys:
            self.assertIn(key, MODEL_REGISTRY)
            spec = MODEL_REGISTRY[key]
            self.assertIsNotNone(spec.manifest_sha256)
            self.assertEqual(len(spec.manifest_sha256), 64)
            self.assertTrue(set(spec.manifest_sha256) <= hex64)
            expected_files = {f for f in spec.files if f != "model.json"}
            pinned_files = dict(spec.file_sha256)
            self.assertEqual(set(pinned_files.keys()), expected_files)
            for digest in pinned_files.values():
                self.assertEqual(len(digest), 64)
                self.assertTrue(set(digest) <= hex64)
        canonical_keys = ("nano", "mini", "base", "pro")
        for key in canonical_keys:
            self.assertIn(key, MODEL_REGISTRY)
            spec = MODEL_REGISTRY[key]
            self.assertIsNotNone(spec.manifest_sha256)
            self.assertEqual(len(spec.manifest_sha256), 64)
            self.assertTrue(set(spec.manifest_sha256) <= hex64)
            expected_files = {f for f in spec.files if f != "model.json"}
            pinned_files = dict(spec.file_sha256)
            self.assertEqual(set(pinned_files.keys()), expected_files)
            for digest in pinned_files.values():
                self.assertEqual(len(digest), 64)
                self.assertTrue(set(digest) <= hex64)
            self.assertIsNotNone(spec.base_url)
            self.assertTrue(spec.base_url.startswith(f"https://huggingface.co/TheBoringDept/privacy-engine-{key}/resolve/"))
            sha_tail = spec.base_url.rsplit("/resolve/", 1)[-1]
            self.assertEqual(len(sha_tail), 40)
            self.assertTrue(set(sha_tail) <= hex64)
        expected_aliases = {
            "nano-v4-i8": "nano",
            "base-electra-v3-i8": "mini",
            "base-ettin-17m-v3-i8": "base",
            "base-ettin-32m-v2-i8": "pro",
        }
        for old_name, canon in expected_aliases.items():
            self.assertEqual(MODEL_ALIASES[old_name], canon)
            self.assertEqual(resolve_model_name(old_name), canon)
            self.assertNotIn(old_name, MODEL_REGISTRY)
            self.assertEqual(resolve_model_name(f"privacy-engine-{canon}"), canon)
        from privacy_engine.hub import _is_hf_host
        self.assertTrue(_is_hf_host("huggingface.co"))
        self.assertTrue(_is_hf_host("datasets-server.huggingface.co"))
        self.assertTrue(_is_hf_host("us.gcp.cdn.hf.co"))
        self.assertFalse(_is_hf_host("evil-huggingface.co"))
        self.assertFalse(_is_hf_host("example.com"))
        with TemporaryDirectory() as tmp:
            with self.assertRaises(ModelUnavailable):
                resolve_model("nano-v2-i8", cache_dir=tmp, local_files_only=True)
            with self.assertRaises(ModelUnavailable):
                resolve_model("does-not-exist", cache_dir=tmp, local_files_only=True)

    def test_verified_http_download_and_tamper_rejection(self):
        with TemporaryDirectory() as srv_dir, TemporaryDirectory() as cache_dir:
            sroot = Path(srv_dir)
            onnx_bytes = b"SYNTHETIC-ONNX-GRAPH-BYTES"
            tok_bytes = b'{"model":{"type":"BPE"}}'
            manifest = {
                "name": "fixture-model",
                "format": "onnx-transformer-v1",
                "sha256": sha256(onnx_bytes).hexdigest(),
                "tokenizer_sha256": sha256(tok_bytes).hexdigest(),
            }
            m_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
            m_pin = sha256(m_bytes).hexdigest()
            (sroot / "model.json").write_bytes(m_bytes)
            (sroot / "detector.onnx").write_bytes(onnx_bytes)
            (sroot / "tokenizer.json").write_bytes(tok_bytes)

            handler = partial(_QuietHandler, directory=str(sroot))
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                spec = ModelSpec(
                    name="fixture-model",
                    format="onnx-transformer-v1",
                    parameters=100,
                    license="Apache-2.0",
                    files=("model.json", "detector.onnx", "tokenizer.json"),
                    description="test fixture",
                    base_url=f"http://127.0.0.1:{port}",
                    manifest_sha256=m_pin,
                )
                # Plain HTTP refused unless allow_http_localhost=True
                with self.assertRaises(ModelUnavailable):
                    download_model(spec, cache_dir=cache_dir)

                # Verified localhost download succeeds
                out = download_model(spec, cache_dir=cache_dir, allow_http_localhost=True)
                self.assertEqual((out / "detector.onnx").read_bytes(), onnx_bytes)

                # Tampering cached file fails closed on re-verify
                (out / "detector.onnx").write_bytes(b"TAMPERED")
                with self.assertRaises(ModelUnavailable):
                    download_model(spec, cache_dir=cache_dir, allow_http_localhost=True)
            finally:
                server.shutdown()
                server.server_close()

    def test_engine_resolves_registered_model_name_and_fails_closed(self):
        import os
        from privacy_engine.detectors import load_manifest_and_graph
        from privacy_engine.detectors.features import VERSION, WIDTH
        from privacy_engine.taxonomy import CATEGORIES

        old_cache = os.environ.get("PRIVACY_ENGINE_CACHE_DIR")
        old_offline = os.environ.get("PRIVACY_ENGINE_OFFLINE")
        with TemporaryDirectory() as cache_dir:
            os.environ["PRIVACY_ENGINE_CACHE_DIR"] = cache_dir
            os.environ["PRIVACY_ENGINE_OFFLINE"] = "1"
            try:
                # Uncached canonical name and legacy alias fail closed in offline mode
                with self.assertRaises(ModelUnavailable):
                    PrivacyEngine(model="base")
                with self.assertRaises(ModelUnavailable):
                    PrivacyEngine(model="base-ettin-17m-v3-i8")

                # Empty directory inside cache must still fail closed (not treated as valid cache)
                empty_dir = Path(cache_dir) / "base"
                empty_dir.mkdir(parents=True, exist_ok=True)
                with self.assertRaises(ModelUnavailable):
                    resolve_model("base", cache_dir=cache_dir, local_files_only=True)
                with self.assertRaises(ModelUnavailable):
                    resolve_model("base-ettin-17m-v3-i8", cache_dir=cache_dir, local_files_only=True)

                # Pre-populated valid registered model resolves through PrivacyEngine / load_manifest_and_graph
                name = "_test_registered_onnx17"
                spec_dir = Path(cache_dir) / name
                spec_dir.mkdir(parents=True, exist_ok=True)
                onnx_bytes = b"SYNTHETIC-ONNX17-GRAPH"
                manifest = {
                    "name": name,
                    "parameters": 100,
                    "features": VERSION,
                    "format": "onnx-17",
                    "input_width": WIDTH,
                    "depth": 4,
                    "source": "test",
                    "categories": list(CATEGORIES),
                    "decoder": {"floor": 0.36, "risk_cut": 0.72, "temperature": 1.0},
                    "sha256": sha256(onnx_bytes).hexdigest(),
                }
                m_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
                m_pin = sha256(m_bytes).hexdigest()
                (spec_dir / "model.json").write_bytes(m_bytes)
                (spec_dir / "detector.onnx").write_bytes(onnx_bytes)

                MODEL_REGISTRY[name] = ModelSpec(
                    name=name,
                    format="onnx-17",
                    parameters=100,
                    license="Apache-2.0",
                    files=("model.json", "detector.onnx"),
                    description="synthetic registered model",
                    manifest_sha256=m_pin,
                    file_sha256=(("detector.onnx", sha256(onnx_bytes).hexdigest()),),
                )
                try:
                    info, _dec, data = load_manifest_and_graph(name)
                    self.assertEqual(info.manifest_sha256, m_pin)
                    self.assertEqual(data, onnx_bytes)

                    # Tampered file inside cache fails closed via PrivacyEngine(model=name)
                    (spec_dir / "detector.onnx").write_bytes(b"TAMPERED")
                    with self.assertRaises(ModelUnavailable):
                        PrivacyEngine(model=name)
                finally:
                    MODEL_REGISTRY.pop(name, None)
            finally:
                if old_cache is None:
                    os.environ.pop("PRIVACY_ENGINE_CACHE_DIR", None)
                else:
                    os.environ["PRIVACY_ENGINE_CACHE_DIR"] = old_cache
                if old_offline is None:
                    os.environ.pop("PRIVACY_ENGINE_OFFLINE", None)
                else:
                    os.environ["PRIVACY_ENGINE_OFFLINE"] = old_offline


class TestBatchAsyncAndASGI(unittest.TestCase):
    def test_protect_batch_and_async_wrappers(self):
        eng = PrivacyEngine()
        results = eng.protect_batch(
            ["Email alice@example.invalid", "Plain status update."],
            max_workers=2,
        )
        self.assertEqual(len(results), 2)
        self.assertTrue(results[0].allowed)
        self.assertNotIn("alice@example.invalid", results[0].require())
        self.assertEqual(results[1].require(), "Plain status update.")
        for r in results:
            r.session.close()

        async def run():
            aeng = AsyncPrivacyEngine(eng, max_concurrency=2)
            r = await aeng.protect("Contact bob@example.invalid")
            self.assertTrue(r.allowed)
            self.assertNotIn("bob@example.invalid", r.require())
            r.session.close()

            async with AsyncLLMGuard(max_concurrency=2) as guard:
                pm = await guard.protect_messages([
                    {"role": "user", "content": "Email carol@example.invalid"}
                ])
                tok = pm.messages[0]["content"].split()[-1]
                restored = await guard.restore_text(f"Sent to {tok}", receipt=pm.receipts[-1])
                self.assertIn("carol@example.invalid", restored)

                pm2 = await guard.protect_messages([
                    {"role": "user", "content": "Email dave@example.invalid"}
                ])
                tok2 = pm2.messages[0]["content"].split()[-1]

                async def gen2():
                    for ch in f"Done {tok2}!":
                        yield ch

                chunks = [c async for c in guard.stream_restore(gen2(), receipt=pm2.receipts[-1])]
                self.assertIn("dave@example.invalid", "".join(chunks))

        asyncio.run(run())

    def test_asgi_middleware_masks_bypasses_and_withholds(self):
        async def call_app(eng, paths, method, path, body_obj, ctype="application/json"):
            seen_body = {}
            events = []

            async def app(scope, receive, send):
                msg = await receive()
                seen_body["raw"] = msg.get("body", b"")
                resp = b'{"ok":true}'
                await send({"type": "http.response.start", "status": 200, "headers": []})
                await send({"type": "http.response.body", "body": resp})

            mw = PrivacyASGIMiddleware(app, eng, paths=paths)
            raw = json.dumps(body_obj).encode("utf-8")
            sent = {"done": False}

            async def receive():
                if not sent["done"]:
                    sent["done"] = True
                    return {"type": "http.request", "body": raw, "more_body": False}
                return {"type": "http.disconnect"}

            async def send(ev):
                events.append(ev)

            scope = {
                "type": "http",
                "method": method,
                "path": path,
                "headers": [(b"content-type", ctype.encode("latin-1"))],
            }
            await mw(scope, receive, send)
            return events[0]["status"], seen_body.get("raw"), events[1]["body"]

        async def run():
            eng_llm = PrivacyEngine()
            # Matching path gets masked
            status, seen, _ = await call_app(eng_llm, ["/chat"], "POST", "/chat", {"text": "Email eve@example.invalid"})
            self.assertEqual(status, 200)
            self.assertNotIn(b"eve@example.invalid", seen)

            # Non-matching path bypasses middleware untouched
            status2, seen2, _ = await call_app(eng_llm, ["/chat"], "POST", "/health", {"text": "Email eve@example.invalid"})
            self.assertEqual(status2, 200)
            self.assertIn(b"eve@example.invalid", seen2)

            # Strict policy withholds suspicious opaque/unknown input with HTTP 422
            strict_eng = PrivacyEngine(policy=Policy.preset("strict"))
            status3, seen3, body3 = await call_app(
                strict_eng, ["/chat"], "POST", "/chat", {"text": "secret_id=AbCdEf1234567890GhIjKl123456"}
            )
            self.assertEqual(status3, 422)
            self.assertIsNone(seen3)
            self.assertIn(b"privacy_withheld", body3)

        asyncio.run(run())


class TestMessyInputsAndConcurrency(unittest.TestCase):
    def test_messy_inputs_and_multithreaded_protect(self):
        eng = PrivacyEngine(policy=Policy.preset("llm"))
        docs = [
            "Name: Alice\u0301 Tan\nEmail: alice@example.invalid\n\n| Col | Val |\n| A | 100 |",
            "```json\n{\"user\": \"bob@example.invalid\", \"status\": \"ok\"}\n```",
            "Summary \U0001f468\u200d\U0001f4bb with ﬁnancial notes. " + ("ordinary prose. " * 260),
            "Contact Support Desk about Project Atlas for Tuesday Morning.",
        ]
        # > 4096 chars checks clean handling / explicit refusal without crash
        for d in docs:
            res = eng.protect(d)
            if res.allowed:
                self.assertIsInstance(res.require(), str)
                res.session.close()
            else:
                self.assertIn(res.audit.reason, ("length", "egress", "policy", "controls"))

        # 8-thread concurrent stress test
        safe_docs = docs[:2] + [docs[3]]
        def worker(i):
            r = eng.protect(safe_docs[i % len(safe_docs)])
            ok = r.allowed
            if ok:
                r.session.close()
            return ok

        with ThreadPoolExecutor(max_workers=8) as ex:
            outcomes = list(ex.map(worker, range(64)))
        self.assertTrue(all(outcomes))


if __name__ == "__main__":
    unittest.main()
