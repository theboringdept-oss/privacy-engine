"""Tests for Layer 2 host custody helpers (GrantSigner, GrantStore, SpoolSink, Watermark, audiences)."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from privacy_engine.disclosure import (
    ActionBudgetPolicy,
    Authority,
    Binding,
    Grant,
    Hold,
    Intent,
    Journal,
)
from privacy_engine.disclosure.host import (
    GrantSigner,
    GrantStore,
    ProtectedClock,
    SpoolSink,
    Watermark,
    backup,
    check_audiences,
    load_identity,
    open_journal,
    save_identity,
)
from privacy_engine.disclosure.transport import canonical, envelope
from privacy_engine.types import InvalidPolicy


class TestHostHelpers(unittest.TestCase):
    def test_grant_signer_store_and_protected_clock(self):
        signer = GrantSigner(b"k" * 32, "issuer_a")
        intent = Intent("t", "s", "o", "p", "purp", "c", None, "op1")
        binding = Binding("t", "s", "issuer_a", "o", "rec1", 1, "role_a")
        grant = Grant(intent, 1, 1, 100, 200, (binding,))
        token = signer.issue(grant)
        verified = signer.verify(token)
        self.assertEqual(verified, grant)

        with TemporaryDirectory() as tmp:
            store = GrantStore(Path(tmp) / "grants.sqlite", signer)
            clock = ProtectedClock(store, source=lambda: 150)
            self.assertEqual(clock(), 150)
            auth = Authority(clock=clock)
            store.accept(auth, token)
            store.revoke(auth, "t", "op1")

            # Replaying into fresh Authority preserves revocation
            auth2 = Authority(clock=lambda: 150)
            store.restore(auth2)
            self.assertIn(("t", "op1"), auth2._revoked)

    def test_spool_sink_idempotent_and_readback(self):
        ticket = "ab" * 16
        env = envelope("desk", ticket, {"decision": True})
        with TemporaryDirectory() as tmp:
            sink = SpoolSink("desk", Path(tmp) / "spool", [ticket])
            self.assertEqual(sink.wrap(env), env)
            self.assertIsNone(sink.readback(ticket))
            receipt = sink.receive(env)
            self.assertEqual(sink.readback(ticket), receipt)
            self.assertEqual(sink.undispatched(), [ticket])
            self.assertEqual(sink.payload(ticket), env)
            sink.mark_dispatched(ticket, "ref-1")
            self.assertEqual(sink.undispatched(), [])

    def test_check_audiences_rejects_aliased_endpoints(self):
        pol = ActionBudgetPolicy({
            "revision": 1,
            "max_calls": 2,
            "max_labels": 1,
            "audiences": {
                "a": ["obs_1"],
                "b": ["obs_2"],
            },
        })
        with self.assertRaises(InvalidPolicy):
            check_audiences(pol, {"a": "https://same.invalid/hook", "b": "https://same.invalid/hook"})
        check_audiences(pol, {"a": "https://a.invalid/hook", "b": "https://b.invalid/hook"})

    def test_identity_custody_watermark_and_backup(self):
        pol = ActionBudgetPolicy({
            "revision": 1,
            "max_calls": 2,
            "max_labels": 1,
            "audiences": {"desk": ["obs"]},
        })
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            jpath = d / "j.sqlite"
            ipath = d / "j.id"
            wpath = d / "j.wm"
            bpath = d / "j.bak"
            j = Journal.create(jpath, pol)
            save_identity(ipath, j.identity)
            wm = Watermark(wpath)
            wm.update(j)
            backup(j, bpath)

            reopened = open_journal(jpath, load_identity(ipath), wm)
            self.assertEqual(reopened.sequence(), j.sequence())
            self.assertTrue(bpath.is_file())


if __name__ == "__main__":
    unittest.main()
