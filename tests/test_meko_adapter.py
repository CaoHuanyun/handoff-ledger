import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from handoff_ledger.agents import (RUNBOOK, ApproverAgent, IntakeAgent,
                                   InvestigatorAgent, SecondShiftAgent)
from handoff_ledger.meko_adapter import (OPERATIONS, FakeMekoTransport,
                                         MekoAdapterStore, QuotaBudget,
                                         QuotaExceeded, TransportError,
                                         record_from_payload,
                                         record_to_payload)
from handoff_ledger.memory_store import MekoMemoryStore
from handoff_ledger.models import Artifact, Decision, KnowledgeDoc, MemoryItem


def _fake_store(budget=None):
    transport = FakeMekoTransport()
    store = MekoMemoryStore(transport=transport, datapack_id="fake-dp",
                            budget=budget)
    return store, transport


class MekoAdapterTest(unittest.TestCase):
    def test_full_story_through_fake_transport(self):
        # The whole demo story must survive serialization + dispatch +
        # budget accounting, so live wiring only swaps the transport.
        store, transport = _fake_store()
        for title, body in RUNBOOK:
            store.add_knowledge(KnowledgeDoc(title=title, body=body))
        IntakeAgent().run(store, "Checkout returns 5xx since the deploy")
        InvestigatorAgent().run(store)
        ApproverAgent().run(store)
        second = IntakeAgent().run(store, "Checkout 5xx again on EU region")
        brief = SecondShiftAgent().brief(store)
        self.assertTrue(second.choice.startswith("known-pattern"))
        self.assertEqual(len(store.decisions()), 4)
        self.assertIn("rejected:", brief)
        self.assertTrue(store.shared_memories())
        self.assertTrue(store.artifacts())
        # Conservative quota: one full story stays far under 500 turns.
        snap = store.budget.snapshot()
        self.assertLessEqual(snap["turns_used"], 60)
        self.assertEqual(snap["turns_used"], len(transport.calls))
        self.assertTrue(set(transport.calls) <= set(OPERATIONS))

    def test_private_memory_not_leaked_through_adapter(self):
        store, _ = _fake_store()
        store.add_memory(MemoryItem(id="mem_p", text="checkout secret note",
                                    source_agent="investigator",
                                    tags=["checkout"]))
        self.assertEqual(store.search_memories(["checkout"],
                                               requester="approver"), [])
        self.assertEqual(
            [m.id for m in store.search_memories(
                ["checkout"], requester="investigator")], ["mem_p"])
        store.promote_memory("mem_p")
        self.assertEqual(
            [m.id for m in store.search_memories(["checkout"])], ["mem_p"])

    def test_quota_refuses_before_call(self):
        budget = QuotaBudget(turns_limit=2, memory_adds_limit=1)
        store, transport = _fake_store(budget=budget)
        store.add_memory(MemoryItem(id="m1", text="a", source_agent="x"))
        with self.assertRaises(QuotaExceeded):
            store.add_memory(MemoryItem(id="m2", text="b", source_agent="x"))
        # Refused BEFORE the transport saw it: no quota spent on spec.
        self.assertEqual(transport.calls, ["add_memory"])
        store.search_memories(["a"])
        with self.assertRaises(QuotaExceeded):
            store.search_memories(["a"])

    def test_malformed_transport_response_fails_loudly(self):
        class BrokenTransport:
            def call(self, operation, payload):
                return {"records": "not-a-list"}
        store = MekoAdapterStore(BrokenTransport(), "dp")
        with self.assertRaises(TransportError):
            store.decisions()

        class NoIdTransport:
            def call(self, operation, payload):
                return {}
        store = MekoAdapterStore(NoIdTransport(), "dp")
        with self.assertRaises(TransportError):
            store.add_memory(MemoryItem(text="a", source_agent="x"))

    def test_codec_roundtrip_and_strict_keys(self):
        for record in (
                MemoryItem(id="m", text="t", source_agent="a", tags=["x"],
                           shared=True, created_at=1.5),
                KnowledgeDoc(id="k", title="t", body="b"),
                Artifact(id="a", name="n", content="c", produced_by="p"),
                Decision(id="d", agent="a", question="q", choice="c",
                         evidence=["e"],
                         rejected=[{"option": "o", "reason": "r"}],
                         memory_ids_used=["m"], confidence=0.5,
                         created_at=2.5)):
            back = record_from_payload(type(record),
                                       record_to_payload(record))
            self.assertEqual(back, record)
        payload = record_to_payload(MemoryItem(text="t", source_agent="a"))
        payload["surprise"] = 1
        with self.assertRaises(TransportError):
            record_from_payload(MemoryItem, payload)

    def test_no_transport_still_refuses_live_calls(self):
        # Env-configured but transport-less: wire unverified, must refuse
        # rather than guess an endpoint.
        old = {k: os.environ.get(k)
               for k in ("MEKO_API_KEY", "MEKO_DATAPACK_ID")}
        os.environ["MEKO_API_KEY"] = "not-a-real-key"
        os.environ["MEKO_DATAPACK_ID"] = "dp"
        try:
            store = MekoMemoryStore()
            with self.assertRaises(NotImplementedError):
                store.add_memory(MemoryItem(text="t", source_agent="a"))
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


    def test_artifacts_fallback_when_no_list_tool(self):
        # Live Meko MCP has artifact_put/get but no list tool
        # (verified local 1.20261215.0): artifacts() must return
        # session-tracked artifacts instead of crashing the story,
        # and other transport errors must still propagate.
        class NoListTransport(FakeMekoTransport):
            def call(self, operation, payload):
                if operation == "artifacts":
                    raise TransportError(
                        "artifacts list has no MCP list tool; "
                        "use artifact_get by name")
                return super().call(operation, payload)

        store = MekoAdapterStore(NoListTransport(), "dp")
        self.assertEqual(store.artifacts(), [])
        store.add_artifact(Artifact(name="post", content="hi",
                                    produced_by="approver"))
        self.assertEqual([a.name for a in store.artifacts()], ["post"])


if __name__ == "__main__":
    unittest.main()
