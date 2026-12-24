import json
import os
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from handoff_ledger import durable as durable_mod
from handoff_ledger.durable import DurableMemoryStore
from handoff_ledger.memory_store import LocalMemoryStore
from handoff_ledger.model_body import ModelBackedAgent, ScriptedModelBody
from handoff_ledger.models import Artifact, Decision, KnowledgeDoc, MemoryItem


def _seeded(store):
    store.add_knowledge(KnowledgeDoc(
        id="know_1", title="checkout runbook",
        body="checkout 5xx: check gateway pool first"))
    store.add_memory(MemoryItem(
        id="mem_priv", text="investigator private note on checkout",
        source_agent="investigator", tags=["checkout"]))
    store.add_memory(MemoryItem(
        id="mem_shared", text="checkout 5xx root cause: gateway pool",
        source_agent="investigator", tags=["checkout"], shared=True))
    store.record_decision(Decision(
        id="dec_1", agent="investigator", question="root cause?",
        choice="gateway pool exhaustion",
        evidence=["runbook know_1", "shared memory mem_shared"],
        rejected=[{"option": "rollback", "reason": "no deploy today"}],
        memory_ids_used=["mem_shared"], confidence=0.9))
    store.add_artifact(Artifact(
        id="art_1", name="status post", content="checkout restored",
        produced_by="approver"))
    return store


class DurableStoreTest(unittest.TestCase):
    def test_snapshot_roundtrip_preserves_governance(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "snap.json")
            _seeded(DurableMemoryStore()).save_snapshot(path)
            self.assertFalse(os.path.exists(
                os.path.join(d, ".snap.json.tmp")))  # atomic, no residue
            back = DurableMemoryStore.load_snapshot(path)
            # Private memory survives but stays owner-scoped.
            self.assertEqual(
                [m.id for m in back.search_memories(
                    ["checkout"], requester="approver")], ["mem_shared"])
            self.assertEqual(
                {m.id for m in back.search_memories(
                    ["checkout"], requester="investigator")},
                {"mem_priv", "mem_shared"})
            self.assertEqual([x.id for x in back.decisions()], ["dec_1"])
            self.assertEqual(back.decisions()[0].rejected[0]["option"],
                             "rollback")
            self.assertEqual([a.id for a in back.artifacts()], ["art_1"])
            self.assertEqual(
                [k.id for k in back.search_knowledge(["checkout"])],
                ["know_1"])

    def test_corrupt_or_tampered_snapshot_refused_atomically(self):
        store = _seeded(DurableMemoryStore())
        with tempfile.TemporaryDirectory() as d:
            bad = os.path.join(d, "bad.json")
            with open(bad, "w", encoding="utf-8") as f:
                f.write("{not json")
            with self.assertRaises(ValueError):
                store.restore_snapshot(bad)
            # Deep nesting (probe 2026-12-24): 20k '[' raised
            # RecursionError past the ValueError refusal, live
            # store must stay untouched.
            deep = os.path.join(d, "deep.json")
            with open(deep, "w", encoding="utf-8") as f:
                f.write("[" * 20000 + "]" * 20000)
            with self.assertRaises(ValueError):
                store.restore_snapshot(deep)
            snap = store.snapshot_dict()
            snap["decisions"][0]["memory_ids_used"] = ["mem_ghost"]
            tampered = os.path.join(d, "tampered.json")
            with open(tampered, "w", encoding="utf-8") as f:
                json.dump(snap, f)
            with self.assertRaises(ValueError):
                store.restore_snapshot(tampered)
            # Duplicate keys: last-wins parsing accepted
            # {"version": 999, "version": 2, ...} as version 2 while
            # a first-wins reader sees 999 -- the digest verifies over
            # the parsed payload, so ambiguity must be refused at
            # parse time, at any nesting level. Bare NaN likewise.
            raw = json.dumps(store.snapshot_dict())
            for name, text in (
                    ("dup.json", '{"version": 999, ' + raw[1:]),
                    ("dupnested.json",
                     raw.replace('"shared": false',
                                 '"shared": true, "shared": false', 1)),
                    ("nan.json", raw.replace('"version": 2',
                                             '"version": NaN', 1))):
                path = os.path.join(d, name)
                with open(path, "w", encoding="utf-8") as f:
                    f.write(text)
                with self.assertRaises(ValueError, msg=name):
                    store.restore_snapshot(path)
            # Oversized snapshot: restore read the whole file before
            # any digest/invariant refusal, so a padded multi-GB file
            # exhausted memory first (valid JSON + trailing whitespace
            # loaded fine). Cap is enforced on read AND on save, so
            # save never writes what restore would refuse.
            padded = os.path.join(d, "padded.json")
            with open(padded, "w", encoding="utf-8") as f:
                f.write(raw + " " * 4096)
            real_cap = durable_mod.MAX_SNAPSHOT_BYTES
            durable_mod.MAX_SNAPSHOT_BYTES = len(raw) + 1024
            try:
                with self.assertRaises(ValueError):
                    store.restore_snapshot(padded)
                durable_mod.MAX_SNAPSHOT_BYTES = 64
                refused = os.path.join(d, "refused.json")
                with self.assertRaises(ValueError):
                    store.save_snapshot(refused)
                self.assertFalse(os.path.exists(refused))
            finally:
                durable_mod.MAX_SNAPSHOT_BYTES = real_cap
            # Failed restores left the live store untouched.
            self.assertEqual([x.id for x in store.decisions()], ["dec_1"])

    def test_invariant_preserving_hand_edit_refused_by_digest(self):
        # Probe: rewriting artifact content / decision choice kept
        # every store invariant, so restore accepted a hand-edited
        # snapshot despite the "tampered snapshots refused" claim.
        # The integrity digest must refuse it, a stripped digest, a
        # bool version and extra keys -- atomically.
        store = _seeded(DurableMemoryStore())
        snap = store.snapshot_dict()
        mutations = [
            lambda d: d["artifacts"][0].update(content="tampered"),
            lambda d: d["decisions"][0].update(choice="tampered"),
            lambda d: d.pop("integrity_sha256"),
            lambda d: d.update(version=True),
            lambda d: d.update(extra="x"),
        ]
        with tempfile.TemporaryDirectory() as td:
            for i, mutate in enumerate(mutations):
                import copy
                bad = copy.deepcopy(snap)
                mutate(bad)
                path = os.path.join(td, f"bad{i}.json")
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(bad, f)
                with self.assertRaises(ValueError, msg=f"mutation {i}"):
                    store.restore_snapshot(path)
        self.assertEqual(store.artifacts()[0].content, "checkout restored")
        self.assertEqual(store.decisions()[0].choice,
                         "gateway pool exhaustion")

    def test_concurrent_agents_no_lost_writes(self):
        store = DurableMemoryStore()
        errors = []

        def worker(n):
            try:
                for i in range(25):
                    store.add_memory(MemoryItem(
                        id=f"mem_{n}_{i}", text=f"checkout note {n} {i}",
                        source_agent=f"agent{n}", tags=["checkout"],
                        shared=True))
                    store.search_memories(["checkout"])
            except Exception as e:  # noqa: BLE001 - collected, asserted
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(n,))
                   for n in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(store.shared_memories()), 200)


    def test_concurrent_saves_same_path_do_not_crash_or_tear(self):
        # Probe (2026-12-23): save_snapshot used one deterministic tmp
        # name, so 8 threads saving the same path renamed each other's
        # tmp away -- 7/240 saves crashed FileNotFoundError despite the
        # thread-safe claim. Unique tmp + serialized save must make
        # every save succeed and leave one valid snapshot, no residue.
        store = DurableMemoryStore()
        for i in range(300):
            store.add_memory(MemoryItem(
                id=f"mem_{i}", text="checkout gateway pool " * 50,
                source_agent="investigator", shared=True))
        errors = []
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "snap.json")

            def saver():
                try:
                    for _ in range(30):
                        store.save_snapshot(path)
                except Exception as e:  # noqa: BLE001 - asserted below
                    errors.append(e)

            threads = [threading.Thread(target=saver) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])
            with open(path, encoding="utf-8") as f:
                self.assertEqual(len(json.load(f)["memories"]), 300)
            self.assertEqual(os.listdir(d), ["snap.json"])  # no tmp residue
            back = DurableMemoryStore.load_snapshot(path)
            self.assertEqual(len(back.shared_memories()), 300)

    def test_bulk_load_is_not_quadratic_and_index_survives_restore(self):
        # Probe (bench.py): duplicate checks rebuilt the full
        # canonical-key set per write -- 5,000 memories took ~43s.
        # Indexed checks must keep the same refusal semantics.
        import time
        store = DurableMemoryStore()
        t0 = time.perf_counter()
        for i in range(2000):
            store.add_memory(MemoryItem(
                id=f"mem_{i}", text=f"checkout note {i}",
                source_agent="bench", tags=["checkout"], shared=True))
        self.assertLess(time.perf_counter() - t0, 10)
        with self.assertRaises(ValueError):  # canonical duplicate
            store.add_memory(MemoryItem(
                id="MEM_0", text="checkout dup", source_agent="bench"))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "snap.json")
            store.save_snapshot(path)
            back = DurableMemoryStore.load_snapshot(path)
        with self.assertRaises(ValueError):  # index restored too
            back.add_memory(MemoryItem(
                id="mem_1", text="checkout dup", source_agent="bench"))
        back.promote_memory("MEM_2")  # canonical lookup still works


class ModelBodySwapTest(unittest.TestCase):
    def test_scripted_body_records_same_trace_format(self):
        store = _seeded(LocalMemoryStore())
        agent = ModelBackedAgent("model-agent", ScriptedModelBody())
        decision = agent.run(store, "checkout again?")
        self.assertEqual(decision.choice, "apply shared precedent")
        self.assertEqual(decision.memory_ids_used, ["mem_shared"])
        # Same trace keys as a rule-agent decision: swap changes the
        # body, not the audit format.
        rule_keys = set(json.loads(
            store.decisions()[0].to_json()).keys())
        self.assertEqual(set(json.loads(decision.to_json()).keys()),
                         rule_keys)
        # Strict JSON: non-finite confidence/created_at must fail
        # loudly, not emit bare NaN/Infinity that strict parsers
        # (JS JSON.parse) reject while Python tolerates them.
        for bad in ({"confidence": float("nan")},
                    {"confidence": float("inf")},
                    {"created_at": float("nan")}):
            with self.assertRaises(ValueError):
                Decision(agent="a", question="q", choice="c",
                         **bad).to_json()
        # Store-cap overflow on the model-body path (agents._fit fixed
        # the rule agents; this path was missed): a near-cap shared
        # memory wrapped as evidence, >100 matching memories, and a
        # >10k question each crashed record_decision and recorded
        # nothing. All three must now record with explicit truncation.
        long_store = LocalMemoryStore()
        long_store.add_memory(MemoryItem(
            text="checkout " + "x" * 9990, source_agent="a",
            shared=True, id="mem_long"))
        d = ModelBackedAgent("agent-b", ScriptedModelBody()).run(
            long_store, "checkout again?")
        self.assertEqual(d.choice, "apply shared precedent")
        self.assertLessEqual(len(d.evidence[0]), 10000)
        self.assertTrue(d.evidence[0].endswith("[truncated]"))
        self.assertEqual(d.memory_ids_used, ["mem_long"])
        many_store = LocalMemoryStore()
        for i in range(150):
            many_store.add_memory(MemoryItem(
                text=f"checkout note {i}", source_agent="a",
                shared=True, id=f"mem_{i:03d}"))
        d = ModelBackedAgent("agent-b", ScriptedModelBody()).run(
            many_store, "checkout again?")
        self.assertEqual(len(d.evidence), 100)
        self.assertEqual(len(d.memory_ids_used), 99)
        self.assertIn("51 more shared memories matched", d.evidence[-1])
        d = ModelBackedAgent("agent-b", ScriptedModelBody()).run(
            LocalMemoryStore(), "q" * 10050)
        self.assertLessEqual(len(d.question), 10000)
        self.assertIn("escalate", d.choice)

    def test_body_without_rejected_options_is_refused(self):
        class BrokenBody:
            def propose(self, context):
                return {"choice": "just do it", "evidence": ["vibes"],
                        "rejected": [], "confidence": 0.99}

        store = _seeded(LocalMemoryStore())
        agent = ModelBackedAgent("model-agent", BrokenBody())
        with self.assertRaises(ValueError):
            agent.run(store, "checkout again?")
        self.assertEqual(len(store.decisions()), 1)  # nothing recorded

    def test_no_precedent_escalates_instead_of_guessing(self):
        store = LocalMemoryStore()
        agent = ModelBackedAgent("model-agent", ScriptedModelBody())
        decision = agent.run(store, "unseen failure mode?")
        self.assertIn("escalate", decision.choice)
        self.assertEqual(decision.memory_ids_used, [])

    def test_stopword_or_substring_overlap_is_not_a_precedent(self):
        # Probe: substring matching applied a shared precedent on
        # stopword overlap alone ("the"/"on"/"is") and on substrings
        # ("art" in "started") -- stretching a precedent the
        # contract forbids. Whole content words only; punctuation
        # and plurals still hit ("checkout?", refund/refunds).
        body = ScriptedModelBody()

        def choice(question, memory):
            return body.propose({
                "question": question,
                "shared_memories": [{"id": "m1", "text": memory,
                                     "tags": []}]})["choice"]

        for question, memory in (
                ("Should we delete the database?",
                 "Checkout gateway timeout; the deploy was rolled back"),
                ("Art budget approval?",
                 "The incident started at noon; gateway timeout"),
                ("Can we go on holiday?",
                 "turn monitoring on for checkout"),
                ("Is the office open?",
                 "the checkout precedent applies")):
            self.assertIn("escalate", choice(question, memory),
                          (question, memory))
        for question, memory in (
                ("checkout?", "checkout 5xx root cause: gateway pool"),
                ("Refund policy?",
                 "refunds are never issued for permanent grants"),
                ("Chargeback handling?",
                 "chargebacks escalate to finance")):
            self.assertEqual("apply shared precedent",
                             choice(question, memory),
                             (question, memory))


class BenchJudgePathTest(unittest.TestCase):
    def test_bench_help_and_bogus_do_not_run_bench(self):
        # Probe (judge path): README scoring map sends judges to
        # bench.py, but --help/--bogus were ignored and the full
        # 5,000-memory bench ran with exit 0 either way.
        import subprocess
        root = os.path.join(os.path.dirname(__file__), "..")
        help_out = subprocess.run(
            [sys.executable, os.path.join(root, "bench.py"), "--help"],
            capture_output=True, text=True, timeout=30)
        self.assertEqual(help_out.returncode, 0, help_out.stderr)
        self.assertIn("usage: python3 bench.py", help_out.stdout)
        self.assertNotIn("synthetic bench:", help_out.stdout)
        bogus = subprocess.run(
            [sys.executable, os.path.join(root, "bench.py"), "--bogus"],
            capture_output=True, text=True, timeout=30)
        self.assertEqual(bogus.returncode, 2)
        self.assertNotIn("synthetic bench:", bogus.stdout)


if __name__ == "__main__":
    unittest.main()


class OpenAICompatibleBodyTest(unittest.TestCase):
    def _store_with_shared(self):
        from handoff_ledger.memory_store import LocalMemoryStore
        from handoff_ledger.models import MemoryItem
        store = LocalMemoryStore()
        item = MemoryItem(text="Duplicate-charge refund precedent: "
                               "approve in full.",
                          source_agent="seed",
                          tags=["duplicate", "refund"])
        store.add_memory(item)
        store.promote_memory(item.id)
        return store, item

    def test_fake_transport_proposal_recorded(self):
        from handoff_ledger.model_body import OpenAICompatibleBody
        store, item = self._store_with_shared()
        seen = {}

        def fake(url, headers, payload):
            seen.update(url=url, headers=headers, payload=payload)
            body = {"choice": "approve in full (shared precedent)",
                    "evidence": [f"shared memory {item.id}"],
                    "rejected": [{"option": "manager approval",
                                  "reason": "precedent exempts it"}],
                    "confidence": 0.9, "memory_ids_used": [item.id]}
            return {"choices": [{"message": {
                "content": __import__("json").dumps(body)}}]}

        body = OpenAICompatibleBody("https://example.invalid/v1",
                                    "test-model", "sk-test",
                                    transport=fake)
        d = ModelBackedAgent("llm-agent", body).run(
            store, "duplicate charge refund?")
        self.assertIn("shared precedent", d.choice)
        self.assertTrue(seen["url"].endswith("/chat/completions"))
        self.assertEqual(seen["headers"]["Authorization"],
                         "Bearer sk-test")
        self.assertIn(item.id, seen["payload"]["messages"][0]["content"])

    def test_malformed_llm_reply_refused_nothing_recorded(self):
        from handoff_ledger.model_body import OpenAICompatibleBody
        store, _ = self._store_with_shared()
        # Strict-JSON class (probe 2026-12-24): duplicate choice keys
        # recorded the last value, bare NaN in evidence and 1e999 in
        # an extra field were accepted whole.
        for content in ("not json", '{"choice": "x"}',
                        '{"choice":"x","evidence":[],"rejected":[],'
                        '"confidence":2}',
                        '{"choice":"escalate","choice":"approve",'
                        '"evidence":[],"rejected":[],"confidence":0.5}',
                        '{"choice":"x","evidence":[NaN],"rejected":[],'
                        '"confidence":0.5}',
                        '{"choice":"x","evidence":[],"rejected":[],'
                        '"confidence":0.5,"x":1e999}',
                        "[" * 20000 + "]" * 20000):
            body = OpenAICompatibleBody(
                "https://example.invalid/v1", "m", "k",
                transport=lambda u, h, p, c=content:
                {"choices": [{"message": {"content": c}}]})
            with self.assertRaises(ValueError):
                ModelBackedAgent("llm-agent", body).run(store, "q?")
        self.assertEqual(store.decisions(), [])

    def test_nontext_content_and_uppercase_fence(self):
        # Probe: content=123/None/list crashed with AttributeError
        # instead of the documented ValueError refusal; a ```JSON
        # fence (uppercase tag) was refused as non-JSON.
        import json as _json
        from handoff_ledger.model_body import OpenAICompatibleBody
        store, item = self._store_with_shared()
        for content in (123, None, ["x"]):
            body = OpenAICompatibleBody(
                "https://example.invalid/v1", "m", "k",
                transport=lambda u, h, p, c=content:
                {"choices": [{"message": {"content": c}}]})
            with self.assertRaises(ValueError):
                ModelBackedAgent("llm-agent", body).run(store, "q?")
        self.assertEqual(store.decisions(), [])
        good = {"choice": "approve in full (shared precedent)",
                "evidence": [f"shared memory {item.id}"],
                "rejected": [{"option": "manager approval",
                              "reason": "precedent exempts it"}],
                "confidence": 0.9, "memory_ids_used": [item.id]}
        body = OpenAICompatibleBody(
            "https://example.invalid/v1", "m", "k",
            transport=lambda u, h, p: {"choices": [{"message": {
                "content": "```JSON\n" + _json.dumps(good) + "\n```"}}]})
        d = ModelBackedAgent("llm-agent", body).run(
            store, "duplicate charge refund?")
        self.assertIn("shared precedent", d.choice)

    def test_blank_or_padded_config_refused_or_stripped(self):
        # Probe: whitespace-only base_url/model/api_key passed the
        # truthiness check and failed only at request time (malformed
        # URL, blank Bearer, unknown model); padded values were sent
        # verbatim; non-str crashed with AttributeError.
        import os
        from unittest import mock
        from handoff_ledger.model_body import OpenAICompatibleBody
        for args in (("   ", "m", "k"), ("https://x", "  ", "k"),
                     ("https://x", "m", "  "), ("///", "m", "k"),
                     (123, "m", "k"), ("https://x", None, "k")):
            with self.assertRaises(ValueError):
                OpenAICompatibleBody(*args,
                                    transport=lambda u, h, p: {})
        seen = {}

        def fake(url, headers, payload):
            seen.update(url=url, auth=headers["Authorization"],
                        model=payload["model"])
            return {"choices": [{"message": {"content":
                    '{"choice":"c","evidence":["e"],'
                    '"rejected":[{"option":"o","reason":"r"}],'
                    '"confidence":0.5}'}}]}

        body = OpenAICompatibleBody(" https://example.invalid/v1/ ",
                                    " m ", " k ", transport=fake)
        body.propose({"question": "q", "shared_memories": []})
        self.assertEqual(
            seen["url"], "https://example.invalid/v1/chat/completions")
        self.assertEqual(seen["model"], "m")
        self.assertTrue(seen["auth"].endswith(" k"))
        self.assertNotIn("  ", seen["auth"])
        with mock.patch.dict(os.environ,
                             {"LLM_BASE_URL": " ", "LLM_MODEL": "m",
                              "LLM_API_KEY": "k"}, clear=True):
            with self.assertRaisesRegex(ValueError, "LLM_BASE_URL"):
                OpenAICompatibleBody.from_env()

    def test_from_env_missing_raises(self):
        import os
        from unittest import mock
        from handoff_ledger.model_body import OpenAICompatibleBody
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                OpenAICompatibleBody.from_env()
