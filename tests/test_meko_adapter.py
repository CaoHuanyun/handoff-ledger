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
        # An over-returning transport must not leak private memory
        # through the adapter either (probe 2026-12-24: a backend
        # returning an unpromoted record for every search handed
        # it to shared_only and non-owner callers, bypassing
        # promote governance; shared_memories also surfaced it
        # still flagged private).
        private = MemoryItem(id="mem_priv", text="secret roadmap",
                             source_agent="alice", shared=False,
                             created_at=1)

        class _OverReturning:
            def call(self, operation, payload):
                return {"records": [record_to_payload(private)]}

        rogue = MekoAdapterStore(_OverReturning(), "dp-rogue")
        self.assertEqual(
            rogue.search_memories(["secret"], shared_only=True), [])
        self.assertEqual(
            rogue.search_memories(["secret"], requester="bob"), [])
        self.assertEqual(rogue.search_memories(["secret"]), [])
        self.assertEqual(
            [m.id for m in rogue.search_memories(
                ["secret"], requester="alice")], ["mem_priv"])
        shared = rogue.shared_memories()
        self.assertEqual([m.shared for m in shared], [True])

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
        # Locally-detectable bad input must be refused BEFORE quota
        # and transport (probe 2026-12-24: bare-string query,
        # shared_only="false", blank promote id, shared="false" and
        # blank-text memories each burned a turn -- two also a
        # memory-add -- and reached the transport before refusal).
        store, transport = _fake_store()
        bad_calls = (
            lambda: store.search_memories("checkout"),
            lambda: store.search_memories(["x"], shared_only="false"),
            lambda: store.search_knowledge("checkout"),
            lambda: store.promote_memory("  "),
            lambda: store.add_memory(MemoryItem(
                text="hi there", source_agent="a", shared="false")),
            lambda: store.add_memory(MemoryItem(
                text=" ", source_agent="a")),
            lambda: store.add_knowledge(KnowledgeDoc(
                title="t", body=" ")),
            lambda: store.add_artifact(Artifact(
                name="n", content=" ", produced_by="p")),
            lambda: store.record_decision(Decision(
                agent="a", question="q", choice="c", evidence=[],
                rejected=[{"option": "o", "reason": "r"}])),
            lambda: store.record_decision(Decision(
                agent="a", question="q", choice="c", evidence=["e"],
                rejected=[{"option": "o", "reason": "r"}],
                confidence=2.0)),
        )
        for call in bad_calls:
            with self.assertRaises((ValueError, TransportError)):
                call()
        self.assertEqual(transport.calls, [])
        snap = store.budget.snapshot()
        self.assertEqual(
            (snap["turns_used"], snap["memory_adds_used"]), (0, 0))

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
        # Blank/padded response ids are uncitable identities
        # (promote/citations refuse padding), and a padded
        # datapack_id addresses a different datapack than named:
        # both passed the old non-blank/truthiness checks.
        class BlankIdTransport:
            def call(self, operation, payload):
                return {"id": "  \n"}
        store = MekoAdapterStore(BlankIdTransport(), "dp")
        with self.assertRaises(TransportError):
            store.add_memory(MemoryItem(text="a", source_agent="x"))
        with self.assertRaises(TransportError):
            MekoAdapterStore(BlankIdTransport(), "  dp-1\n")
        # A well-formed but different response id (server hash /
        # memory id) is not the record's identity: readback carries
        # the record id, so returning it cites nothing stored.
        class WrongIdTransport:
            def call(self, operation, payload):
                return {"id": "server-hash-xyz"}
        store = MekoAdapterStore(WrongIdTransport(), "dp")
        with self.assertRaises(TransportError):
            store.add_memory(MemoryItem(id="mem-1", text="a",
                                        source_agent="x"))
        with self.assertRaises(TransportError):
            store.add_artifact(Artifact(id="art-1", name="n",
                                        content="c", produced_by="x"))
        self.assertEqual(store._session_artifacts, [])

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

    def test_codec_refuses_non_strict_json_and_typed_garbage(self):
        # Probe 2026-12-24: NaN/Infinity/lone surrogates passed the
        # codec round-trip (not strict JSON / not UTF-8 encodable),
        # and record_from_payload checked keys only, so a malformed
        # live response (text=123, shared="false") reached callers.
        for record in (
                Decision(agent="a", question="q", choice="c",
                         confidence=float("nan")),
                MemoryItem(text="t", source_agent="a",
                           created_at=float("inf")),
                MemoryItem(text="t\ud800", source_agent="a")):
            with self.assertRaises(TransportError):
                record_to_payload(record)
        base = record_to_payload(MemoryItem(
            id="m", text="t", source_agent="a", tags=["x"],
            shared=False, created_at=1.5))
        for field, bad in (("text", 123), ("shared", "false"),
                           ("tags", "xy"), ("tags", [1]),
                           ("created_at", "now"),
                           ("created_at", float("nan")), ("id", None)):
            payload = dict(base, **{field: bad})
            with self.assertRaises(TransportError, msg=field):
                record_from_payload(MemoryItem, payload)
        dec = record_to_payload(Decision(
            id="d", agent="a", question="q", choice="c",
            evidence=["e"], rejected=[{"option": "o", "reason": "r"}],
            confidence=0.5, created_at=2.5))
        for field, bad in (("evidence", "e"), ("confidence", "high"),
                           ("rejected", [{"option": "o"}]),
                           ("rejected", [{"option": 1, "reason": "r"}]),
                           ("memory_ids_used", "m")):
            payload = dict(dec, **{field: bad})
            with self.assertRaises(TransportError, msg=field):
                record_from_payload(Decision, payload)

        class MalformedRecordsTransport:
            def call(self, operation, payload):
                return {"records": [dict(base, shared="false", text=123)]}
        store = MekoAdapterStore(MalformedRecordsTransport(), "dp")
        with self.assertRaises(TransportError):
            store.search_memories(["t"])
        # Shape-valid but invariant-invalid incoming records must not
        # reach callers either: blank text, empty-evidence /
        # confidence>1 decisions, and duplicate ids in one response
        # are all states the store itself refuses at write time.
        def store_returning(records):
            class T:
                def call(self, operation, payload):
                    return {"records": records}
            return MekoAdapterStore(T(), "dp")
        blank = record_to_payload(MemoryItem(
            id="m2", text="   ", source_agent="a", shared=True))
        with self.assertRaises(TransportError):
            store_returning([blank]).shared_memories()
        bad_dec = record_to_payload(Decision(
            id="d2", agent="a", question="q", choice="c", evidence=[],
            rejected=[{"option": "o", "reason": "r"}], confidence=2.0))
        with self.assertRaises(TransportError):
            store_returning([bad_dec]).decisions()
        good = record_to_payload(MemoryItem(
            id="m3", text="hello world", source_agent="a", shared=True))
        with self.assertRaises(TransportError):
            store_returning([good, good]).shared_memories()
        # A valid batch still passes, citations stubbed not refused.
        ok_dec = record_to_payload(Decision(
            id="d3", agent="a", question="q", choice="c",
            evidence=["e"], rejected=[{"option": "o", "reason": "r"}],
            memory_ids_used=["m3"], confidence=0.5))
        self.assertEqual(
            store_returning([ok_dec]).decisions()[0].id, "d3")
        # Session artifact fallback must not alias the caller's object.
        class NoListTransport(FakeMekoTransport):
            def call(self, operation, payload):
                if operation == "artifacts":
                    raise TransportError("no MCP list tool")
                return super().call(operation, payload)
        store = MekoAdapterStore(NoListTransport(), "dp")
        art = Artifact(name="post", content="hi", produced_by="approver")
        store.add_artifact(art)
        art.content = "rewritten"
        listed = store.artifacts()
        self.assertEqual(listed[0].content, "hi")
        listed[0].content = "rewritten again"
        self.assertEqual(store.artifacts()[0].content, "hi")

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

    def test_live_transport_never_publishes_private_or_crashes_on_shape(self):
        # Probe (2026-12-24): the live transport's search filter used
        # truthiness for `shared` and rewrote it to True before the
        # adapter codec validated types, so a record with
        # shared="false" was silently returned as a SHARED memory --
        # private context published by shape drift, exactly when the
        # cloud datapack path is used. Malformed own-marker
        # records / non-list items / non-object JSON responses also
        # crashed with KeyError/AttributeError or silently yielded [].
        import json as _json
        from handoff_ledger.meko_live import (LiveMekoTransport,
                                              MekoLiveClient)

        rec = {"id": "m1", "text": "fraud precedent",
               "source_agent": "a", "shared": False, "tags": []}
        wrap = lambda r: {"text": _json.dumps(
            {"_hl": "memory", "record": r})}

        class FakeClient:
            def __init__(self, outs):
                self.outs = outs

            def call_tool(self, name, args):
                if name == "conversation_create":
                    return {"id": "c1"}
                return self.outs[name]

        def search(outs, **kw):
            t = LiveMekoTransport(FakeClient(outs), "dp")
            return t.call("search_memories",
                          {"query_terms": ["fraud"], **kw})

        empty = {"memory_get_all": {"memories": []}}
        # shared="false" must refuse, never come back shared=True.
        with self.assertRaises(TransportError):
            search({"memory_search": {"results": [
                wrap({**rec, "shared": "false"})]}, **empty},
                shared_only=True)
        # Genuine private stays private; genuine shared still hits.
        self.assertEqual(
            search({"memory_search": {"results": [wrap(rec)]}, **empty},
                   shared_only=True)["records"], [])
        hits = search({"memory_search": {"results": [
            wrap({**rec, "shared": True})]}, **empty},
            shared_only=True)["records"]
        self.assertEqual([h["id"] for h in hits], ["m1"])
        # Reader-equivalent spellings recall like the local store:
        # fullwidth / zero-width-split shared text must hit an ASCII
        # query (live filter was casefold-only, probe 2027-01-01).
        for text in ("ｆｒａｕｄ precedent", "fra\u200bud precedent"):
            hits = search({"memory_search": {"results": [
                wrap({**rec, "text": text, "shared": True})]}, **empty},
                shared_only=True)["records"]
            self.assertEqual([h["id"] for h in hits], ["m1"], text)
        # Malformed own-marker / item shapes: TransportError, and a
        # foreign (non-ledger) memory is still ignored, not fatal.
        for outs, op in [
                ({"memory_search": {"results": [
                    {"text": _json.dumps({"_hl": "memory"})}]}, **empty},
                 "search_memories"),
                ({"memory_get_all": {"memories": [123]}}, "decisions"),
                ({"memory_get_all": {"memories": {"a": 1}}}, "decisions")]:
            t = LiveMekoTransport(FakeClient(outs), "dp")
            with self.assertRaises(TransportError):
                t.call(op, {"query_terms": ["fraud"]})
        t = LiveMekoTransport(FakeClient(
            {"memory_get_all": {"memories": [{"text": "foreign"}]}}),
            "dp")
        self.assertEqual(t.call("decisions", {})["records"], [])
        self.assertEqual(t.foreign_ignored, 1)
        # Non-object JSON / non-UTF8 / empty create response.
        class Resp:
            def __init__(self, b):
                self.b = b

            def read(self, n=-1):
                return self.b if n is None or n < 0 else self.b[:n]

            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

        for body, call in [(b"[1,2]", "list"), (b"\xff\xfe", "list"),
                           (b'{"data": []}', "create")]:
            c = MekoLiveClient(
                api_key="k",
                opener=lambda req, timeout=None, b=body: Resp(b))
            with self.assertRaises(TransportError):
                c.list_datapacks() if call == "list" \
                    else c.create_datapack("x")
        # Strict JSON on the wire (probe 2026-12-24): duplicate keys
        # parsed last-wins and bare NaN/inf accepted, so one response
        # presented two payloads to different readers. Response-level
        # and own-marker record-level both refuse; foreign stays
        # ignored even when it is not strict JSON either.
        for body in (b'{"data": {"items": []}, "data": {"items": '
                     b'[{"id": "shadow"}]}}',
                     b'{"data": {"items": [{"id": NaN}]}}',
                     b'{"data": {"items": [{"score": 1e999}]}}'):
            c = MekoLiveClient(
                api_key="k",
                opener=lambda req, timeout=None, b=body: Resp(b))
            with self.assertRaises(TransportError):
                c.list_datapacks()
        dup_record = ('{"_hl": "memory", "record": {"id": "m1", '
                      '"id": "m2", "text": "fraud precedent", '
                      '"source_agent": "a", "shared": true, "tags": []}}')
        with self.assertRaises(TransportError):
            search({"memory_search": {"results": [
                {"text": dup_record}]}, **empty}, shared_only=True)
        t = LiveMekoTransport(FakeClient(
            {"memory_get_all": {"memories": [
                {"text": '{"a": 1, "a": 2}'}]}}), "dp")
        self.assertEqual(t.call("decisions", {})["records"], [])
        self.assertEqual(t.foreign_ignored, 1)
        # Deep nesting (probe 2026-12-24): 20k '[' raised
        # RecursionError past every ValueError refusal path, at
        # response level and in the foreign-record lenient re-parse.
        deep = ("[" * 20000 + "]" * 20000).encode()
        c = MekoLiveClient(
            api_key="k", opener=lambda req, timeout=None: Resp(deep))
        with self.assertRaises(TransportError):
            c.list_datapacks()
        t = LiveMekoTransport(FakeClient(
            {"memory_get_all": {"memories": [
                {"text": deep.decode()}]}}), "dp")
        self.assertEqual(t.call("decisions", {})["records"], [])
        self.assertEqual(t.foreign_ignored, 1)
        # Server-id shape drift (probe 2026-12-24): a padded memory
        # id was stored verbatim and sent to memory_promote, which
        # reported ok for an id matching nothing (promotion silently
        # not applied); non-list results crashed add_memory with
        # AttributeError after the write landed; a blank/padded
        # conversation id was accepted as a live session. Numeric
        # server ids keep working via str().
        for out in ({"id": "  srv1\n"}, {"results": "srv1"},
                    {"results": ["srv1"]},
                    {"results": [{"id": " srv1"}]}):
            t = LiveMekoTransport(
                FakeClient({"memory_add": out}), "dp")
            with self.assertRaises(TransportError):
                t.call("add_memory", {"record": {"id": "m1"}})
        class PromoteClient(FakeClient):
            def __init__(self, outs):
                super().__init__(outs)
                self.promoted = None

            def call_tool(self, name, args):
                if name == "memory_promote":
                    self.promoted = args["memory_ids"]
                    return {}
                return super().call_tool(name, args)

        pc = PromoteClient({"memory_add": {"results": [{"id": 123}]}})
        t = LiveMekoTransport(pc, "dp")
        self.assertEqual(
            t.call("add_memory", {"record": {"id": "m1"}}), {"id": "m1"})
        t.call("promote_memory", {"memory_id": "m1"})
        self.assertEqual(pc.promoted, ["123"])
        for conv_out in ({"id": "  "}, {"id": " c1\n"}, {"id": ["c1"]}):
            class ConvClient:
                def call_tool(self, name, args):
                    return conv_out
            t = LiveMekoTransport(ConvClient(), "dp")
            with self.assertRaises(TransportError):
                t.call("decisions", {})
        # Blank/padded/non-str api_key (probe 2026-12-24, model-body
        # blank-config class漏修 in the live client): "  " passed
        # the truthiness check and became the Bearer credential
        # instead of falling through to env/file; a padded key was
        # sent verbatim; int/bytes keys were silently stringified.
        for bad_key in ("  ", "two words", "key\ninjected", 123,
                        b"bytes-key"):
            with self.assertRaises(TransportError):
                MekoLiveClient(api_key=bad_key,
                               opener=lambda *a, **kw: None)
        padded = MekoLiveClient(api_key="  dummy-key  ",
                                opener=lambda *a, **kw: None)
        self.assertEqual(padded._key, "dummy-key")
        # Datapack-id shape drift (probe 2026-12-24): the one server
        # id every later call is addressed by was never _server_id-
        # checked -- create_datapack returned missing/blank/padded
        # ids (scripts then crashed on created["datapack_id"] after
        # creation, or addressed a different datapack), the
        # transport stored a padded id verbatim, and describe
        # interpolated "../admin?x=1" into the request path.
        for body in (b'{"data": {"name": "x"}}',
                     b'{"data": {"datapack_id": ""}}',
                     b'{"data": {"datapack_id": "  dp1  "}}',
                     b'{"data": {"datapack_id": ["dp1"]}}'):
            c = MekoLiveClient(
                api_key="dummy-key",
                opener=lambda req, timeout=None, b=body: Resp(b))
            with self.assertRaises(TransportError):
                c.create_datapack("x")
        c = MekoLiveClient(
            api_key="dummy-key",
            opener=lambda req, timeout=None:
                Resp(b'{"data": {"datapack_id": 123}}'))
        self.assertEqual(c.create_datapack("x")["datapack_id"], "123")
        for bad_dp in ("", "  ", " dp1", None, ["dp1"]):
            with self.assertRaises(TransportError):
                LiveMekoTransport(object(), bad_dp)
        seen = []

        def describe_opener(req, timeout=None):
            seen.append(req.full_url)
            return Resp(b'{"data": {}}')

        c = MekoLiveClient(api_key="dummy-key",
                           opener=describe_opener)
        c.describe_datapack("../admin?x=1")
        self.assertTrue(seen[0].endswith(
            "/datapacks/..%2Fadmin%3Fx%3D1"), seen)
        with self.assertRaises(TransportError):
            c.describe_datapack("  ")
        # JSON-RPC response-id mismatch (probe 2026-12-24): a reply
        # carrying another call's id was accepted as this call's
        # result/error. Mismatched ids refuse; matching int, string
        # echo, and null id (parse-error shape) still work.
        for body in (b'{"jsonrpc": "2.0", "id": 999, "result": '
                     b'{"structuredContent": {"result": '
                     b'{"memories": []}}}}',
                     b'{"jsonrpc": "2.0", "id": 999, "error": '
                     b'{"message": "other call failed"}}'):
            c = MekoLiveClient(
                api_key="dummy-key",
                opener=lambda req, timeout=None, b=body: Resp(b))
            with self.assertRaises(TransportError):
                c.call_tool("memory_get_all", {})
        for ok_id in (b'1', b'"1"', b'null'):
            body = (b'{"jsonrpc": "2.0", "id": ' + ok_id +
                    b', "result": {"structuredContent": '
                    b'{"result": {"memories": []}}}}')
            c = MekoLiveClient(
                api_key="dummy-key",
                opener=lambda req, timeout=None, b=body: Resp(b))
            self.assertEqual(
                c.call_tool("memory_get_all", {}), {"memories": []})
        # Malformed success shapes (probe 2026-12-24): no
        # result/error, non-object structuredContent, and content
        # with no usable text all fell through to {"text": ""},
        # so memory_get_all silently read back zero records --
        # an empty-looking audit trail instead of a loud shape
        # refusal. A plain-text content reply still works.
        for body in (b'{"jsonrpc": "2.0", "id": 1}',
                     b'{"jsonrpc": "2.0", "id": 1, "result": '
                     b'{"structuredContent": "oops"}}',
                     b'{"jsonrpc": "2.0", "id": 1, "result": '
                     b'{"content": [{"type": "text", "text": 123},'
                     b' 42]}}'):
            c = MekoLiveClient(
                api_key="dummy-key",
                opener=lambda req, timeout=None, b=body: Resp(b))
            with self.assertRaises(TransportError):
                c.call_tool("memory_get_all", {})
        c = MekoLiveClient(
            api_key="dummy-key",
            opener=lambda req, timeout=None: Resp(
                b'{"jsonrpc": "2.0", "id": 1, "result": '
                b'{"content": [{"type": "text", '
                b'"text": "{\\"memories\\": []}"}]}}'))
        self.assertEqual(
            c.call_tool("memory_get_all", {}), {"memories": []})

    def test_live_scripts_help_guard_and_probe_decision_shape(self):
        # Probe: verify_live built rejected=["no"] (strings), which
        # record_decision refuses -- the first working cloud run would
        # crash mid-verification after spending quota. Neither live
        # script had an argv guard, so --help/typos started a real
        # datapack run. Both must be judge-safe offline.
        import subprocess
        app_dir = os.path.join(os.path.dirname(__file__), "..")
        for script in ("verify_live.py", "run_meko_story.py"):
            for flag, want in (("--help", 0), ("-h", 0), ("--bogus", 2)):
                r = subprocess.run([sys.executable, script, flag],
                                   cwd=app_dir, capture_output=True,
                                   text=True, timeout=30)
                self.assertEqual(r.returncode, want, (script, flag, r.stdout, r.stderr))
            r = subprocess.run([sys.executable, script, "--help"],
                               cwd=app_dir, capture_output=True, text=True,
                               timeout=30)
            self.assertIn("usage:", r.stdout)
        # Endpoint scope is an honesty label (local runs are never
        # reported as cloud, #589): substring matching called
        # 127.0.0.1.evil.example / a /localhost path / userinfo
        # LOCAL and a real [::1] local server CLOUD, and only the
        # REST base was checked, so REST-local + MCP-cloud would
        # create a datapack on one backend and run on the other.
        # Hostname-parsed scope over BOTH endpoints; mixed refused
        # by both scripts before creating anything (probe).
        from handoff_ledger.meko_live import endpoint_scope
        local_rest = "http://127.0.0.1:7777/api/v1"
        local_mcp = "http://localhost:7777/mcp"
        cloud_rest = "https://api.mekodata.ai/api/v1"
        cloud_mcp = "https://mcp.mekodata.ai/mcp"
        self.assertEqual(endpoint_scope(local_rest, local_mcp), "local")
        self.assertEqual(endpoint_scope(cloud_rest, cloud_mcp), "cloud")
        self.assertEqual(endpoint_scope(local_rest, cloud_mcp), "mixed")
        self.assertEqual(endpoint_scope(cloud_rest, local_mcp), "mixed")
        for evil in ("https://127.0.0.1.evil.example/api/v1",
                     "https://api.example.com/localhost/api/v1",
                     "https://api.example.com/api/v1?x=localhost",
                     "http://user:127.0.0.1@api.example.com/api/v1"):
            self.assertEqual(endpoint_scope(evil, cloud_mcp), "cloud",
                             evil)
        # inet_aton spellings, IPv4-mapped IPv6, and the
        # unspecified address all connect to this machine but
        # read CLOUD -- the honesty claim inverted (local run
        # labelled cloud, #589). A numeric remote spelling
        # (134744072 = 8.8.8.8) must stay cloud.
        for local in ("http://[::1]:7777/api/v1",
                      "http://127.0.0.2:7777/api/v1",
                      "http://dev.localhost:7777/api/v1",
                      "http://2130706433:7777/api/v1",
                      "http://0x7f000001:7777/api/v1",
                      "http://0177.0.0.1:7777/api/v1",
                      "http://127.1:7777/api/v1",
                      "http://0.0.0.0:7777/api/v1",
                      "http://[::ffff:127.0.0.1]:7777/api/v1"):
            self.assertEqual(endpoint_scope(local, local_mcp), "local",
                             local)
        self.assertEqual(
            endpoint_scope("http://134744072/api/v1", cloud_mcp),
            "cloud")
        # The endpoint banner printed REST_BASE/MCP_URL verbatim:
        # userinfo or a query token in the env override landed in
        # scrollback/logs. Banner must go through the redactor,
        # which keeps scheme/host/port/path only.
        from handoff_ledger.meko_live import redacted_endpoint_url
        self.assertEqual(
            redacted_endpoint_url(
                "https://user:s3cr3t@api.example.com/api/v1"),
            "https://api.example.com/api/v1")
        self.assertEqual(
            redacted_endpoint_url(
                "https://mcp.example.com/mcp?api_key=sk-x#frag"),
            "https://mcp.example.com/mcp")
        self.assertEqual(
            redacted_endpoint_url("http://[::1]:7777/api/v1"),
            "http://[::1]:7777/api/v1")
        self.assertEqual(redacted_endpoint_url("not a url"),
                         "<unparseable endpoint>")
        for script in ("verify_live.py", "run_meko_story.py"):
            with open(os.path.join(app_dir, script)) as fh:
                src = fh.read()
            self.assertIn("redacted_endpoint_url(REST_BASE)", src)
            self.assertIn("redacted_endpoint_url(MCP_URL)", src)
            self.assertNotIn("{REST_BASE}", src)
            self.assertNotIn("{MCP_URL}", src)
            self.assertIn("endpoint_scope(REST_BASE, MCP_URL)", src)
            self.assertIn('scope == "mixed"', src)
            self.assertLess(src.index('scope == "mixed"'),
                            src.index("MekoLiveClient()"))
        sys.path.insert(0, app_dir)
        import verify_live
        from handoff_ledger.memory_store import LocalMemoryStore
        store = LocalMemoryStore()
        mid = store.add_memory(MemoryItem(
            text="probe", source_agent="verify", tags=["probe"]))
        did = store.record_decision(verify_live.probe_decision(mid))
        self.assertTrue(did)

    def test_live_response_read_is_bounded(self):
        # Probe: _request did resp.read() unbounded -- a broken or
        # proxied endpoint could stream gigabytes into memory inside
        # the 60s timeout (5MB pad body accepted whole). Records are
        # field-capped, so anything past the cap is refused unparsed;
        # same bound on the LLM adapter transport.
        import json as _json
        from unittest import mock
        from handoff_ledger.meko_live import (MAX_RESPONSE_BYTES,
                                              MekoLiveClient)

        class Resp:
            def __init__(self, b):
                self.b = b
                self.asked = None

            def read(self, n=-1):
                self.asked = n
                return self.b if n is None or n < 0 else self.b[:n]

            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

        big = _json.dumps(
            {"data": {"pad": "x" * (MAX_RESPONSE_BYTES + 1)}}).encode()
        resp = Resp(big)
        c = MekoLiveClient(api_key="test",
                           opener=lambda req, timeout=None: resp)
        # The oversize refusal must keep its own message: it used to
        # be caught by _request's generic handler and rewrapped as
        # "Meko call failed http=None", misreading a local size
        # refusal as an HTTP failure (probe 2026-12-24).
        with self.assertRaises(TransportError) as cm:
            c.list_datapacks()
        self.assertIn("exceeds", str(cm.exception))
        self.assertNotIn("http=None", str(cm.exception))
        self.assertEqual(resp.asked, MAX_RESPONSE_BYTES + 1)
        # Normal-sized body still parses.
        ok = Resp(b'{"data": {"items": [{"id": "dp1"}]}}')
        c = MekoLiveClient(api_key="test",
                           opener=lambda req, timeout=None: ok)
        self.assertEqual(c.list_datapacks(), [{"id": "dp1"}])
        # SSE replies: heartbeat comment first and JSON split over
        # two data: lines must parse (probe: both used to raise
        # "response not JSON" on a healthy MCP reply); last event wins.
        for body, want in (
                (b': ping\nevent: message\ndata: {"data": {"items": '
                 b'[{"id": "dp2"}]}}\n\n', [{"id": "dp2"}]),
                (b'event: message\ndata: {"data": {"items":\n'
                 b'data: [{"id": "dp3"}]}}\n\n', [{"id": "dp3"}]),
                (b'data: {"data": {"items": [{"id": "old"}]}}\n\n'
                 b'data: {"data": {"items": [{"id": "dp4"}]}}\n\n',
                 [{"id": "dp4"}])):
            c = MekoLiveClient(
                api_key="<redacted>",
                opener=lambda req, timeout=None, b=body: Resp(b))
            self.assertEqual(c.list_datapacks(), want)
        # list_datapacks element shape (probe 2026-12-24): a
        # non-object item crashed verify_live's reuse scan with
        # AttributeError, a padded datapack_id passed verbatim to
        # describe/transport, and an empty id was handed on as an
        # address. All refuse as TransportError; numeric ids
        # normalise to str like _server_id elsewhere.
        for body in (b'{"data": {"items": ["oops"]}}',
                     b'{"data": [{"datapack_id": "  dp1  "}]}',
                     b'{"data": [{"datapack_id": ""}]}',
                     b'{"data": [{"id": " dp1"}]}'):
            c = MekoLiveClient(api_key="k",
                               opener=lambda req, timeout=None, b=body: Resp(b))
            with self.assertRaises(TransportError):
                c.list_datapacks()
        c = MekoLiveClient(
            api_key="k",
            opener=lambda req, timeout=None: Resp(
                b'{"data": [{"datapack_id": 7}]}'))
        self.assertEqual(c.list_datapacks(), [{"datapack_id": "7"}])
        # LLM adapter transport: same cap, ValueError refusal.
        from handoff_ledger.model_body import OpenAICompatibleBody
        body = OpenAICompatibleBody("https://example.invalid/v1", "m", "k")
        with mock.patch("handoff_ledger.model_body.urllib.request.urlopen",
                        return_value=Resp(big)):
            with self.assertRaises(ValueError):
                body._http_transport("https://example.invalid/v1/chat",
                                     {}, {})

    def test_tools_list_probe_is_one_readonly_wire_call(self):
        # Approved probe (2026-12-25): 1x tools/list, wire<=3, no
        # writes. Mock opener only -- no key, no quota, no network.
        import io, json as _json
        from contextlib import redirect_stdout, redirect_stderr
        import verify_live
        from handoff_ledger.meko_live import MekoLiveClient
        from handoff_ledger.meko_adapter import TransportError

        class Resp:
            def __init__(self, b): self.b = b
            def read(self, n=-1):
                return self.b if n is None or n < 0 else self.b[:n]
            def __enter__(self): return self
            def __exit__(self, *a): pass

        seen = []
        tools = [{"name": t} for t in verify_live.REQUIRED_TOOLS]
        body = _json.dumps({"jsonrpc": "2.0", "id": 1, "result":
                            {"tools": tools}}).encode()

        def opener(req, timeout=None):
            seen.append(_json.loads(req.data.decode()))
            return Resp(body)

        c = MekoLiveClient(api_key="dummy-key", opener=opener)
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(verify_live.probe_tools(client=c), 0)
        self.assertEqual(c.wire_calls, 1)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["method"], "tools/list")
        self.assertNotIn("dummy-key", out.getvalue())
        # Missing required tool -> exit 1, still one wire call.
        body2 = _json.dumps({"jsonrpc": "2.0", "id": 1, "result":
                             {"tools": [{"name": "memory_add"}]}}).encode()
        c2 = MekoLiveClient(api_key="k",
                            opener=lambda req, timeout=None: Resp(body2))
        with redirect_stdout(io.StringIO()), \
                redirect_stderr(io.StringIO()):
            self.assertEqual(verify_live.probe_tools(client=c2), 3)
        self.assertEqual(c2.wire_calls, 1)
        # BLOCKER (exit 3): path-only knowledge upload, and a
        # cloud-required argument the transport never sends.
        for tools_b in (
                [{"name": t, "inputSchema": {"required": ["path"],
                  "properties": {"path": {}}}}
                 if t == "knowledgebase_upload_document" else {"name": t}
                 for t in verify_live.REQUIRED_TOOLS],
                [{"name": t, "inputSchema":
                  {"required": ["conversation_id", "mystery"],
                   "properties": {}}}
                 if t == "memory_add" else {"name": t}
                 for t in verify_live.REQUIRED_TOOLS]):
            bb = _json.dumps({"jsonrpc": "2.0", "id": 1, "result":
                              {"tools": tools_b}}).encode()
            cb = MekoLiveClient(
                api_key="dummy-key",
                opener=lambda req, timeout=None, b=bb: Resp(b))
            with redirect_stdout(io.StringIO()), \
                    redirect_stderr(io.StringIO()):
                self.assertEqual(verify_live.probe_tools(client=cb), 3)
            self.assertEqual(cb.wire_calls, 1)
        # add_knowledge cloud form (probe 2026-12-25): document
        # upload carries hash/head/size, never a local path;
        # oversize refuses instead of truncating the head.
        import base64 as _b64, hashlib as _hl
        from handoff_ledger.meko_live import LiveMekoTransport
        calls = []
        class DocClient:
            def call_tool(self, name, args):
                calls.append((name, args))
                return {"conversation_id": "c1"} \
                    if name == "conversation_create" else {}
        t = LiveMekoTransport(DocClient(), "dp")
        t.call("add_knowledge", {"record": {"id": "k1", "title": "t",
                                            "body": "b"}})
        name, args = calls[-1]
        self.assertEqual(name, "knowledgebase_upload_document")
        raw = _b64.b64decode(args["content_head_base64"])
        self.assertEqual(args["size"], len(raw))
        self.assertEqual(args["content_hash"],
                         _hl.sha256(raw).hexdigest())
        self.assertNotIn("path", args)
        with self.assertRaises(TransportError):
            t.call("add_knowledge", {"record": {
                "id": "k2", "title": "t", "body": "x" * 70000}})
        with self.assertRaises(TransportError):
            LiveMekoTransport(DocClient(), "dp",
                              knowledge_upload="guess")
        # Pagination (2026-12-25 P0): nextCursor followed within
        # the 3-page budget, cursor sent verbatim; a 4th page,
        # duplicate names, or a counter-less injected client all
        # refuse instead of judging a partial list complete.
        pages = []
        for i, t in enumerate(verify_live.REQUIRED_TOOLS):
            pg = {"tools": [{"name": t}]}
            if i < len(verify_live.REQUIRED_TOOLS) - 1:
                pg["nextCursor"] = f"cur{i}"
            pages.append(_json.dumps(
                {"jsonrpc": "2.0", "id": 1, "result": pg}).encode())
        # 8 one-tool pages exceed the 3-page budget -> exit 1.
        seq = iter(pages)
        def opener_p(req, timeout=None):
            rid = _json.loads(req.data.decode())["id"]
            pg = _json.loads(next(seq))
            pg["id"] = rid
            return Resp(_json.dumps(pg).encode())
        cp = MekoLiveClient(api_key="k", opener=opener_p)
        with redirect_stdout(io.StringIO()), \
                redirect_stderr(io.StringIO()):
            self.assertEqual(verify_live.probe_tools(client=cp), 1)
        self.assertEqual(cp.wire_calls, 3)
        # Two pages, all required tools -> exit 0, 2 wire.
        half = len(verify_live.REQUIRED_TOOLS) // 2
        two = [_json.dumps({"jsonrpc": "2.0", "id": 1, "result": {
                   "tools": [{"name": t} for t in
                             verify_live.REQUIRED_TOOLS[:half]],
                   "nextCursor": "curA"}}).encode(),
               _json.dumps({"jsonrpc": "2.0", "id": 1, "result": {
                   "tools": [{"name": t} for t in
                             verify_live.REQUIRED_TOOLS[half:]]}}).encode()]
        seq2 = iter(two); sent_params = []
        def opener2(req, timeout=None):
            payload = _json.loads(req.data.decode())
            sent_params.append(payload["params"])
            pg = _json.loads(next(seq2))
            pg["id"] = payload["id"]
            return Resp(_json.dumps(pg).encode())
        c4 = MekoLiveClient(api_key="k", opener=opener2)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(verify_live.probe_tools(client=c4), 0)
        self.assertEqual(c4.wire_calls, 2)
        self.assertEqual(sent_params, [{}, {"cursor": "curA"}])
        # Counter-less injected client: refused, 0 sent.
        class NoCounter:
            def list_tools_detailed(self):
                raise AssertionError("must not be called")
        with redirect_stdout(io.StringIO()), \
                redirect_stderr(io.StringIO()):
            self.assertEqual(
                verify_live.probe_tools(client=NoCounter()), 1)
        # Shape drift refuses: non-list tools, padded/blank names,
        # foreign response id (shared _rpc guard).
        for bad in (b'{"jsonrpc":"2.0","id":1,"result":{"tools":{}}}',
                    b'{"jsonrpc":"2.0","id":1,"result":{"tools":'
                    b'[{"name":" memory_add"}]}}',
                    b'{"jsonrpc":"2.0","id":1,"result":{"tools":[{}]}}',
                    b'{"jsonrpc":"2.0","id":999,"result":{"tools":[]}}'):
            c3 = MekoLiveClient(
                api_key="dummy-key",
                opener=lambda req, timeout=None, b=bad: Resp(b))
            with self.assertRaises(TransportError):
                c3.list_tools()


if __name__ == "__main__":
    unittest.main()
