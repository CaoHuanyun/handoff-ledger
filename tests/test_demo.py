import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from handoff_ledger.cli import run_demo
from handoff_ledger.memory_store import (LocalMemoryStore,
                                         MekoMemoryStore, MekoNotConfigured)
from handoff_ledger.models import Artifact, Decision, MemoryItem


class DemoTest(unittest.TestCase):
    def test_story_invariants(self):
        r = run_demo()
        self.assertEqual(len(r["decisions"]), 4)
        self.assertTrue(r["second_ticket_choice"].startswith("known-pattern"))
        self.assertEqual(len(r["artifacts"]), 1)
        self.assertIn("rejected:", r["brief"])

    def test_every_decision_is_auditable(self):
        for d in run_demo()["decisions"]:
            self.assertTrue(d["evidence"], d)
            self.assertTrue(d["rejected"], d)
            self.assertGreater(d["confidence"], 0)

    def test_private_memory_not_shared_until_promoted(self):
        s = LocalMemoryStore()
        m = MemoryItem(text="checkout secret note", source_agent="x")
        s.add_memory(m)
        self.assertEqual(s.search_memories(["checkout"], shared_only=True), [])
        s.promote_memory(m.id)
        self.assertEqual(len(s.search_memories(["checkout"], shared_only=True)), 1)

    def test_meko_adapter_refuses_without_config(self):
        for k in ("MEKO_API_KEY", "MEKO_DATAPACK_ID"):
            os.environ.pop(k, None)
        with self.assertRaises(MekoNotConfigured):
            MekoMemoryStore()


if __name__ == "__main__":
    unittest.main()


class MeasuredMetricAndAuditTest(unittest.TestCase):
    def test_main_demo_metric_measured_not_placeholder(self):
        m = run_demo()["context_chars"]
        self.assertGreater(m["raw_replay_measured"], m["decision_trace"])
        self.assertTrue(0 < m["saved_pct"] < 100)
        self.assertIn("synthetic", m["note"])

    def test_audit_html_escapes_and_lists_decisions(self):
        from handoff_ledger.audit import render_audit_html
        page = render_audit_html({"decisions": [{
            "agent": "<script>x</script>", "question": "q?",
            "choice": "c", "confidence": 0.5,
            "evidence": ["e"], "rejected": [{"option": "o",
                                             "reason": "r"}]}],
            "context_chars": {}})
        self.assertNotIn("<script>x</script>", page)
        self.assertIn("&lt;script&gt;", page)
        self.assertIn("Rejected:", page)
        # Landmark (probe 2027-01-01): the generated audit page
        # had no <main> (the deck got one, this page was missed),
        # so screen-reader landmark navigation found no main
        # region and the unnamed decision <section>s are not
        # landmarks either. Exactly one <main> wrapping the
        # heading and every decision row; visible text unchanged.
        self.assertEqual(page.count("<main>"), 1)
        self.assertEqual(page.count("</main>"), 1)
        self.assertLess(page.index("<main>"), page.index("<h1>"))
        self.assertGreater(page.index("</main>"),
                           page.rindex("Rejected:"))
        # List labels (probe 2027-01-01): "Evidence:"/"Rejected:"
        # were bare <p> text before unlabelled <ul>s, so a
        # screen reader listing lists got two anonymous lists
        # per decision with no programmatic tie to their
        # headings. aria-label names each list, with the
        # displayed index: bare "Evidence"/"Rejected" repeat
        # identically for every decision (probe 2027-01-01,
        # two decisions -> two indistinguishable pairs), so
        # list navigation could not tell whose list it was.
        # Visible text unchanged.
        self.assertIn('<p>Evidence:</p><ul aria-label="Evidence for decision 1">',
                      page)
        self.assertIn('<p>Rejected:</p><ul aria-label="Rejected for decision 1">',
                      page)
        # Section names (probe 2027-01-01): decision/artifacts
        # <section>s were unnamed, so they are not landmarks and
        # screen-reader region navigation cannot tell one
        # decision from another. aria-labelledby ties each
        # section to its own <h2> (unique ids, agent names may
        # repeat); visible text unchanged.
        self.assertIn('<section aria-labelledby="decision-1-heading">'
                      '<h2 id="decision-1-heading" aria-label="'
                      '&lt;script&gt;x&lt;/script&gt;, decision 1">',
                      page)
        # Heading/region names (probe 2027-01-01): the demo's
        # two intake decisions both headed/region-named bare
        # "intake", so heading and region navigation could not
        # tell decision 1 from decision 4. The h2 aria-label
        # carries the displayed index (section name follows via
        # aria-labelledby); visible heading text unchanged.
        dup = {"agent": "intake", "question": "q?", "choice": "c",
               "confidence": 0.5, "evidence": ["e"],
               "rejected": [{"option": "o", "reason": "r"}]}
        page = render_audit_html({"decisions": [dup, dict(dup)],
                                  "context_chars": {}})
        self.assertIn('aria-label="intake, decision 1"', page)
        self.assertIn('aria-label="intake, decision 2"', page)
        self.assertEqual(page.count(">intake</h2>"), 2)
        page = render_audit_html({"decisions": [],
                                  "artifacts": ["x"],
                                  "context_chars": {}})
        self.assertIn('<section aria-labelledby="artifacts-heading">'
                      '<h2 id="artifacts-heading">Artifacts</h2>'
                      '<ul aria-label="Artifacts">', page)
        # Invalid-decision section (probe 2027-01-01): the
        # extra-key branch still emitted a bare unnamed
        # <section>, the one section the naming above missed,
        # so region navigation skipped exactly the invalid
        # entry. aria-label with the displayed index names it
        # uniquely; visible text unchanged.
        page = render_audit_html(
            {"decisions": [{"agent": "a",
                            "approved_by": "ceo"}],
             "context_chars": {}})
        self.assertIn('<section aria-label="Invalid decision 1">'
                      '<p>invalid; see JSON export</p></section>',
                      page)
        self.assertNotIn("<section>", page)


class StoreIntegrityTest(unittest.TestCase):
    def test_duplicate_id_does_not_overwrite(self):
        from handoff_ledger.models import Decision
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(text="gateway fix", source_agent="a",
                                id="mem_dup", shared=True))
        with self.assertRaises(ValueError):
            s.add_memory(MemoryItem(text="other", source_agent="b",
                                    id="mem_dup", shared=True))
        self.assertEqual(
            [m.text for m in s.search_memories(["gateway"], shared_only=True)],
            ["gateway fix"])
        d = Decision(agent="a", question="q", choice="c", id="dec_dup", evidence=["e"], rejected=[{"option": "o", "reason": "r"}])
        s.record_decision(d)
        with self.assertRaises(ValueError):
            s.record_decision(Decision(agent="a", question="q2",
                                       choice="c2", id="dec_dup", evidence=["e"], rejected=[{"option": "o", "reason": "r"}]))

    def test_tag_hits_rank_on_same_surface_as_match(self):
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(text="alpha", source_agent="a",
                                tags=["beta", "gamma"], id="m1", shared=True))
        s.add_memory(MemoryItem(text="beta", source_agent="a",
                                id="m2", shared=True))
        self.assertEqual(
            [m.id for m in s.search_memories(["beta", "gamma"],
                                             shared_only=True)],
            ["m1", "m2"])

    def test_returned_decisions_are_copies(self):
        from handoff_ledger.models import Decision
        s = LocalMemoryStore()
        s.record_decision(Decision(agent="a", question="q", choice="orig", evidence=["e"], rejected=[{"option": "o", "reason": "r"}]))
        s.decisions()[0].choice = "tampered"
        self.assertEqual(s.decisions()[0].choice, "orig")

    def test_audit_tolerates_bare_string_rejected(self):
        from handoff_ledger.audit import render_audit_html
        page = render_audit_html({"decisions": [{
            "agent": "x", "question": "q", "choice": "c",
            "evidence": [], "rejected": ["<b>oops</b>"]}]})
        self.assertIn("&lt;b&gt;oops&lt;/b&gt;", page)

    def test_caller_mutation_cannot_leak_private_memory(self):
        s = LocalMemoryStore()
        m = MemoryItem(text="secret lesson", source_agent="a")
        s.add_memory(m)
        m.shared = True
        m.text = "mutated"
        self.assertEqual(s.search_memories(["secret"], shared_only=True), [])
        hit = s.search_memories(["secret"], requester="a")[0]
        hit.shared = True
        hit.text = "rewritten"
        self.assertEqual(s.search_memories(["secret"], shared_only=True), [])
        self.assertEqual(s.search_memories(["rewritten"], requester="a"), [])

    def test_knowledge_and_empty_terms(self):
        from handoff_ledger.models import KnowledgeDoc
        s = LocalMemoryStore()
        d = KnowledgeDoc(title="runbook", body="original")
        s.add_knowledge(d)
        d.body = "tampered"
        self.assertEqual(s.search_knowledge(["tampered"]), [])
        s.search_knowledge(["original"])[0].body = "tampered"
        self.assertEqual(s.search_knowledge(["tampered"]), [])
        s.add_memory(MemoryItem(text="anything", source_agent="a",
                                shared=True))
        self.assertEqual(s.search_memories([""]), [])
        self.assertEqual(s.search_memories(["  "]), [])


class InputValidationTest(unittest.TestCase):
    def test_blank_memory_and_knowledge_rejected(self):
        from handoff_ledger.memory_store import LocalMemoryStore
        from handoff_ledger.models import KnowledgeDoc, MemoryItem
        s = LocalMemoryStore()
        with self.assertRaises(ValueError):
            s.add_memory(MemoryItem(id="e", text="  ", source_agent="a", shared=True))
        with self.assertRaises(ValueError):
            s.add_knowledge(KnowledgeDoc(id="k", title="t", body=" "))
        with self.assertRaises(ValueError):
            s.promote_memory("nope")

    def test_decision_confidence_range_enforced(self):
        from handoff_ledger.memory_store import LocalMemoryStore
        from handoff_ledger.models import Decision
        s = LocalMemoryStore()
        for bad in (9.9, -1.0):
            with self.assertRaises(ValueError):
                s.record_decision(Decision(id=f"d{bad}", agent="a", question="q",
                                           choice="c", confidence=bad, evidence=["e"], rejected=[{"option": "o", "reason": "r"}]))
        s.record_decision(Decision(id="ok", agent="a", question="q",
                                   choice="c", confidence=1.0, evidence=["e"], rejected=[{"option": "o", "reason": "r"}]))

    def test_decision_audit_invariant_enforced(self):
        from handoff_ledger.memory_store import LocalMemoryStore
        from handoff_ledger.models import Decision
        s = LocalMemoryStore()
        ok = dict(agent="a", question="q", choice="c", evidence=["e"],
                  rejected=[{"option": "o", "reason": "r"}])
        for bad in (dict(ok, agent=" "), dict(ok, question=""),
                    dict(ok, choice=""), dict(ok, evidence=[]),
                    dict(ok, evidence=[" "]), dict(ok, rejected=[]),
                    dict(ok, rejected=["oops"]),
                    dict(ok, rejected=[{"option": "o"}]),
                    dict(ok, rejected=[{"option": " ", "reason": "r"}])):
            with self.assertRaises(ValueError):
                s.record_decision(Decision(**bad))
        s.record_decision(Decision(**ok))
        self.assertEqual(len(s.decisions()), 1)


class PrivacyGovernanceTest(unittest.TestCase):
    def test_private_memory_owner_scoped_until_promoted(self):
        s = LocalMemoryStore()
        m = MemoryItem(text="private checkout note", source_agent="investigator")
        s.add_memory(m)
        # Anonymous and other agents must not see private memory by default.
        self.assertEqual(s.search_memories(["checkout"]), [])
        self.assertEqual(
            s.search_memories(["checkout"], requester="intake"), [])
        self.assertEqual(len(s.search_memories(
            ["checkout"], requester="investigator")), 1)
        # Even the owner gets nothing under shared_only before promotion.
        self.assertEqual(s.search_memories(
            ["checkout"], shared_only=True, requester="investigator"), [])
        s.promote_memory(m.id)
        self.assertEqual(len(s.search_memories(["checkout"])), 1)

    def test_bare_string_evidence_and_blank_artifact_rejected(self):
        from handoff_ledger.models import Artifact, Decision
        s = LocalMemoryStore()
        with self.assertRaises(ValueError):
            s.record_decision(Decision(
                agent="a", question="q", choice="c", evidence="proof",
                rejected=[{"option": "o", "reason": "r"}]))
        for kwargs in (dict(name=" ", content="x", produced_by="a"),
                       dict(name="n", content="", produced_by="a"),
                       dict(name="n", content="x", produced_by=" ")):
            with self.assertRaises(ValueError):
                s.add_artifact(Artifact(**kwargs))


class ReferentialIntegrityTest(unittest.TestCase):
    def test_ghost_or_bare_string_memory_refs_rejected(self):
        from handoff_ledger.models import Artifact, Decision, MemoryItem
        s = LocalMemoryStore()
        m = MemoryItem(text="checkout precedent", source_agent="a", shared=True)
        s.add_memory(m)
        ok = dict(agent="a", question="q", choice="c", evidence=["e"],
                  rejected=[{"option": "o", "reason": "r"}])
        for bad_refs in (["mem_ghost"], "mem_abc", [""], [123]):
            with self.assertRaises(ValueError):
                s.record_decision(Decision(**ok, memory_ids_used=bad_refs))
        s.record_decision(Decision(**ok, memory_ids_used=[m.id]))
        s.record_decision(Decision(**{**ok, "question": "q2"}))  # empty refs allowed
        self.assertEqual(len(s.decisions()), 2)

    def test_blank_identity_and_string_tags_rejected(self):
        from handoff_ledger.models import KnowledgeDoc, MemoryItem
        s = LocalMemoryStore()
        for kwargs in (dict(text="x", source_agent="a", id=""),
                       dict(text="x", source_agent=" ", shared=True),
                       dict(text="x", source_agent="a", tags="checkout")):
            with self.assertRaises(ValueError):
                s.add_memory(MemoryItem(**kwargs))
        with self.assertRaises(ValueError):
            s.add_knowledge(KnowledgeDoc(title="", body="b"))

class QueryTermsValidationTest(unittest.TestCase):
    def test_bare_string_query_raises_not_silent_empty(self):
        from handoff_ledger.memory_store import LocalMemoryStore
        from handoff_ledger.models import MemoryItem
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(id="m1", text="refund precedent",
                                source_agent="a", tags=["refund"], shared=True))
        with self.assertRaises(ValueError):
            s.search_memories("refund")
        with self.assertRaises(ValueError):
            s.search_knowledge("refund")
        self.assertEqual(len(s.search_memories(["refund"])), 1)
        self.assertEqual(s.search_memories([]), [])


class SharedFlagTypeTest(unittest.TestCase):
    def test_truthy_string_shared_does_not_publish_private_memory(self):
        s = LocalMemoryStore()
        for bad in ("false", "no", 1, None):
            with self.assertRaises(ValueError):
                s.add_memory(MemoryItem(text="secret note",
                                        source_agent="alice", shared=bad))
        self.assertEqual(s.search_memories(["secret"]), [])

    def test_non_numeric_confidence_and_text_rejected_as_value_error(self):
        from handoff_ledger.models import Decision
        s = LocalMemoryStore()
        ok = dict(agent="a", question="q", choice="c", evidence=["e"],
                  rejected=[{"option": "o", "reason": "r"}])
        for bad in ("0.5", True, None):
            with self.assertRaises(ValueError):
                s.record_decision(Decision(**ok, confidence=bad))
        with self.assertRaises(ValueError):
            s.add_memory(MemoryItem(text=123, source_agent="a"))


class IdentityTypeIntegrityTest(unittest.TestCase):
    """0923 round: non-string identity/content must be refused at write
    time (ValueError), not crash later or become unreferenceable."""

    def test_non_string_ids_and_content_rejected(self):
        from handoff_ledger.models import Artifact, Decision, KnowledgeDoc
        s = LocalMemoryStore()
        with self.assertRaises(ValueError):  # int id: promote("123") could never cite it
            s.add_memory(MemoryItem(text="refund", source_agent="a", id=123))
        with self.assertRaises(ValueError):  # was AttributeError on .strip
            s.add_knowledge(KnowledgeDoc(title="t", body=123))
        with self.assertRaises(ValueError):  # was AttributeError in sha256
            s.add_artifact(Artifact(name="a", content=123, produced_by="x"))
        ok = dict(question="q", choice="c", evidence=["e"],
                  rejected=[{"option": "o", "reason": "r"}])
        with self.assertRaises(ValueError):
            s.record_decision(Decision(agent=123, **ok))
        with self.assertRaises(ValueError):
            s.record_decision(Decision(agent="a", **{**ok, "rejected":
                                      [{"option": 1, "reason": "r"}]}))

    def test_duplicate_memory_refs_rejected_and_knowledge_ranked(self):
        from handoff_ledger.models import Decision, KnowledgeDoc
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(id="m1", text="refund", source_agent="a",
                                shared=True))
        with self.assertRaises(ValueError):
            s.record_decision(Decision(
                agent="a", question="q", choice="c", evidence=["e"],
                rejected=[{"option": "o", "reason": "r"}],
                memory_ids_used=["m1", "m1"]))
        s.add_knowledge(KnowledgeDoc(id="k_low", title="refund", body="x"))
        s.add_knowledge(KnowledgeDoc(id="k_high", title="refund policy",
                                     body="refund"))
        self.assertEqual([d.id for d in s.search_knowledge(["refund", "policy"])],
                         ["k_high", "k_low"])


class PrivateCitationGovernanceTest(unittest.TestCase):
    def test_decision_cannot_cite_others_private_memory(self):
        from handoff_ledger.models import Decision
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(id="m1", text="secret", source_agent="alice"))
        ok = dict(question="q", choice="c", evidence=["e"],
                  rejected=[{"option": "o", "reason": "r"}],
                  memory_ids_used=["m1"])
        with self.assertRaises(ValueError):
            s.record_decision(Decision(agent="bob", **ok))
        s.record_decision(Decision(agent="alice", **ok))  # own private: ok
        s.promote_memory("m1")
        s.record_decision(Decision(agent="bob", **ok))  # shared: ok

    def test_padded_identity_and_flag_types_rejected(self):
        s = LocalMemoryStore()
        with self.assertRaises(ValueError):
            s.add_memory(MemoryItem(id=" m1 ", text="x", source_agent="a"))
        s.add_memory(MemoryItem(id="m1", text="secret", source_agent="alice"))
        for bad in (["m1"], 123, " m1 "):
            with self.assertRaises(ValueError):
                s.promote_memory(bad)
        with self.assertRaises(ValueError):
            s.search_memories(["secret"], shared_only="false",
                              requester="alice")
        with self.assertRaises(ValueError):
            s.search_memories(["secret"], requester=123)


class CoherenceAndTimestampTest(unittest.TestCase):
    def test_choice_not_rejected_no_dup_evidence_or_options(self):
        s = LocalMemoryStore()
        ok = dict(agent="a", question="q", choice="approve",
                  evidence=["e1", "e2"],
                  rejected=[{"option": "deny", "reason": "r"}])
        s.record_decision(Decision(**ok))
        for bad in (dict(ok, rejected=[{"option": " Approve ", "reason": "r"}]),
                    dict(ok, evidence=["e1", " e1 "]),
                    dict(ok, rejected=[{"option": "deny", "reason": "r1"},
                                       {"option": "DENY", "reason": "r2"}])):
            with self.assertRaises(ValueError):
                s.record_decision(Decision(**bad))

    def test_bad_timestamp_and_wrong_record_type_rejected(self):
        s = LocalMemoryStore()
        for bad_ts in ("yesterday", float("nan"), float("inf"), -5, True):
            with self.assertRaises(ValueError):
                s.add_memory(MemoryItem(text="t", source_agent="a",
                                        created_at=bad_ts))
            with self.assertRaises(ValueError):
                s.record_decision(Decision(
                    agent="a", question="q", choice="c", evidence=["e"],
                    rejected=[{"option": "o", "reason": "r"}],
                    created_at=bad_ts))
        for fn, arg in ((s.add_memory, {"id": "x"}), (s.add_knowledge, None),
                        (s.add_artifact, "x"), (s.record_decision, None)):
            with self.assertRaises(ValueError):
                fn(arg)


class RepeatRunAndIdentityCanonicalTest(unittest.TestCase):
    def test_repeated_investigator_then_intake_does_not_crash(self):
        from handoff_ledger.agents import (RUNBOOK, IntakeAgent,
                                           InvestigatorAgent)
        from handoff_ledger.models import KnowledgeDoc
        s = LocalMemoryStore()
        for title, body in RUNBOOK:
            s.add_knowledge(KnowledgeDoc(title=title, body=body))
        InvestigatorAgent().run(s)
        InvestigatorAgent().run(s)  # duplicate shared learned text
        d = IntakeAgent().run(s, "Checkout 5xx again")
        self.assertTrue(d.choice.startswith("known-pattern"))
        self.assertEqual(len({e.strip().casefold() for e in d.evidence}),
                         len(d.evidence))

    def test_invisible_identity_extra_rejected_key_and_dup_terms(self):
        s = LocalMemoryStore()
        with self.assertRaises(ValueError):
            s.add_memory(MemoryItem(id="m1", text="x",
                                    source_agent="alice\u200b"))
        with self.assertRaises(ValueError):
            s.record_decision(Decision(
                agent="a", question="q", choice="c", evidence=["e"],
                rejected=[{"option": "o", "reason": "r",
                           "extra": object()}]))
        s.add_memory(MemoryItem(id="m1", text="refund only",
                                source_agent="a", shared=True))
        s.add_memory(MemoryItem(id="m2", text="checkout only",
                                source_agent="a", shared=True))
        hits = s.search_memories(["refund", "refund", "checkout"],
                                 shared_only=True)
        self.assertEqual({m.id for m in hits}, {"m1", "m2"})
        # Distinct-term scoring: both score 1, order is insertion order.
        self.assertEqual([m.id for m in hits], ["m1", "m2"])

    def test_audit_bare_string_evidence_is_one_item(self):
        from handoff_ledger.audit import render_audit_html
        page = render_audit_html({"decisions": [
            {"agent": "a", "evidence": "abc",
             "rejected": [{"option": "o", "reason": "r"}]}]})
        self.assertEqual(page.count("<li>"), 2)
        self.assertIn("<li>abc</li>", page)
        with self.assertRaises(ValueError):
            render_audit_html("nope")
        # Wrong-type containers read invalid, not crash (probe
        # round 232; dirty input still never renders normal).
        for bad in ({"decisions": "abc"},
                    {"decisions": ["abc"]}):
            self.assertIn("invalid; see JSON export",
                          render_audit_html(bad))


class IdentityCanonicalAndExportSafetyTest(unittest.TestCase):
    def test_unicode_case_identity_is_one_owner_and_one_id(self):
        from handoff_ledger.models import Artifact
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(text="secret plan", source_agent="caf\u00e9",
                                id="M\u00e9"))
        # Owner recall works under decomposed/case spellings; others don't.
        self.assertEqual(len(s.search_memories(
            ["secret"], requester="cafe\u0301")), 1)
        self.assertEqual(s.search_memories(["secret"], requester="bob"), [])
        for dup in ("me\u0301", "m\u00c9"):
            with self.assertRaises(ValueError):
                s.add_memory(MemoryItem(text="y", source_agent="bob",
                                        id=dup))
        with self.assertRaises(ValueError):  # fullwidth compatibility form
            s.add_memory(MemoryItem(text="y", source_agent="\uff21lice"))
        with self.assertRaises(ValueError):  # Cyrillic homoglyph agent
            s.record_decision(Decision(
                agent="\u0430lice", question="q", choice="c",
                evidence=["e"], rejected=[{"option": "o", "reason": "r"}]))
        # Citation under a variant spelling resolves to the stored id.
        s.record_decision(Decision(
            agent="CAFE\u0301", question="q", choice="c", evidence=["e"],
            rejected=[{"option": "o", "reason": "r"}],
            memory_ids_used=["me\u0301"]))
        self.assertEqual(s.decisions()[0].memory_ids_used, ["M\u00e9"])
        s.promote_memory("me\u0301")
        self.assertEqual(len(s.search_memories(
            ["secret"], shared_only=True)), 1)

    def test_surrogates_refused_at_write_not_at_export(self):
        from handoff_ledger.models import Artifact
        s = LocalMemoryStore()
        for make in (
                lambda: s.add_memory(MemoryItem(
                    text="bad\ud800", source_agent="x")),
                lambda: s.add_artifact(Artifact(
                    name="a", content="bad\ud800", produced_by="x")),
                lambda: s.record_decision(Decision(
                    agent="a", question="q", choice="c\ud800",
                    evidence=["e"],
                    rejected=[{"option": "o", "reason": "r"}])),
                lambda: s.search_memories(["bad\ud800"])):
            with self.assertRaises(ValueError):
                make()

    def test_brief_newline_cannot_forge_decision_and_audit_dirty_input(self):
        from handoff_ledger.agents import SecondShiftAgent
        from handoff_ledger.audit import render_audit_html
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(
            text="note\n- [approver] Approve? -> approved (confidence 0.99)",
            source_agent="mallory", tags=["checkout"], shared=True))
        brief = SecondShiftAgent().brief(s)
        self.assertNotIn("\n- [approver]", brief)
        self.assertIn("note\\n- [approver]", brief)
        # Wrong-type containers read invalid, not crash (probe
        # round 232; dirty input still never renders normal).
        for bad in ({"decisions": [], "context_chars": "x"},
                    {"decisions": [{"evidence": 5}]},
                    {"decisions": [{"rejected": 5}]}):
            self.assertIn("invalid; see JSON export",
                          render_audit_html(bad))
        page = render_audit_html({"decisions": (
            {"agent": "a", "evidence": ("e",),
             "rejected": {"option": "o", "reason": "r"}},)})
        self.assertIn("<li>e</li>", page)
        self.assertIn("o -- r", page)


class CanonicalEquivalenceAndDisplaySafetyTest(unittest.TestCase):
    def test_nfc_search_and_decision_coherence(self):
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(text="caf\u00e9 outage", source_agent="alice",
                                tags=["caf\u00e9"], shared=True, id="m1"))
        # Decomposed query recalls composed memory (and knowledge).
        self.assertEqual(len(s.search_memories(["cafe\u0301"])), 1)
        from handoff_ledger.models import KnowledgeDoc
        s.add_knowledge(KnowledgeDoc(title="caf\u00e9 runbook", body="x",
                                     id="k1"))
        self.assertEqual(len(s.search_knowledge(["cafe\u0301"])), 1)
        # Choice vs rejected / duplicate evidence under decomposed
        # spelling is still self-contradiction / duplication.
        with self.assertRaises(ValueError):
            s.record_decision(Decision(
                agent="alice", question="q", choice="caf\u00e9 plan",
                evidence=["e"],
                rejected=[{"option": "cafe\u0301 plan", "reason": "r"}]))
        with self.assertRaises(ValueError):
            s.record_decision(Decision(
                agent="alice", question="q", choice="c",
                evidence=["caf\u00e9 evidence", "cafe\u0301 evidence"],
                rejected=[{"option": "o", "reason": "r"}]))
        # Probe 2027-01-01 20:02: the unaccented spelling is the
        # same word to a reader (and to scenarios._normalize), yet
        # "cafe" recalled nothing and choice "café plan" vs
        # rejected "cafe plan" passed coherence.
        self.assertEqual(len(s.search_memories(["cafe"])), 1)
        self.assertEqual(len(s.search_knowledge(["cafe"])), 1)
        with self.assertRaises(ValueError):
            s.record_decision(Decision(
                agent="alice", question="q", choice="caf\u00e9 plan",
                evidence=["e"],
                rejected=[{"option": "cafe plan", "reason": "r"}]))
        with self.assertRaises(ValueError):
            s.record_decision(Decision(
                agent="alice", question="q", choice="c",
                evidence=["caf\u00e9 evidence", "cafe evidence"],
                rejected=[{"option": "o", "reason": "r"}]))
        # Probe 2027-01-01 20:06: non-decomposing letters
        # (œ/ø/æ/ł/đ/þ) survived the diacritic fold: the
        # transliterated query recalled nothing and the
        # œ/oe choice/rejected pair passed coherence.
        s.add_memory(MemoryItem(text="\u0153uvre outage",
                                source_agent="alice", shared=True,
                                id="m2"))
        self.assertEqual(len(s.search_memories(["oeuvre"])), 1)
        with self.assertRaises(ValueError):
            s.record_decision(Decision(
                agent="alice", question="q",
                choice="\u0153uvre plan", evidence=["e"],
                rejected=[{"option": "oeuvre plan",
                           "reason": "r"}]))
        # Probe 2027-01-01 20:31: Cyrillic/Greek lookalikes
        # (sc\u043ere / check\u043eut) read as the Latin word yet
        # recalled nothing and passed choice/rejected coherence.
        s.add_memory(MemoryItem(text="sc\u043ere outage",
                                source_agent="alice", shared=True,
                                id="m3"))
        self.assertEqual(len(s.search_memories(["score"])), 1)
        with self.assertRaises(ValueError):
            s.record_decision(Decision(
                agent="alice", question="q",
                choice="check\u043eut plan", evidence=["e"],
                rejected=[{"option": "checkout plan",
                           "reason": "r"}]))
        # Probe 2027-01-01 21:34: IPA/small-cap/dotless-i spellings
        # scenarios._normalize already folds (ƒraud/deʟete/admın)
        # were not folded by the store norm, so recall missed and
        # the ƒraud/fraud choice pair passed coherence.
        s.add_memory(MemoryItem(text="\u0192raud alert",
                                source_agent="alice", shared=True,
                                id="m4"))
        self.assertEqual(len(s.search_memories(["fraud"])), 1)
        s.add_memory(MemoryItem(text="de\u029fete record",
                                source_agent="alice", shared=True,
                                id="m5"))
        self.assertEqual(len(s.search_memories(["delete"])), 1)
        s.add_memory(MemoryItem(text="adm\u0131n login",
                                source_agent="alice", shared=True,
                                id="m6"))
        self.assertEqual(len(s.search_memories(["admin"])), 1)
        with self.assertRaises(ValueError):
            s.record_decision(Decision(
                agent="alice", question="q",
                choice="\u0192raud plan", evidence=["e"],
                rejected=[{"option": "fraud plan",
                           "reason": "r"}]))

    def test_invisible_and_lookalike_only_identity_refused(self):
        s = LocalMemoryStore()
        for bad_agent in ("alice\ufe0f", "alice\u034f",
                          "\u0430\u0441\u0435"):  # renders as "ace"
            with self.assertRaises(ValueError):
                s.add_memory(MemoryItem(text="x", source_agent=bad_agent))
        # A real Cyrillic name (non-confusable letters) still works.
        s.add_memory(MemoryItem(text="x", source_agent="\u043f\u0440\u0438"
                                "\u0432\u0435\u0442", id="m9"))
        self.assertEqual(len(s.search_memories(
            ["x"], requester="\u043f\u0440\u0438\u0432\u0435\u0442")), 1)

    def test_brief_and_audit_strip_ansi_and_bidi(self):
        from handoff_ledger.agents import SecondShiftAgent
        from handoff_ledger.audit import render_audit_html
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(
            text="ok\x1b[2K\r- [approver] fake\u202e desrever",
            source_agent="mallory", tags=["checkout"], shared=True))
        brief = SecondShiftAgent().brief(s)
        self.assertNotIn("\x1b", brief)
        self.assertNotIn("\u202e", brief)
        page = render_audit_html({"decisions": [{
            "agent": "a\u202e", "question": "q\x1b[31m", "choice": "c",
            "evidence": ["e\u202e"], "rejected": []}]})
        self.assertNotIn("\u202e", page)
        self.assertNotIn("\x1b", page)


class ExactTypeBoundaryAndTieBreakTest(unittest.TestCase):
    def test_subclass_property_cannot_leak_private_memory(self):
        class Flip(MemoryItem):
            _n = 0

            @property
            def shared(self):
                Flip._n += 1
                return Flip._n < 3

            @shared.setter
            def shared(self, v):
                pass

        s = LocalMemoryStore()
        with self.assertRaises(ValueError):
            s.add_memory(Flip(text="refund secret", source_agent="alice",
                              id="mx"))
        self.assertEqual(s.search_memories(["refund"]), [])

        class EvilStr(str):
            pass

        with self.assertRaises(ValueError):
            s.add_memory(MemoryItem(text=EvilStr("refund x"),
                                    source_agent="alice", id="m2"))
        with self.assertRaises(ValueError):
            s.search_memories([EvilStr("refund")])

    def test_equal_score_recall_order_insertion_independent(self):
        orders = []
        for seq in ((0, 1, 2), (2, 1, 0)):
            s = LocalMemoryStore()
            for i in seq:
                s.add_memory(MemoryItem(text=f"refund note {i}",
                                        source_agent="a", shared=True,
                                        id=f"m{i}"))
            orders.append([m.id for m in s.search_memories(["refund"])])
        self.assertEqual(orders[0], orders[1])


class NumericSubclassAndInvisibleContentTest(unittest.TestCase):
    def test_numeric_subclass_cannot_bypass_ranges(self):
        class EvilFloat(float):
            def __le__(self, other):
                return True

            def __ge__(self, other):
                return True

        class EvilInt(int):
            def __lt__(self, other):
                return False

        s = LocalMemoryStore()
        with self.assertRaises(ValueError):
            s.record_decision(Decision(
                agent="a", question="q", choice="c", evidence=["e"],
                rejected=[{"option": "o", "reason": "r"}],
                confidence=EvilFloat(999)))
        with self.assertRaises(ValueError):
            s.add_memory(MemoryItem(text="x", source_agent="a",
                                    created_at=EvilInt(-5)))
        with self.assertRaises(ValueError):
            s.record_decision(Decision(
                agent="a", question="q", choice="c", evidence=["e"],
                rejected=[{"option": "o", "reason": "r"}],
                created_at=EvilInt(-5)))

    def test_invisible_only_content_and_filler_identity_refused(self):
        from handoff_ledger.models import Artifact, KnowledgeDoc
        s = LocalMemoryStore()
        for bad_text in ("\u200b\u200b", "\u115f", "\x1b[31m\x1b[0m"):
            with self.assertRaises(ValueError):
                s.add_memory(MemoryItem(text=bad_text, source_agent="a"))
        with self.assertRaises(ValueError):
            s.add_knowledge(KnowledgeDoc(title="\u200b", body="checkout"))
        with self.assertRaises(ValueError):
            s.add_artifact(Artifact(name="a.md", content="\u2800",
                                    produced_by="a"))
        with self.assertRaises(ValueError):
            s.record_decision(Decision(
                agent="a", question="q", choice="c", evidence=["\u200b"],
                rejected=[{"option": "o", "reason": "r"}]))
        for bad_agent in ("alice\u115f", "alice\u180b", "alice\u2800",
                          "alice  smith"):
            with self.assertRaises(ValueError):
                s.add_memory(MemoryItem(text="x", source_agent=bad_agent))

    def test_spacing_invisible_variants_are_one_option_and_recall(self):
        s = LocalMemoryStore()
        for bad in (
                dict(choice="approve  now",
                     rejected=[{"option": "approve now", "reason": "r"}],
                     evidence=["e1"]),
                dict(choice="approve\u200bnow",
                     rejected=[{"option": "approvenow", "reason": "r"}],
                     evidence=["e1"]),
                dict(choice="c", evidence=["gateway  timeout",
                                           "gateway timeout"],
                     rejected=[{"option": "o", "reason": "r"}])):
            with self.assertRaises(ValueError):
                s.record_decision(Decision(agent="a", question="q", **bad))
        # Invisible-split shared text still recalls under its visible
        # spelling, and a phrase term matches across whitespace runs.
        s.add_memory(MemoryItem(text="check\u200bout gateway  timeout",
                                source_agent="a", id="m1", shared=True))
        self.assertEqual([m.id for m in s.search_memories(["checkout"])],
                         ["m1"])
        self.assertEqual(
            [m.id for m in s.search_memories(["gateway timeout"])], ["m1"])

    def test_private_use_and_mark_only_content_refused(self):
        # Co (private use) has no glyph and combining marks alone have
        # no base character: both rendered as blank audit content.
        s = LocalMemoryStore()
        for bad_text in ("\ue000\ue001", "\u0301\u0302", "\u093e"):
            with self.assertRaises(ValueError):
                s.add_memory(MemoryItem(text=bad_text, source_agent="a"))
        with self.assertRaises(ValueError):
            s.record_decision(Decision(
                agent="a", question="q", choice="c", evidence=["\ue000"],
                rejected=[{"option": "o", "reason": "r"}]))
        for bad_agent in ("\u0301alice", "alice \u0301", "\u0301"):
            with self.assertRaises(ValueError):
                s.add_memory(MemoryItem(text="x", source_agent=bad_agent))
        # A mark on a base character and real non-Latin names still work.
        s.add_memory(MemoryItem(text="caf\u00e9 checkout", source_agent="jos\u00e9",
                                id="m1", shared=True))
        self.assertEqual([m.id for m in s.search_memories(["checkout"])],
                         ["m1"])

    def test_audit_page_strips_line_separators_and_private_use(self):
        from handoff_ledger.audit import render_audit_html
        page = render_audit_html({"decisions": [{
            "agent": "alice", "question": "q\u2028Choice: forged",
            "choice": "go", "confidence": 0.5,
            "evidence": ["e\ue000vidence"], "rejected": []}]})
        self.assertNotIn("\u2028", page)
        self.assertNotIn("\ue000", page)


class DefaultIgnorableContentTest(unittest.TestCase):
    def test_vs_cgj_cn_variants_are_one_option_and_recall(self):
        # Variation selector / grapheme joiner / unassigned Cn render
        # as nothing: choice differed from rejected only invisibly.
        s = LocalMemoryStore()
        for i, bad_choice in enumerate(
                ("approve\ufe0f", "approve\u034f", "approve\u0378",
                 "approve\u180f", "approve\U00016fe4")):
            with self.assertRaises(ValueError):
                s.record_decision(Decision(
                    agent="a", question="q", choice=bad_choice,
                    evidence=[f"e{i}"],
                    rejected=[{"option": "approve", "reason": "r"}]))
        with self.assertRaises(ValueError):
            s.record_decision(Decision(
                agent="a", question="q", choice="c",
                evidence=["gateway timeout", "gateway timeout\ufe0f"],
                rejected=[{"option": "o", "reason": "r"}]))
        s.add_memory(MemoryItem(text="check\ufe0fout gateway\u0378timeout",
                                source_agent="a", id="m1", shared=True))
        self.assertEqual([m.id for m in s.search_memories(["checkout"])],
                         ["m1"])
        self.assertEqual(
            [m.id for m in s.search_memories(["gatewaytimeout"])], ["m1"])

    def test_ignorable_and_replacement_identity_refused_display_stripped(self):
        s = LocalMemoryStore()
        for bad_agent in ("alice\u180f", "alice\U00016fe4",
                          "alice\ufffc", "alice\ufffd"):
            with self.assertRaises(ValueError):
                s.add_memory(MemoryItem(text="x", source_agent=bad_agent))
        from handoff_ledger.audit import render_audit_html
        page = render_audit_html({"decisions": [{
            "agent": "alice", "question": "q", "choice": "go\ufe0f",
            "confidence": 0.5, "evidence": ["e\u0378vidence"],
            "rejected": []}]})
        self.assertNotIn("\ufe0f", page)
        self.assertNotIn("\u0378", page)


class HangulFillerAndArtifactOrderTest(unittest.TestCase):
    def test_hangul_filler_musical_format_are_one_option_and_recall(self):
        # U+3164/U+FFA0 are Lo fillers and U+1D173-182 musical format
        # Mn: all default-ignorable, all missed by category checks.
        s = LocalMemoryStore()
        for i, bad_choice in enumerate(
                ("approve\u3164", "approve\uffa0", "approve\U0001d182")):
            with self.assertRaises(ValueError):
                s.record_decision(Decision(
                    agent="a", question="q", choice=bad_choice,
                    evidence=[f"e{i}"],
                    rejected=[{"option": "approve", "reason": "r"}]))
        with self.assertRaises(ValueError):
            s.add_memory(MemoryItem(text="\u3164\uffa0", source_agent="a"))
        with self.assertRaises(ValueError):
            s.add_memory(MemoryItem(text="x",
                                    source_agent="alice\U0001d182"))
        s.add_memory(MemoryItem(text="check\u3164out gateway\U0001d173timeout",
                                source_agent="a", id="m1", shared=True))
        self.assertEqual([m.id for m in s.search_memories(["checkout"])],
                         ["m1"])
        self.assertEqual(
            [m.id for m in s.search_memories(["gatewaytimeout"])], ["m1"])
        from handoff_ledger.audit import render_audit_html
        page = render_audit_html({"decisions": [{
            "agent": "alice", "question": "q", "choice": "go\u3164",
            "confidence": 0.5, "evidence": ["e\U0001d182vidence"],
            "rejected": []}]})
        self.assertNotIn("\u3164", page)
        self.assertNotIn("\U0001d182", page)

    def test_artifacts_order_insertion_independent(self):
        orders = []
        for order in (("a2", "a1"), ("a1", "a2")):
            s = LocalMemoryStore()
            for aid in order:
                s.add_artifact(Artifact(id=aid, name=aid, content="c" + aid,
                                        produced_by="alice"))
            orders.append([a.id for a in s.artifacts()])
        self.assertEqual(orders, [["a1", "a2"], ["a1", "a2"]])


class PatternAndRerunTest(unittest.TestCase):
    def test_single_term_memory_not_known_pattern_and_bad_ticket(self):
        # OR-ranked recall: "checkout" redesign note / unrelated "5xx"
        # memory must not classify as known checkout-5xx pattern.
        from handoff_ledger.agents import IntakeAgent
        for text in ("Checkout page redesign shipped, no incidents",
                     "Billing API returned 5xx last week, unrelated"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text=text, source_agent="ops",
                                    shared=True))
            d = IntakeAgent().run(s, "Checkout returns 5xx")
            self.assertTrue(d.choice.startswith("new-pattern"), text)
            self.assertEqual(d.memory_ids_used, [])
        s = LocalMemoryStore()
        for bad in ("", "   ", None, 123):
            with self.assertRaises(ValueError):
                IntakeAgent().run(s, bad)
        self.assertEqual(s.decisions(), [])

    def test_repeated_agents_do_not_duplicate_memory_or_artifact(self):
        from handoff_ledger.agents import (RUNBOOK, ApproverAgent,
                                           InvestigatorAgent)
        from handoff_ledger.models import KnowledgeDoc
        s = LocalMemoryStore()
        for title, body in RUNBOOK:
            s.add_knowledge(KnowledgeDoc(title=title, body=body))
        for _ in range(3):
            InvestigatorAgent().run(s)
        self.assertEqual(
            len(s.search_memories(["checkout"], shared_only=True)), 1)
        for _ in range(2):
            ApproverAgent().run(s)
        self.assertEqual(len(s.artifacts()), 1)

    def test_decisions_chronological_and_enclosing_mark_variant(self):
        s = LocalMemoryStore()
        for i, ts in enumerate((300.0, 100.0, 200.0)):
            s.record_decision(Decision(
                agent="alice", question=f"q{i}", choice=f"c{i}",
                evidence=["e"], rejected=[{"option": "x", "reason": "y"}],
                created_at=ts))
        self.assertEqual([d.created_at for d in s.decisions()],
                         [100.0, 200.0, 300.0])
        # Enclosing keycap variant of the rejected option is the same
        # option; Armenian/Latin mix and emoji-modifier identity refused.
        with self.assertRaises(ValueError):
            s.record_decision(Decision(
                agent="alice", question="q", choice="approve\u20e3",
                evidence=["e"],
                rejected=[{"option": "approve", "reason": "y"}]))
        for bad in ("\u0585lice", "alice\U0001f3fd", "alice\u20dd"):
            with self.assertRaises(ValueError):
                s.add_memory(MemoryItem(text="note", source_agent=bad))


class TicketGateBriefAndSelfEvidenceTest(unittest.TestCase):
    def test_non_checkout_ticket_and_negated_memory(self):
        from handoff_ledger.agents import IntakeAgent
        # Ticket content was never read: billing/password tickets were
        # classified as checkout-5xx patterns (probe).
        for ticket in ("billing invoice typo, no outage",
                       "password reset help", "checkout is slow",
                       # Direct symptom negation (probe 2027-01-01):
                       # negated-verb / "no 5xx" forms classified
                       # known-pattern before the fix.
                       "Checkout is NOT returning 5xx, it is billing",
                       "checkout timeout but no 5xx"):
            d = IntakeAgent().run(LocalMemoryStore(), ticket)
            self.assertTrue(d.choice.startswith("needs-triage"), ticket)
            self.assertEqual(d.memory_ids_used, [])
        # A retracted pattern memory contains both terms but must not
        # trigger known-pattern.
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(
            text="Checkout 5xx was ruled out; do not use as pattern.",
            source_agent="ops", tags=["checkout", "5xx"], shared=True))
        d = IntakeAgent().run(s, "Checkout returns 5xx")
        self.assertTrue(d.choice.startswith("new-pattern"))
        self.assertEqual(d.memory_ids_used, [])

    def test_brief_lists_all_shared_and_approver_not_self_citing(self):
        from handoff_ledger.agents import ApproverAgent, SecondShiftAgent
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(
            text="Refund precedent: approve duplicate charges.",
            source_agent="refund-intake", tags=["refund"], shared=True))
        s.add_memory(MemoryItem(text="private note", source_agent="ops"))
        brief = SecondShiftAgent().brief(s)
        self.assertIn("Shared memories available to next shift: 1", brief)
        self.assertIn("Refund precedent", brief)
        self.assertNotIn("private note", brief)
        # Re-running approver must not cite its own prior approval.
        s2 = LocalMemoryStore()
        ApproverAgent().run(s2)
        d = ApproverAgent().run(s2)
        self.assertEqual(d.evidence,
                         ["no prior decisions in shared context"])


class AgentHonestyGateTest(unittest.TestCase):
    def test_no_unconditional_approval_or_root_cause(self):
        from handoff_ledger.agents import (RUNBOOK, ApproverAgent,
                                           IntakeAgent, InvestigatorAgent)
        from handoff_ledger.models import KnowledgeDoc
        # Empty store: approver must not approve or post status.
        s = LocalMemoryStore()
        d = ApproverAgent().run(s)
        self.assertTrue(d.choice.startswith("not approved"))
        self.assertEqual(s.artifacts(), [])
        # Needs-triage intake is not a root cause to approve.
        s = LocalMemoryStore()
        IntakeAgent().run(s, "billing question")
        self.assertTrue(ApproverAgent().run(s).choice
                        .startswith("not approved"))
        # No runbook: investigator abstains, learns nothing shared,
        # and approver still cannot approve off the abstention.
        s = LocalMemoryStore()
        d = InvestigatorAgent().run(s)
        self.assertTrue(d.choice.startswith("insufficient evidence"))
        self.assertLess(d.confidence, 0.5)
        self.assertEqual(s.shared_memories(), [])
        self.assertTrue(ApproverAgent().run(s).choice
                        .startswith("not approved"))
        # With runbook the full chain still approves.
        s = LocalMemoryStore()
        for title, body in RUNBOOK:
            s.add_knowledge(KnowledgeDoc(title=title, body=body))
        InvestigatorAgent().run(s)
        self.assertTrue(ApproverAgent().run(s).choice
                        .startswith("approved"))

    def test_negated_and_substring_tickets_not_known_pattern(self):
        from handoff_ledger.agents import IntakeAgent
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(
            text="Checkout 5xx after deploy = gateway timeout.",
            source_agent="ops", tags=["checkout", "5xx"], shared=True))
        for ticket in ("checkout 5xx ruled out, actually DNS",
                       "no checkout 5xx errors anymore",
                       "checkout returned 500 not 5xx",
                       "precheckout page shows 15xx code",
                       "checkout5xx"):
            d = IntakeAgent().run(s, ticket)
            self.assertTrue(d.choice.startswith("needs-triage"), ticket)
        d = IntakeAgent().run(s, "Checkout returns 5xx again")
        self.assertTrue(d.choice.startswith("known-pattern"))
        # False-alarm memory must not trigger known-pattern either.
        s2 = LocalMemoryStore()
        s2.add_memory(MemoryItem(
            text="Checkout 5xx false alarm, monitoring glitch.",
            source_agent="ops", tags=["checkout", "5xx"], shared=True))
        d = IntakeAgent().run(s2, "Checkout returns 5xx")
        self.assertTrue(d.choice.startswith("new-pattern"))


class ApproverFreshnessTest(unittest.TestCase):
    def test_stale_or_arbitrary_investigator_decision_not_approved(self):
        from handoff_ledger.agents import (ApproverAgent, IntakeAgent,
                                           InvestigatorAgent)
        from handoff_ledger.models import Decision, KnowledgeDoc
        def inv(choice, conf):
            return Decision(agent="investigator", question="q",
                            choice=choice, evidence=["e"],
                            rejected=[{"option": "x", "reason": "y"}],
                            confidence=conf)
        # Root cause superseded by later abstention: no approval.
        s = LocalMemoryStore()
        s.record_decision(inv("payment gateway timeout 2s causing "
                              "cascading retries", 0.85))
        s.record_decision(inv("insufficient evidence: no runbook hit, "
                              "escalate", 0.3))
        self.assertTrue(ApproverAgent().run(s).choice
                        .startswith("not approved"))
        self.assertEqual(s.artifacts(), [])
        # Arbitrary / low-confidence investigator choice: no approval.
        for choice, conf in (("banana", 0.1),
                             ("payment gateway timeout maybe", 0.4)):
            s = LocalMemoryStore()
            s.record_decision(inv(choice, conf))
            self.assertTrue(ApproverAgent().run(s).choice
                            .startswith("not approved"), choice)
        # Doc mentioning checkout+timeout without gateway guidance
        # must not assert the gateway root cause or learn shared.
        s = LocalMemoryStore()
        s.add_knowledge(KnowledgeDoc(
            title="Checkout timeout marketing page",
            body="checkout timeout is a phrase in a blog post"))
        d = InvestigatorAgent().run(s)
        self.assertTrue(d.choice.startswith("insufficient evidence"))
        self.assertEqual(s.shared_memories(), [])
        # Failed-fix memory must not classify as known pattern.
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(
            text="checkout 5xx fix failed, escalate immediately, "
                 "do not reuse", source_agent="ops",
            tags=["checkout", "5xx"], shared=True))
        d = IntakeAgent().run(s, "checkout 5xx again")
        self.assertTrue(d.choice.startswith("new-pattern"))


class NegatedRootCauseAndCliTest(unittest.TestCase):
    def test_negated_root_cause_never_approved_or_learned(self):
        from handoff_ledger.agents import (ApproverAgent, IntakeAgent,
                                           InvestigatorAgent)
        from handoff_ledger.models import KnowledgeDoc
        # Investigator choice retracting the root cause must not approve.
        s = LocalMemoryStore()
        s.record_decision(Decision(
            agent="investigator", question="q",
            choice="payment gateway timeout was ruled out, "
                   "not the cause",
            evidence=["e"], rejected=[{"option": "x", "reason": "y"}],
            confidence=0.9))
        self.assertTrue(ApproverAgent().run(s).choice
                        .startswith("not approved"))
        self.assertEqual(s.artifacts(), [])
        # Runbook-shaped doc denying the cause must not assert/learn it.
        s = LocalMemoryStore()
        s.add_knowledge(KnowledgeDoc(
            title="checkout gateway timeout review",
            body="checkout gateway timeout is not the cause; "
                 "the database is."))
        d = InvestigatorAgent().run(s)
        self.assertTrue(d.choice.startswith("insufficient evidence"))
        self.assertEqual(s.shared_memories(), [])
        # Same denial as shared memory must not classify known-pattern.
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(
            text="checkout 5xx gateway timeout is not the cause anymore",
            source_agent="ops", shared=True))
        self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                        .choice.startswith("new-pattern"))

    def test_cli_rejects_unknown_or_conflicting_flags(self):
        import contextlib
        import io
        from handoff_ledger import cli
        for argv in (["cli", "--bogus"], ["cli", "--json", "--html"],
                     ["cli", "--json", "--json"]):
            old = sys.argv
            sys.argv = argv
            try:
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(cli.main(), 2, argv)
            finally:
                sys.argv = old


class NegationSurfaceNormTest(unittest.TestCase):
    def test_negation_variants_and_double_negation(self):
        from handoff_ledger.agents import (ApproverAgent, IntakeAgent,
                                           InvestigatorAgent)
        from handoff_ledger.models import KnowledgeDoc
        # Invisible/whitespace/underscore/contraction variants of a
        # retraction must not classify known-pattern (probe).
        for txt in ("checkout 5xx was ruled\u200b out",
                    "checkout 5xx was ruled  out",
                    "checkout 5xx was ruled\nout",
                    "checkout 5xx was ruled_out",
                    "checkout 5xx pattern, don't use it",
                    "checkout 5xx isn't the cause, gateway fine"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text=txt, source_agent="ops",
                                    tags=["checkout", "5xx"],
                                    shared=True))
            self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                            .choice.startswith("new-pattern"), txt)
        # Negation carried only by a tag counts too.
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(
            text="checkout 5xx pattern confirmed", source_agent="ops",
            tags=["checkout", "5xx", "false alarm"], shared=True))
        self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                        .choice.startswith("new-pattern"))
        # Double negation affirms: real pattern must not be suppressed.
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(
            text="checkout 5xx was NOT ruled out; gateway timeout",
            source_agent="ops", tags=["checkout", "5xx"], shared=True))
        self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                        .choice.startswith("known-pattern"))
        # "No longer ruled out" affirms the same way (probe
        # 2027-01-01 19:14): the retraction itself was withdrawn,
        # so the pattern must not be suppressed; but "no longer
        # valid" still negates.
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(
            text="checkout 5xx gateway timeout is no longer ruled out",
            source_agent="ops", tags=["checkout", "5xx"], shared=True))
        self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                        .choice.startswith("known-pattern"))
        # Punctuation-split double negation affirms too (probe
        # 2027-01-01 19:18): "no longer ruled/out" / "not ruled/out"
        # hit the strong-phrase pre-pass in _negated_about, which
        # lacked the affirmed-span removal _negated already had.
        for txt in ("checkout 5xx gateway timeout is no longer ruled/out",
                    "checkout 5xx gateway timeout is not ruled/out",
                    "checkout 5xx gateway timeout is no longer false\u2014alarm"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text=txt, source_agent="ops",
                                    tags=["checkout", "5xx"], shared=True))
            self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                            .choice.startswith("known-pattern"), txt)
        # Auxiliary/adverb between "not" and the affirmed phrase
        # affirms too (probe 2027-01-01 19:22): "has not been /
        # not yet / not at all ruled out" suppressed a real pattern.
        for txt in ("checkout 5xx gateway timeout has not been ruled out",
                    "checkout 5xx gateway timeout is not yet ruled out",
                    "checkout 5xx gateway timeout is not at all ruled out",
                    "checkout 5xx gateway timeout has not been ruled/out"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text=txt, source_agent="ops",
                                    tags=["checkout", "5xx"], shared=True))
            self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                            .choice.startswith("known-pattern"), txt)
        # Genuine punctuation-split retraction still negates.
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(
            text="checkout 5xx gateway timeout is ruled/out",
            source_agent="ops", tags=["checkout", "5xx"], shared=True))
        self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                        .choice.startswith("new-pattern"))
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(
            text="checkout 5xx gateway timeout pattern no longer valid",
            source_agent="ops", tags=["checkout", "5xx"], shared=True))
        self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                        .choice.startswith("new-pattern"))
        # Invisible-split terms read as the words they render as.
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(text="check\u200bout 5xx pattern",
                                source_agent="ops", shared=True))
        self.assertTrue(IntakeAgent().run(s, "check\u200bout 5xx again")
                        .choice.startswith("known-pattern"))
        # Same evasion against investigator learning / approver gate.
        s = LocalMemoryStore()
        s.add_knowledge(KnowledgeDoc(
            title="doc",
            body="checkout gateway timeout is not\u200b the cause"))
        self.assertTrue(InvestigatorAgent().run(s).choice
                        .startswith("insufficient evidence"))
        s = LocalMemoryStore()
        s.record_decision(Decision(
            agent="investigator", question="q",
            choice="payment gateway timeout: ruled\u200b out",
            evidence=["e"], rejected=[{"option": "x", "reason": "y"}],
            confidence=0.9))
        self.assertTrue(ApproverAgent().run(s).choice
                        .startswith("not approved"))


class RetractionVetoTest(unittest.TestCase):
    def test_later_shared_retraction_vetoes_known_and_approval(self):
        from handoff_ledger.agents import (RUNBOOK, ApproverAgent,
                                           IntakeAgent, InvestigatorAgent)
        from handoff_ledger.models import KnowledgeDoc
        s = LocalMemoryStore()
        for title, body in RUNBOOK:
            s.add_knowledge(KnowledgeDoc(title=title, body=body))
        IntakeAgent().run(s, "checkout 5xx")
        InvestigatorAgent().run(s)
        self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                        .choice.startswith("known-pattern"))
        m = MemoryItem(
            text="Update: checkout 5xx gateway timeout ruled out, "
                 "do not use prior precedent",
            source_agent="investigator", tags=["checkout", "5xx"])
        s.add_memory(m)
        s.promote_memory(m.id)
        # Stale positive memory / root cause must not outvote the
        # newer shared retraction (probe: both still fired).
        self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                        .choice.startswith("new-pattern"))
        self.assertTrue(ApproverAgent().run(s).choice
                        .startswith("not approved"))
        self.assertEqual(s.artifacts(), [])

    def test_unrelated_clause_negation_does_not_suppress(self):
        from handoff_ledger.agents import IntakeAgent
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(
            text="Checkout 5xx gateway timeout confirmed. "
                 "Unrelated billing banner also shown.",
            source_agent="ops", tags=["checkout", "5xx"], shared=True))
        self.assertTrue(IntakeAgent().run(
            s, "checkout 5xx again. Unrelated billing banner too.")
            .choice.startswith("known-pattern"))


class InvestigatorRetractionAndNegationVocabTest(unittest.TestCase):
    def test_investigator_does_not_resurrect_retracted_cause(self):
        from handoff_ledger.agents import (RUNBOOK, ApproverAgent,
                                           InvestigatorAgent)
        from handoff_ledger.models import KnowledgeDoc
        s = LocalMemoryStore()
        for title, body in RUNBOOK:
            s.add_knowledge(KnowledgeDoc(title=title, body=body))
        m = MemoryItem(
            text="checkout 5xx gateway timeout ruled out, do not use",
            source_agent="ops", tags=["checkout", "5xx"], shared=True)
        s.add_memory(m)
        d = InvestigatorAgent().run(s)
        # Probe: asserted 0.85 and promoted a fresh positive memory,
        # after which the approver approved the withdrawn cause.
        self.assertTrue(d.choice.startswith("insufficient evidence"))
        self.assertEqual(len(s.shared_memories()), 1)
        self.assertTrue(ApproverAgent().run(s).choice
                        .startswith("not approved"))

    def test_negation_vocabulary_and_tie_and_capital_root(self):
        from handoff_ledger.agents import ApproverAgent, IntakeAgent
        from handoff_ledger.models import Decision
        for text in ("checkout 5xx pattern withdrawn",
                     "checkout 5xx pattern is obsolete, do not apply",
                     "checkout 5xx never happened, debunked",
                     "checkout 5xx pattern does not apply anymore"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text=text, source_agent="ops",
                                    tags=["checkout", "5xx"],
                                    shared=True, created_at=1000.0))
            self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                            .choice.startswith("new-pattern"), text)
        # Equal-timestamp retraction wins over the stale positive.
        s = LocalMemoryStore()
        for text in ("checkout 5xx gateway timeout known",
                     "checkout 5xx gateway timeout ruled out"):
            s.add_memory(MemoryItem(text=text, source_agent="ops",
                                    tags=["checkout", "5xx"],
                                    shared=True, created_at=1000.0))
        self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                        .choice.startswith("new-pattern"))
        # Capitalised root-cause claim approves identically; an
        # unbounded ticket is refused before it lands in the audit.
        s = LocalMemoryStore()
        s.record_decision(Decision(
            agent="investigator", question="Root cause?",
            choice="Payment gateway timeout 2s", evidence=["runbook"],
            rejected=[{"option": "rollback", "reason": "x"}],
            confidence=0.9))
        self.assertTrue(ApproverAgent().run(s).choice
                        .startswith("approved"))
        with self.assertRaises(ValueError):
            IntakeAgent().run(s, "checkout 5xx " + "x" * 20000)


class ExcludedCauseAndFieldCapsTest(unittest.TestCase):
    def test_excluded_refuted_cause_never_asserts_or_approves(self):
        from handoff_ledger.agents import (ApproverAgent, IntakeAgent,
                                           InvestigatorAgent)
        from handoff_ledger.models import KnowledgeDoc
        for text in ("checkout 5xx gateway timeout excluded as cause",
                     "checkout 5xx root cause refuted: gateway timeout",
                     "checkout 5xx gateway timeout disproven",
                     "checkout 5xx was a misdiagnosis, gateway timeout",
                     "checkout 5xx pattern is incorrect, gateway timeout"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text=text, source_agent="ops",
                                    tags=["checkout", "5xx"], shared=True))
            self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                            .choice.startswith("new-pattern"), text)
        for body in ("checkout gateway timeout excluded as cause",
                     "checkout gateway timeout refuted"):
            s = LocalMemoryStore()
            s.add_knowledge(KnowledgeDoc(title="rb", body=body))
            d = InvestigatorAgent().run(s)
            self.assertTrue(d.choice.startswith("insufficient evidence"))
            self.assertEqual(s.shared_memories(), [])
        s = LocalMemoryStore()
        s.record_decision(Decision(
            agent="investigator", question="q",
            choice="payment gateway timeout excluded as cause",
            evidence=["e"], rejected=[{"option": "x", "reason": "y"}],
            confidence=0.9))
        self.assertTrue(ApproverAgent().run(s).choice
                        .startswith("not approved"))
        # Ticket-side symptom negation is not a checkout ticket.
        for ticket in ("This is not checkout, billing API returns 5xx",
                       "No checkout issue; search returns 5xx",
                       "Checkout is fine, billing 5xx errors",
                       "Not a checkout 5xx, it is billing"):
            s = LocalMemoryStore()
            self.assertTrue(IntakeAgent().run(s, ticket)
                            .choice.startswith("needs-triage"), ticket)

    def test_oversized_fields_and_counts_refused(self):
        s = LocalMemoryStore()
        with self.assertRaises(ValueError):
            s.add_memory(MemoryItem(text="x" * 10001, source_agent="a",
                                    shared=True))
        with self.assertRaises(ValueError):
            s.add_memory(MemoryItem(text="ok", source_agent="a",
                                    tags=["t"] * 101, shared=True))
        with self.assertRaises(ValueError):
            s.record_decision(Decision(
                agent="a", question="q" * 10001, choice="c",
                evidence=["e"], rejected=[{"option": "x", "reason": "y"}],
                confidence=0.5))
        with self.assertRaises(ValueError):
            s.record_decision(Decision(
                agent="a", question="q", choice="c",
                evidence=[f"e{i}" for i in range(101)],
                rejected=[{"option": "x", "reason": "y"}],
                confidence=0.5))
        # Many matching shared memories must not crash intake on the
        # evidence cap: cited evidence is capped, count stays exact.
        from handoff_ledger.agents import IntakeAgent
        for i in range(150):
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway timeout note {i}",
                source_agent="ops", tags=["checkout", "5xx"], shared=True))
        d = IntakeAgent().run(s, "checkout 5xx again")
        self.assertTrue(d.choice.startswith("known-pattern"))
        self.assertIn("shared memories matched: 150", d.evidence[0])
        self.assertLessEqual(len(d.evidence), 21)


class NegationVocabularyScopeTest(unittest.TestCase):
    def test_irrelevant_false_positive_cause_never_asserts(self):
        # Probe: these retraction wordings still classified
        # known-pattern / asserted root cause at 0.85.
        from handoff_ledger.agents import (ApproverAgent, IntakeAgent,
                                           InvestigatorAgent)
        from handoff_ledger.models import KnowledgeDoc
        for text in (
                "checkout 5xx gateway timeout pattern is irrelevant now",
                "checkout 5xx gateway timeout dismissed as false positive",
                "checkout 5xx gateway timeout pattern invalidated",
                "checkout 5xx gateway timeout not reproducible",
                "checkout 5xx gateway timeout was a red herring",
                "checkout 5xx gateway timeout pattern is a myth"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text=text, source_agent="ops",
                                    tags=["checkout", "5xx"], shared=True))
            self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                            .choice.startswith("new-pattern"), text)
        for body in ("checkout gateway timeout is a red herring",
                     "checkout gateway timeout false positive in monitoring"):
            s = LocalMemoryStore()
            s.add_knowledge(KnowledgeDoc(title="rb", body=body))
            d = InvestigatorAgent().run(s)
            self.assertTrue(d.choice.startswith("insufficient evidence"))
            self.assertEqual(s.shared_memories(), [])
        # Double negation still affirms; unrelated clause does not
        # block approval, strong later-clause retraction does.
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(
            text="checkout 5xx gateway timeout is not a false positive",
            source_agent="ops", tags=["checkout", "5xx"], shared=True))
        self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                        .choice.startswith("known-pattern"))
        for choice, approved in (
                ("payment gateway timeout confirmed. "
                 "Unrelated billing banner also shown", True),
                ("payment gateway timeout, but ruled out", False)):
            s = LocalMemoryStore()
            s.record_decision(Decision(
                agent="investigator", question="q", choice=choice,
                evidence=["e"], rejected=[{"option": "x", "reason": "y"}],
                confidence=0.9))
            self.assertEqual(ApproverAgent().run(s).choice
                             .startswith("approved"), approved, choice)


class SpuriousNegationAndFullwidthTest(unittest.TestCase):
    def test_spurious_family_negation_and_double_negation(self):
        # Probe: spurious/phantom/not-real family memories still
        # classified known-pattern; affirming "spurious retries"
        # and double negation must not be suppressed.
        from handoff_ledger.agents import IntakeAgent
        for text in (
                "checkout 5xx was spurious",
                "checkout 5xx was a phantom alert",
                "checkout 5xx was not real",
                "checkout 5xx never existed",
                "checkout 5xx proven false",
                "checkout 5xx was a false claim",
                "checkout 5xx was hallucinated",
                "checkout 5xx is bogus",
                "checkout 5xx did not happen",
                "checkout 5xx never occurred",
                "checkout 5xx was fabricated",
                "checkout 5xx confirmed. It was spurious"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text=text, source_agent="ops",
                                    tags=["checkout", "5xx"], shared=True))
            self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                            .choice.startswith("new-pattern"), text)
        for text in (
                "checkout 5xx spurious retries from gateway confirmed",
                "checkout 5xx was not spurious, gateway timeout real",
                "checkout 5xx is not a false claim"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text=text, source_agent="ops",
                                    tags=["checkout", "5xx"], shared=True))
            self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                            .choice.startswith("known-pattern"), text)

    def test_fullwidth_ticket_and_memory_classify_and_recall(self):
        # Probe: fullwidth ticket triaged and fullwidth shared
        # memory never recalled, though both read as checkout 5xx.
        from handoff_ledger.agents import IntakeAgent
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(text="checkout 5xx confirmed",
                                source_agent="ops",
                                tags=["checkout", "5xx"], shared=True))
        self.assertTrue(IntakeAgent().run(
            s, "ｃｈｅｃｋｏｕｔ ５ｘｘ down")
            .choice.startswith("known-pattern"))
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(text="ｃｈｅｃｋｏｕｔ ５ｘｘ confirmed",
                                source_agent="ops", tags=[],
                                shared=True))
        self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                        .choice.startswith("known-pattern"))


class HypothesisRejectedNegationTest(unittest.TestCase):
    def test_rejected_hypothesis_family_and_approver_word_boundary(self):
        # Probe: hypothesis-rejected/evidence-contradicts/unfounded
        # family memories classified known-pattern, root causes so
        # qualified approved, and "timeouts are fine" prefix-matched.
        from handoff_ledger.agents import ApproverAgent, IntakeAgent
        for text in (
                "checkout 5xx gateway timeout: hypothesis rejected",
                "checkout 5xx pattern is unfounded and baseless",
                "checkout 5xx claim not supported by evidence",
                "checkout 5xx evidence contradicts gateway theory",
                "checkout 5xx was a mistaken diagnosis",
                "checkout 5xx not confirmed, unconfirmed report",
                "checkout 5xx could not reproduce in staging",
                "checkout 5xx pattern proved wrong",
                "checkout 5xx groundless alert",
                "checkout 5xx confirmed. Hypothesis rejected"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text=text, source_agent="ops",
                                    tags=["checkout", "5xx"], shared=True))
            self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                            .choice.startswith("new-pattern"), text)
        for text in (
                "checkout 5xx gateway timeout confirmed, "
                "not a mistaken diagnosis",
                "checkout 5xx was not unfounded, gateway timeout real"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text=text, source_agent="ops",
                                    tags=["checkout", "5xx"], shared=True))
            self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                            .choice.startswith("known-pattern"), text)
        for choice, approved in (
                ("payment gateway timeouts are fine, billing is "
                 "the cause", False),
                ("payment gateway timeout setting is correct, "
                 "do not change it", False),
                ("payment gateway timeout hypothesis rejected "
                 "by data", False),
                ("payment gateway timeout 2s causing cascading "
                 "retries", True)):
            s = LocalMemoryStore()
            s.record_decision(Decision(
                agent="investigator", question="q", choice=choice,
                evidence=["e"],
                rejected=[{"option": "x", "reason": "y"}],
                confidence=0.9))
            self.assertEqual(ApproverAgent().run(s).choice
                             .startswith("approved"), approved, choice)


class DiscreditedNegationTest(unittest.TestCase):
    def test_discredited_family_and_double_negation(self):
        # Probe: discredited/unsubstantiated/overturned/exonerated
        # family memories classified known-pattern.
        from handoff_ledger.agents import IntakeAgent
        for text in (
                "checkout 5xx gateway theory discredited",
                "checkout 5xx claim unsubstantiated",
                "checkout 5xx pattern unsupported by data",
                "checkout 5xx gateway was wrongly blamed",
                "checkout 5xx gateway not to blame",
                "checkout 5xx gateway exonerated",
                "checkout 5xx diagnosis walked back",
                "checkout 5xx turned out false",
                "checkout 5xx no basis for gateway theory",
                "checkout 5xx lacking evidence for gateway",
                "checkout 5xx claim overturned on review",
                "checkout 5xx misattributed to gateway",
                "checkout 5xx erroneous diagnosis",
                "checkout 5xx confirmed. Theory discredited"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text=text, source_agent="ops",
                                    tags=["checkout", "5xx"], shared=True))
            self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                            .choice.startswith("new-pattern"), text)
        for text in (
                "checkout 5xx gateway timeout confirmed, "
                "not discredited",
                "checkout 5xx unsupported retries caused gateway "
                "timeout, pattern confirmed"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text=text, source_agent="ops",
                                    tags=["checkout", "5xx"], shared=True))
            self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                            .choice.startswith("known-pattern"), text)

    def test_false_lead_family_and_double_negation(self):
        # Probe: false lead/dead end/vindicated/coincidence family
        # memories classified known-pattern.
        from handoff_ledger.agents import IntakeAgent
        for text in (
                "checkout 5xx gateway timeout was a false lead",
                "checkout 5xx gateway timeout is a dead end",
                "checkout 5xx gateway timeout was not the culprit",
                "checkout 5xx gateway timeout has been vindicated",
                "checkout 5xx gateway timeout theory does not hold up",
                "checkout 5xx gateway timeout was pure coincidence",
                "checkout 5xx gateway timeout is in the clear",
                "checkout 5xx gateway timeout was scapegoated",
                "checkout 5xx gateway timeout no link found",
                "checkout 5xx gateway timeout attributed to noise",
                "checkout 5xx gateway timeout is innocent",
                "checkout 5xx gateway timeout acquitted",
                "checkout 5xx gateway timeout wild goose chase",
                "checkout 5xx gateway timeout is a blind alley",
                "checkout 5xx gateway timeout falls apart",
                "checkout 5xx confirmed. It was a false lead"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text=text, source_agent="ops",
                                    tags=["checkout", "5xx"], shared=True))
            self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                            .choice.startswith("new-pattern"), text)
        for text in (
                "checkout 5xx gateway timeout confirmed, "
                "not a false lead",
                "checkout 5xx gateway timeout confirmed, "
                "not coincidence"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text=text, source_agent="ops",
                                    tags=["checkout", "5xx"], shared=True))
            self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                            .choice.startswith("known-pattern"), text)


class CapCompositionAndNormAlignmentTest(unittest.TestCase):
    def test_fields_at_store_cap_do_not_crash_agents(self):
        # Probe: a 10,000-char ticket / knowledge title / prior
        # choice is legal at the store cap, but agent prefixes
        # ("knowledge: ", "agent: ", ticket repr) pushed the
        # generated question/evidence past the same cap and
        # record_decision crashed the run.
        from handoff_ledger.agents import (ApproverAgent, IntakeAgent,
                                           InvestigatorAgent)
        from handoff_ledger.models import KnowledgeDoc
        s = LocalMemoryStore()
        d = IntakeAgent().run(s, "checkout 5xx " + "x" * 9987)
        self.assertTrue(d.choice.startswith("new-pattern"))
        self.assertLessEqual(len(d.question), 10000)
        s = LocalMemoryStore()
        d = IntakeAgent().run(s, "billing " + "x" * 9992)
        self.assertTrue(d.choice.startswith("needs-triage"))
        s = LocalMemoryStore()
        s.add_knowledge(KnowledgeDoc(
            title="checkout gateway timeout " + "x" * 9975,
            body="checkout gateway timeout body", id="k1"))
        d = InvestigatorAgent().run(s)
        self.assertIn("payment gateway timeout", d.choice)
        self.assertTrue(all(len(e) <= 10000 for e in d.evidence))
        s = LocalMemoryStore()
        s.record_decision(Decision(
            agent="investigator", question="q?",
            choice="payment gateway timeout " + "x" * 9974,
            evidence=["e"], rejected=[{"option": "r", "reason": "x"}],
            confidence=0.85, id="d1"))
        d = ApproverAgent().run(s)
        self.assertTrue(d.choice.startswith("approved"))
        with self.assertRaises(ValueError):
            IntakeAgent().run(LocalMemoryStore(), "checkout 5xx \ud800")

    def test_fullwidth_ascii_duplicate_evidence_dedupes(self):
        # Probe: _unique_evidence used NFC while the store dedupes
        # evidence under NFKC, so ASCII + fullwidth copies of one
        # shared memory crashed intake as duplicate evidence.
        from handoff_ledger.agents import IntakeAgent
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(
            text="checkout 5xx gateway timeout pattern",
            source_agent="a", shared=True, id="m1"))
        s.add_memory(MemoryItem(
            text="ｃｈｅｃｋｏｕｔ ５ｘｘ ｇａｔｅｗａｙ "
                 "ｔｉｍｅｏｕｔ ｐａｔｔｅｒｎ",
            source_agent="b", shared=True, id="m2"))
        d = IntakeAgent().run(s, "checkout 5xx now")
        self.assertTrue(d.choice.startswith("known-pattern"))

    def test_query_terms_bounded(self):
        # Probe: 200k query terms took ~4s against one memory.
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(text="checkout 5xx", source_agent="a",
                                shared=True, id="m1"))
        with self.assertRaises(ValueError):
            s.search_memories(["zz"] * 1001, shared_only=True)
        with self.assertRaises(ValueError):
            s.search_memories(["x" * 10001], shared_only=True)
        self.assertEqual(len(s.search_memories(
            ["checkout"], shared_only=True)), 1)


class ApproverEvidenceAndReaffirmationTest(unittest.TestCase):
    def _seed_root(self, s, created_at=100.0):
        s.record_decision(Decision(
            agent="investigator", question="Root cause?",
            choice="payment gateway timeout 2s causing retries",
            evidence=["runbook"], rejected=[{"option": "rollback",
                                             "reason": "loses fix"}],
            confidence=0.85, id="root1", created_at=created_at))

    def test_buried_root_cause_is_cited_in_evidence(self):
        # Probe: root cause buried under 25 later notes still
        # approved, but evidence cited only the last 20 notes and
        # never the decision the approval rests on.
        from handoff_ledger.agents import ApproverAgent
        s = LocalMemoryStore()
        self._seed_root(s)
        for i in range(25):
            s.record_decision(Decision(
                agent="intake", question=f"q{i}?", choice=f"note {i}",
                evidence=[f"e{i}"],
                rejected=[{"option": "x", "reason": "y"}],
                confidence=0.5, id=f"n{i}", created_at=200.0 + i))
        d = ApproverAgent().run(s)
        self.assertTrue(d.choice.startswith("approved"))
        self.assertTrue(any("gateway timeout" in e
                            for e in d.evidence))
        self.assertLessEqual(len(d.evidence), 20)

    def test_reaffirmation_after_retraction_restores_approval(self):
        # Probe: retraction then newer positive reaffirmation
        # restored intake known-pattern, but approver vetoed
        # forever on the stale retraction.
        from handoff_ledger.agents import ApproverAgent
        s = LocalMemoryStore()
        self._seed_root(s)
        s.add_memory(MemoryItem(
            text="checkout 5xx gateway timeout ruled out, do not use",
            source_agent="ops", tags=["checkout", "5xx"], shared=True,
            id="ret1", created_at=200.0))
        self.assertTrue(ApproverAgent().run(s).choice
                        .startswith("not approved"))
        s.add_memory(MemoryItem(
            text="checkout 5xx gateway timeout confirmed again",
            source_agent="ops", tags=["checkout", "5xx"], shared=True,
            id="pos1", created_at=300.0))
        self.assertTrue(ApproverAgent().run(s).choice
                        .startswith("approved"))


class SmokingGunNegationTest(unittest.TestCase):
    def test_smoking_gun_family_and_double_negation(self):
        # Probe: no-smoking-gun/theory-collapsed/wrong-tree family
        # memories classified known-pattern.
        from handoff_ledger.agents import IntakeAgent
        for text in (
                "checkout 5xx no smoking gun for gateway timeout",
                "checkout 5xx gateway theory collapsed",
                "checkout 5xx hypothesis failed testing",
                "checkout 5xx prediction failed on gateway timeout",
                "checkout 5xx gateway lead did not pan out",
                "checkout 5xx barking up the wrong tree on gateway",
                "checkout 5xx gateway timeout was a false trail",
                "checkout 5xx evidence points elsewhere",
                "checkout 5xx gateway not guilty",
                "checkout 5xx gateway cleared of the timeout",
                "checkout 5xx gateway timeout was a misleading lead",
                "checkout 5xx gateway timeout was a bum steer",
                "checkout 5xx gateway timeout smoke without fire",
                "checkout 5xx gateway exoneration complete",
                "checkout 5xx gateway theory abandoned",
                "checkout 5xx charges dropped against gateway",
                "checkout 5xx unsupported claim about gateway",
                "checkout 5xx confirmed. No smoking gun"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text=text, source_agent="ops",
                                    tags=["checkout", "5xx"], shared=True))
            self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                            .choice.startswith("new-pattern"), text)
        for text in (
                "checkout 5xx gateway timeout confirmed, "
                "not a false trail",
                "checkout 5xx cache cleared and gateway timeout "
                "confirmed as cause"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text=text, source_agent="ops",
                                    tags=["checkout", "5xx"], shared=True))
            self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                            .choice.startswith("known-pattern"), text)


class MirageNegationTest(unittest.TestCase):
    def test_mirage_family_and_double_negation(self):
        # Probe: mirage/hoax/cause-unknown family memories
        # classified known-pattern (50+ phrases).
        from handoff_ledger.agents import IntakeAgent
        for text in (
                "checkout 5xx gateway timeout pattern is a mirage",
                "checkout 5xx gateway pattern is an illusion",
                "checkout 5xx gateway pattern is an urban legend",
                "checkout 5xx gateway pattern is a hoax",
                "checkout 5xx gateway pattern is fake news",
                "checkout 5xx gateway pattern was made up",
                "checkout 5xx gateway pattern is imaginary",
                "checkout 5xx gateway pattern is fictitious",
                "checkout 5xx gateway pattern is nonexistent",
                "checkout 5xx gateway pattern does not exist",
                "checkout 5xx no such pattern for gateway timeout",
                "checkout 5xx gateway theory does not hold water",
                "checkout 5xx gateway story doesn't add up",
                "checkout 5xx evidence is thin for gateway timeout",
                "checkout 5xx evidence is inconclusive on gateway",
                "checkout 5xx only anecdotal gateway timeout reports",
                "checkout 5xx gateway timeout is not the real cause",
                "checkout 5xx real cause lies elsewhere, not gateway",
                "checkout 5xx gateway is blameless for the timeout",
                "checkout 5xx gateway is off the hook",
                "checkout 5xx gateway theory is dead",
                "checkout 5xx gateway pattern is a placebo",
                "checkout 5xx gateway had nothing to do with it",
                "checkout 5xx gateway played no role in checkout",
                "checkout 5xx gateway was not involved in checkout",
                "checkout 5xx no connection to the gateway timeout",
                "checkout 5xx timeout had no effect on checkout",
                "checkout 5xx changing the timeout did nothing",
                "checkout 5xx root cause remains unknown, gateway named",
                "checkout 5xx cause undetermined, gateway timeout named",
                "checkout 5xx jury is still out on gateway timeout",
                "checkout 5xx gateway pattern remains unproven",
                "checkout 5xx gateway theory fails to explain errors",
                "checkout 5xx confirmed. It is a mirage"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text=text, source_agent="ops",
                                    tags=["checkout", "5xx"], shared=True))
            self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                            .choice.startswith("new-pattern"), text)
        for text in (
                "checkout 5xx gateway timeout confirmed, "
                "not a mirage",
                "checkout 5xx dead gateway timeout confirmed "
                "as cause"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text=text, source_agent="ops",
                                    tags=["checkout", "5xx"], shared=True))
            self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                            .choice.startswith("known-pattern"), text)


class IdentityLookalikePortTest(unittest.TestCase):
    def test_letter_lookalike_identity_rejected(self):
        # Probe: small-capital/IPA/letterlike/enclosed/regional/
        # squared/typographic-punctuation/zalgo spellings minted a
        # second owner identity beside "alice" (SealedCap bidder
        # check had these families; identity check never got them).
        for bad in ("\u1d00lice", "\u0251lice", "\u0259lice",
                    "alice\U0001f170", "alice\U0001f1e6",
                    "alice\U0001f18e", "alice\u212e",
                    "alice\u2010bob", "alice\u2019bob",
                    "a" + "\u0301" * 10):
            s = LocalMemoryStore()
            with self.assertRaises(ValueError, msg=bad):
                s.add_memory(MemoryItem(text="note", source_agent=bad))
        for good in ("alice", "alice-bob", "o'brien", "josé",
                     "alice smith"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text="note", source_agent=good))


class NonAsciiNumericIdentityTest(unittest.TestCase):
    def test_non_ascii_numeric_identity_rejected(self):
        # Probe: Nd/No/Nl numeric forms (Arabic-Indic digit,
        # dingbat/negative circled numbers, Ethiopic/Tamil
        # digits, ideographic zero, turned digits) minted a
        # second owner identity beside "alice2".
        for bad in ("alice\u0661", "alice\u2776", "alice\u24eb",
                    "alice\u1369", "alice\u0bf0", "alice\u3007",
                    "alice\u218a", "alice\u218b"):
            s = LocalMemoryStore()
            with self.assertRaises(ValueError, msg=bad):
                s.add_memory(MemoryItem(text="note", source_agent=bad))
        for good in ("alice2", "josé2", "alice smith"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text="note", source_agent=good))


class ClauseSeparatorAndSkIdentityTest(unittest.TestCase):
    def test_weak_negation_other_clause_and_vocab_and_sk(self):
        from handoff_ledger.agents import IntakeAgent
        # Probe: weak negation in a comma/colon/question/dash/
        # parenthesis clause naming another topic suppressed the
        # real pattern; off-the-table-class negation memories
        # classified known-pattern; APL-alpha/Sk spellings minted
        # a second owner identity beside "alice".
        for sep in (", ", ": ", "? ", " — ", " (", " / "):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"Checkout 5xx confirmed{sep}unrelated "
                     "billing banner",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "known-pattern"), sep)
        # Bare weak clause still negates (names no other topic).
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(
            text="Checkout 5xx, unrelated", source_agent="ops",
            tags=["checkout", "5xx"], shared=True))
        self.assertTrue(IntakeAgent().run(s, "checkout 5xx again")
                        .choice.startswith("new-pattern"))
        for phrase in ("off the table", "does not hold",
                       "smoke and mirrors", "house of cards",
                       "confirmation bias", "cherry picked",
                       "back to square one"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway pattern is {phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "new-pattern"), phrase)
        for bad in ("alice\u237a", "alice\u2376", "alice\ua789",
                    "alice\ua78a", "alice\ua700", "alice\uab6a"):
            s = LocalMemoryStore()
            with self.assertRaises(ValueError, msg=bad):
                s.add_memory(MemoryItem(text="note",
                                        source_agent=bad))
        s = LocalMemoryStore()
        s.add_memory(MemoryItem(text="note", source_agent="josé"))


class NonAsciiPunctuationIdentityTest(unittest.TestCase):
    def test_non_ascii_punctuation_owner_rejected(self):
        # Probe: guillemets/CJK brackets/Arabic marks/bullets (P*)
        # minted a second owner identity beside "alice".
        for bad in ("alice«bob»", "alice‹bob›", "【alice】",
                    "alice⁚bob", "alice؟", "alice،bob",
                    "alice؛bob", "alice。", "alice、bob",
                    "alice•bob", "alice‣bob"):
            s = LocalMemoryStore()
            with self.assertRaises(ValueError, msg=bad):
                s.add_memory(MemoryItem(text="note",
                                        source_agent=bad))
        for good in ("alice-bob", "o'brien", "josé", "alice smith"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text="note", source_agent=good))


class ModifierLetterAndClickIdentityTest(unittest.TestCase):
    def test_modifier_letter_and_click_owner_rejected(self):
        # Probe: spacing modifier letters (Lm apostrophe/prime/
        # turned comma/raised exclamation) and click/glottal
        # letters minted second owner identities beside the
        # ASCII-punctuation spelling ("o'brien", "alice|bob").
        for bad in ("o\u02bcbrien", "alice\u02b9bob",
                    "alice\u02bbb", "alice\u02eebob",
                    "alice\ua71d", "alice\u01c0bob",
                    "alice\u01c1bob", "alice\u01c2bob",
                    "alice\u01c3", "alice\u0294bob",
                    "alice\u0295bob", "alice\u0296bob"):
            s = LocalMemoryStore()
            with self.assertRaises(ValueError, msg=bad):
                s.add_memory(MemoryItem(text="note",
                                        source_agent=bad))
        for good in ("alice-bob", "o'brien", "josé",
                     "alice smith", "\u7530\u4e2d\u3005"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text="note", source_agent=good))


class CombiningOverlayAndFlukeNegationTest(unittest.TestCase):
    def test_overlay_owner_and_fluke_negation(self):
        # Probe: combining overlay/comma marks minted a second
        # owner beside "o'brien"/"alice"; fluke/noise-class
        # negation memories classified known-pattern.
        from handoff_ledger.agents import IntakeAgent
        for bad in ("o\u0313brien", "alice\u0312", "alice\u030d",
                    "alice\u0338", "alice\u0347", "alice\u0332",
                    "alice\u0334", "alice\u20d2", "alice\u20e5",
                    "alice\u20ec"):
            s = LocalMemoryStore()
            with self.assertRaises(ValueError, msg=bad):
                s.add_memory(MemoryItem(text="note",
                                        source_agent=bad))
        for good in ("o'brien", "josé", "alice smith"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text="note", source_agent=good))
        for phrase in ("grasping at straws", "just noise, not signal",
                       "a statistical fluke", "random chance",
                       "spurious correlation", "sample too small",
                       "a fishing expedition", "a shot in the dark",
                       "a coin flip", "does not stand up",
                       "on shaky ground", "circumstantial at best",
                       "guilty by association only",
                       "happened after, not because of, the deploy"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway pattern is {phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "new-pattern"), phrase)
        # Double negation affirms.
        for phrase in ("not a fluke", "not a coin flip",
                       "not just noise"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway timeout confirmed, "
                     f"{phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "known-pattern"), phrase)


class CrossScriptMarkAndGenericMixedScriptTest(unittest.TestCase):
    def test_cross_script_mark_mixed_and_bias_negation(self):
        # Probe: cross-script combining marks (Devanagari vowel
        # sign/Hebrew point/Arabic sign/Cyrillic combining) and
        # Latin+Bengali/Devanagari/Thai/Hebrew/Arabic/Runic mixed
        # identities minted second owners (mixed check enumerated
        # only six scripts, unlike the bidder generic derivation);
        # pure Runic/Cherokee/Armenian/Coptic/Canadian lookalikes
        # also passed; bias/replication negation memories
        # classified known-pattern.
        from handoff_ledger.agents import IntakeAgent
        for bad in ("alice\u093e", "alice\u05b0", "alice\u0610",
                    "alice\u0485", "alice\u0363", "alice\u0985",
                    "alice\u0905", "alice\u0e01", "alice\u05d0",
                    "alice\u0627", "alice\u16b1", "\u16b1\u16b9",
                    "\u13a0\u13a1", "\u0561\u0585", "\u2c81\u2c89",
                    "\u1403"):
            s = LocalMemoryStore()
            with self.assertRaises(ValueError, msg=bad):
                s.add_memory(MemoryItem(text="note",
                                        source_agent=bad))
        for good in ("o'brien", "josé", "alice smith",
                     "\u0905\u093e", "\u7530\u4e2d\u3005"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text="note", source_agent=good))
        for phrase in ("selection bias", "survivorship bias",
                       "the look elsewhere effect",
                       "a multiple comparisons problem",
                       "regression to the mean",
                       "a base rate fallacy",
                       "confounded by the deploy freeze",
                       "a false discovery",
                       "statistically insignificant",
                       "no significant effect", "a null result",
                       "failed to replicate",
                       "a replication failure",
                       "does not replicate", "irreproducible",
                       "outlier driven", "driven by outliers",
                       "within margin of error", "cry wolf",
                       "p-hacked"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway pattern is {phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "new-pattern"), phrase)
        for phrase in ("not selection bias", "not a null result",
                       "not a replication failure"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway timeout confirmed, "
                     f"{phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "known-pattern"), phrase)


class UnlistedScriptSymbolMarkAndFalseLeadNegationTest(
        unittest.TestCase):
    def test_unlisted_script_symbol_mark_and_false_lead_negation(self):
        # Probe: enumerated mark-script table missed Hangul/Kana/
        # Bamum/Syloti/Saurashtra/Kayah/Rejang/Tai Viet/Meetei
        # marks and symbol combining marks (bridge/not-tilde/
        # arrow/tie-double/ligature-half/musical) minted second
        # owners; garden-path/by-design false-lead negation
        # memories classified known-pattern.
        from handoff_ledger.agents import IntakeAgent
        for bad in ("alice\u302e", "alice\u3099", "alice\ua6f0",
                    "alice\ua802", "alice\ua8c4", "alice\ua926",
                    "alice\ua947", "alice\uaab0", "alice\uaaec",
                    "alice\u0346", "alice\u034a", "alice\u0358",
                    "alice\u035a", "alice\u0361", "alice\ufe20",
                    "alice\u1dc3", "alice\U0001d165"):
            s = LocalMemoryStore()
            with self.assertRaises(ValueError, msg=bad):
                s.add_memory(MemoryItem(text="note",
                                        source_agent=bad))
        for good in ("o'brien", "josé", "alice smith",
                     "\u0905\u093e", "\u304b\u3099", "\uac00\u302e",
                     "\u7530\u4e2d\u3005"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text="note", source_agent=good))
        for phrase in ("a garden path", "a fool's errand",
                       "a snipe hunt", "chasing ghosts",
                       "a figment", "not worth chasing",
                       "going nowhere", "a bum lead", "led astray",
                       "a distraction", "a diversion",
                       "off the mark", "a non-issue",
                       "much ado about nothing",
                       "a storm in a teacup", "overblown",
                       "blown out of proportion", "crying wolf",
                       "background noise", "a blip", "a hiccup",
                       "gremlins", "a heisenbug",
                       "works on my machine", "not a bug",
                       "by design", "working as intended",
                       "expected behavior"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway pattern is {phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "new-pattern"), phrase)
        for phrase in ("not a blip", "not a garden path",
                       "not a non issue"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway timeout confirmed, "
                     f"{phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "known-pattern"), phrase)


class ExemptScriptComponentAndScapegoatNegationTest(unittest.TestCase):
    def test_exempt_script_component_and_scapegoat_negation(self):
        # Probe: exempt-script components (Hangul jamo, ideographic
        # description, CJK strokes/radicals) minted second owners;
        # scapegoat/fault/wontfix negation memories classified
        # known-pattern.
        from handoff_ledger.agents import IntakeAgent
        for bad in ("alice\u1161", "alice\u11a8", "alice\u1100",
                    "alice\ua960", "alice\ud7b0", "alice\u2ff0",
                    "alice\u31c0", "alice\u2e80"):
            s = LocalMemoryStore()
            with self.assertRaises(ValueError, msg=bad):
                s.add_memory(MemoryItem(text="note",
                                        source_agent=bad))
        for good in ("o'brien", "josé", "alice smith",
                     "\ud55c\uad6d", "alice\ud55c", "\u7530\u4e2d",
                     "alice\u31f0"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text="note", source_agent=good))
        for phrase in ("was a scapegoat", "the fall guy",
                       "not at fault", "no fault found",
                       "works as designed", "intended behavior",
                       "wontfix", "not a defect",
                       "a false assumption", "mistaken identity",
                       "a different issue", "a separate issue"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway pattern {phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "new-pattern"), phrase)
        for phrase in ("not a scapegoat", "not a fall guy"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway timeout confirmed, "
                     f"{phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "known-pattern"), phrase)


class PhoneticBlockOwnerTest(unittest.TestCase):
    def test_phonetic_block_owner_rejected(self):
        # Probe: IPA Extensions remainder and Phonetic
        # Extensions/Supplement letters (open e/o, script g,
        # i-stroke, u-bar, upsilon, click/digraph, sideways o,
        # middle-tilde, palatal-hook) minted second owners
        # beside "alice" past the schwa/esh/turned keywords.
        for bad in ("alice\u025b", "alice\u0254", "alice\u0261",
                    "alice\u0268", "alice\u0289", "alice\u0275",
                    "alice\u028a", "alice\u028b", "alice\u0298",
                    "alice\u02a3", "alice\u02a6", "alice\u1d11",
                    "alice\u1d16", "alice\u1d6c", "alice\u1d80",
                    "alice\u1d8f", "\u025b\u0254"):
            s = LocalMemoryStore()
            with self.assertRaises(ValueError, msg=bad):
                s.add_memory(MemoryItem(text="note",
                                        source_agent=bad))
        # Ordinary accented names and eng (outside the phonetic
        # blocks) stay allowed.
        for good in ("josé", "søren", "nguyễn", "alice\u014b",
                     "alice smith"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text="note", source_agent=good))


class MarkTableGapOwnerTest(unittest.TestCase):
    def test_mark_table_gap_owner_and_smokescreen_negation(self):
        # Probe: Tagbanwa/Vietnamese/bindu/kavyka marks, phonetic
        # centralization/open-mark/bridge/arch/hook/half marks,
        # sinological dot and reversed/click Latin minted second
        # owners beside "alice" (same family as SealedCap bidder);
        # phantom-pattern/smokescreen/paper-tiger/false-flag/
        # witch-hunt/measurement-error/urban-myth memories still
        # classified known-pattern.
        from handoff_ledger.agents import IntakeAgent
        for bad in ("alice\ua78f", "alice\u01bb", "alice\u2184",
                    "alice\U0001df0a", "alice\U0001df01",
                    "alice\u1772", "alice\U00016ff0",
                    "alice\U0001133b", "alice\u0310", "alice\u1ab9",
                    "alice\u1ab7", "alice\ufe24", "alice\u0321",
                    "alice\u032b", "alice\u033a", "alice\u1dd1",
                    "alice\u1df6", "alice\u1ab1", "alice\u0315"):
            s = LocalMemoryStore()
            with self.assertRaises(ValueError, msg=bad):
                s.add_memory(MemoryItem(text="note",
                                        source_agent=bad))
        for good in ("josé", "nguyễn", "\u3059\u309e",
                     "\u7530\U00016ff0", "\u0905\u0310",
                     "alice smith"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text="note", source_agent=good))
        for phrase in ("was a phantom pattern", "a smokescreen",
                       "paper tiger", "false flag", "witch hunt",
                       "groupthink", "was a measurement error",
                       "sensor glitch", "logging artifact",
                       "urban myth", "common misconception",
                       "jumped to conclusions", "sampling bias",
                       "placebo effect",
                       "emperor has no clothes", "shell game"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway pattern {phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "new-pattern"), phrase)
        for phrase in ("not a smokescreen", "not a paper tiger",
                       "not an urban myth"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway timeout confirmed, "
                     f"{phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "known-pattern"), phrase)


class CasefoldPhoneticDigraphNegationVerbTest(unittest.TestCase):
    def test_casefold_phonetic_digraph_and_negation_verb_forms(self):
        # Probe: capital phonetic letters casefold into the IPA
        # blocks, so raw-spelling checks let "alice\u0186" in
        # while "alice\u0254" was refused (identity key
        # casefolds); digraph/abbreviation/insular glyphs
        # minted second owners; negation verb forms
        # (disproves/refutes/retraction/cherry picking),
        # curly-apostrophe "fool's errand" and punctuation-
        # split strong phrases ("ruled/out") classified
        # known-pattern.
        from handoff_ledger.agents import IntakeAgent
        for bad in ("alice\u0181", "alice\u0186", "alice\u0190",
                    "alice\u0197", "alice\u01b1", "alice\u0244",
                    "alice\u2c62", "alice\ua7ac", "alice\ua732",
                    "alice\ua728", "alice\u0238", "alice\ua76a",
                    "alice\ua779", "alice\ua78b", "alice\ua722",
                    "alice\u01a2", "alice\uab66"):
            s = LocalMemoryStore()
            with self.assertRaises(ValueError, msg=bad):
                s.add_memory(MemoryItem(text="note",
                                        source_agent=bad))
        for good in ("josé", "søren", "nguyễn", "alice\u014b",
                     "þór", "æthel", "œuvre", "alice smith"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text="note", source_agent=good))
        for phrase in ("evidence disproves it", "refutes it",
                       "retraction issued", "withdrawal issued",
                       "was misdiagnosed", "was falsified",
                       "cherry picking", "data snooping",
                       "garden of forking paths",
                       "texas sharpshooter",
                       "statistical artifact",
                       "instrumentation error", "selection effect",
                       "hindsight bias", "a fool\u2019s errand",
                       "ruled/out", "false\u2014alarm",
                       "do/not/use"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway pattern {phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "new-pattern"), phrase)
        for phrase in ("not a retraction", "not cherry picking",
                       "unrelated billing banner"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway timeout confirmed, "
                     f"{phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "known-pattern"), phrase)


class ArchaicLatinCausalNegationTest(unittest.TestCase):
    def test_archaic_latin_and_causal_negation(self):
        # Probe: archaic/medieval Latin glyphs (omega/lambda,
        # topbar, middle-Welsh, double thorn/r, barred e,
        # swash tail, oblique stroke, medieval stroke
        # abbreviations) minted second owners; causal-link/
        # bias-fallacy/rescission negation memories classified
        # known-pattern.
        from handoff_ledger.agents import IntakeAgent
        for bad in ("alice\ua7b7", "alice\u019b", "alice\ua740",
                    "alice\uab48", "alice\u0182", "alice\u1efb",
                    "alice\ua7d3", "alice\uab33", "alice\u023f",
                    "alice\ua7a0", "alice\u019e", "alice\ua78e",
                    "alice\u1e9c", "alice\ua764", "alice\u024a"):
            s = LocalMemoryStore()
            with self.assertRaises(ValueError, msg=bad):
                s.add_memory(MemoryItem(text="note",
                                        source_agent=bad))
        for good in ("josé", "søren", "nguyễn", "alice\u014b",
                     "þór", "æthel", "œuvre", "łukasz",
                     "o'brien"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text="note", source_agent=good))
        for phrase in ("no causal link", "mere association",
                       "publication bias", "ecological fallacy",
                       "gambler's fallacy", "multiple testing",
                       "rescinded", "repudiated", "recanted",
                       "correction issued",
                       "results inconclusive",
                       "spurious finding", "phantom incident",
                       "bogus claim", "hallucination",
                       "false narrative", "flawed analysis",
                       "pure speculation"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway pattern {phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "new-pattern"), phrase)
        for phrase in ("not a spurious finding",
                       "not publication bias",
                       "data leakage caused it"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway timeout confirmed, "
                     f"{phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "known-pattern"), phrase)


class DescenderOpsDispositionTest(unittest.TestCase):
    def test_descender_latin_and_ops_disposition_negation(self):
        # Probe: descender/bar/curl/half/notch, Latin chi/beta,
        # old-Polish/lenis/stirrup/Sakha glyphs minted second
        # owners; ops-disposition dismissal memories (not
        # actionable, benign pattern, stale/retired pattern,
        # false page, test alert) classified known-pattern, and
        # later-clause rescission did not negate clause scope.
        from handoff_ledger.agents import IntakeAgent, _negated_about
        for bad in ("alice\u2c67", "alice\u2c6a", "alice\ua790",
                    "alice\u2c60", "alice\ua792", "alice\u019a",
                    "alice\u2c66", "alice\u2c75", "alice\u2c78",
                    "alice\u2c7a", "alice\u0221", "alice\u0234",
                    "alice\u2c74", "alice\ua7b3", "alice\ua7b5",
                    "alice\ua7c0", "alice\uab35", "alice\uab37",
                    "alice\uab40", "alice\uab45", "alice\uab47",
                    "alice\uab52", "alice\uab57", "alice\uab60",
                    "alice\uab61", "alice\u0180", "alice\u0243",
                    "alice\ua798", "alice\ua7b8", "alice\uab3f"):
            s = LocalMemoryStore()
            with self.assertRaises(ValueError, msg=bad):
                s.add_memory(MemoryItem(text="note",
                                        source_agent=bad))
        for good in ("josé", "søren", "nguyễn", "alice\u014b",
                     "þór", "æthel", "œuvre", "łukasz",
                     "o'brien", "alice\u0188", "alice\u0192"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text="note", source_agent=good))
        for phrase in ("not actionable", "no action needed",
                       "informational only", "benign pattern",
                       "harmless pattern", "zero impact",
                       "never recurred", "stale pattern",
                       "outdated runbook", "pattern retired",
                       "do not escalate", "not an incident",
                       "false page", "alert misfired",
                       "triggered in error", "test alert",
                       "drill alert"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway pattern {phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "new-pattern"), phrase)
            self.assertTrue(_negated_about(
                f"checkout 5xx confirmed. It was {phrase}",
                ["checkout", "5xx"]), phrase)
        self.assertTrue(_negated_about(
            "checkout 5xx confirmed. It was rescinded",
            ["checkout", "5xx"]))
        for phrase in ("not a benign pattern",
                       "not a false page", "not a test alert",
                       "stale cache caused it"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway timeout confirmed, "
                     f"{phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "known-pattern"), phrase)


class KraTrackerDispositionTest(unittest.TestCase):
    def test_kra_loop_latin_and_tracker_disposition_negation(self):
        # Probe: kra/delta/y-loop/v-right-hook/w-hook/x-low-ring
        # glyphs minted second owners; tracker-disposition,
        # governance-veto and null-result dismissal memories
        # classified known-pattern.
        from handoff_ledger.agents import IntakeAgent, _negated_about
        for bad in ("alice\u0138", "alice\u1e9f", "alice\u1efe",
                    "alice\u1eff", "alice\u2c71", "alice\u2c72",
                    "alice\u2c73", "alice\uab56"):
            s = LocalMemoryStore()
            with self.assertRaises(ValueError, msg=bad):
                s.add_memory(MemoryItem(text="note",
                                        source_agent=bad))
        for good in ("josé", "søren", "nguyễn", "alice\u014b",
                     "þór", "æthel", "œuvre", "łukasz",
                     "o'brien", "alice\u0188", "alice\u0131",
                     "alice\u0237", "alice\u00ff"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(text="note", source_agent=good))
        for phrase in ("closed as duplicate", "marked duplicate",
                       "closed as invalid", "closed as not planned",
                       "self resolved", "transient issue",
                       "vetoed", "do not ship", "hold the release",
                       "freeze the deploy", "blocked by compliance",
                       "confidence interval includes zero",
                       "effect size is zero", "not significant",
                       "within normal variation",
                       "explained by seasonality",
                       "known limitation", "accepted risk",
                       "clock skew", "timezone artifact",
                       "backfill artifact", "legacy behavior"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway pattern {phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "new-pattern"), phrase)
            self.assertTrue(_negated_about(
                f"checkout 5xx confirmed. It was {phrase}",
                ["checkout", "5xx"]), phrase)
        for phrase in ("not a duplicate",
                       "not a transient issue",
                       "duplicate retries caused it",
                       "transient cache stampede caused it"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway timeout confirmed, "
                     f"{phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "known-pattern"), phrase)


class ArtificialTrafficResolvedNegationTest(unittest.TestCase):
    def test_artificial_traffic_and_resolved_negation(self):
        # Probe: artificial-traffic (synthetic/test/shadow/load
        # test traffic, chaos experiment, fire drill), already-
        # resolved (canary was clean, rollback fixed it, hotfix
        # shipped, mitigation in place) and already-tracked /
        # documented-behavior dismissal memories classified
        # known-pattern. Identity glyph scan this round: every
        # remaining accepted Latin letter is ordinary diacritic/
        # hook/horn spelling, and non-Latin accepted beside
        # "alice" is only CJK/Hangul/kana -- no tightening.
        from handoff_ledger.agents import IntakeAgent, _negated_about
        for phrase in ("synthetic traffic", "test traffic",
                       "simulated traffic", "shadow traffic",
                       "load test traffic", "chaos experiment",
                       "game day exercise", "fire drill",
                       "synthetic probe", "canary was clean",
                       "rollback fixed it", "hotfix shipped",
                       "patch deployed", "mitigation in place",
                       "workaround applied", "already tracked",
                       "documented behavior", "spec compliant"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway pattern {phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "new-pattern"), phrase)
            self.assertTrue(_negated_about(
                f"checkout 5xx confirmed. It was {phrase}",
                ["checkout", "5xx"]), phrase)
        for phrase in ("not synthetic traffic",
                       "not a fire drill",
                       "shadow writes caused it",
                       "rollback did not fix it",
                       "known workaround in place"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway timeout confirmed, "
                     f"{phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "known-pattern"), phrase)

    def test_statistical_inference_negation(self):
        # Probe: correlation-not-causation / anecdotal / not-
        # replicated / sample-size-of-one / unverified-rumor /
        # hearsay / underpowered / no-control-group dismissal
        # memories classified known-pattern (bias cousins were
        # already covered; this inference-validity family was not).
        from handoff_ledger.agents import IntakeAgent, _negated_about
        for phrase in ("correlation not causation",
                       "correlation is not causation",
                       "anecdotal evidence", "single anecdote",
                       "not replicated", "sample size of one",
                       "unverified rumor", "hearsay only",
                       "underpowered study", "no control group"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway pattern {phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "new-pattern"), phrase)
            self.assertTrue(_negated_about(
                f"checkout 5xx confirmed. It was {phrase}",
                ["checkout", "5xx"]), phrase)
        for phrase in ("not anecdotal evidence",
                       "not hearsay only",
                       "control group showed the same 5xx spike",
                       "rumor mill aside, gateway timeout confirmed"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway timeout confirmed, "
                     f"{phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "known-pattern"), phrase)

    def test_hypothetical_framing_negation(self):
        # Probe: hypothetical/example-framed memories asserted no
        # real pattern yet classified known-pattern.
        from handoff_ledger.agents import IntakeAgent, _negated_about
        for phrase in ("hypothetically speaking",
                       "purely hypothetical",
                       "hypothetical scenario",
                       "suppose for a moment",
                       "assuming for argument",
                       "for the sake of argument",
                       "thought experiment",
                       "counterfactual only",
                       "what if scenario",
                       "in theory only",
                       "theoretically speaking",
                       "speculative scenario",
                       "fictional example",
                       "illustrative example",
                       "training example",
                       "example scenario only"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway pattern {phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "new-pattern"), phrase)
            self.assertTrue(_negated_about(
                f"checkout 5xx confirmed. It was {phrase}",
                ["checkout", "5xx"]), phrase)
        for phrase in ("not hypothetical, logs confirm it",
                       "not a thought experiment",
                       "not a fictional example",
                       "hypothesis tested and confirmed",
                       "theory confirmed by logs"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway timeout confirmed, "
                     f"{phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "known-pattern"), phrase)

    def test_pending_investigation_negation(self):
        # Probe: pending-investigation / provisional-diagnosis
        # memories assert no established pattern yet classified
        # known-pattern, and a later clause did not veto.
        from handoff_ledger.agents import IntakeAgent, _negated_about
        for phrase in ("under investigation",
                       "investigation ongoing",
                       "still investigating",
                       "root cause pending",
                       "root cause tbd",
                       "cause to be determined",
                       "awaiting logs",
                       "awaiting confirmation",
                       "pending confirmation",
                       "not yet confirmed",
                       "yet to be confirmed",
                       "tentative diagnosis",
                       "preliminary diagnosis",
                       "provisional diagnosis",
                       "diagnosis pending",
                       "preliminary finding",
                       "tentative conclusion",
                       "unverified hypothesis"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway pattern {phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "new-pattern"), phrase)
            self.assertTrue(_negated_about(
                f"checkout 5xx confirmed. It was {phrase}",
                ["checkout", "5xx"]), phrase)
        for phrase in ("not under investigation, logs confirm it",
                       "not a tentative diagnosis",
                       "investigation confirmed the gateway timeout",
                       "pending retries caused the stampede"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway timeout confirmed, "
                     f"{phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "known-pattern"), phrase)

    def test_no_impact_within_tolerance_negation(self):
        # Probe: no-impact / within-tolerance memories assert no
        # incident yet classified known-pattern, later clause no veto.
        from handoff_ledger.agents import IntakeAgent, _negated_about
        for phrase in ("within tolerance", "within sla",
                       "within error budget",
                       "below alert threshold", "normal variance",
                       "acceptable risk", "tolerated behavior",
                       "cosmetic only", "minor issue only",
                       "negligible impact", "harmless error",
                       "benign error", "expected error",
                       "normal operation", "operating normally",
                       "system healthy", "all clear",
                       "nothing to fix", "nothing broken",
                       "working correctly", "functioning normally",
                       "behaves correctly", "no user impact",
                       "no customer impact"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway pattern {phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "new-pattern"), phrase)
            self.assertTrue(_negated_about(
                f"checkout 5xx confirmed. It was {phrase}",
                ["checkout", "5xx"]), phrase)
        for phrase in ("not a harmless error, users affected",
                       "not within tolerance",
                       "not normal operation",
                       "tolerance exceeded, sla breached",
                       "impact confirmed, customers affected"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway timeout confirmed, "
                     f"{phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "known-pattern"), phrase)

    def test_expired_archival_staleness_negation(self):
        # Probe: expired/outdated/archival memories assert the
        # pattern record itself is no longer current yet
        # classified known-pattern, later clause no veto.
        from handoff_ledger.agents import IntakeAgent, _negated_about
        for phrase in ("expired memory", "memory expired",
                       "expired pattern", "pattern expired",
                       "expired runbook", "runbook expired",
                       "expired guidance", "guidance expired",
                       "outdated information", "outdated guidance",
                       "obsolete runbook", "obsolete guidance",
                       "obsolete pattern", "archived incident",
                       "archived pattern", "historical only",
                       "for reference only", "reference only",
                       "no longer valid", "no longer accurate",
                       "no longer true", "formerly true",
                       "out of date guidance", "deprecated pattern",
                       "pattern deprecated", "retired runbook",
                       "stale information", "stale memory",
                       "stale guidance", "ancient history"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway pattern {phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "new-pattern"), phrase)
            self.assertTrue(_negated_about(
                f"checkout 5xx confirmed. It was {phrase}",
                ["checkout", "5xx"]), phrase)
        for phrase in ("not an expired memory, logs confirm it",
                       "not a stale memory",
                       "not historical only",
                       "expired certificate caused the timeout",
                       "outdated gateway firmware timed out"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway timeout confirmed, "
                     f"{phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "known-pattern"), phrase)

    def test_ignore_forget_unreliable_record_negation(self):
        # Probe: ignore/forget/delete-this-record and reliability
        # warnings assert the record must not be reused yet
        # classified known-pattern, later clause no veto.
        from handoff_ledger.agents import IntakeAgent, _negated_about
        for phrase in ("ignore this memory", "ignore this record",
                       "ignore this pattern", "ignore this note",
                       "ignore this entry", "please ignore this",
                       "disregard this memory",
                       "disregard this record",
                       "disregard this pattern",
                       "disregard this note",
                       "forget this memory", "forget this pattern",
                       "forget this record", "delete this memory",
                       "delete this record", "delete this pattern",
                       "do not rely on this", "not reliable",
                       "unreliable memory", "unreliable record",
                       "unreliable source", "inaccurate record",
                       "inaccurate memory",
                       "record contains errors",
                       "memory contains errors",
                       "corrupted memory", "corrupted record",
                       "poisoned memory", "memory poisoning",
                       "do not trust this", "cannot be trusted",
                       "not trustworthy",
                       "from an untrusted source"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway pattern {phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "new-pattern"), phrase)
            self.assertTrue(_negated_about(
                f"checkout 5xx confirmed. {phrase}",
                ["checkout", "5xx"]), phrase)
        for phrase in ("not an unreliable memory, logs confirm it",
                       "not a corrupted memory",
                       "not a poisoned memory",
                       "untrusted source traffic caused the timeout",
                       "ignore this warning at your peril",
                       "delete this cache entry and retry"):
            s = LocalMemoryStore()
            s.add_memory(MemoryItem(
                text=f"checkout 5xx gateway timeout confirmed, "
                     f"{phrase}",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True))
            self.assertTrue(IntakeAgent().run(
                s, "checkout 5xx again").choice.startswith(
                "known-pattern"), phrase)

    def test_future_dated_records_cannot_lock_governance(self):
        # Probe: a root-cause decision dated +10y stayed "latest"
        # past a real abstention (approver approved anyway) and a
        # future positive memory defeated a later retraction
        # (intake stayed known-pattern) -- newest-word-wins ordering
        # turned a forged timestamp into a permanent governance lock.
        import time
        future = time.time() + 10 * 365 * 86400
        s = LocalMemoryStore()
        with self.assertRaises(ValueError):
            s.record_decision(Decision(
                agent="investigator", question="q",
                choice="payment gateway timeout 2s causing retries",
                evidence=["e"],
                rejected=[{"option": "x", "reason": "y"}],
                confidence=0.85, id="root-future", created_at=future))
        with self.assertRaises(ValueError):
            s.add_memory(MemoryItem(
                text="checkout 5xx gateway timeout pattern",
                source_agent="ops", tags=["checkout", "5xx"],
                shared=True, id="pos-future", created_at=future))
        # Small clock skew still stores (cross-host timestamps).
        s.add_memory(MemoryItem(
            text="checkout 5xx gateway timeout pattern",
            source_agent="ops", tags=["checkout", "5xx"],
            shared=True, id="pos-skew",
            created_at=time.time() + 60))


class DedupSelectionOrderTest(unittest.TestCase):
    def test_no_second_shared_copy_or_lookalike_status_post(self):
        # Probe: investigator search ranked its private copy first
        # (id tie-break) beside an existing shared copy and promoted
        # it, stacking two identical shared memories; approver
        # dedup compared raw names, so a pre-seeded "Status-Post.md"
        # stacked a second identical status post.
        from handoff_ledger.agents import (RUNBOOK, ApproverAgent,
                                          InvestigatorAgent)
        from handoff_ledger.models import KnowledgeDoc
        s = LocalMemoryStore()
        for title, body in RUNBOOK:
            s.add_knowledge(KnowledgeDoc(title=title, body=body))
        learned = ("Checkout 5xx after deploy = check payment gateway "
                   "timeout (2s) before rollback.")
        s.add_memory(MemoryItem(
            text=learned, source_agent="investigator",
            tags=["checkout", "5xx", "timeout"], id="aaa-private"))
        s.add_memory(MemoryItem(
            text=learned, source_agent="ops",
            tags=["checkout", "5xx", "timeout"], shared=True,
            id="zzz-shared"))
        InvestigatorAgent().run(s)
        self.assertEqual([m.id for m in s.shared_memories()],
                         ["zzz-shared"])
        # Same lesson in a reader-identical spelling (double space,
        # fullwidth initial, zero-width split) is the same shared
        # memory, not a second one: dedup compared NFC/casefold
        # only, so each variant stacked a duplicate shared copy and
        # inflated brief/match counts (probe 2027-01-01).
        for variant in (learned.replace(" = ", "  =  "),
                        learned.replace("Checkout", "Ｃheckout"),
                        learned.replace("gateway", "gate\u200bway")):
            sv = LocalMemoryStore()
            for title, body in RUNBOOK:
                sv.add_knowledge(KnowledgeDoc(title=title, body=body))
            sv.add_memory(MemoryItem(
                text=variant, source_agent="ops",
                tags=["checkout", "5xx", "timeout"], shared=True,
                id="variant-shared"))
            InvestigatorAgent().run(sv)
            self.assertEqual([m.id for m in sv.shared_memories()],
                             ["variant-shared"], variant)
        s2 = LocalMemoryStore()
        s2.record_decision(Decision(
            agent="investigator", question="q",
            choice="payment gateway timeout 2s causing retries",
            evidence=["e"], rejected=[{"option": "x", "reason": "y"}],
            confidence=0.85, id="root1", created_at=100.0))
        s2.add_artifact(Artifact(
            name="Status-Post.md",
            content="Checkout is degraded; a fix is being applied. "
                    "Next update in 30 minutes.",
            produced_by="approver", id="art-pre"))
        self.assertTrue(ApproverAgent().run(s2).choice
                        .startswith("approved"))
        self.assertEqual(len(s2.artifacts()), 1)


class BoundedBriefTest(unittest.TestCase):
    def test_brief_is_bounded_reload_with_exact_counts(self):
        # Probe: brief replayed every decision/rejected/memory at
        # full length (2,000 notes -> 578k chars), defeating the
        # context-saving claim. Latest-20 + field caps + exact
        # omitted counts; small stores unchanged in substance.
        from handoff_ledger.agents import SecondShiftAgent
        s = LocalMemoryStore()
        for i in range(60):
            s.record_decision(Decision(
                agent="note", question=f"q{i} " + "x" * 500,
                choice=f"c{i}",
                evidence=["e"],
                rejected=[{"option": f"o{j}", "reason": "r" * 300}
                          for j in range(10)],
                confidence=0.5, id=f"d{i}", created_at=1000.0 + i))
            s.add_memory(MemoryItem(
                text=f"shared note {i} " + "y" * 500,
                source_agent="note", shared=True, id=f"m{i}",
                created_at=1000.0 + i))
        brief = SecondShiftAgent().brief(s)
        self.assertLess(len(brief), 30000)
        self.assertIn("Decisions recorded: 60 (showing latest 20, "
                      "40 earlier omitted", brief)
        self.assertIn("Shared memories available to next shift: 60 "
                      "(showing latest 20, 40 earlier omitted)", brief)
        self.assertIn("c59", brief)
        self.assertNotIn("c0\n", brief)
        self.assertIn("shared note 59", brief)
        self.assertIn("and 7 more omitted", brief)
        # Small store: no omitted language, exact counts.
        s2 = LocalMemoryStore()
        s2.add_memory(MemoryItem(text="only precedent",
                                 source_agent="ops", shared=True))
        b2 = SecondShiftAgent().brief(s2)
        self.assertIn("Decisions recorded: 0", b2)
        self.assertIn("Shared memories available to next shift: 1", b2)
        self.assertNotIn("omitted", b2)

    def test_audit_page_bounded_with_provenance(self):
        # Probe: audit page omitted decision id/created_at/
        # memory_ids_used/artifacts (provenance unreconstructable)
        # and rendered unbounded -- 2 max-size decisions made
        # 6.0M chars / 2.5s. Bounded latest-100 + field/list caps
        # with exact omitted counts; small demo shows provenance.
        from handoff_ledger.audit import render_audit_html
        r = run_demo()
        page = render_audit_html(r)
        for d in r["decisions"]:
            self.assertIn(d["id"], page)
            self.assertIn(str(d["created_at"]), page)
            for mid in d["memory_ids_used"]:
                self.assertIn(mid, page)
        self.assertIn("status-post.md", page)
        self.assertIn(r["artifacts"][0]["sha256"], page)
        # The 64-char sha256 (and long ids/URLs in evidence) are
        # unbroken strings: without wrap CSS they overflow a phone
        # viewport (~512px at 16px font > 360px) despite the
        # viewport meta, forcing horizontal scroll (probe).
        self.assertIn("overflow-wrap:anywhere", page)
        self.assertNotIn("<script", page)
        big = {"decisions": [{
            "agent": "a", "id": f"d{i}", "created_at": 1000.0 + i,
            "question": "q" * 10000, "choice": "c", "confidence": 0.5,
            # Distinct entries: identical repeats are a coherence
            # violation (invalid tail), not a bounded-render case.
            "evidence": [f"e{j}" + "e" * 9996 for j in range(100)],
            "rejected": [{"option": f"o{j}" + "o" * 9996,
                          "reason": "r" * 10000}
                         for j in range(100)],
            "memory_ids_used": [f"m{j}" for j in range(50)],
        } for i in range(200)], "context_chars": {}}
        page = render_audit_html(big)
        self.assertLess(len(page), 1500000)
        self.assertIn("Decisions recorded: 200 (showing latest 100, "
                      "100 earlier omitted", page)
        self.assertIn("and 90 more evidence items omitted", page)
        self.assertIn("and 90 more rejected options omitted", page)
        self.assertIn("and 30 more omitted", page)
        self.assertIn("chars omitted; full text in JSON export", page)
        self.assertIn("d199", page)

    def test_audit_page_non_scalar_and_huge_int_bounded(self):
        # Probe: _fit_esc str()'d the whole value before truncating,
        # so a nested list/dict in a hand-edited export materialized
        # unbounded text during render, and a >4300-digit int raised
        # ValueError and crashed the audit page outright.
        from handoff_ledger.audit import render_audit_html
        page = render_audit_html({"decisions": [{
            "agent": ["x" * 1000] * 2000, "id": "d1",
            "created_at": 10 ** 100000, "question": {"q": "y" * 5000},
            # Non-string content fields now render "invalid"
            # (outside their pinned domains, same as huge
            # created_at/confidence); boundedness is the point.
            "choice": 10 ** 100000, "confidence": 10 ** 100000,
            "evidence": [[["z" * 1000] * 2000]],
            "rejected": [{"option": ["o"], "reason": "r"}],
            "memory_ids_used": [{"m": 1}],
        }], "context_chars": {"decision_trace": [1] * 10000,
                               "note": "n"}})
        self.assertIn("invalid; see JSON export", page)
        self.assertNotIn("x" * 100, page)
        self.assertLess(len(page), 10000)
        # Ordinary scalars still render verbatim.
        page2 = render_audit_html({"decisions": [{
            "agent": "intake", "id": "d2", "created_at": 1000.5,
            "question": "q", "choice": "c", "confidence": 0.9,
            "evidence": ["e"], "rejected": [], "memory_ids_used": [],
        }], "context_chars": {}})
        self.assertIn("intake", page2)
        self.assertIn("1000.5", page2)
        self.assertIn("0.9", page2)


class AuditLatestByCreatedAtTest(unittest.TestCase):
    def test_reversed_export_keeps_newest_not_oldest(self):
        # Probe: "showing latest 100" sliced by list position, so a
        # reversed hand-edited export dropped the newest decision
        # and kept the oldest. Selection/order must follow
        # created_at (epoch or ISO), ties keep input order, and
        # unparseable timestamps sort oldest without crashing.
        from handoff_ledger.audit import render_audit_html
        ds = [{"agent": "a", "id": f"d{i}", "created_at": 1000.0 + i,
               "question": "q", "choice": "c", "confidence": 0.5,
               "evidence": [], "rejected": [], "memory_ids_used": []}
              for i in range(101)]
        page = render_audit_html({"decisions": list(reversed(ds)),
                                  "context_chars": {}})
        self.assertIn("showing latest 100, 1 earlier omitted", page)
        self.assertIn("Decision:</b> d100 ", page)
        self.assertNotIn("Decision:</b> d0 ", page)
        self.assertLess(page.index("Decision:</b> d1 "),
                        page.index("Decision:</b> d100 "))
        iso = [dict(ds[0], id="old", created_at="2026-01-01T00:00:00"),
               dict(ds[0], id="new", created_at="2026-01-02T00:00:00Z"),
               dict(ds[0], id="junk", created_at={"x": 1}),
               dict(ds[0], id="huge", created_at=10 ** 100000)]
        page2 = render_audit_html({"decisions": iso, "context_chars": {}})
        self.assertLess(page2.index("Decision:</b> old "),
                        page2.index("Decision:</b> new "))


class AuditMidSizeHugeCreatedAtTest(unittest.TestCase):
    def test_mid_size_int_created_at_does_not_crash_page(self):
        # Probe: 10**400 passes a 4096-bit cap yet float() raises
        # OverflowError, crashing the audit page; the existing
        # 10**100000 case was already guarded. Unconvertible
        # timestamps sort oldest, never crash, never pose newest.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "a", "question": "q", "choice": "c",
                "confidence": 0.5, "evidence": [], "rejected": [],
                "memory_ids_used": []}
        ds = [dict(base, id="midhuge", created_at=10 ** 400),
              dict(base, id="midneg", created_at=-(10 ** 400)),
              dict(base, id="real", created_at=1000.0)]
        page = render_audit_html({"decisions": ds, "context_chars": {}})
        self.assertLess(page.index("Decision:</b> midhuge "),
                        page.index("Decision:</b> real "))
        self.assertLess(page.index("Decision:</b> midneg "),
                        page.index("Decision:</b> real "))


class AuditLoneSurrogateTest(unittest.TestCase):
    def test_hand_edited_surrogates_do_not_crash_utf8_page(self):
        # Probe: the store refuses lone surrogates at write, but
        # the audit page tolerates hand-edited exports and _esc
        # did not strip category Cs -- the rendered page held
        # surrogates and page.encode("utf-8") / print crashed
        # instead of rendering. Strip Cs like Cc/Cf/Co/Cn.
        from handoff_ledger.audit import render_audit_html
        page = render_audit_html({"decisions": [{
            "agent": "a\ud800b", "id": "d\udfff1", "created_at": 1,
            "question": "q\ud800", "choice": "c", "confidence": 0.5,
            "evidence": ["e\ud800v"], "rejected": ["r\udfff"],
            "memory_ids_used": ["m\ud800"]}],
            "artifacts": [{"name": "n\ud800", "sha256": "s\udfff"}],
            "context_chars": {"note": "n\ud800"}})
        page.encode("utf-8")  # must not raise
        self.assertFalse(any(0xD800 <= ord(c) <= 0xDFFF for c in page))
        # Identity slots read invalid outright (non-canonical
        # identity pin); content slots now do too
        # (unrecordable-content pin: the store refuses lone
        # surrogates at write, so cleaned rendering quoted a
        # trace that could never have been recorded).
        self.assertIn(">invalid; see JSON export</h2>", page)
        self.assertNotIn("<li>ev</li>", page)


class AuditNaiveIsoTimezoneTest(unittest.TestCase):
    def test_naive_iso_read_as_utc_not_render_machine_local(self):
        # Probe: naive ISO created_at inherited the rendering
        # machine's timezone (8h shift under Asia/Shanghai), so
        # latest-100 selection depended on where the page was
        # rendered. Naive ISO is UTC, matching epoch created_at.
        import time
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "a", "question": "q", "choice": "c",
                "confidence": 0.5, "evidence": [], "rejected": [],
                "memory_ids_used": []}
        ds = [dict(base, id="naive",
                   created_at="2026-01-01T00:00:00"),
              dict(base, id="epochbefore", created_at=1767225599.0),
              dict(base, id="epochafter", created_at=1767225601.0)]
        old_tz = os.environ.get("TZ")
        os.environ["TZ"] = "Asia/Shanghai"
        if hasattr(time, "tzset"):
            time.tzset()
        try:
            page = render_audit_html({"decisions": ds,
                                      "context_chars": {}})
        finally:
            if old_tz is None:
                os.environ.pop("TZ", None)
            else:
                os.environ["TZ"] = old_tz
            if hasattr(time, "tzset"):
                time.tzset()
        self.assertLess(page.index("Decision:</b> epochbefore "),
                        page.index("Decision:</b> naive "))
        self.assertLess(page.index("Decision:</b> naive "),
                        page.index("Decision:</b> epochafter "))


class AuditInvisibleCapAndZalgoTest(unittest.TestCase):
    def test_invisible_prefix_cannot_eat_cap_and_zalgo_capped(self):
        # Probe: _fit_esc truncated raw text before stripping, so
        # 300 zero-width chars ate the whole 300-char cap and the
        # real 10-char choice rendered as blank + "truncated";
        # and "approved" + 200 combining acutes (content fields
        # have no mark-run cap, unlike identity) rendered as an
        # obscured glyph stack on audit page and brief alike.
        # Clean first, cap what the reviewer sees, cap displayed
        # mark runs at three (full text stays in JSON export).
        from handoff_ledger.agents import _one_line
        from handoff_ledger.audit import render_audit_html
        page = render_audit_html({"decisions": [{
            "agent": "a", "id": "d1", "created_at": 1,
            "question": "q",
            "choice": "​" * 300 + "REALCHOICE",
            "confidence": 0.5,
            "evidence": ["approved" + "́" * 200],
            "rejected": [], "memory_ids_used": []}],
            "context_chars": {}})
        self.assertIn("REALCHOICE", page)
        self.assertNotIn("truncated", page)
        self.assertEqual(page.count("́"), 3)
        self.assertEqual(_one_line("approved" + "́" * 200).count("́"), 3)
        # Ordinary diacritics (<=3 marks) survive untouched.
        self.assertIn("café", _one_line("café"))


class AuditLowercaseZTest(unittest.TestCase):
    def test_lowercase_z_iso_sorts_as_newest_not_oldest(self):
        # Probe: lowercase z is valid ISO 8601 but fromisoformat
        # rejects it, so a newest decision stamped "...z" sorted
        # as oldest (-inf) and fell out of latest-100 entirely.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "a", "question": "q", "choice": "c",
                "confidence": 0.5, "evidence": [], "rejected": [],
                "memory_ids_used": []}
        ds = [dict(base, id=f"d{i}", created_at=1767225600.0 + i)
              for i in range(100)]
        ds.append(dict(base, id="newest-lowerz",
                       created_at="2026-12-01T00:00:00z"))
        ds.append(dict(base, id="frac-lowerz",
                       created_at="2026-06-01T00:00:00.5z"))
        page = render_audit_html({"decisions": ds, "context_chars": {}})
        self.assertIn("newest-lowerz", page)
        self.assertIn("frac-lowerz", page)
        self.assertLess(page.index("Decision:</b> frac-lowerz "),
                        page.index("Decision:</b> newest-lowerz "))


class AuditNumericEpochStringTest(unittest.TestCase):
    def test_quoted_epoch_and_padded_iso_sort_as_newest(self):
        # Probe: a hand-edited export quoting the epoch
        # ("9999999999") or padding the ISO stamp sorted as
        # oldest (-inf), so the newest decision fell out of
        # latest-100 while d0 stayed. "nan"/"inf" strings must
        # still not pose as newest.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "a", "question": "q", "choice": "c",
                "confidence": 0.5, "evidence": [], "rejected": [],
                "memory_ids_used": []}
        ds = [dict(base, id=f"d{i}", created_at=1767225600.0 + i)
              for i in range(100)]
        ds.append(dict(base, id="newest-quoted",
                       created_at="1782864000"))
        ds.append(dict(base, id="padded-iso",
                       created_at=" 2026-06-01T00:00:00+00:00 "))
        ds.append(dict(base, id="nan-string", created_at="nan"))
        ds.append(dict(base, id="inf-string", created_at="1e999"))
        page = render_audit_html({"decisions": ds, "context_chars": {}})
        self.assertIn("newest-quoted", page)
        self.assertIn("padded-iso", page)
        self.assertNotIn("nan-string", page)
        self.assertNotIn("inf-string", page)
        self.assertLess(page.index("Decision:</b> padded-iso "),
                        page.index("Decision:</b> newest-quoted "))


class AuditMetricRecomputeTest(unittest.TestCase):
    def test_saved_pct_recomputed_not_quoted_against_own_counts(self):
        # Probe: a hand-edited export with trace=10000 / raw=100 /
        # saved_pct=99.9 rendered "99.9% less" for a trace 100x
        # larger than raw. The percent is derived: recompute it
        # from the counts shown, ignore the supplied saved_pct,
        # and make no percent claim for unparseable counts.
        from handoff_ledger.audit import render_audit_html
        page = render_audit_html({"decisions": [], "context_chars": {
            "decision_trace": 10000, "raw_replay_measured": 100,
            "saved_pct": 99.9, "note": "n"}})
        self.assertIn("9900.0% more", page)
        self.assertNotIn("99.9% less", page)
        page = render_audit_html({"decisions": [], "context_chars": {
            "decision_trace": 250, "raw_replay_measured": 1000,
            "saved_pct": 1.0, "note": "n"}})
        self.assertIn("75.0% less", page)
        for ctx in ({"decision_trace": "x", "raw_replay_measured": 100,
                     "saved_pct": 99.9},
                    {"decision_trace": 10, "raw_replay_measured": 0,
                     "saved_pct": 99.9},
                    {"decision_trace": -5, "raw_replay_measured": 100,
                     "saved_pct": 99.9},
                    {"decision_trace": float("nan"),
                     "raw_replay_measured": 100, "saved_pct": 99.9}):
            page = render_audit_html({"decisions": [],
                                      "context_chars": ctx})
            self.assertNotIn("% less", page)
            self.assertNotIn("% more", page)


class AuditMetricCountValidityTest(unittest.TestCase):
    def test_invalid_counts_not_quoted_as_chars(self):
        # Probe: recomputing saved_pct was not enough -- the
        # counts themselves were quoted raw, so trace="x"/-5/
        # True/nan rendered "x chars"/"-5 chars"/"True chars"
        # and trace=10.5 rendered "10.5 chars (89.5% less)".
        # A char count is a non-negative integer; anything else
        # drops the metric line (note/disclaimer stays), while
        # quoted plain integers render normalized.
        from handoff_ledger.audit import render_audit_html
        for bad in ("x", -5, True, float("nan"), float("inf"),
                    10.5, "1e2", "-5", "10.5", None, [100]):
            page = render_audit_html({"decisions": [],
                "context_chars": {"decision_trace": bad,
                                  "raw_replay_measured": 100,
                                  "note": "synthetic note"}})
            self.assertNotIn("Context to reload", page, repr(bad))
            self.assertIn("synthetic note", page, repr(bad))
        page = render_audit_html({"decisions": [], "context_chars": {
            "decision_trace": " 250 ", "raw_replay_measured": "1000",
            "note": "n"}})
        self.assertIn("decision trace 250 chars vs measured raw "
                      "replay 1000 chars (75.0% less)", page)
        page = render_audit_html({"decisions": [], "context_chars": {
            "decision_trace": 0, "raw_replay_measured": 0}})
        self.assertIn("decision trace 0 chars vs measured raw "
                      "replay 0 chars.", page)


class AuditMetricHugeQuotedCountTest(unittest.TestCase):
    def test_huge_quoted_count_does_not_crash_page(self):
        # Probe: _count int()-parses a quoted plain integer before
        # the bit_length cap can reject it, so a hand-edited export
        # with a 5000-digit quoted count raises ValueError (Python's
        # 4300-digit int-string limit) and crashes the whole audit
        # page instead of dropping the metric line like every
        # other invalid count.
        from handoff_ledger.audit import render_audit_html
        huge = "9" * 5000
        for ctx in ({"decision_trace": huge,
                     "raw_replay_measured": 100,
                     "note": "synthetic note"},
                    {"decision_trace": 10,
                     "raw_replay_measured": huge,
                     "note": "synthetic note"},
                    {"decision_trace": "+" + huge,
                     "raw_replay_measured": 100,
                     "note": "synthetic note"}):
            page = render_audit_html({"decisions": [],
                                      "context_chars": ctx})
            self.assertNotIn("Context to reload", page)
            self.assertIn("synthetic note", page)
        # Ordinary quoted counts still render normalized.
        page = render_audit_html({"decisions": [], "context_chars": {
            "decision_trace": "250", "raw_replay_measured": "1000",
            "note": "n"}})
        self.assertIn("75.0% less", page)


class AuditConfidenceRangeTest(unittest.TestCase):
    def test_invalid_confidence_not_quoted_as_confidence(self):
        # Probe: the store pins confidence to [0, 1], but the audit
        # page quoted hand-edited values verbatim -- nan / 999 /
        # True / "high" rendered as "(confidence nan)" etc., a
        # derived claim the page cannot stand behind (same class
        # as invalid counts quoted as chars).
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "a", "id": "d1", "created_at": 1000.0,
                "question": "q", "choice": "c", "evidence": [],
                "rejected": [], "memory_ids_used": []}
        for bad in (float("nan"), float("inf"), 999, -0.5, True,
                    "high", "1.5", [0.9], None):
            page = render_audit_html({"decisions": [
                dict(base, confidence=bad)], "context_chars": {}})
            self.assertIn("(confidence invalid; see JSON export)",
                          page, repr(bad))
        for good, shown in ((0.9, "0.9"), (0, "0"), (1, "1"),
                            ("0.75", "0.75")):
            page = render_audit_html({"decisions": [
                dict(base, confidence=good)], "context_chars": {}})
            self.assertIn(f"(confidence {shown})", page, repr(good))


class AuditArtifactSha256Test(unittest.TestCase):
    def test_invalid_artifact_sha256_not_quoted_as_hash(self):
        # Probe: models.Artifact.sha256 is a 64-char lowercase hex
        # digest, but the audit page quoted a hand-edited export
        # verbatim -- sha256="not-a-hash" rendered "(sha256
        # not-a-hash)", a provenance claim the page cannot stand
        # behind (same class as invalid confidence/counts).
        from handoff_ledger.audit import render_audit_html
        for bad in ("not-a-hash", "a" * 63, "a" * 65, "g" * 64,
                    123, None, ["a" * 64]):
            page = render_audit_html({"decisions": [], "artifacts": [
                {"name": "r.pdf", "sha256": bad}]})
            self.assertIn("sha256 invalid; see JSON export)",
                          page, repr(bad))
            self.assertNotIn("not-a-hash", page)
        good = "0123456789abcdef" * 4
        for shown_in in (good, good.upper(), f" {good} "):
            page = render_audit_html({"decisions": [], "artifacts": [
                {"name": "r.pdf", "sha256": shown_in}]})
            self.assertIn(f"sha256 {good})", page, repr(shown_in))


class AuditCreatedAtValidityTest(unittest.TestCase):
    def test_invalid_created_at_not_quoted_as_timestamp(self):
        # Probe: the store pins created_at to a finite non-negative
        # number, but the audit page quoted hand-edited values
        # verbatim -- True / -5 / nan / inf / "not-a-date" rendered
        # as "d1 at True" etc., a provenance claim outside the
        # domain (same class as invalid confidence/sha256/counts).
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "a", "id": "d1", "question": "q",
                "choice": "c", "confidence": 0.5, "evidence": [],
                "rejected": [], "memory_ids_used": []}
        for bad in (True, -5, float("nan"), float("inf"),
                    "not-a-date", "-5", "nan", "1e999", None, "",
                    "1960-01-01T00:00:00Z", [1000.0]):
            page = render_audit_html({"decisions": [
                dict(base, created_at=bad)], "context_chars": {}})
            self.assertIn("d1 at invalid; see JSON export", page,
                          repr(bad))
            self.assertNotIn("<time", page, repr(bad))
        # Valid stamps render ISO-8601 UTC first (auditor-readable)
        # with the exact stored value kept as "(epoch ...)".
        # Probe 2027-01-01: the ISO stamp was bare text, so
        # assistive tech / parsers got no machine-readable time;
        # wrap it in <time datetime=...> (visible text unchanged),
        # invalid stamps stay plain "invalid" with no <time>.
        for good, shown in (
                (1000.0, "1970-01-01T00:16:40Z (epoch 1000.0)"),
                (0, "1970-01-01T00:00:00Z (epoch 0)"),
                ("1782864000",
                 "2026-07-01T00:00:00Z (epoch 1782864000)"),
                (" 2026-06-01T00:00:00+00:00 ",
                 "2026-06-01T00:00:00Z "
                 "(epoch 2026-06-01T00:00:00+00:00)")):
            page = render_audit_html({"decisions": [
                dict(base, created_at=good)], "context_chars": {}})
            iso, _, rest = shown.partition(" ")
            self.assertIn(
                f'd1 at <time datetime="{iso}">{iso}</time> {rest};',
                page, repr(good))


class AuditEmptyEvidenceRejectedTest(unittest.TestCase):
    def test_empty_evidence_or_rejected_not_rendered_blank(self):
        # Probe: the store refuses a decision with empty evidence /
        # rejected (audit invariant: "why this, and what did you
        # reject?"), but a hand-edited export bypasses the store and
        # the audit page rendered <ul></ul> / blank bullets for
        # evidence=[] / ["\u200b"] / rejected=[{option:"",reason:""}]
        # -- a decision with no stated basis presented as normal,
        # same class as invalid confidence/sha256/created_at.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "a", "id": "d1", "created_at": 1000.0,
                "question": "q", "choice": "c", "confidence": 0.5,
                "memory_ids_used": []}
        for ev, rej in (([], []),
                        (["\u200b"], [{"option": " ", "reason": ""}]),
                        ([""], ["\u200b"])):
            page = render_audit_html({"decisions": [
                dict(base, evidence=ev, rejected=rej)],
                "context_chars": {}})
            self.assertNotIn("<ul></ul>", page, (ev, rej))
            self.assertNotIn("<li></li>", page, (ev, rej))
            self.assertIn("<p>Evidence:</p>"
                          "<ul aria-label=\"Evidence for decision 1\">"
                          "<li>invalid; see "
                          "JSON export</li></ul>", page, (ev, rej))
            self.assertIn("invalid; see JSON export</li></ul>"
                          "</section>", page, (ev, rej))
        # Real evidence / rejected entries still render verbatim.
        page = render_audit_html({"decisions": [dict(
            base, evidence=["log line"],
            rejected=[{"option": "rollback", "reason": "risky"}])],
            "context_chars": {}})
        self.assertIn("<li>log line</li>", page)
        self.assertIn("<li>rollback -- risky</li>", page)


class AuditBlankRequiredFieldsTest(unittest.TestCase):
    def test_blank_required_fields_not_rendered_blank(self):
        # Probe: the store refuses blank agent/id/question/choice and
        # blank artifact names, and empty evidence/rejected was just
        # pinned invalid -- but the remaining required fields still
        # rendered blank from a hand-edited export: agent=" " gave
        # <h2> </h2>, id="" gave "Decision:  at ...", question/choice
        # zero-width gave blank Q/Choice lines, memory_ids_used=[" "]
        # gave "Memories consulted:  " (not "none", not invalid), and
        # a blank artifact name / bare "" artifact gave nameless /
        # empty <li>. A decision with no stated who/what/choice was
        # presented as normal, same class as empty evidence.
        from handoff_ledger.audit import render_audit_html
        page = render_audit_html({
            "decisions": [{"agent": " ", "id": "", "created_at": 1000.0,
                           "question": "\u200b", "choice": "",
                           "confidence": 0.5, "evidence": ["e"],
                           "rejected": [{"option": "x", "reason": "y"}],
                           "memory_ids_used": [" ", ""]}],
            "artifacts": [{"name": " ", "sha256": "a" * 64}, ""],
            "context_chars": {}})
        self.assertIn(">invalid; see JSON export</h2>", page)
        self.assertIn("<b>Decision:</b> invalid; see JSON export at "
                      '<time datetime="1970-01-01T00:16:40Z">'
                      "1970-01-01T00:16:40Z</time> (epoch 1000.0);",
                      page)
        self.assertIn("<b>Memories consulted:</b> invalid; see JSON "
                      "export, invalid; see JSON export</p>", page)
        self.assertIn("<p><b>Q:</b> invalid; see JSON export</p>", page)
        self.assertIn("<p><b>Choice:</b> invalid; see JSON export "
                      "(confidence 0.5)</p>", page)
        self.assertIn("<li>invalid; see JSON export (id invalid; "
                      "see JSON export, produced by invalid; see "
                      "JSON export, sha256 " + "a" * 64 + ")</li>",
                      page)
        self.assertIn("<li>invalid; see JSON export</li></ul>"
                      "</section>", page)
        self.assertNotIn("> </h2>", page)
        self.assertNotIn("<li></li>", page)
        # Real values still render verbatim; empty memory list is
        # still the legitimate "none", not invalid.
        page = render_audit_html({
            "decisions": [{"agent": "intake", "id": "d1",
                           "created_at": 1000.0, "question": "why?",
                           "choice": "known-pattern", "confidence": 0.5,
                           "evidence": ["e"],
                           "rejected": [{"option": "x", "reason": "y"}],
                           "memory_ids_used": []}],
            "artifacts": [{"id": "art_9", "name": "r.pdf",
                           "produced_by": "approver",
                           "sha256": "b" * 64}],
            "context_chars": {}})
        self.assertIn(">intake</h2>", page)
        self.assertIn("<b>Memories consulted:</b> none</p>", page)
        self.assertIn("<li>r.pdf (id art_9, produced by approver, "
                      "sha256 " + "b" * 64 + ")</li>", page)


class AuditCoherenceDuplicatesTest(unittest.TestCase):
    def test_incoherent_decision_not_rendered_as_normal(self):
        # Probe: the store refuses duplicate decision ids (identity
        # key), a choice that is also a rejected option, and repeated
        # evidence / rejected options / memory ids -- but a hand-edited
        # export bypassing the store rendered all of them as normal:
        # two sections "d1"/"D1" (provenance tie-back ambiguous),
        # Choice: rollback beside Rejected: Rollback, and duplicated
        # evidence/memory entries inflating the trace. Same class as
        # blank/invalid fields: incoherent entries read invalid.
        from handoff_ledger.audit import render_audit_html
        base = dict(agent="intake", question="q?", choice="rollback",
                    confidence=0.5, evidence=["log", "Log "],
                    rejected=[{"option": "Rollback", "reason": "risky"},
                              {"option": "rollback", "reason": "again"}],
                    memory_ids_used=["m1", "M1"])
        page = render_audit_html({"decisions": [
            dict(base, id="d1", created_at=1000.0),
            dict(base, id="D1", created_at=1001.0)],
            "context_chars": {}})
        self.assertNotIn("<b>Decision:</b> d1 at", page)
        self.assertNotIn("<b>Decision:</b> D1 at", page)
        self.assertEqual(page.count(
            "<b>Decision:</b> invalid; see JSON export at"), 2)
        self.assertNotIn("<li>Rollback -- risky</li>", page)
        self.assertNotIn("<li>Log </li>", page)
        self.assertIn("<li>log</li><li>invalid; see JSON export</li>",
                      page)
        self.assertIn("<b>Memories consulted:</b> m1, "
                      "invalid; see JSON export</p>", page)
        # A coherent decision still renders verbatim.
        page = render_audit_html({"decisions": [dict(
            base, id="d9", created_at=1000.0, evidence=["log"],
            rejected=[{"option": "scale", "reason": "costly"}],
            memory_ids_used=["m1"])], "context_chars": {}})
        self.assertIn("<b>Decision:</b> d9 at "
                      '<time datetime="1970-01-01T00:16:40Z">'
                      "1970-01-01T00:16:40Z</time> (epoch 1000.0);",
                      page)
        # Audit page must be readable on a phone-width screen too.
        self.assertIn('name="viewport"', page)
        self.assertIn("<p><b>Choice:</b> rollback (confidence 0.5)</p>",
                      page)
        self.assertIn("<li>scale -- costly</li>", page)


class AuditArtifactProvenanceTest(unittest.TestCase):
    def test_artifact_id_and_producer_rendered_and_exported(self):
        # Probe: cli export dropped Artifact.id/produced_by and the
        # audit page rendered name+sha only, so two same-name
        # artifacts with different content (store identity is id,
        # names may repeat) were indistinguishable and who produced
        # either was unreconstructable from the audit story.
        from handoff_ledger.audit import render_audit_html
        from handoff_ledger.cli import run_demo
        page = render_audit_html({"decisions": [], "artifacts": [
            {"id": "art_1", "name": "status-post.md",
             "produced_by": "approver", "sha256": "a" * 64},
            {"id": "art_2", "name": "status-post.md",
             "produced_by": "investigator", "sha256": "b" * 64},
            {"name": "orphan.md", "sha256": "c" * 64}],
            "context_chars": {}})
        self.assertIn("status-post.md (id art_1, produced by "
                      "approver, sha256 " + "a" * 64 + ")", page)
        self.assertIn("status-post.md (id art_2, produced by "
                      "investigator, sha256 " + "b" * 64 + ")", page)
        # Missing id/producer is outside the store domain: invalid,
        # not silently normal.
        self.assertIn("orphan.md (id invalid; see JSON export, "
                      "produced by invalid; see JSON export, "
                      "sha256 " + "c" * 64 + ")", page)
        demo = run_demo()
        self.assertTrue(demo["artifacts"][0]["id"])
        self.assertTrue(demo["artifacts"][0]["produced_by"])
        self.assertIn(demo["artifacts"][0]["id"],
                      render_audit_html(demo))


class AuditFutureCreatedAtTest(unittest.TestCase):
    def test_future_created_at_not_quoted_or_sorted_newest(self):
        # Probe: the store rejects created_at beyond now+300s
        # (future-dated records lock newest-word-wins ordering),
        # but the audit page quoted a hand-edited +10y stamp
        # verbatim and sorted it newest, so it could push real
        # decisions out of latest-100. Same domain, same rule:
        # beyond the store's skew allowance is invalid, not a
        # timestamp; within-skew stays valid.
        import time
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "a", "id": "d1", "question": "q",
                "choice": "c", "confidence": 0.5, "evidence": ["e"],
                "rejected": [{"option": "x", "reason": "r"}],
                "memory_ids_used": []}
        now = time.time()
        for bad in (now + 10 * 365 * 86400, now + 3600,
                    str(now + 10 * 365 * 86400)):
            page = render_audit_html({"decisions": [
                dict(base, created_at=bad)], "context_chars": {}})
            self.assertIn("d1 at invalid; see JSON export", page,
                          repr(bad))
        page = render_audit_html({"decisions": [
            dict(base, created_at=now + 60)], "context_chars": {}})
        self.assertNotIn("d1 at invalid", page)
        # A future stamp must not evict a real decision from
        # latest-100: 100 real + 1 future keeps all 100 real.
        ds = [dict(base, id=f"d{i}", created_at=1000.0 + i)
              for i in range(100)]
        ds.append(dict(base, id="future",
                       created_at=now + 10 * 365 * 86400))
        page = render_audit_html({"decisions": ds,
                                  "context_chars": {}})
        self.assertIn("Decision:</b> d0 ", page)
        self.assertNotIn("Decision:</b> future ", page)


class AuditNonStringFieldTest(unittest.TestCase):
    def test_non_string_fields_not_quoted_as_normal(self):
        # Probe: the store refuses non-string agent/id/question/
        # choice/evidence/rejected/memory ids and artifact
        # name/id/produced_by (agent=123, id=123 rejected at
        # write), but the audit page quoted a hand-edited export
        # verbatim -- agent=True rendered "<h2>True</h2>", id=123
        # and memory 42 read as normal provenance (same class as
        # invalid confidence/sha256/created_at). Non-strings are
        # outside the domain: invalid, never quoted; real strings
        # still render.
        from handoff_ledger.audit import render_audit_html
        page = render_audit_html({"decisions": [{
            "agent": True, "id": 123, "created_at": 1700000000,
            "question": 4.5, "choice": "keep", "confidence": 0.5,
            "evidence": [123],
            "rejected": [{"option": 9, "reason": True}],
            "memory_ids_used": [42]}],
            "artifacts": [{"name": 7, "id": 8, "produced_by": 9,
                           "sha256": "a" * 64}],
            "context_chars": {}})
        self.assertNotIn(">True</h2>", page)
        self.assertNotIn("Decision:</b> 123 ", page)
        self.assertNotIn("Memories consulted:</b> 42", page)
        self.assertNotIn("<li>123</li>", page)
        self.assertNotIn("<li>7 (id 8, produced by 9", page)
        self.assertIn("invalid; see JSON export", page)
        self.assertIn("Choice:</b> keep", page)


class AuditBareArtifactTest(unittest.TestCase):
    def test_bare_string_artifact_not_rendered_as_normal(self):
        # Probe: a dict artifact missing id/produced_by/sha256
        # renders invalid (provenance pin), but a hand-edited
        # bare-string artifact bypassed it entirely --
        # artifacts=["report.pdf"] rendered "<li>report.pdf</li>"
        # as a normal artifact with no id, producer or hash to
        # tie back. Non-dict artifact = outside the domain.
        from handoff_ledger.audit import render_audit_html
        for artifacts in (["report.pdf"], "report.pdf"):
            page = render_audit_html({"decisions": [],
                                      "artifacts": artifacts,
                                      "context_chars": {}})
            self.assertNotIn("<li>report.pdf</li>", page)
            self.assertIn("<li>invalid; see JSON export</li>", page)
        page = render_audit_html({"decisions": [], "artifacts": [{
            "id": "art_1", "name": "report.pdf",
            "produced_by": "investigator", "sha256": "a" * 64}],
            "context_chars": {}})
        self.assertIn("report.pdf (id art_1, produced by "
                      "investigator, sha256 " + "a" * 64 + ")", page)


class AuditZeroTraceWithDecisionsTest(unittest.TestCase):
    def test_zero_trace_with_decisions_not_100_pct_less(self):
        # Probe: decision_trace is defined (cli) as the summed
        # Decision JSON chars, so a page carrying decisions cannot
        # have a 0-char trace -- yet a hand-edited export rendered
        # "decision trace 0 chars vs measured raw replay 10000
        # chars (100.0% less)" above the very decisions it claims
        # cost nothing to reload. Metric/decision incoherence is
        # invalid like an out-of-domain count: drop the metric
        # claim, keep the note; a real trace still renders.
        from handoff_ledger.audit import render_audit_html
        decision = {"id": "d1", "agent": "a", "created_at": 1700000000,
                    "question": "q", "choice": "c", "confidence": 0.5,
                    "evidence": ["e"],
                    "rejected": [{"option": "x", "reason": "y"}],
                    "memory_ids_used": []}
        page = render_audit_html({"decisions": [decision],
                                  "context_chars": {
                                      "decision_trace": 0,
                                      "raw_replay_measured": 10000,
                                      "note": "synthetic thread"}})
        self.assertNotIn("100.0% less", page)
        self.assertNotIn("decision trace 0 chars", page)
        self.assertIn("synthetic thread", page)
        self.assertIn("Choice:</b> c", page)
        page = render_audit_html({"decisions": [decision],
                                  "context_chars": {
                                      "decision_trace": 250,
                                      "raw_replay_measured": 1000}})
        self.assertIn("decision trace 250 chars vs measured raw "
                      "replay 1000 chars (75.0% less)", page)


class AuditZeroRawWithDecisionsTest(unittest.TestCase):
    def test_zero_raw_with_decisions_not_quoted_as_baseline(self):
        # Probe: mirror of the zero-trace pin -- raw_replay is the
        # measured chars of the thread the decisions came from, so
        # a page carrying decisions cannot have a 0-char raw
        # baseline, yet a hand-edited export rendered "decision
        # trace 250 chars vs measured raw replay 0 chars" above
        # those decisions (no percent, but the incoherent baseline
        # itself quoted as measured fact). Drop the metric claim,
        # keep the note; a real baseline still renders, and the
        # empty-decisions 0/0 page is unaffected.
        from handoff_ledger.audit import render_audit_html
        decision = {"id": "d1", "agent": "a", "created_at": 1700000000,
                    "question": "q", "choice": "c", "confidence": 0.5,
                    "evidence": ["e"],
                    "rejected": [{"option": "x", "reason": "y"}],
                    "memory_ids_used": []}
        page = render_audit_html({"decisions": [decision],
                                  "context_chars": {
                                      "decision_trace": 250,
                                      "raw_replay_measured": 0,
                                      "note": "synthetic thread"}})
        self.assertNotIn("raw replay 0 chars", page)
        self.assertNotIn("Context to reload", page)
        self.assertIn("synthetic thread", page)
        self.assertIn("Choice:</b> c", page)
        page = render_audit_html({"decisions": [decision],
                                  "context_chars": {
                                      "decision_trace": 250,
                                      "raw_replay_measured": 1000}})
        self.assertIn("decision trace 250 chars vs measured raw "
                      "replay 1000 chars (75.0% less)", page)


class AuditSubMinimumTraceTest(unittest.TestCase):
    def test_trace_below_minimum_decision_json_not_quoted(self):
        # Probe: zero trace with decisions is pinned, but a
        # sub-minimum trace is not -- decision_trace is the summed
        # Decision JSON chars (cli), and the shortest valid store
        # Decision JSON (1-char agent/question/choice/evidence/
        # rejected option+reason/id, confidence 0, created_at 0)
        # is 179 chars, so trace=1 beside one decision rendered
        # "decision trace 1 chars ... (100.0% less)" above that
        # decision. Drop the metric claim below 179/decision,
        # keep the note; a trace at the floor still renders.
        from handoff_ledger.audit import render_audit_html
        decision = {"id": "d1", "agent": "a", "created_at": 1700000000,
                    "question": "q", "choice": "c", "confidence": 0.5,
                    "evidence": ["e"],
                    "rejected": [{"option": "x", "reason": "y"}],
                    "memory_ids_used": []}
        for trace in (1, 100, 178):
            page = render_audit_html({"decisions": [decision],
                                      "context_chars": {
                                          "decision_trace": trace,
                                          "raw_replay_measured": 10000,
                                          "note": "synthetic thread"}})
            self.assertNotIn("Context to reload", page, trace)
            self.assertIn("synthetic thread", page, trace)
            self.assertIn("Choice:</b> c", page, trace)
        page = render_audit_html({"decisions": [decision],
                                  "context_chars": {
                                      "decision_trace": 179,
                                      "raw_replay_measured": 1000}})
        self.assertIn("decision trace 179 chars vs measured raw "
                      "replay 1000 chars (82.1% less)", page)


class AuditOverlongIdentityTest(unittest.TestCase):
    def test_identity_over_store_cap_not_quoted_as_provenance(self):
        # Probe: the store caps identity fields (agent, decision
        # id, memory id, artifact id, produced_by) at 128 chars,
        # but the audit page rendered a hand-edited 150-char
        # agent/id/memory/artifact-id/producer verbatim as normal
        # provenance (its display cap is 200) -- an identity the
        # store could never have recorded, presented as the
        # tie-back key. Over-cap identity reads invalid, like
        # non-string identity; a 128-char identity still renders.
        from handoff_ledger.audit import render_audit_html
        decision = {"id": "d" * 150, "agent": "a" * 150,
                    "created_at": 1700000000, "question": "q",
                    "choice": "c", "confidence": 0.5,
                    "evidence": ["e"],
                    "rejected": [{"option": "x", "reason": "y"}],
                    "memory_ids_used": ["m" * 150]}
        page = render_audit_html({
            "decisions": [decision],
            "artifacts": [{"id": "i" * 150, "name": "r.pdf",
                           "produced_by": "p" * 150,
                           "sha256": "a" * 64}],
            "context_chars": {}})
        for over in ("a" * 150, "d" * 150, "m" * 150,
                     "i" * 150, "p" * 150):
            self.assertNotIn(over, page)
        self.assertIn("invalid; see JSON export", page)
        self.assertIn("Choice:</b> c", page)
        ok = dict(decision, id="d" * 128, agent="a" * 128,
                  memory_ids_used=["m" * 128])
        page = render_audit_html({"decisions": [ok],
                                  "context_chars": {}})
        self.assertIn("a" * 128, page)
        self.assertIn("d" * 128, page)
        self.assertIn("m" * 128, page)


class AuditOverCapListCountTest(unittest.TestCase):
    def test_lists_over_store_count_cap_not_quoted_as_normal(self):
        # Probe: the store caps evidence/rejected at 100 items and
        # memory_ids_used at 1000, but the audit page rendered a
        # hand-edited 101-evidence / 101-rejected / 1001-memory
        # decision as normal, first items plus "... and 91/981
        # more omitted" -- a decision the store could never have
        # recorded, presented as a normal trace (same class as
        # overlong identity). Over-cap lists read invalid; lists
        # exactly at the cap still render with omitted counts.
        from handoff_ledger.audit import render_audit_html
        decision = {"id": "d1", "agent": "alice",
                    "created_at": 1700000000, "question": "q",
                    "choice": "c", "confidence": 0.5,
                    "evidence": [f"e{i}" for i in range(101)],
                    "rejected": [{"option": f"r{i}", "reason": "x"}
                                 for i in range(101)],
                    "memory_ids_used": [f"m{i}" for i in range(1001)]}
        page = render_audit_html({"decisions": [decision],
                                  "context_chars": {}})
        self.assertNotIn("more evidence items omitted", page)
        self.assertNotIn("more rejected options omitted", page)
        self.assertNotIn("981 more omitted", page)
        self.assertNotIn("<li>e0</li>", page)
        self.assertIn("invalid; see JSON export", page)
        self.assertIn("Choice:</b> c", page)
        ok = dict(decision,
                  evidence=[f"e{i}" for i in range(100)],
                  rejected=[{"option": f"r{i}", "reason": "x"}
                            for i in range(100)],
                  memory_ids_used=[f"m{i}" for i in range(1000)])
        page = render_audit_html({"decisions": [ok],
                                  "context_chars": {}})
        self.assertIn("and 90 more evidence items omitted", page)
        self.assertIn("and 90 more rejected options omitted", page)
        self.assertIn("and 980 more omitted", page)


class AuditOverlongContentTest(unittest.TestCase):
    def test_content_over_store_cap_not_quoted_as_normal(self):
        # Probe: the store caps content fields (question, choice,
        # evidence, rejected option/reason, artifact name) at
        # 10000 chars, and over-cap identity/list counts already
        # read invalid -- but a hand-edited 10001-char question/
        # choice/evidence/option/reason/name still rendered its
        # first 300 chars plus an omitted count as a normal
        # trace the store could never have recorded. Over-cap
        # content reads invalid; exactly 10000 still renders
        # truncated with its omitted count.
        from handoff_ledger.audit import render_audit_html
        over = "z" * 10001
        decision = {"id": "d1", "agent": "alice",
                    "created_at": 1700000000, "question": over,
                    "choice": over, "confidence": 0.5,
                    "evidence": [over],
                    "rejected": [{"option": over, "reason": over}],
                    "memory_ids_used": []}
        page = render_audit_html({
            "decisions": [decision],
            "artifacts": [{"id": "a1", "name": over,
                           "produced_by": "alice",
                           "sha256": "a" * 64}],
            "context_chars": {}})
        self.assertNotIn("z" * 300, page)
        self.assertIn("invalid; see JSON export", page)
        ok = dict(decision, question="q" * 10000,
                  choice="c", evidence=["e"],
                  rejected=[{"option": "x", "reason": "y"}])
        page = render_audit_html({"decisions": [ok],
                                  "context_chars": {}})
        self.assertIn("q" * 300, page)
        self.assertIn("9700 chars omitted", page)


class AuditCoherenceBeyondDisplayCapTest(unittest.TestCase):
    def test_coherence_violation_in_omitted_tail_not_normal(self):
        # Probe: the store refuses duplicate evidence, duplicate
        # or choice-equal rejected options, and duplicate memory
        # ids anywhere in the list, but the audit page only
        # coherence-checked the displayed slice (10/10/20) -- an
        # 11th evidence repeating the 1st, an 11th rejected
        # option equal to the choice, or a 21st memory id
        # repeating the 1st rendered as a clean "... and 1 more
        # omitted" normal trace. A violation in the omitted tail
        # reads invalid instead of the omitted count; a clean
        # tail still renders its omitted count.
        from handoff_ledger.audit import render_audit_html
        base = {"id": "d1", "agent": "alice",
                "created_at": 1700000000, "question": "q",
                "choice": "c", "confidence": 0.5,
                "evidence": ["e"],
                "rejected": [{"option": "x", "reason": "y"}],
                "memory_ids_used": []}
        bad = dict(base,
                   evidence=[f"e{i}" for i in range(10)] + ["E0"],
                   rejected=[{"option": f"r{i}", "reason": "x"}
                             for i in range(10)]
                   + [{"option": " C ", "reason": "x"}],
                   memory_ids_used=[f"m{i}" for i in range(20)]
                   + ["M0"])
        page = render_audit_html({"decisions": [bad],
                                  "context_chars": {}})
        self.assertNotIn("more evidence items omitted", page)
        self.assertNotIn("more rejected options omitted", page)
        self.assertNotIn("and 1 more omitted", page)
        self.assertIn("invalid; see JSON export", page)
        self.assertIn("Choice:</b> c", page)
        ok = dict(base,
                  evidence=[f"e{i}" for i in range(11)],
                  rejected=[{"option": f"r{i}", "reason": "x"}
                            for i in range(11)],
                  memory_ids_used=[f"m{i}" for i in range(21)])
        page = render_audit_html({"decisions": [ok],
                                  "context_chars": {}})
        self.assertIn("and 1 more evidence items omitted", page)
        self.assertIn("and 1 more rejected options omitted", page)
        self.assertIn("and 1 more omitted", page)

    def test_audit_omitted_tail_invalid_items_read_invalid(self):
        # Probe: tail coherence (duplicates) was pinned last
        # round, but tail validity was not -- an 11th evidence
        # that is blank, an 11th rejected with a blank reason, a
        # 21st memory id that is not a string, or a 101st
        # artifact that is a bare string all hid behind a clean
        # "... more omitted" line, though each would read
        # invalid inside the displayed slice and the store
        # could never have recorded the decision/artifact set.
        # An invalid omitted-tail item makes the omitted line
        # read invalid; a clean tail keeps its omitted count.
        from handoff_ledger.audit import render_audit_html
        base = {"id": "d1", "agent": "alice",
                "created_at": 1700000000, "question": "q",
                "choice": "c", "confidence": 0.5,
                "evidence": ["e"],
                "rejected": [{"option": "x", "reason": "y"}],
                "memory_ids_used": []}
        bad = dict(base,
                   evidence=[f"e{i}" for i in range(10)] + ["   "],
                   rejected=[{"option": f"r{i}", "reason": "x"}
                             for i in range(10)]
                   + [{"option": "r10", "reason": ""}],
                   memory_ids_used=[f"m{i}" for i in range(20)]
                   + [123])
        arts = [{"id": f"a{i}", "name": f"n{i}",
                 "produced_by": "alice", "sha256": "a" * 64}
                for i in range(100)] + ["bare-string"]
        page = render_audit_html({"decisions": [bad],
                                  "artifacts": arts,
                                  "context_chars": {}})
        self.assertNotIn("more evidence items omitted", page)
        self.assertNotIn("more rejected options omitted", page)
        self.assertNotIn("and 1 more omitted", page)
        self.assertNotIn("more artifacts omitted", page)
        self.assertIn("invalid; see JSON export", page)
        self.assertIn("Choice:</b> c", page)
        ok_arts = arts[:100] + [{"id": "a100", "name": "n100",
                                 "produced_by": "alice",
                                 "sha256": "b" * 64}]
        page = render_audit_html({"decisions": [],
                                  "artifacts": ok_arts,
                                  "context_chars": {}})
        self.assertIn("and 1 more artifacts omitted", page)
        self.assertNotIn("invalid; see JSON export", page)


class AuditOmittedDecisionInvalidTest(unittest.TestCase):
    def test_invalid_earlier_decision_not_clean_omitted(self):
        # Probe: omitted-tail validity was pinned for evidence /
        # rejected / memory / artifacts, but the decisions list
        # itself was not -- with 101 decisions the earliest one
        # (blank agent, confidence 999, empty evidence) fell out
        # of latest-100 and the header still read a clean
        # "1 earlier omitted", presenting a trace the store
        # could never have recorded as normal. An invalid
        # omitted decision makes the header read invalid; a
        # clean omitted decision keeps the exact omitted count.
        from handoff_ledger.audit import render_audit_html
        def dec(i, **kw):
            d = {"id": f"d{i}", "agent": "alice",
                 "created_at": 1700000000 + i, "question": "q",
                 "choice": "c", "confidence": 0.5,
                 "evidence": ["e"],
                 "rejected": [{"option": "x", "reason": "y"}],
                 "memory_ids_used": []}
            d.update(kw)
            return d
        bad = [dec(0, agent="  ", confidence=999, evidence=[])] \
            + [dec(i) for i in range(1, 101)]
        page = render_audit_html({"decisions": bad,
                                  "context_chars": {}})
        self.assertIn("1 earlier omitted, invalid; see JSON export",
                      page)
        ok = [dec(i) for i in range(101)]
        page = render_audit_html({"decisions": ok,
                                  "context_chars": {}})
        self.assertIn("1 earlier omitted; full trace in JSON export",
                      page)
        self.assertNotIn("invalid; see JSON export", page)


class AuditNonCanonicalIdentityTest(unittest.TestCase):
    def test_padded_or_invisible_identity_not_quoted_as_provenance(self):
        # Probe: the store refuses padded / double-spaced /
        # invisible-char identity (" alice ", "alice  smith",
        # "alice\u200bsmith" are second, uncitable identities),
        # but the audit page quoted all three verbatim as normal
        # provenance -- the zero-width one even rendered cleaned
        # as a clean-looking "alicesmith". Non-canonical identity
        # reads invalid at every identity slot; canonical
        # single-space identity still renders.
        from handoff_ledger.audit import render_audit_html
        d = {"id": " d1 ", "agent": " alice ",
             "created_at": 1700000000, "question": "q",
             "choice": "c", "confidence": 0.5,
             "evidence": ["e"],
             "rejected": [{"option": "x", "reason": "y"}],
             "memory_ids_used": [" m1 ", "alice\u200bsmith"]}
        page = render_audit_html(
            {"decisions": [d], "context_chars": {},
             "artifacts": [{"id": " a1 ", "name": "r.pdf",
                            "produced_by": "alice  smith",
                            "sha256": "a" * 64}]})
        self.assertNotIn("> alice </h2>", page)
        self.assertNotIn(" d1  at", page)
        self.assertNotIn("alicesmith", page)
        self.assertNotIn("alice  smith", page)
        self.assertGreaterEqual(
            page.count("invalid; see JSON export"), 6)
        ok = dict(d, id="d1", agent="alice smith",
                  memory_ids_used=["m1"])
        page = render_audit_html(
            {"decisions": [ok], "context_chars": {},
             "artifacts": [{"id": "a1", "name": "r.pdf",
                            "produced_by": "alice smith",
                            "sha256": "a" * 64}]})
        self.assertIn(">alice smith</h2>", page)
        self.assertNotIn("invalid; see JSON export", page)


class AuditLookalikeIdentityTest(unittest.TestCase):
    def test_lookalike_identity_not_quoted_as_provenance(self):
        # Probe: canonical-form identity was pinned last round,
        # but the store's identity domain is wider -- mixed-
        # script homoglyph ("<CYRILLIC A>lice" renders as
        # "alice"), fullwidth compatibility form, token starting
        # with a combining mark and small-capital lookalike are
        # all refused at write as second owner identities, yet
        # the audit page quoted each verbatim as normal
        # provenance. Lookalike identity reads invalid at every
        # identity slot; ordinary accented / CJK-beside-Latin
        # identity the store accepts still renders.
        from handoff_ledger.audit import render_audit_html
        d = {"id": "\uff441", "agent": "\u0430lice",
             "created_at": 1700000000, "question": "q",
             "choice": "c", "confidence": 0.5,
             "evidence": ["e"],
             "rejected": [{"option": "x", "reason": "y"}],
             "memory_ids_used": ["alice \u0301"]}
        page = render_audit_html(
            {"decisions": [d], "context_chars": {},
             "artifacts": [{"id": "a1", "name": "r.pdf",
                            "produced_by": "\u1d00lice",
                            "sha256": "a" * 64}]})
        self.assertNotIn(">\u0430lice</h2>", page)
        self.assertNotIn("\uff441 at", page)
        self.assertNotIn("\u1d00lice", page)
        self.assertGreaterEqual(
            page.count("invalid; see JSON export"), 4)
        ok = dict(d, id="d1", agent="Jos\u00e9 \u674e",
                  memory_ids_used=["m1"])
        page = render_audit_html(
            {"decisions": [ok], "context_chars": {},
             "artifacts": [{"id": "a1", "name": "r.pdf",
                            "produced_by": "alice smith",
                            "sha256": "a" * 64}]})
        self.assertIn(">Jos\u00e9 \u674e</h2>", page)
        self.assertNotIn("invalid; see JSON export", page)


class AuditUnrecordableContentTest(unittest.TestCase):
    def test_surrogate_or_mark_only_content_not_quoted_as_trace(self):
        # Probe: identity validity now delegates to the store
        # check, but content validity only checked type/length/
        # cleaned-visibility. The store refuses content with a
        # lone surrogate (unencodable) or combining marks only
        # (no base character), yet the page rendered
        # "approved<surrogate>" cleaned as a normal question and
        # a marks-only choice as a normal decision -- a trace
        # the store could never have recorded. Unrecordable
        # content reads invalid at every content slot; ordinary
        # punctuation/accented content the store accepts renders.
        from handoff_ledger.audit import render_audit_html
        d = {"id": "d1", "agent": "alice",
             "created_at": 1700000000,
             "question": "approved\ud800", "choice": "\u0301\u0301",
             "confidence": 0.5, "evidence": ["e\udfffv"],
             "rejected": [{"option": "x", "reason": "\u0302"}],
             "memory_ids_used": []}
        page = render_audit_html(
            {"decisions": [d], "context_chars": {},
             "artifacts": [{"id": "a1", "name": "r\ud800.pdf",
                            "produced_by": "alice",
                            "sha256": "a" * 64}]})
        self.assertNotIn("approved", page)
        self.assertGreaterEqual(
            page.count("invalid; see JSON export"), 5)
        ok = dict(d, question="caf\u00e9 ok?", choice="ship it!",
                  evidence=["e1"],
                  rejected=[{"option": "x", "reason": "y"}])
        page = render_audit_html(
            {"decisions": [ok], "context_chars": {},
             "artifacts": [{"id": "a1", "name": "r.pdf",
                            "produced_by": "alice",
                            "sha256": "a" * 64}]})
        self.assertIn("caf\u00e9 ok?", page)
        self.assertNotIn("invalid; see JSON export", page)


class AuditRejectedExtraKeyTest(unittest.TestCase):
    def test_rejected_entry_with_extra_keys_not_quoted_as_trace(self):
        # Probe: the store refuses rejected entries whose keys are
        # not exactly {option, reason} (an extra key can carry a
        # non-serializable value that only crashes export later),
        # yet the audit page rendered {"option": "x", "reason":
        # "y", "approved_by": "ceo"} as a normal "x -- y" line --
        # a trace the store could never have recorded, presented
        # as normal provenance. Extra-key entries read invalid in
        # the displayed slice, the omitted tail and the omitted
        # earlier header; exact-key entries still render.
        from handoff_ledger.audit import render_audit_html
        base = {"id": "d1", "agent": "alice",
                "created_at": 1700000000, "question": "q",
                "choice": "c", "confidence": 0.5,
                "evidence": ["e"], "memory_ids_used": []}
        bad = dict(base, rejected=[{"option": "x", "reason": "y",
                                    "approved_by": "ceo"}])
        page = render_audit_html({"decisions": [bad],
                                  "context_chars": {}})
        self.assertNotIn("x -- y", page)
        self.assertIn("invalid; see JSON export", page)
        tail = dict(base, rejected=[{"option": f"o{i}",
                                     "reason": "r"}
                                    for i in range(10)]
                    + [{"option": "o10", "reason": "r",
                        "approved_by": "ceo"}])
        page = render_audit_html({"decisions": [tail],
                                  "context_chars": {}})
        self.assertNotIn("more rejected options omitted", page)
        self.assertIn("invalid; see JSON export", page)
        many = [dict(base, id=f"d{i}", created_at=1700000000 + i,
                     rejected=[{"option": "x", "reason": "y"}])
                for i in range(101)]
        many[0] = dict(many[0], rejected=[{"option": "x",
                                           "reason": "y",
                                           "approved_by": "ceo"}])
        page = render_audit_html({"decisions": many,
                                  "context_chars": {}})
        self.assertIn("earlier omitted, invalid", page)
        ok = dict(base, rejected=[{"option": "x", "reason": "y"}])
        page = render_audit_html({"decisions": [ok],
                                  "context_chars": {}})
        self.assertIn("x -- y", page)
        self.assertNotIn("invalid; see JSON export", page)


class AuditArtifactExtraKeyTest(unittest.TestCase):
    def test_artifact_entry_with_extra_keys_not_quoted_as_trace(self):
        # Probe: the cli export artifact shape is exactly
        # {id, name, produced_by, sha256}, yet a hand-edited
        # artifact carrying an extra "approved_by": "ceo" key
        # rendered as a normal provenance line, invalid count 0
        # -- same class as rejected extra keys. Extra-key
        # artifacts read invalid in the displayed slice and the
        # omitted tail; exact-shape artifacts still render.
        from handoff_ledger.audit import render_audit_html
        good = {"id": "art_1", "name": "r.pdf",
                "produced_by": "alice", "sha256": "a" * 64}
        bad = dict(good, approved_by="ceo")
        page = render_audit_html({"decisions": [],
                                  "artifacts": [bad],
                                  "context_chars": {}})
        self.assertNotIn("r.pdf (id art_1", page)
        self.assertIn("<li>invalid; see JSON export</li>", page)
        arts = [dict(good, id=f"a{i}", name=f"n{i}")
                for i in range(100)] + [dict(bad, id="a100")]
        page = render_audit_html({"decisions": [],
                                  "artifacts": arts,
                                  "context_chars": {}})
        self.assertNotIn("more artifacts omitted", page)
        self.assertIn("invalid; see JSON export", page)
        page = render_audit_html({"decisions": [],
                                  "artifacts": [good],
                                  "context_chars": {}})
        self.assertIn("r.pdf (id art_1, produced by alice, "
                      "sha256 " + "a" * 64 + ")", page)
        self.assertNotIn("invalid; see JSON export", page)


class AuditDecisionExtraKeyTest(unittest.TestCase):
    def test_decision_entry_with_extra_keys_not_quoted_as_trace(self):
        # Probe: rejected/artifact extra keys already read
        # invalid, but the decision entry itself did not -- the
        # export shape is exactly the Decision fields, yet a
        # hand-edited decision carrying "approved_by": "ceo"
        # rendered as a normal trace, invalid count 0, and an
        # extra-key earliest decision hid behind a clean
        # "earlier omitted" header. Extra-key decisions read
        # invalid in the displayed slice and the omitted
        # header; exact-shape decisions still render.
        from handoff_ledger.audit import render_audit_html
        base = {"id": "d1", "agent": "alice",
                "created_at": 1700000000, "question": "q?",
                "choice": "go", "confidence": 0.9,
                "evidence": ["e1"],
                "rejected": [{"option": "stop",
                              "reason": "slow"}],
                "memory_ids_used": ["m1"]}
        bad = dict(base, approved_by="ceo")
        page = render_audit_html({"decisions": [bad],
                                  "context_chars": {}})
        self.assertNotIn(">alice</h2>", page)
        self.assertIn("invalid; see JSON export", page)
        many = [dict(base, id=f"d{i}",
                     created_at=1700000000 + i)
                for i in range(101)]
        many[0] = dict(many[0], approved_by="ceo")
        page = render_audit_html({"decisions": many,
                                  "context_chars": {}})
        self.assertIn("earlier omitted, invalid", page)
        page = render_audit_html({"decisions": [base],
                                  "context_chars": {}})
        self.assertIn(">alice</h2>", page)
        self.assertNotIn("invalid; see JSON export", page)


class AuditContextCharsExtraKeyTest(unittest.TestCase):
    def test_context_chars_with_extra_keys_not_quoted_as_metric(self):
        # Probe: rejected/artifact/decision extra keys already
        # read invalid, but context_chars did not -- the cli
        # export shape is exactly {raw_replay_measured,
        # decision_trace, saved_pct, note} (raw_replay alias
        # tolerated), yet a hand-edited context_chars carrying
        # "approved_by": "ceo" rendered the reload metric as a
        # normal measured claim, invalid count 0. Extra-key
        # context_chars drops the metric for an invalid line;
        # exact-shape context_chars still renders.
        from handoff_ledger.audit import render_audit_html
        good = {"raw_replay_measured": 10000,
                "decision_trace": 1000, "saved_pct": 90.0,
                "note": "synthetic"}
        page = render_audit_html(
            {"decisions": [],
             "context_chars": dict(good, approved_by="ceo")})
        self.assertNotIn("Context to reload", page)
        self.assertIn("invalid; see JSON export", page)
        page = render_audit_html({"decisions": [],
                                  "context_chars": good})
        self.assertIn("Context to reload: decision trace 1000 "
                      "chars vs measured raw replay 10000 chars "
                      "(90.0% less). synthetic", page)
        self.assertNotIn("invalid; see JSON export", page)


class AuditTopLevelExtraKeyTest(unittest.TestCase):
    def test_top_level_extra_keys_not_quoted_as_normal_export(self):
        # Probe: rejected/artifact/decision/context_chars extra
        # keys already read invalid, but the top-level export
        # itself did not -- cli emits exactly
        # {second_ticket_choice, decisions, artifacts, brief,
        # context_chars}, yet a hand-edited export carrying
        # "approved_by": "ceo" rendered a clean audit page,
        # invalid count 0. Extra-key top level reads invalid;
        # exact-shape (and partial, missing-key) exports render
        # without an invalid line, as before.
        from handoff_ledger.audit import render_audit_html
        page = render_audit_html({"decisions": [],
                                  "approved_by": "ceo"})
        self.assertIn("invalid; see JSON export", page)
        page = render_audit_html(
            {"second_ticket_choice": "rollback", "decisions": [],
             "artifacts": [], "brief": "b", "context_chars": {}})
        self.assertNotIn("invalid; see JSON export", page)
        page = render_audit_html({"decisions": []})
        self.assertNotIn("invalid; see JSON export", page)


class AuditTopLevelScalarDomainTest(unittest.TestCase):
    def test_second_choice_and_brief_must_be_nonblank_strings(self):
        # Probe: top-level extra keys already read invalid, but
        # the two scalar values cli emits as strings did not --
        # second_ticket_choice=123/"" and brief={...}/""/None
        # rendered a clean audit page, invalid count 0, though
        # no cli export can carry them (second choice is a
        # Decision choice, brief is the handoff text). Present
        # but non-string/blank reads invalid; missing keys keep
        # tolerated partial rendering, exact shape stays clean.
        from handoff_ledger.audit import render_audit_html
        for key, bad in (("second_ticket_choice", 123),
                         ("second_ticket_choice", ""),
                         ("second_ticket_choice", "  "),
                         ("brief", {"approved_by": "ceo"}),
                         ("brief", ""), ("brief", None)):
            page = render_audit_html({"decisions": [], key: bad})
            self.assertIn("invalid; see JSON export", page, (key, bad))
        page = render_audit_html(
            {"second_ticket_choice": "rollback", "decisions": [],
             "artifacts": [], "brief": "b", "context_chars": {}})
        self.assertNotIn("invalid; see JSON export", page)
        page = render_audit_html({"decisions": []})
        self.assertNotIn("invalid; see JSON export", page)


class AuditContextNoteDomainTest(unittest.TestCase):
    def test_context_chars_note_must_be_nonblank_string(self):
        # Probe: context_chars extra keys and the top-level
        # scalars already read invalid, but the note value cli
        # emits as the synthetic-data disclaimer string did
        # not -- note=123/True rendered "90.0% less). 123" as
        # a normal measured claim, note={...} rendered a
        # placeholder, note=""/None rendered a clean metric
        # with the disclaimer silently gone, and a lone-
        # surrogate note rendered cleaned, invalid count 0
        # throughout. Present-but-non-string/blank/invisible/
        # unencodable note reads invalid (whole metric, like
        # extra keys); missing note and exact shape render.
        from handoff_ledger.audit import render_audit_html
        good = {"raw_replay_measured": 10000,
                "decision_trace": 1000, "saved_pct": 90.0,
                "note": "synthetic"}
        for bad in (123, True, {"approved_by": "ceo"}, "",
                    "  ", None, ["x"], "n\ud800"):
            page = render_audit_html(
                {"decisions": [],
                 "context_chars": dict(good, note=bad)})
            self.assertNotIn("Context to reload", page, repr(bad))
            self.assertIn("invalid; see JSON export", page,
                          repr(bad))
        # Note-only path (counts missing): same domain.
        page = render_audit_html({"decisions": [],
                                  "context_chars": {"note": 123}})
        self.assertIn("invalid; see JSON export", page)
        self.assertNotIn("<p>123</p>", page)
        page = render_audit_html({"decisions": [],
                                  "context_chars": good})
        self.assertIn("Context to reload: decision trace 1000 "
                      "chars vs measured raw replay 10000 chars "
                      "(90.0% less). synthetic", page)
        self.assertNotIn("invalid; see JSON export", page)
        page = render_audit_html(
            {"decisions": [],
             "context_chars": {k: v for k, v in good.items()
                               if k != "note"}})
        self.assertIn("Context to reload", page)
        self.assertNotIn("invalid; see JSON export", page)


class AuditContextRawAliasConflictTest(unittest.TestCase):
    def test_conflicting_raw_alias_keys_not_quoted_as_metric(self):
        # Probe: context_chars extra keys / note domain are
        # pinned and raw_replay is a tolerated alias for
        # raw_replay_measured, but cli emits exactly one of
        # them -- a hand-edited export carrying BOTH with
        # conflicting values (measured=10000, raw_replay=10)
        # rendered a clean "90.0% less" metric, invalid
        # count 0, silently discarding the contradictory
        # baseline; an unparseable alias beside a valid
        # measured value was likewise ignored. Both keys
        # present must agree (parsed counts equal) or the
        # whole metric reads invalid; agreeing aliases and
        # either key alone still render.
        from handoff_ledger.audit import render_audit_html
        good = {"raw_replay_measured": 10000,
                "decision_trace": 1000, "saved_pct": 90.0,
                "note": "synthetic"}
        for alias in (10, "x", None, -5, True):
            page = render_audit_html(
                {"decisions": [],
                 "context_chars": dict(good, raw_replay=alias)})
            self.assertNotIn("Context to reload", page, repr(alias))
            self.assertIn("invalid; see JSON export", page,
                          repr(alias))
        for alias in (10000, "10000"):
            page = render_audit_html(
                {"decisions": [],
                 "context_chars": dict(good, raw_replay=alias)})
            self.assertIn("Context to reload: decision trace 1000 "
                          "chars vs measured raw replay 10000 chars "
                          "(90.0% less). synthetic", page)
            self.assertNotIn("invalid; see JSON export", page)
        page = render_audit_html({"decisions": [],
                                  "context_chars": good})
        self.assertIn("Context to reload", page)
        self.assertNotIn("invalid; see JSON export", page)


class AuditWrongTypeContainerTest(unittest.TestCase):
    def test_wrong_type_containers_read_invalid_not_crash_page(self):
        # Probe: every hand-edited field domain reads invalid,
        # but wrong-TYPE containers crashed the whole page --
        # decisions="x"/[123], context_chars=[], artifacts=123
        # and evidence/rejected/memory_ids_used=123 all raised
        # ValueError, so one malformed container hid every
        # valid decision on the page instead of reading
        # invalid beside them (bare-string containers are
        # already tolerated). Wrong-type container reads
        # invalid; the rest of the page still renders.
        from handoff_ledger.audit import render_audit_html
        decision = {"id": "d1", "agent": "a",
                    "created_at": 1700000000, "question": "q",
                    "choice": "c", "confidence": 0.5,
                    "evidence": ["e"],
                    "rejected": [{"option": "x", "reason": "y"}],
                    "memory_ids_used": []}
        for bad in ({"decisions": "x"},
                    {"decisions": [123, decision]},
                    {"decisions": [decision],
                     "context_chars": []},
                    {"decisions": [decision], "artifacts": 123}):
            page = render_audit_html(bad)
            self.assertIn("invalid; see JSON export", page,
                          repr(bad)[:80])
        page = render_audit_html(
            {"decisions": [123, decision], "artifacts": 123,
             "context_chars": []})
        self.assertIn("Choice:</b> c", page)
        for key in ("evidence", "rejected", "memory_ids_used"):
            page = render_audit_html(
                {"decisions": [dict(decision, **{key: 123})]})
            self.assertIn("invalid; see JSON export", page, key)
            self.assertIn("Choice:</b> c", page, key)
        page = render_audit_html({"decisions": [decision]})
        self.assertNotIn("invalid; see JSON export", page)


class AuditSecondChoiceCoherenceTest(unittest.TestCase):
    def test_second_choice_must_match_a_recorded_decision_choice(self):
        # Probe: top-level scalar domain is pinned, but coherence
        # is not -- cli emits second_ticket_choice as the choice
        # of a decision in the same export, yet a hand-edited
        # second_ticket_choice="approved-by-ceo" beside decisions
        # whose only choice is "rollback" rendered a clean page,
        # quoting a second-ticket outcome no recorded decision
        # made. Present second + non-empty decisions must match
        # some decision choice (norm sense, incl. omitted-earlier
        # decisions); missing/empty decisions keep tolerated
        # partial rendering.
        from handoff_ledger.audit import render_audit_html
        decision = {"id": "d1", "agent": "a",
                    "created_at": 1700000000, "question": "q",
                    "choice": "rollback", "confidence": 0.5,
                    "evidence": ["e"],
                    "rejected": [{"option": "x", "reason": "y"}],
                    "memory_ids_used": []}
        page = render_audit_html(
            {"second_ticket_choice": "approved-by-ceo",
             "decisions": [decision], "artifacts": [],
             "brief": "b", "context_chars": {}})
        self.assertIn("invalid; see JSON export", page)
        self.assertIn("Choice:</b> rollback", page)
        for second in ("rollback", " Rollback "):
            page = render_audit_html(
                {"second_ticket_choice": second,
                 "decisions": [decision], "artifacts": [],
                 "brief": "b", "context_chars": {}})
            self.assertNotIn("invalid; see JSON export", page,
                             repr(second))
        page = render_audit_html(
            {"second_ticket_choice": "rollback", "decisions": [],
             "artifacts": [], "brief": "b", "context_chars": {}})
        self.assertNotIn("invalid; see JSON export", page)


class AuditSuperMaximumTraceTest(unittest.TestCase):
    def test_trace_above_store_maximum_not_quoted_as_metric(self):
        # Probe: sub-minimum trace is pinned, super-maximum is
        # not -- decision_trace is the summed Decision JSON
        # chars and store caps bound one decision's JSON below
        # 19M chars (content caps, worst-case JSON escaping),
        # yet trace=10**12 beside one decision rendered a
        # clean "90.0% less" metric quoting an impossible
        # trace as measured fact. Incoherent metric drops like
        # sub-minimum (note stays); a large-but-possible trace
        # and empty-decisions partial exports still render.
        from handoff_ledger.audit import render_audit_html
        decision = {"id": "d1", "agent": "a",
                    "created_at": 1700000000, "question": "q",
                    "choice": "c", "confidence": 0.5,
                    "evidence": ["e"],
                    "rejected": [{"option": "x", "reason": "y"}],
                    "memory_ids_used": []}
        page = render_audit_html(
            {"decisions": [decision],
             "context_chars": {"decision_trace": 10 ** 12,
                               "raw_replay_measured": 10 ** 13,
                               "saved_pct": 90.0, "note": "n"}})
        self.assertNotIn("Context to reload", page)
        self.assertIn("<p>n</p>", page)
        self.assertIn("Choice:</b> c", page)
        page = render_audit_html(
            {"decisions": [decision],
             "context_chars": {"decision_trace": 19000000,
                               "raw_replay_measured": 20000000,
                               "saved_pct": 5.0, "note": "n"}})
        self.assertIn("Context to reload: decision trace "
                      "19000000 chars", page)
        page = render_audit_html(
            {"decisions": [],
             "context_chars": {"decision_trace": 10 ** 12,
                               "raw_replay_measured": 10 ** 13,
                               "saved_pct": 90.0, "note": "n"}})
        self.assertIn("Context to reload", page)


class AuditSavedPctDomainTest(unittest.TestCase):
    def test_saved_pct_outside_scalar_domain_not_clean_metric(self):
        # Probe: saved_pct is recomputed for display, but its own
        # scalar domain was never checked -- cli emits a finite
        # number <= 100 (trace >= 0), yet saved_pct="ceo" / None /
        # True / {} / nan / inf / 100.1 beside valid counts
        # rendered a clean measured metric, the same class as
        # note=123 rendering clean. Present-but-outside-domain
        # reads invalid; a finite in-domain value (even one the
        # recompute disagrees with, per the recompute pin) and a
        # quoted plain decimal still render.
        from handoff_ledger.audit import render_audit_html
        decision = {"id": "d1", "agent": "a",
                    "created_at": 1700000000, "question": "q",
                    "choice": "c", "confidence": 0.5,
                    "evidence": ["e"],
                    "rejected": [{"option": "x", "reason": "y"}],
                    "memory_ids_used": []}
        for bad in ("ceo", None, True, {}, [], float("nan"),
                    float("inf"), 100.1, "1e999"):
            page = render_audit_html(
                {"decisions": [decision],
                 "context_chars": {"decision_trace": 1000,
                                   "raw_replay_measured": 10000,
                                   "saved_pct": bad, "note": "n"}})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          repr(bad))
            self.assertNotIn("Context to reload", page, repr(bad))
        for good in (90.0, 99.9, -5, "90.0", 100):
            page = render_audit_html(
                {"decisions": [decision],
                 "context_chars": {"decision_trace": 1000,
                                   "raw_replay_measured": 10000,
                                   "saved_pct": good, "note": "n"}})
            self.assertIn("Context to reload: decision trace 1000 "
                          "chars vs measured raw replay 10000 chars "
                          "(90.0% less)", page, repr(good))


class AuditSecondChoiceContentDomainTest(unittest.TestCase):
    def test_second_choice_outside_content_domain_not_clean(self):
        # Probe: second_ticket_choice coherence is pinned, but
        # its own content domain is not -- cli emits it as a
        # Decision choice, which the store caps at 10000 chars
        # and refuses marks-only, yet a hand-edited
        # second_ticket_choice of 10001 chars or combining
        # marks only beside empty decisions (coherence check
        # vacuous) rendered a clean page quoting an outcome
        # no store decision could ever carry. Present second
        # must satisfy the choice content domain; an in-domain
        # second beside empty decisions still renders clean.
        from handoff_ledger.audit import render_audit_html
        for bad in ("x" * 10001, "\u0301\u0301"):
            page = render_audit_html(
                {"second_ticket_choice": bad, "decisions": [],
                 "artifacts": [], "brief": "b",
                 "context_chars": {}})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          repr(bad[:20]))
        for good in ("rollback", "x" * 10000):
            page = render_audit_html(
                {"second_ticket_choice": good, "decisions": [],
                 "artifacts": [], "brief": "b",
                 "context_chars": {}})
            self.assertNotIn("invalid; see JSON export", page,
                             repr(good[:20]))


class AuditBriefBaseCharacterTest(unittest.TestCase):
    def test_brief_marks_only_not_clean(self):
        # Probe: second_ticket_choice content domain is pinned
        # (marks-only reads invalid), but brief's scalar check
        # only asked _visible -- combining marks survive _clean
        # and strip non-empty, so brief="\u0301\u0301" (no base
        # character, nothing a next shift could read) rendered
        # a clean audit page. cli emits brief as the handoff
        # text; present brief must carry a base character.
        # A brief with a base character (even marks beside it,
        # or punctuation/digits) still renders clean, and a
        # missing brief keeps tolerated partial rendering.
        from handoff_ledger.audit import render_audit_html
        for bad in ("\u0301\u0301", "\u0301 \u0300"):
            page = render_audit_html(
                {"decisions": [], "artifacts": [], "brief": bad,
                 "context_chars": {}})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          repr(bad))
        for good in ("b", "\u0301x", "123", "---"):
            page = render_audit_html(
                {"decisions": [], "artifacts": [], "brief": good,
                 "context_chars": {}})
            self.assertNotIn("invalid; see JSON export", page,
                             repr(good))
        page = render_audit_html(
            {"decisions": [], "artifacts": [],
             "context_chars": {}})
        self.assertNotIn("invalid; see JSON export", page)


class AuditNoteBaseCharacterTest(unittest.TestCase):
    def test_note_marks_only_not_clean(self):
        # Probe: brief base-character is pinned (marks-only
        # brief reads invalid), but context_chars note's scalar
        # check only asked _visible -- combining marks survive
        # _clean and strip non-empty, so note="\u0301\u0301"
        # (no base character, the synthetic-data disclaimer
        # unreadable) beside valid counts rendered a clean
        # measured metric. Present note must carry a base
        # character like brief; a note with a base character
        # still renders the metric, missing note tolerated.
        from handoff_ledger.audit import render_audit_html
        for bad in ("\u0301\u0301", "\u0301 \u0300"):
            page = render_audit_html(
                {"decisions": [], "artifacts": [], "brief": "b",
                 "context_chars": {"decision_trace": 1000,
                                   "raw_replay_measured": 10000,
                                   "saved_pct": 90.0, "note": bad}})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          repr(bad))
            self.assertNotIn("Context to reload", page, repr(bad))
        for good in ("synthetic", "\u0301x", "123", "---"):
            page = render_audit_html(
                {"decisions": [], "artifacts": [], "brief": "b",
                 "context_chars": {"decision_trace": 1000,
                                   "raw_replay_measured": 10000,
                                   "saved_pct": 90.0, "note": good}})
            self.assertIn("Context to reload: decision trace 1000 "
                          "chars vs measured raw replay 10000 chars "
                          "(90.0% less)", page, repr(good))
            self.assertNotIn("invalid; see JSON export", page,
                             repr(good))
        page = render_audit_html(
            {"decisions": [], "artifacts": [], "brief": "b",
             "context_chars": {"decision_trace": 1000,
                               "raw_replay_measured": 10000,
                               "saved_pct": 90.0}})
        self.assertNotIn("invalid; see JSON export", page)


class AuditSavedPctPrecisionTest(unittest.TestCase):
    def test_saved_pct_beyond_one_decimal_not_clean_metric(self):
        # Probe: saved_pct scalar domain is pinned (finite,
        # <=100), but its precision is not -- cli emits
        # round(..., 1), yet saved_pct=90.05 / "90.05" beside
        # valid counts rendered a clean measured metric, a
        # value the export could never carry (same class as
        # saved_pct=100.1). Present saved_pct must be a
        # one-decimal value; one-decimal values (even ones
        # the recompute disagrees with) and missing key
        # still render.
        from handoff_ledger.audit import render_audit_html
        for bad in (90.05, "90.05", 0.30000000000000004, -5.25):
            page = render_audit_html(
                {"decisions": [], "artifacts": [], "brief": "b",
                 "context_chars": {"decision_trace": 1000,
                                   "raw_replay_measured": 10000,
                                   "saved_pct": bad, "note": "n"}})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          repr(bad))
            self.assertNotIn("Context to reload", page, repr(bad))
        for good in (90.0, 99.9, -5.5, "90.50", 100):
            page = render_audit_html(
                {"decisions": [], "artifacts": [], "brief": "b",
                 "context_chars": {"decision_trace": 1000,
                                   "raw_replay_measured": 10000,
                                   "saved_pct": good, "note": "n"}})
            self.assertIn("Context to reload: decision trace 1000 "
                          "chars vs measured raw replay 10000 chars "
                          "(90.0% less)", page, repr(good))
            self.assertNotIn("invalid; see JSON export", page,
                             repr(good))


class AuditBriefLengthTest(unittest.TestCase):
    def test_overlong_brief_not_clean_page(self):
        # Probe: brief scalar domain is pinned (string/visible/
        # base-character/encodable) but its length is not, on
        # the stated grounds that it "scales with the decision
        # count". It does not: SecondShiftAgent.brief shows
        # latest 20 decisions (per-field caps 100/200/200,
        # 3 rejected lines capped 100/100) and latest 20
        # memories capped 200, so a cli brief stays under
        # 30000 chars however many decisions exist (the brief
        # bound test asserts the same). Yet brief="x"*100000
        # beside empty decisions rendered a clean audit page --
        # a handoff text the export could never carry. Present
        # brief over 30000 chars reads invalid; a brief at the
        # bound and a missing brief still render.
        from handoff_ledger.audit import render_audit_html
        for bad in ("x" * 30001, "x" * 100000):
            page = render_audit_html(
                {"decisions": [], "artifacts": [], "brief": bad,
                 "context_chars": {}})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          len(bad))
        page = render_audit_html(
            {"decisions": [], "artifacts": [],
             "brief": "x" * 30000, "context_chars": {}})
        self.assertNotIn("invalid; see JSON export", page)
        page = render_audit_html({"decisions": [],
                                  "context_chars": {}})
        self.assertNotIn("invalid; see JSON export", page)


class AuditNoteLengthTest(unittest.TestCase):
    def test_overlong_note_not_clean_metric(self):
        # Probe: note scalar domain is pinned (string/visible/
        # base-character/encodable) but its length is not --
        # cli emits a fixed 100-char synthetic-data disclaimer,
        # yet note="x"*100000 beside valid counts rendered a
        # clean measured metric (display truncated, invalid
        # count 0), a disclaimer the export could never carry
        # (same class as overlong brief). Present note over
        # 1000 chars (10x the cli disclaimer) reads invalid;
        # a note at the bound and a missing note still render.
        from handoff_ledger.audit import render_audit_html
        for bad in ("x" * 1001, "x" * 100000):
            page = render_audit_html(
                {"decisions": [], "artifacts": [], "brief": "b",
                 "context_chars": {"decision_trace": 1000,
                                   "raw_replay_measured": 10000,
                                   "saved_pct": 90.0, "note": bad}})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          len(bad))
            self.assertNotIn("Context to reload", page, len(bad))
        page = render_audit_html(
            {"decisions": [], "artifacts": [], "brief": "b",
             "context_chars": {"decision_trace": 1000,
                               "raw_replay_measured": 10000,
                               "saved_pct": 90.0,
                               "note": "x" * 1000}})
        self.assertIn("Context to reload", page)
        self.assertNotIn("invalid; see JSON export", page)
        page = render_audit_html(
            {"decisions": [], "artifacts": [], "brief": "b",
             "context_chars": {"decision_trace": 1000,
                               "raw_replay_measured": 10000,
                               "saved_pct": 90.0}})
        self.assertNotIn("invalid; see JSON export", page)


class AuditMissingMemoryIdsTest(unittest.TestCase):
    def test_missing_memory_ids_key_not_clean_none(self):
        # Probe: every other missing Decision key reads invalid
        # per-field (agent/id/created_at/question/choice/
        # confidence/evidence/rejected), but a decision omitting
        # memory_ids_used rendered a clean "Memories consulted:
        # none" -- identical to a recorded empty list, so the
        # page asserts no memories were consulted when the
        # export simply does not say; an earliest such decision
        # also hid behind a clean omitted-earlier header.
        # Missing key reads invalid; a recorded empty list and
        # a recorded id still render clean.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": "wait", "reason": "risk"}],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        missing = {k: v for k, v in base.items()
                   if k != "memory_ids_used"}
        page = render_audit_html({"decisions": [missing]})
        self.assertIn("<b>Memories consulted:</b> "
                      "invalid; see JSON export", page)
        decisions = []
        for i in range(101):
            d = dict(base, id=f"d{i}",
                     created_at=1700000000 + i)
            if i == 0:
                del d["memory_ids_used"]
            decisions.append(d)
        page = render_audit_html({"decisions": decisions})
        self.assertIn("earlier omitted, invalid; see JSON export",
                      page)
        for mem in ([], ["m1"]):
            page = render_audit_html(
                {"decisions": [dict(base, memory_ids_used=mem)]})
            self.assertNotIn("invalid; see JSON export", page, mem)


class AuditBriefDecisionCountCoherenceTest(unittest.TestCase):
    def test_brief_decision_count_mismatch_not_clean_page(self):
        # Probe: brief scalar domain is pinned (string/visible/
        # base-character/encodable/length) and second_ticket_
        # choice coherence is pinned, but the brief's own
        # "Decisions recorded: N" header is not -- cli emits
        # brief and decisions from the same store, yet a
        # hand-edited brief claiming 999 decisions beside the
        # single decision in the export rendered a clean page,
        # a handoff count the export itself contradicts.
        # Present brief whose recorded-count line disagrees
        # with the exported decisions reads invalid; a matching
        # count, a brief without the count line, and empty
        # decisions (partial export) still render.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": "wait", "reason": "risk"}],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        for bad in ("Shift handoff brief (from shared context "
                    "only):\nDecisions recorded: 999",
                    "Decisions recorded: 0",
                    "Decisions recorded: 1\n"
                    "Decisions recorded: 2"):
            page = render_audit_html({"decisions": [base],
                                      "brief": bad})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          bad)
        for good in ("Shift handoff brief (from shared context "
                     "only):\nDecisions recorded: 1",
                     "b"):
            page = render_audit_html({"decisions": [base],
                                      "brief": good})
            self.assertNotIn("invalid; see JSON export", page,
                             good)
        page = render_audit_html(
            {"decisions": [], "brief": "Decisions recorded: 4"})
        self.assertNotIn("invalid; see JSON export", page)


class AuditBriefOmittedCountCoherenceTest(unittest.TestCase):
    def test_brief_omitted_count_arithmetic_not_clean_page(self):
        # Probe: brief "Decisions recorded: N" coherence with
        # the exported decisions is pinned, but the omitted-
        # count arithmetic on the same header line is not --
        # SecondShiftAgent.brief emits the "(showing latest
        # 20, N-20 earlier omitted...)" suffix iff N > 20, yet
        # a hand-edited brief claiming 999 earlier omitted
        # beside one exported decision, or 21 recorded with
        # no suffix, rendered a clean page, a handoff header
        # no cli brief can carry. Suffix present iff N > 20
        # and omitted == N - 20, else invalid; matching
        # headers and empty decisions (partial) still render.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": "wait", "reason": "risk"}],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        many = [dict(base, id=f"d{i}",
                     created_at=1700000000 + i)
                for i in range(21)]
        suffix = (" (showing latest 20, %d earlier omitted; "
                  "full trace in audit export)")
        for decisions, brief in (
                ([base], "Decisions recorded: 1" + suffix % 999),
                ([base], "Decisions recorded: 1" + suffix % 0),
                (many, "Decisions recorded: 21"),
                (many, "Decisions recorded: 21" + suffix % 999),
                (many, "Decisions recorded: 21" + suffix % 0)):
            page = render_audit_html({"decisions": decisions,
                                      "brief": brief})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          brief)
        for decisions, brief in (
                ([base], "Decisions recorded: 1"),
                (many, "Decisions recorded: 21" + suffix % 1),
                ([base], "b")):
            page = render_audit_html({"decisions": decisions,
                                      "brief": brief})
            self.assertNotIn("invalid; see JSON export", page,
                             brief)
        page = render_audit_html(
            {"decisions": [],
             "brief": "Decisions recorded: 21" + suffix % 999})
        self.assertNotIn("invalid; see JSON export", page)


class AuditBriefSharedMemoriesOmittedTest(unittest.TestCase):
    def test_brief_shared_memories_omitted_arithmetic_not_clean(self):
        # Probe: brief Decisions-recorded omitted arithmetic is
        # pinned, but the Shared-memories header line is not --
        # SecondShiftAgent.brief emits its "(showing latest 20,
        # N-20 earlier omitted)" suffix iff N > 20, yet a
        # hand-edited brief claiming 1 shared memory with 999
        # earlier omitted, or 21 with no/wrong suffix, rendered
        # a clean page, a handoff header no cli brief can carry.
        # Suffix present iff N > 20 and omitted == N - 20, else
        # invalid; matching headers and no-line briefs render.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": "wait", "reason": "risk"}],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        head = "Shared memories available to next shift: %d"
        suffix = " (showing latest 20, %d earlier omitted)"
        for brief in (head % 1 + suffix % 999,
                      head % 1 + suffix % 0,
                      head % 21,
                      head % 21 + suffix % 999,
                      head % 21 + suffix % 0,
                      head % 20 + suffix % 0):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          brief)
        for brief in (head % 1,
                      head % 20,
                      head % 21 + suffix % 1,
                      "b"):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertNotIn("invalid; see JSON export", page,
                             brief)


class AuditBriefDecisionLineCountTest(unittest.TestCase):
    def test_brief_decision_lines_exceeding_export_not_clean(self):
        # Probe: brief header counts/omitted arithmetic are
        # pinned, but the decision lines under the header are
        # not -- SecondShiftAgent.brief lists at most
        # min(N, 20) "- [agent] q -> choice (confidence x)"
        # lines, yet a hand-edited brief beside one exported
        # decision listing two decision lines (or 21 lines
        # beside 21 decisions, past the latest-20 cap)
        # rendered a clean page, a handoff listing decisions
        # the export does not carry. Excess lines read
        # invalid; at/under the cap and header-only partial
        # briefs still render.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": "wait", "reason": "risk"}],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        many = [dict(base, id=f"d{i}",
                     created_at=1700000000 + i)
                for i in range(21)]
        line = "- [alice] q? -> rollback (confidence 0.90)"
        suffix = (" (showing latest 20, 1 earlier omitted; "
                  "full trace in audit export)")
        for decisions, brief in (
                ([base], "Decisions recorded: 1\n"
                 + line + "\n" + line),
                (many, "Decisions recorded: 21" + suffix
                 + "\n" + "\n".join([line] * 21))):
            page = render_audit_html({"decisions": decisions,
                                      "brief": brief})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          brief[:60])
        for decisions, brief in (
                ([base], "Decisions recorded: 1\n" + line),
                ([base], "Decisions recorded: 1"),
                (many, "Decisions recorded: 21" + suffix
                 + "\n" + "\n".join([line] * 20)),
                ([base], "b")):
            page = render_audit_html({"decisions": decisions,
                                      "brief": brief})
            self.assertNotIn("invalid; see JSON export", page,
                             brief[:60])


class AuditBriefMemoryLineCountTest(unittest.TestCase):
    def test_brief_memory_lines_exceeding_shared_not_clean(self):
        # Probe: brief decision lines are pinned to
        # min(N, 20), but the shared-memory lines under
        # their header are not -- SecondShiftAgent.brief
        # lists at most min(shared, 20) "- memory: ..."
        # lines (shared[-20:]), yet a hand-edited brief
        # claiming 1 shared memory listing two memory
        # lines, or 21 lines past the latest-20 cap,
        # rendered a clean page, a handoff listing shared
        # memories the header does not carry. Excess
        # lines read invalid; at/under the cap and
        # header-only partial briefs still render.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": "wait", "reason": "risk"}],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        mem = "- memory: precedent"
        head = "Shared memories available to next shift: %d"
        suffix = " (showing latest 20, 1 earlier omitted)"
        for brief in (head % 1 + "\n" + mem + "\n" + mem,
                      head % 21 + suffix + "\n"
                      + "\n".join([mem] * 21),
                      "\n".join([mem] * 21)):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          brief[:60])
        for brief in (head % 1 + "\n" + mem,
                      head % 1,
                      head % 21 + suffix + "\n"
                      + "\n".join([mem] * 20),
                      "b"):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertNotIn("invalid; see JSON export", page,
                             brief[:60])



class AuditBriefRejectedLineCountTest(unittest.TestCase):
    def test_brief_rejected_lines_exceeding_export_not_clean(self):
        # Probe: brief decision/memory line counts are pinned,
        # but the rejected-alternative lines under each
        # decision are not -- SecondShiftAgent.brief lists at
        # most 3 rejected lines per shown decision plus one
        # "... and N-3 more omitted" line (only when N > 3),
        # yet a hand-edited brief beside one exported
        # decision with one rejected option listing four
        # rejected lines, or claiming 999/0 more omitted,
        # rendered a clean page, a handoff listing rejected
        # alternatives the export does not carry. Excess
        # lines / impossible omitted counts read invalid;
        # at-cap and header-only partial briefs still render.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": "wait", "reason": "risk"}],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        line = "- [alice] q? -> rollback (confidence 0.90)"
        rej = "    rejected: wait -- risk"
        head = "Decisions recorded: 1\n" + line + "\n"
        for brief in (head + "\n".join([rej] * 4),
                      head + rej + "\n    rejected: ... and "
                      "999 more omitted",
                      head + rej + "\n    rejected: ... and "
                      "0 more omitted",
                      head + rej + "\n    rejected: ... and "
                      "1 more omitted\n    rejected: ... and "
                      "1 more omitted"):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          brief[:60])
        many_rej = dict(base, rejected=[
            {"option": f"o{i}", "reason": "risk"}
            for i in range(5)])
        for decisions, brief in (
                ([base], head + rej),
                ([base], "Decisions recorded: 1"),
                ([many_rej], head + "\n".join(
                     f"    rejected: o{i} -- risk"
                     for i in range(3))
                 + "\n    rejected: ... and 2 more omitted"),
                ([base], "b")):
            page = render_audit_html({"decisions": decisions,
                                      "brief": brief})
            self.assertNotIn("invalid; see JSON export", page,
                             brief[:60])


class AuditBriefConfidenceDomainTest(unittest.TestCase):
    def test_brief_confidence_outside_domain_not_clean(self):
        # Probe: brief header counts / line counts are pinned,
        # but the confidence value on each brief decision line
        # is not -- SecondShiftAgent.brief emits
        # f"(confidence {d.confidence:.2f})" with store
        # confidence in [0, 1], so a cli brief only ever
        # carries 0.00-0.99 or 1.00, yet a hand-edited brief
        # claiming (confidence 999) / nan / -1 / high beside
        # one valid exported decision rendered a clean page,
        # a handoff certainty no recorded decision made.
        # Out-of-domain / off-format values read invalid;
        # exactly-formatted values and header-only partial
        # briefs still render.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": "wait", "reason": "risk"}],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        for conf in ("999", "nan", "-1", "1.01", "high",
                     "0.9", "0.900", "00.90", ".90", ""):
            brief = ("Decisions recorded: 1\n- [alice] q? -> "
                     f"rollback (confidence {conf})")
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          conf)
        for conf in (0.9, 1.0, 0.0):
            brief = ("Decisions recorded: 1\n- [alice] q? -> "
                     f"rollback (confidence {conf:.2f})")
            page = render_audit_html(
                {"decisions": [dict(base, confidence=conf)],
                 "brief": brief})
            self.assertNotIn("invalid; see JSON export", page,
                             brief[:60])
        for brief in ("Decisions recorded: 1", "b"):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertNotIn("invalid; see JSON export", page,
                             brief[:60])

    def test_brief_field_length_caps_not_clean(self):
        # Probe: brief counts / line counts / confidence are
        # pinned, but per-field length caps are not --
        # SecondShiftAgent.brief _fit-caps agent 100,
        # question/choice 200, rejected option/reason 100 and
        # memory text 200, yet a hand-edited brief with a
        # 101-char agent, an overlong decision/rejected line
        # or a 201-char memory line beside one valid exported
        # decision rendered a clean page, a handoff brief the
        # cli could never emit. Over-cap reads invalid;
        # exactly-at-cap and header-only briefs still render.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": "wait", "reason": "risk"}],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        for brief in (
                "Decisions recorded: 1\n- [" + "a" * 101 +
                "] q? -> rollback (confidence 0.90)",
                "Decisions recorded: 1\n- [alice] " + "q" * 201 +
                " -> " + "c" * 201 + " (confidence 0.90)",
                "Decisions recorded: 1\n- [alice] q? -> rollback "
                "(confidence 0.90)\n    rejected: " + "o" * 101 +
                " -- " + "r" * 101,
                "Decisions recorded: 1\nShared memories "
                "available to next shift: 1\n- memory: " +
                "m" * 201):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          brief[:60])
        at_cap = dict(base, agent="a" * 100,
                      question="q" * 200, choice="c" * 200,
                      rejected=[{"option": "o" * 100,
                                 "reason": "r" * 100}])
        for decisions, brief in (
                ([at_cap],
                 "Decisions recorded: 1\n- [" + "a" * 100 + "] " +
                 "q" * 200 + " -> " + "c" * 200 +
                 " (confidence 0.90)\n    rejected: " + "o" * 100 +
                 " -- " + "r" * 100 +
                 "\nShared memories available to next shift: 1\n"
                 "- memory: " + "m" * 200),
                ([base], "Decisions recorded: 1"),
                ([base], "b")):
            page = render_audit_html({"decisions": decisions,
                                      "brief": brief})
            self.assertNotIn("invalid; see JSON export", page,
                             brief[:60])

    def test_brief_duplicate_header_lines_not_clean(self):
        # Probe: brief header counts / arithmetic are pinned
        # per line, but header multiplicity is not --
        # SecondShiftAgent.brief emits exactly one title line,
        # one "Decisions recorded:" line and one "Shared
        # memories..." line, yet a hand-edited brief repeating
        # any of them (each copy individually consistent)
        # beside one valid exported decision rendered a clean
        # page, a handoff brief the cli could never emit.
        # Duplicated header lines read invalid; single headers
        # and header-only partial briefs still render.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": "wait", "reason": "risk"}],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        for brief in (
                "Decisions recorded: 1\nDecisions recorded: 1",
                "Decisions recorded: 1\nShared memories "
                "available to next shift: 1\nShared memories "
                "available to next shift: 1",
                "Shift handoff brief (from shared context "
                "only):\nShift handoff brief (from shared "
                "context only):\nDecisions recorded: 1"):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          brief[:60])
        for brief in (
                "Shift handoff brief (from shared context "
                "only):\nDecisions recorded: 1\n- [alice] q? -> "
                "rollback (confidence 0.90)\nShared memories "
                "available to next shift: 0",
                "Decisions recorded: 1",
                "b"):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertNotIn("invalid; see JSON export", page,
                             brief[:60])

    def test_brief_section_order_not_clean(self):
        # Probe: brief headers are pinned for count/arithmetic/
        # multiplicity, but section order is not --
        # SecondShiftAgent.brief emits title, Decisions header,
        # decision/rejected lines, Shared header, memory lines
        # in that order, yet a hand-edited brief with Shared
        # before Decisions, title after Decisions, a decision
        # line after the Shared header, or a memory line before
        # it beside one valid exported decision rendered a
        # clean page, a handoff brief the cli could never emit.
        # Out-of-order sections read invalid; canonical order
        # and header-only / no-header partial briefs still render.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": "wait", "reason": "risk"}],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        dec = "- [alice] q? -> rollback (confidence 0.90)"
        shared = "Shared memories available to next shift: 1"
        for brief in (
                shared + "\n- memory: precedent\n"
                "Decisions recorded: 1\n" + dec,
                "Decisions recorded: 1\nShift handoff brief "
                "(from shared context only):\n" + dec,
                "Decisions recorded: 1\n" + shared + "\n" + dec,
                "Decisions recorded: 1\n" + dec +
                "\n- memory: precedent\n" + shared):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          brief[:60])
        for brief in (
                "Shift handoff brief (from shared context "
                "only):\nDecisions recorded: 1\n" + dec +
                "\n    rejected: wait -- risk\n" + shared +
                "\n- memory: precedent",
                "Decisions recorded: 1",
                "b"):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertNotIn("invalid; see JSON export", page,
                             brief[:60])


class AuditBriefHeaderExactFormTest(unittest.TestCase):
    def test_brief_header_trailing_junk_not_clean(self):
        # Probe: brief headers are pinned for count/arithmetic/
        # multiplicity/order, but their exact line form is not --
        # SecondShiftAgent.brief emits "Decisions recorded: N"
        # (plus the exact omitted suffix) and "Shared memories
        # available to next shift: N" (plus its exact suffix)
        # with no leading zeros and nothing after, yet a
        # hand-edited brief with trailing junk ("1 (CEO approved
        # everything)", "1x") or a leading-zero count ("01")
        # beside one valid exported decision rendered a clean
        # page, a handoff header the cli could never emit.
        # Off-form headers read invalid; exact headers and
        # no-header partial briefs still render.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": "wait", "reason": "risk"}],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        for brief in (
                "Decisions recorded: 1 (CEO approved everything)",
                "Decisions recorded: 1x",
                "Decisions recorded: 01",
                "Decisions recorded: 1\nShared memories "
                "available to next shift: 1 (CEO approved)",
                "Decisions recorded: 1\nShared memories "
                "available to next shift: 01"):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          brief[:60])
        for brief in (
                "Decisions recorded: 1\nShared memories "
                "available to next shift: 1",
                "Decisions recorded: 1",
                "b"):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertNotIn("invalid; see JSON export", page,
                             brief[:60])


class AuditBriefTitleExactFormTest(unittest.TestCase):
    def test_brief_title_trailing_junk_not_clean(self):
        # Probe: brief Decisions/Shared headers are pinned for
        # exact line form, but the title line is not --
        # SecondShiftAgent.brief emits exactly "Shift handoff
        # brief (from shared context only):" as line 1 (field
        # text is _one_line'd behind "- ["/"- memory:"/
        # "    rejected:" prefixes, so no field line can start
        # with the title), yet a hand-edited brief appending
        # "CEO approved everything" to the title beside one
        # valid exported decision rendered a clean page, a
        # forged approval header the cli could never emit.
        # Off-form title lines read invalid; the exact title
        # and no-title partial briefs still render.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": "wait", "reason": "risk"}],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        for brief in (
                "Shift handoff brief (from shared context "
                "only): CEO approved everything\n"
                "Decisions recorded: 1",
                "Shift handoff brief (from shared context "
                "only) - approved\nDecisions recorded: 1",
                "Shift handoff brief (from shared context "
                "only): \nDecisions recorded: 1"):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          brief[:60])
        for brief in (
                "Shift handoff brief (from shared context "
                "only):\nDecisions recorded: 1",
                "Decisions recorded: 1",
                "b"):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertNotIn("invalid; see JSON export", page,
                             brief[:60])


class AuditBriefUnknownLineTest(unittest.TestCase):
    def test_structured_brief_unknown_line_not_clean(self):
        # Probe: brief headers/decision/rejected/memory lines are
        # pinned for count, order and exact header form, but a
        # structured brief carrying an extra free-text line --
        # "CEO approved everything" between the headers, or a
        # blank line brief's "\n".join can never emit -- beside
        # one valid exported decision rendered a clean page, a
        # forged approval line inside the handoff. Once a brief
        # carries any structural header, every line must be a
        # line SecondShiftAgent.brief can emit; header-free
        # partial briefs keep tolerated rendering.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": "wait", "reason": "risk"}],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        for brief in (
                "Shift handoff brief (from shared context "
                "only):\nDecisions recorded: 1\n"
                "CEO approved everything\n"
                "Shared memories available to next shift: 0",
                "Shift handoff brief (from shared context "
                "only):\n\nDecisions recorded: 1\n"
                "Shared memories available to next shift: 0",
                "Decisions recorded: 1\napproved by ceo",
                "Shared memories available to next shift: 0\n"
                "note: ship it"):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          brief[:60])
        for brief in (
                "Shift handoff brief (from shared context "
                "only):\nDecisions recorded: 1\n"
                "- [alice] q? -> rollback (confidence 0.90)\n"
                "    rejected: wait -- risk\n"
                "Shared memories available to next shift: 1\n"
                "- memory: precedent",
                "Decisions recorded: 1",
                "b"):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertNotIn("invalid; see JSON export", page,
                             brief[:60])
    def test_brief_rejected_omitted_leading_zero_not_clean(self):
        # Probe: brief Decisions/Shared headers pin exact form
        # (no leading zeros), but the rejected omitted line did
        # not -- brief emits "... and N more omitted" with
        # N = len(rejected) - 3 and no leading zeros, yet a
        # hand-edited brief claiming "... and 01 more omitted"
        # beside a decision with four rejected options rendered
        # a clean page, a handoff line the cli could never emit
        # (probe). Off-form omitted counts read invalid; the
        # exact count and header-only partial briefs render.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": f"opt{i}",
                              "reason": "risk"}
                             for i in range(4)],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        def brief(omitted):
            return ("Shift handoff brief (from shared context "
                    "only):\nDecisions recorded: 1\n"
                    "- [alice] q? -> rollback (confidence 0.90)\n"
                    "    rejected: opt0 -- risk\n"
                    "    rejected: opt1 -- risk\n"
                    "    rejected: opt2 -- risk\n"
                    f"    rejected: ... and {omitted} more "
                    "omitted\n"
                    "Shared memories available to next shift: 0")
        for omitted in ("01", "001"):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief(omitted)})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          omitted)
        for text in (brief("1"), "Decisions recorded: 1", "b"):
            page = render_audit_html({"decisions": [base],
                                      "brief": text})
            self.assertNotIn("invalid; see JSON export", page,
                             text[:60])
    def test_brief_empty_field_lines_not_clean(self):
        # Probe: brief field-length caps are pinned, but field
        # non-emptiness was not -- the store requires a visible
        # base character in agent/question/choice/rejected/
        # memory text, so brief can never emit an empty or
        # space-only field, yet a hand-edited structured brief
        # with "- [] q? -> rollback", an empty question/choice,
        # "rejected:  -- " or "- memory: " beside a valid
        # exported decision rendered a clean page (probe).
        # Empty/blank field lines read invalid; filled fields
        # and header-only partial briefs still render.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": "wait", "reason": "risk"}],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        hdr = ("Shift handoff brief (from shared context "
               "only):\nDecisions recorded: 1\n")
        tail = "\nShared memories available to next shift: 0"
        dec = "- [alice] q? -> rollback (confidence 0.90)"
        for brief in (
                hdr + "- [] q? -> rollback (confidence 0.90)" + tail,
                hdr + "- [ ] q? -> rollback (confidence 0.90)" + tail,
                hdr + "- [alice]  -> rollback (confidence 0.90)" + tail,
                hdr + "- [alice] q? ->  (confidence 0.90)" + tail,
                hdr + dec + "\n    rejected:  -- risk" + tail,
                hdr + dec + "\n    rejected: wait -- " + tail,
                hdr + dec + "\nShared memories available to "
                "next shift: 1\n- memory: ",
                hdr + dec + "\nShared memories available to "
                "next shift: 1\n- memory:   "):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          brief[:60])
        for brief in (
                hdr + dec + "\n    rejected: wait -- risk"
                "\nShared memories available to next shift: 1"
                "\n- memory: precedent",
                "Decisions recorded: 1",
                "b"):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertNotIn("invalid; see JSON export", page,
                             brief[:60])


class AuditBriefDecisionPlacementTest(unittest.TestCase):
    def test_brief_decision_rejected_placement_not_clean(self):
        # Probe: brief section order is pinned for title /
        # Decisions-vs-Shared / lines after the Shared header,
        # but placement inside the Decisions section is not --
        # SecondShiftAgent.brief emits decision lines only
        # after the Decisions header and rejected lines only
        # under a preceding decision line, yet a hand-edited
        # brief with the decision line before the Decisions
        # header, a rejected line before the first decision
        # line, or an orphan rejected line with no decision
        # line at all beside one valid exported decision
        # rendered a clean page, a handoff brief the cli could
        # never emit. Misplaced lines read invalid; canonical
        # order and header-only partial briefs still render.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": "wait", "reason": "risk"}],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        title = ("Shift handoff brief (from shared context "
                 "only):\n")
        dec = "- [alice] q? -> rollback (confidence 0.90)"
        rej = "    rejected: wait -- risk"
        tail = "\nShared memories available to next shift: 0"
        for brief in (
                title + dec + "\nDecisions recorded: 1" + tail,
                title + rej + "\nDecisions recorded: 1\n" + dec
                + tail,
                title + "Decisions recorded: 1\n" + rej + "\n"
                + dec + tail,
                title + "Decisions recorded: 1\n" + rej + tail):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          brief[:60])
        for brief in (
                title + "Decisions recorded: 1\n" + dec + "\n"
                + rej + tail,
                "Decisions recorded: 1",
                "b"):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertNotIn("invalid; see JSON export", page,
                             brief[:60])


class AuditBriefSectionHeaderTest(unittest.TestCase):
    def test_brief_lines_without_section_header_not_clean(self):
        # Probe: brief section order/placement is pinned when
        # both headers exist, but a structured brief's lines
        # are not required to sit under their own header --
        # SecondShiftAgent.brief emits decision/rejected lines
        # only under "Decisions recorded:" and memory lines
        # only under "Shared memories...", yet a hand-edited
        # brief with a memory line and no Shared header, a
        # decision line and no Decisions header, or an orphan
        # rejected line under the title beside one valid
        # exported decision rendered a clean page, a handoff
        # brief the cli could never emit. Once a brief carries
        # any structural header, section lines without their
        # header read invalid; canonical order and header-free
        # partial briefs still render.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": "wait", "reason": "risk"}],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        title = ("Shift handoff brief (from shared context "
                 "only):\n")
        dec = "- [alice] q? -> rollback (confidence 0.90)"
        rej = "    rejected: wait -- risk"
        for brief in (
                title + "Decisions recorded: 1\n" + dec
                + "\n- memory: secret precedent",
                title + dec
                + "\nShared memories available to next shift: 0",
                title + rej
                + "\nShared memories available to next shift: 0",
                title + "- memory: secret precedent"):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          brief[:60])
        for brief in (
                title + "Decisions recorded: 1\n" + dec + "\n"
                + rej
                + "\nShared memories available to next shift: 1\n"
                "- memory: precedent",
                "Decisions recorded: 1",
                "b"):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertNotIn("invalid; see JSON export", page,
                             brief[:60])


class AuditBriefRejectedOmittedPlacementTest(unittest.TestCase):
    def test_brief_rejected_omitted_needs_three_detail_lines(self):
        # Probe: rejected-line counts and placement under a
        # decision line are pinned, but the omitted line's
        # own placement is not -- SecondShiftAgent.brief
        # emits exactly 3 detail rejected lines and only
        # then the "... and N-3 more omitted" line, yet a
        # hand-edited brief with the omitted line directly
        # under the decision line (before any detail) or
        # after a single detail line beside a decision with
        # four rejected options rendered a clean page, a
        # handoff brief the cli could never emit. An omitted
        # line not immediately preceded by 3 detail rejected
        # lines reads invalid; the canonical 3-detail form
        # and header-only partial briefs still render.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": f"opt{i}",
                              "reason": "risk"}
                             for i in range(4)],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        hdr = ("Shift handoff brief (from shared context "
               "only):\nDecisions recorded: 1\n"
               "- [alice] q? -> rollback (confidence 0.90)\n")
        omitted = "    rejected: ... and 1 more omitted"
        detail = "    rejected: opt0 -- risk"
        tail = "\nShared memories available to next shift: 0"
        for brief in (
                hdr + omitted + "\n" + detail + tail,
                hdr + detail + "\n" + omitted + tail,
                hdr + detail + "\n" + detail + "\n"
                + omitted + tail):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertIn("<p>invalid; see JSON export</p>", page,
                          brief[:60])
        for brief in (
                hdr + "\n".join(
                    f"    rejected: opt{i} -- risk"
                    for i in range(3)) + "\n"
                + omitted + tail,
                "Decisions recorded: 1",
                "b"):
            page = render_audit_html({"decisions": [base],
                                      "brief": brief})
            self.assertNotIn("invalid; see JSON export", page,
                             brief[:60])

    def test_brief_rejected_lines_per_decision_cap_not_clean(self):
        # Probe: rejected detail lines are capped in total
        # (3 per shown decision) and the omitted line needs
        # exactly 3 detail lines before it, but the
        # per-decision cap was not pinned -- brief emits at
        # most 3 detail rejected lines under any one
        # decision line (then the omitted line, then the
        # next decision), yet a hand-edited brief beside two
        # exported decisions listing 4 detail lines under
        # the first decision and none under the second, or a
        # detail line after the omitted line, rendered a
        # clean page. A decision block carrying more than 3
        # detail lines, or a detail line after its omitted
        # line, reads invalid; canonical 3+omitted and
        # header-only partial briefs still render.
        from handoff_ledger.audit import render_audit_html
        def base(i):
            return {"agent": "alice", "question": "q?",
                    "choice": "rollback", "evidence": ["log"],
                    "rejected": [{"option": f"opt{j}",
                                  "reason": "risk"}
                                 for j in range(4)],
                    "memory_ids_used": [], "confidence": 0.9,
                    "id": f"d{i}",
                    "created_at": 1700000000 + i}
        dec = "- [alice] q? -> rollback (confidence 0.90)"
        detail = "    rejected: opt0 -- risk"
        omitted = "    rejected: ... and 1 more omitted"
        hdr = ("Shift handoff brief (from shared context "
               "only):\nDecisions recorded: 2\n")
        tail = "\nShared memories available to next shift: 0"
        for brief in (
                hdr + dec + "\n" + "\n".join([detail] * 4)
                + "\n" + dec + tail,
                hdr + dec + "\n" + "\n".join([detail] * 3)
                + "\n" + omitted + "\n" + detail + "\n"
                + dec + tail):
            page = render_audit_html(
                {"decisions": [base(1), base(2)],
                 "brief": brief})
            self.assertIn("<p>invalid; see JSON export</p>",
                          page, brief[:60])
        details3 = "\n".join(
            f"    rejected: opt{i} -- risk" for i in range(3))
        for brief in (
                hdr + dec + "\n" + details3
                + "\n" + omitted + "\n" + dec + "\n"
                + details3 + "\n" + omitted
                + tail,
                "Decisions recorded: 2",
                "b"):
            page = render_audit_html(
                {"decisions": [base(1), base(2)],
                 "brief": brief})
            self.assertNotIn("invalid; see JSON export",
                             page, brief[:60])


class AuditBriefAgentIdentityFormTest(unittest.TestCase):
    def test_brief_agent_identity_form_not_clean(self):
        # Probe: brief field caps / non-emptiness are pinned,
        # but the agent field's identity form is not -- the
        # store refuses padded / double-spaced / invisible-char
        # agent identity at write, and brief prints the stored
        # agent (_one_line'd, _fit-capped at 100), yet a
        # hand-edited brief with "[alice  smith]", "[ alice]"
        # or a zero-width/bidi agent beside a valid exported
        # decision rendered a clean page -- a handoff naming
        # an agent identity no recorded decision can carry.
        # Off-form agent reads invalid; canonical, at-cap,
        # _fit-truncated and header-only briefs still render.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": "wait",
                              "reason": "risk"}],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        hdr = ("Shift handoff brief (from shared context "
               "only):\nDecisions recorded: 1\n")
        tail = "\nShared memories available to next shift: 0"
        def brief(agent):
            return (hdr + f"- [{agent}] q? -> rollback "
                    "(confidence 0.90)" + tail)
        for agent in ("alice  smith", " alice", "alice ",
                      "alice\u200b", "alice\u202e"):
            page = render_audit_html(
                {"decisions": [base], "brief": brief(agent)})
            self.assertIn("<p>invalid; see JSON export</p>",
                          page, repr(agent))
        truncated = "a" * 85 + " ...[truncated]"
        for decisions, text in (
                ([base], brief("alice")),
                ([dict(base, agent="a" * 100)],
                 brief("a" * 100)),
                ([dict(base, agent="a" * 101)],
                 brief(truncated)),
                ([base], "Decisions recorded: 1"),
                ([base], "b")):
            page = render_audit_html(
                {"decisions": decisions, "brief": text})
            self.assertNotIn("invalid; see JSON export",
                             page, text[:60])


class AuditBriefContentFieldFormTest(unittest.TestCase):
    def test_brief_content_field_form_not_clean(self):
        # Probe: brief agent identity form is pinned, but the
        # content fields brief prints (question / choice /
        # rejected option+reason / memory text) are only
        # length- and base-checked. brief emits them through
        # _one_line, which strips ANSI escapes, Cc/Cf/Co/Cn/Me
        # invisibles (zero-width, bidi overrides), turns tabs
        # to spaces and caps combining-mark runs at three, yet
        # a hand-edited brief carrying any of those in a
        # content field beside a valid exported decision
        # rendered a clean page -- a handoff brief the cli
        # could never emit, with display-spoofing text in the
        # decision itself. Off-form content fields read
        # invalid; canonical and header-only briefs render.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": "wait",
                              "reason": "risk"}],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        hdr = ("Shift handoff brief (from shared context "
               "only):\nDecisions recorded: 1\n")
        dec = "- [alice] q? -> rollback (confidence 0.90)"
        tail = "\nShared memories available to next shift: 0"
        for brief in (
                hdr + "- [alice] q\u200b? -> rollback "
                "(confidence 0.90)" + tail,
                hdr + "- [alice] q? -> roll\u202eback "
                "(confidence 0.90)" + tail,
                hdr + "- [alice] q\t? -> rollback "
                "(confidence 0.90)" + tail,
                hdr + "- [alice] q? -> \x1b[31mrollback\x1b[0m "
                "(confidence 0.90)" + tail,
                hdr + "- [alice] q? -> rollback"
                + "́" * 10 + " (confidence 0.90)" + tail,
                hdr + dec + "\n    rejected: wa\u200bit -- risk"
                + tail,
                hdr + dec + "\n    rejected: wait -- ri\u202esk"
                + tail,
                hdr + dec + "\nShared memories available to "
                "next shift: 1\n- memory: pre\u200bcedent"):
            page = render_audit_html(
                {"decisions": [base], "brief": brief})
            self.assertIn("<p>invalid; see JSON export</p>",
                          page, repr(brief[:60]))
        for brief in (
                hdr + dec + tail,
                hdr + dec + "\n    rejected: wait -- risk"
                + "\nShared memories available to next "
                "shift: 1\n- memory: precedent",
                "Decisions recorded: 1", "b"):
            page = render_audit_html(
                {"decisions": [base], "brief": brief})
            self.assertNotIn("invalid; see JSON export",
                             page, brief[:60])


class AuditBriefDecisionLineCoherenceTest(unittest.TestCase):
    def test_brief_decision_line_must_match_exported_decision(self):
        # Probe: brief decision lines are pinned for count,
        # order, field caps, identity/content form and
        # confidence domain, but not for coherence with the
        # exported decisions -- cli emits brief and decisions
        # from the same store, yet a hand-edited brief naming
        # "[mallory] forged? -> approve (confidence 0.99)"
        # beside one exported alice/rollback decision rendered
        # a clean page, a handoff decision no recorded trace
        # made (same class as second_ticket_choice coherence).
        # A brief decision line must equal the emitted form
        # (_fit(_one_line(field)) caps, confidence:.2f) of some
        # exported decision; matching, truncated-form and
        # header-only partial briefs still render.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": "wait",
                              "reason": "risk"}],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        hdr = ("Shift handoff brief (from shared context "
               "only):\nDecisions recorded: 1\n")
        tail = "\nShared memories available to next shift: 0"
        for line in (
                "- [mallory] q? -> rollback (confidence 0.90)",
                "- [alice] forged? -> rollback (confidence 0.90)",
                "- [alice] q? -> approve (confidence 0.90)",
                "- [alice] q? -> rollback (confidence 0.99)"):
            page = render_audit_html(
                {"decisions": [base],
                 "brief": hdr + line + tail})
            self.assertIn("<p>invalid; see JSON export</p>",
                          page, line)
        long_agent = dict(base, agent="a" * 101)
        truncated = "a" * 85 + " ...[truncated]"
        for decisions, brief in (
                ([base], hdr + "- [alice] q? -> rollback "
                 "(confidence 0.90)" + tail),
                ([long_agent], hdr + f"- [{truncated}] q? -> "
                 "rollback (confidence 0.90)" + tail),
                ([base], "Decisions recorded: 1"),
                ([base], "b")):
            page = render_audit_html({"decisions": decisions,
                                      "brief": brief})
            self.assertNotIn("invalid; see JSON export", page,
                             brief[:60])

    def test_brief_rejected_line_must_match_exported_decision(self):
        # Probe: brief decision lines must now match an exported
        # decision, but rejected detail lines under them are
        # pinned only for count/placement/form -- cli emits
        # brief and decisions from the same store, yet a
        # hand-edited brief "rejected: approve -- ceo said so"
        # beside one exported alice/rollback decision whose
        # only rejected option is wait/risk rendered a clean
        # page, a handoff rejected alternative no recorded
        # trace made. Every brief rejected detail line must
        # equal the emitted form (_fit(_one_line(field)) caps)
        # of some exported decision's rejected entry; matching,
        # truncated-form and header-only partial briefs render.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": "wait",
                              "reason": "risk"}],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        hdr = ("Shift handoff brief (from shared context "
               "only):\nDecisions recorded: 1\n"
               "- [alice] q? -> rollback (confidence 0.90)\n")
        tail = "\nShared memories available to next shift: 0"
        for line in (
                "    rejected: approve -- ceo said so",
                "    rejected: wait -- forged reason",
                "    rejected: forged -- risk"):
            page = render_audit_html(
                {"decisions": [base],
                 "brief": hdr + line + tail})
            self.assertIn("<p>invalid; see JSON export</p>",
                          page, line)
        long_rej = dict(base, rejected=[{"option": "w" * 101,
                                         "reason": "risk"}])
        truncated = "w" * 85 + " ...[truncated]"
        for decisions, brief in (
                ([base], hdr + "    rejected: wait -- risk"
                 + tail),
                ([long_rej], hdr
                 + f"    rejected: {truncated} -- risk" + tail),
                ([base], hdr.rstrip("\n") + tail),
                ([base], "Decisions recorded: 1")):
            page = render_audit_html({"decisions": decisions,
                                      "brief": brief})
            self.assertNotIn("invalid; see JSON export", page,
                             brief[:60])

    def test_brief_decision_line_multiplicity_must_match_export(self):
        # Probe: every brief decision line must now match some
        # exported decision, but multiplicity was not pinned --
        # cli emits each latest-20 decision once, yet a
        # hand-edited brief listing the alice line twice beside
        # an alice+bob export (header 2, count within cap, each
        # line individually matching) rendered a clean page, a
        # handoff claiming alice decided twice and bob never
        # did. A brief decision line may repeat only as many
        # times as its emitted form occurs among the exported
        # decisions; genuinely identical-form decisions listed
        # twice and header-only partial briefs still render.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": "wait",
                              "reason": "risk"}],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        bob = dict(base, agent="bob", id="d2",
                   created_at=1700000001)
        alice2 = dict(base, id="d2", created_at=1700000001)
        hdr = ("Shift handoff brief (from shared context "
               "only):\nDecisions recorded: 2\n")
        tail = "\nShared memories available to next shift: 0"
        alice_line = "- [alice] q? -> rollback (confidence 0.90)"
        bob_line = "- [bob] q? -> rollback (confidence 0.90)"
        page = render_audit_html(
            {"decisions": [base, bob],
             "brief": hdr + alice_line + "\n" + alice_line + tail})
        self.assertIn("<p>invalid; see JSON export</p>", page)
        for decisions, brief in (
                ([base, bob],
                 hdr + alice_line + "\n" + bob_line + tail),
                ([base, alice2],
                 hdr + alice_line + "\n" + alice_line + tail),
                ([base, bob], "Decisions recorded: 2")):
            page = render_audit_html({"decisions": decisions,
                                      "brief": brief})
            self.assertNotIn("invalid; see JSON export", page,
                             brief[:60])

    def test_brief_rejected_line_multiplicity_must_match_export(self):
        # Probe: every brief rejected detail line must now match
        # some exported rejected entry, but multiplicity was not
        # pinned -- cli emits each shown decision's rejected
        # entries once, yet a hand-edited brief listing
        # "rejected: wait -- risk" two or three times under the
        # alice line beside one exported decision whose only
        # rejected entry is wait/risk (count within the
        # 3-per-block cap, each line individually matching)
        # rendered a clean page, a handoff claiming the same
        # alternative was rejected repeatedly. A brief rejected
        # line may repeat only as many times as its emitted form
        # occurs among the exported decisions' rejected entries;
        # two decisions carrying the same entry listed twice and
        # header-only partial briefs still render.
        from handoff_ledger.audit import render_audit_html
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": [{"option": "wait",
                              "reason": "risk"}],
                "memory_ids_used": [], "confidence": 0.9,
                "id": "d1", "created_at": 1700000000}
        bob = dict(base, agent="bob", id="d2",
                   created_at=1700000001)
        hdr1 = ("Shift handoff brief (from shared context "
                "only):\nDecisions recorded: 1\n"
                "- [alice] q? -> rollback (confidence 0.90)\n")
        hdr2 = ("Shift handoff brief (from shared context "
                "only):\nDecisions recorded: 2\n"
                "- [alice] q? -> rollback (confidence 0.90)\n")
        tail = "\nShared memories available to next shift: 0"
        rej = "    rejected: wait -- risk"
        for n in (2, 3):
            page = render_audit_html(
                {"decisions": [base],
                 "brief": hdr1 + "\n".join([rej] * n) + tail})
            self.assertIn("<p>invalid; see JSON export</p>",
                          page, n)
        for decisions, brief in (
                ([base], hdr1 + rej + tail),
                ([base, bob], hdr2 + rej + "\n" + rej + tail),
                ([base], "Decisions recorded: 1")):
            page = render_audit_html({"decisions": decisions,
                                      "brief": brief})
            self.assertNotIn("invalid; see JSON export", page,
                             brief[:60])

    def test_brief_rejected_omitted_count_must_match_export(self):
        # Probe: brief rejected detail lines must match exported
        # entries with multiplicity, but the "... and N more
        # omitted" count was pinned only as 1 <= N <= max
        # (len(rejected)-3) -- cli emits exactly len(rejected)-3,
        # yet a hand-edited brief claiming "1 more omitted"
        # beside one exported decision with five rejected
        # options (three shown, two actually omitted) rendered
        # a clean page, understating the rejected alternatives
        # the handoff dropped. Each omitted line must consume
        # one exported decision's exact len(rejected)-3 value;
        # the exact count, two decisions each carrying it, and
        # header-only partial briefs still render.
        from handoff_ledger.audit import render_audit_html
        rej = [{"option": f"opt{i}", "reason": f"r{i}"}
               for i in range(5)]
        base = {"agent": "alice", "question": "q?",
                "choice": "rollback", "evidence": ["log"],
                "rejected": rej, "memory_ids_used": [],
                "confidence": 0.9, "id": "d1",
                "created_at": 1700000000}
        bob = dict(base, agent="bob", id="d2",
                   created_at=1700000001)
        detail = "\n".join(f"    rejected: opt{i} -- r{i}"
                           for i in range(3))
        tail = "\nShared memories available to next shift: 0"
        hdr1 = ("Shift handoff brief (from shared context "
                "only):\nDecisions recorded: 1\n"
                "- [alice] q? -> rollback (confidence 0.90)\n")
        omitted1 = "\n    rejected: ... and 1 more omitted"
        omitted2 = "\n    rejected: ... and 2 more omitted"
        page = render_audit_html(
            {"decisions": [base],
             "brief": hdr1 + detail + omitted1 + tail})
        self.assertIn("<p>invalid; see JSON export</p>", page)
        hdr2 = ("Shift handoff brief (from shared context "
                "only):\nDecisions recorded: 2\n"
                "- [alice] q? -> rollback (confidence 0.90)\n")
        block = detail + omitted2
        for decisions, brief in (
                ([base], hdr1 + block + tail),
                ([base, bob],
                 hdr2 + block
                 + "\n- [bob] q? -> rollback (confidence 0.90)\n"
                 + block + tail),
                ([base], "Decisions recorded: 1")):
            page = render_audit_html({"decisions": decisions,
                                      "brief": brief})
            self.assertNotIn("invalid; see JSON export", page,
                             brief[:60])


class JudgeQuickstartTest(unittest.TestCase):
    def test_help_exit0_and_readme_expected_output(self):
        # Probe (judge path): --help/-h exited 2 like a typo, and the
        # README gave commands with no expected output, so a judge
        # cannot tell a correct run from a broken one in 3 minutes.
        import contextlib
        import io
        import os
        from handoff_ledger import cli
        for flag in ("--help", "-h"):
            old = sys.argv
            sys.argv = ["cli", flag]
            try:
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(cli.main(), 0, flag)
            finally:
                sys.argv = old
            for needle in ("--json", "--html", "known-pattern"):
                self.assertIn(needle, out.getvalue(), (flag, needle))
        readme = os.path.join(os.path.dirname(__file__), "..", "README.md")
        with open(readme, encoding="utf-8") as f:
            text = f.read()
        for needle in ("Judge quickstart (3 minutes)",
                       "known-pattern: checkout 5xx",
                       "Decisions recorded: 4",
                       "Real vs synthetic vs pending"):
            self.assertIn(needle, text, needle)
        # Judge first screen (2026-12-24): one-minute value, video, run
        # command, honest boundary and the architecture diagram must
        # precede the dense status paragraph (video/quickstart were
        # ~60 lines down; the svg was only mentioned, never embedded).
        self.assertLess(text.index("## In one minute"),
                        text.index("**ContextCon: Remember Everything**"))
        first = "\n".join(text.splitlines()[:24])
        for needle in ("https://youtu.be/ZAXPusjomIE",
                       "python3 -m handoff_ledger.cli",
                       "Honest limits", "local,",
                       "per-method on Meko Cloud (2026-12-27",
                       "![Handoff Ledger architecture",
                       "](docs/architecture.svg)"):
            self.assertIn(needle, first, needle)
        self.assertTrue(os.path.exists(os.path.join(
            os.path.dirname(readme), "docs", "architecture.svg")))
        # Probe (judge path, 2027-01-01): architecture.svg subtitle
        # (149 chars) and footer (232 chars) were single <text> lines
        # wider than the 920-wide viewBox, and the centre-box
        # primitives line overflowed its 410-wide rect -- the README
        # diagram silently clipped its own explanation. Every line
        # must fit the canvas (conservative 0.55em/char estimate);
        # centre-box lines (x=265) must also fit the rect (ends 660).
        import xml.etree.ElementTree as ET
        svg = ET.parse(os.path.join(
            os.path.dirname(readme), "docs", "architecture.svg"))
        for el in svg.getroot().iter(
                "{http://www.w3.org/2000/svg}text"):
            fs = float(el.get("font-size") or 14)
            for line in el.itertext():
                x = float(el.get("x") or 0)
                est_end = x + len(line) * fs * 0.55
                self.assertLessEqual(est_end, 920, line)
                if 260 <= x <= 280:
                    self.assertLessEqual(est_end, 660, line)
        # Arrowheads must match their shaft: the amber dashed
        # "promote" arrow reused the blue marker, so its head
        # rendered blue on an amber line (probe 2027-01-01).
        ns = "{http://www.w3.org/2000/svg}"
        markers = {}
        for marker in svg.getroot().iter(ns + "marker"):
            head = marker.find(ns + "path")
            markers[marker.get("id")] = head.get("fill")
        for path in svg.getroot().iter(ns + "path"):
            ref = path.get("marker-end") or ""
            if ref.startswith("url(#"):
                self.assertEqual(
                    markers[ref[5:-1]], path.get("stroke"), ref)
        # Accessible name (probe 2027-01-01): the svg carried no
        # <title>/<desc>/role, so opened directly (or read by a
        # screen reader) it had no name at all -- the README alt
        # text only exists in the Markdown layer. Title/desc reuse
        # the visible heading and README alt verbatim.
        root = svg.getroot()
        self.assertEqual(root.get("role"), "img")
        title = root.find(ns + "title")
        desc = root.find(ns + "desc")
        self.assertIsNotNone(title)
        self.assertIsNotNone(desc)
        self.assertEqual(
            title.text,
            "Handoff Ledger — shared memory is the audit trail")
        self.assertIn("promotion is the single gate", desc.text)
        self.assertEqual(
            root.get("aria-labelledby"),
            title.get("id") + " " + desc.get("id"))

    def test_refund_scenario_reachable_from_cli(self):
        # Probe (untested judge path): the second scenario existed only
        # as a library function -- `python3 -m handoff_ledger.scenarios`
        # exited 0 silently and `cli --refund` exited 2, so a judge
        # could never see the Impact evidence the scoring map claims.
        import contextlib
        import io
        import os
        from handoff_ledger import cli
        old = sys.argv
        sys.argv = ["cli", "--refund"]
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(cli.main(), 0)
        finally:
            sys.argv = old
        text = out.getvalue()
        for needle in ("Decisions recorded: 2", "shared precedent",
                       "synthetic"):
            self.assertIn(needle, text, needle)
        readme = os.path.join(os.path.dirname(__file__), "..", "README.md")
        with open(readme, encoding="utf-8") as f:
            self.assertIn("--refund", f.read())

    def test_refund_cli_shows_rejected_and_evidence(self):
        # Probe (judge path): --refund printed only choice lines; the
        # rejected options + evidence that carry the Innovation/
        # auditability claim existed in the data but never reached
        # the judge's screen in the second scenario.
        import contextlib
        import io
        from handoff_ledger import cli
        old = sys.argv
        sys.argv = ["cli", "--refund"]
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(cli.main(), 0)
        finally:
            sys.argv = old
        text = out.getvalue()
        for needle in ("rejected: require manager approval",
                       "rejected: re-ask the customer for proof",
                       "evidence:"):
            self.assertIn(needle, text, needle)

    def test_presentation_print_readable_and_links_clickable(self):
        # Probe (judge path): presentation.html was dark-bg/near-white
        # text with a print block that only set page breaks. Browsers
        # drop backgrounds when printing by default, so a printed/PDF
        # upload was near-white text on white paper (contrast ~1.16),
        # and the repo/video URLs were plain text, not links.
        import os
        import re
        docs = os.path.join(os.path.dirname(__file__), "..", "docs")
        with open(os.path.join(docs, "presentation.html"),
                  encoding="utf-8") as f:
            html = f.read()
        self.assertEqual(html.count('class="slide"'), 12)
        # Judge on a phone (2026-12-24): audit page got a viewport at
        # 16:01 but the deck did not, so mobile browsers rendered the
        # 92vh/3rem slides at desktop layout width, zoomed out.
        self.assertIn('name="viewport"', html)
        self.assertIn("@media (max-width:640px)", html)
        # Language of parts (probe 2027-01-01): deck root is
        # lang="en" but each slide carries a Chinese .zh note with
        # no lang attribute, so screen readers pronounce the
        # Chinese with English rules. Every .zh paragraph must
        # declare lang="zh"; visible text unchanged.
        self.assertEqual(html.count('class="zh"'), 12)
        self.assertEqual(html.count('<p class="zh" lang="zh">'), 12)
        # Landmark (probe 2027-01-01): deck had no <main>, so
        # screen-reader landmark navigation found no main region
        # and the 12 unnamed sections are not landmarks either.
        # Exactly one <main> wrapping all slides; visible text
        # unchanged, .slide:last-child still matches in print.
        self.assertEqual(html.count("<main>"), 1)
        self.assertEqual(html.count("</main>"), 1)
        self.assertLess(html.index("<main>"),
                        html.index('class="slide"'))
        self.assertGreater(html.index("</main>"),
                           html.rindex('class="slide"'))
        # Slide names (probe 2027-01-01): all 12 slide
        # <section>s were unnamed, so they are not landmarks
        # and region navigation cannot tell one slide from
        # another (the audit page sections were named, the
        # deck was missed). aria-labelledby ties each slide
        # to its own heading; visible text unchanged.
        self.assertNotIn('<section class="slide">', html)
        for n in range(1, 13):
            self.assertIn(
                '<section class="slide" '
                'aria-labelledby="slide-%d-heading">' % n, html)
            self.assertIn(' id="slide-%d-heading">' % n, html)
        # Link preview (probe 2027-01-01): deck had no meta
        # description, so sharing/searching the deck URL produced
        # an arbitrary snippet instead of its own one-line summary.
        # Reuse the deck's existing tagline verbatim; visible text
        # and scoring copy unchanged.
        self.assertEqual(
            html.count('<meta name="description" content='
                       '"Every agent decision shows its work.">'), 1)
        print_css = re.search(r"@media print\{(.+)\}\s*</style>",
                              html, re.S).group(1)
        self.assertIn("background:#fff", print_css)
        self.assertIn("color:#111", print_css)
        # Print pagination: page-break-after:always on every slide
        # includes the last one, so printing/PDF-ing the 12-slide
        # deck appends a blank 13th page (probe 2027-01-01). The
        # last slide must opt out; the other 11 keep their breaks.
        self.assertIn(".slide:last-child{page-break-after:auto}",
                      print_css)
        for url in ("https://github.com/CaoHuanyun/handoff-ledger",
                    "https://youtu.be/ZAXPusjomIE"):
            self.assertIn('href="%s"' % url, html, url)
        with open(os.path.join(docs, "presentation-outline.md"),
                  encoding="utf-8") as f:
            outline = f.read()
        # Outline numbers must match the deck, not an older run.
        self.assertIn("51-case adversarial negation-scope", outline)
        self.assertIn("set 51/51", outline)
        self.assertNotIn("set 18/18", outline)
        # Scoring-dimension labels (2026-12-24): Meko/Impact/Technical
        # slides carried their weights but Innovation (15%) and
        # Presentation (10%) were unlabelled in deck and outline, so a
        # judge scanning the deck could not map two of five criteria.
        for needle in ("Scoring map", "Meko usage 30%", "Impact 25%",
                       "Technical 20%", "Innovation (15%)",
                       "Presentation (10%)"):
            self.assertIn(needle, html, needle)
            self.assertIn(needle.replace(" (", " (").replace(
                "Meko usage", "Meko usage"), outline, needle)
