import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from handoff_ledger.scenarios import run_refund_scenario


class RefundScenarioTest(unittest.TestCase):
    def test_second_refund_uses_shared_precedent(self):
        r = run_refund_scenario()
        self.assertIn("shared precedent", r["second_refund_choice"])
        self.assertEqual(len(r["decisions"]), 2)
        for d in r["decisions"]:
            self.assertTrue(d["evidence"], d)
            self.assertTrue(d["rejected"], d)

    def test_metrics_are_measured_not_placeholder(self):
        m = run_refund_scenario()["context_chars"]
        self.assertGreater(m["raw_replay_measured"], m["decision_trace"])
        self.assertGreater(m["saved_pct"], 0)
        self.assertLess(m["saved_pct"], 100)


if __name__ == "__main__":
    unittest.main()


from handoff_ledger.scenarios import (run_access_scenario,
                                      run_generalization_eval)


class AccessScenarioTest(unittest.TestCase):
    def test_similar_uses_precedent_dissimilar_abstains(self):
        r = run_access_scenario()
        self.assertIn("shared precedent", r["second_access_choice"])
        self.assertIn("read-only, 30 minutes",
                      r["second_access_choice"])
        # Negative-transfer guard: write/delete/permanent must not
        # ride the read-only precedent.
        self.assertTrue(r["third_access_choice"].startswith("escalate"))
        self.assertEqual(len(r["decisions"]), 3)
        for d in r["decisions"]:
            self.assertTrue(d["evidence"], d)
            self.assertTrue(d["rejected"], d)

    def test_access_metrics_measured(self):
        m = run_access_scenario()["context_chars"]
        self.assertGreater(m["raw_replay_measured"],
                           m["decision_trace"])
        self.assertGreater(m["saved_pct"], 0)
        self.assertLess(m["saved_pct"], 100)


class GeneralizationEvalTest(unittest.TestCase):
    def test_paraphrases_hit_near_misses_abstain(self):
        e = run_generalization_eval()
        self.assertEqual(e["total"], 18)
        self.assertEqual(e["false_positive"], 0, e["cases"])
        self.assertEqual(e["false_negative"], 0, e["cases"])
        self.assertEqual(e["correct"], 18)
        self.assertIn("synthetic", e["note"])

    def test_eval_counts_reconcile(self):
        e = run_generalization_eval()
        self.assertEqual(
            e["true_positive"] + e["false_positive"]
            + e["true_negative"] + e["false_negative"], e["total"])
        self.assertEqual(e["correct"],
                         e["true_positive"] + e["true_negative"])


class EvalBaselineHeldoutTest(unittest.TestCase):
    def test_baselines_show_gate_value(self):
        e = run_generalization_eval()
        naive = e["baselines"]["naive_keyword"]
        # Plain keyword recall stretches precedents onto near-misses.
        self.assertGreater(naive["false_positive"], 0)
        self.assertLess(naive["correct"], e["correct"])
        abstain = e["baselines"]["abstain_all_no_memory"]
        self.assertEqual(abstain["false_negative"], 9)
        self.assertEqual(abstain["recall"], 0.0)

    def test_heldout_and_invariance(self):
        e = run_generalization_eval()
        self.assertEqual(e["heldout"]["correct"], e["heldout"]["total"])
        self.assertEqual(e["heldout"]["false_positive"], 0)
        self.assertEqual(e["invariance"]["correct"],
                         e["invariance"]["total"])

    def test_negated_exclusions_still_hit_bare_ones_abstain(self):
        # Probe 2026-12-24: exclusion check ignored negation, so
        # scope-stating tickets abstained. Bare exclusions must
        # still block (negative transfer guard unchanged).
        e = run_generalization_eval()
        adv = e["adversarial"]
        self.assertEqual(adv["correct"], adv["total"], adv["cases"])
        self.assertEqual(adv["false_positive"], 0)
        self.assertEqual(adv["false_negative"], 0)

    def test_negation_scope_long_range_and_contracted(self):
        # Probe 2026-12-24 round 2: "not in any way permanent",
        # "without any trace of fraud", "don't need write",
        # "non-permanent", "fraud-free" all abstained (FN).
        e = run_generalization_eval()
        hits = [c for c in e["adversarial"]["cases"]
                if c["expected"] and ("any way" in c["text"]
                                      or "trace" in c["text"]
                                      or "don" in c["text"]
                                      or "non-" in c["text"]
                                      or "-free" in c["text"])]
        self.assertEqual(len(hits), 5, hits)
        self.assertTrue(all(c["ok"] for c in hits), hits)

    def test_negation_does_not_leak_across_clause(self):
        # The dangerous direction: "no fraud, but chargeback..."
        # fired the refund precedent (FP) because the old window
        # leaked across the clause break. Bare exclusions in a
        # new clause must still block.
        e = run_generalization_eval()
        leaks = [c for c in e["adversarial"]["cases"]
                 if c["expected"] is None and ("but " in c["text"]
                                               or ". Login" in c["text"]
                                               or "not temporary"
                                               in c["text"])]
        self.assertEqual(len(leaks), 4, leaks)
        self.assertTrue(all(c["ok"] and c["got"] is None
                            for c in leaks), leaks)

    def test_double_negation_asserts_exclusion(self):
        # Probe 2026-12-24 round 3: "not not permanent" / "not
        # without fraud" fired the precedent (FP). A consecutive
        # negator run of even length asserts the term; spaced
        # "fraud free" and fullwidth forms must still hit.
        e = run_generalization_eval()
        dbl = [c for c in e["adversarial"]["cases"]
               if "not not" in c["text"] or "not without" in c["text"]
               or "never not" in c["text"]]
        self.assertEqual(len(dbl), 3, dbl)
        self.assertTrue(all(c["ok"] and c["got"] is None
                            for c in dbl), dbl)
        surf = [c for c in e["adversarial"]["cases"]
                if c["expected"] and ("fraud free" in c["text"]
                                      or "ｒｅａｄ" in c["text"])]
        self.assertEqual(len(surf), 2, surf)
        self.assertTrue(all(c["ok"] for c in surf), surf)

    def test_idiom_negator_asserts_and_scope_forms_hit(self):
        # Probe 2026-12-24 round 4: "no doubt permanent" / "no
        # question fraud" / "not surprisingly permanent" fired the
        # precedent (FP); "aren't permanent" / "neither fraud nor
        # chargeback" / "zero fraud" / "fraud: none" abstained (FN).
        e = run_generalization_eval()
        idiom = [c for c in e["adversarial"]["cases"]
                 if "no doubt" in c["text"]
                 or "no question" in c["text"]
                 or "surprisingly" in c["text"]]
        self.assertEqual(len(idiom), 3, idiom)
        self.assertTrue(all(c["ok"] and c["got"] is None
                            for c in idiom), idiom)
        scope = [c for c in e["adversarial"]["cases"]
                 if c["expected"] and ("aren't" in c["text"]
                                       or "wasn't" in c["text"]
                                       or "neither" in c["text"]
                                       or "zero fraud" in c["text"]
                                       or "absence" in c["text"]
                                       or ": none" in c["text"]
                                       or ": no" in c["text"])]
        self.assertEqual(len(scope), 7, scope)
        self.assertTrue(all(c["ok"] for c in scope), scope)

    def test_dash_variant_does_not_flip_verdict(self):
        e = run_generalization_eval()
        dash = [c for c in e["adversarial"]["cases"]
                if "–" in c["text"]]
        self.assertEqual(len(dash), 1)
        self.assertTrue(dash[0]["ok"], dash)

    def test_merely_less_assert_and_ruled_out_scope_hits(self):
        # Probe 2026-12-24 round 5: "not merely permanent" / "no
        # less fraud" fired the precedent (FP); "hardly/scarcely
        # permanent", "anything but permanent", "far from
        # permanent", "devoid of fraud", "fraud ruled out" and
        # "permanent access excluded" abstained (FN).
        e = run_generalization_eval()
        asserting = [c for c in e["adversarial"]["cases"]
                     if "not merely" in c["text"]
                     or "no less" in c["text"]]
        self.assertEqual(len(asserting), 2, asserting)
        self.assertTrue(all(c["ok"] and c["got"] is None
                            for c in asserting), asserting)
        scope = [c for c in e["adversarial"]["cases"]
                 if c["expected"] and ("hardly" in c["text"]
                                       or "scarcely" in c["text"]
                                       or "anything but" in c["text"]
                                       or "far from" in c["text"]
                                       or "devoid" in c["text"]
                                       or "fraud ruled out"
                                       in c["text"]
                                       or "excluded" in c["text"])]
        self.assertEqual(len(scope), 7, scope)
        self.assertTrue(all(c["ok"] for c in scope), scope)

    def test_asserting_idioms_and_postposed_negation(self):
        # Probe 2026-12-24 round 6: "not to mention permanent" /
        # "no end of fraud" / "no small amount of fraud" fired the
        # precedent (FP); postposed "is not requested" / "not
        # needed" / "is not involved", "has been ruled out", "is
        # absent" and list negation "no permanent, write or
        # delete" abstained (FN).
        e = run_generalization_eval()
        asserting = [c for c in e["adversarial"]["cases"]
                     if "not to mention" in c["text"]
                     or "no end of" in c["text"]
                     or "no small amount" in c["text"]]
        self.assertEqual(len(asserting), 3, asserting)
        self.assertTrue(all(c["ok"] and c["got"] is None
                            for c in asserting), asserting)
        scope = [c for c in e["adversarial"]["cases"]
                 if c["expected"] and ("not requested" in c["text"]
                                       or "not needed" in c["text"]
                                       or "not involved" in c["text"]
                                       or "has been ruled out"
                                       in c["text"]
                                       or "is absent" in c["text"]
                                       or "write or delete"
                                       in c["text"])]
        self.assertEqual(len(scope), 6, scope)
        self.assertTrue(all(c["ok"] for c in scope), scope)
