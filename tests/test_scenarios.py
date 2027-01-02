import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from handoff_ledger.scenarios import (_all_terms, _normalize,
                                      _term_present,
                                      run_refund_scenario)


class RefundScenarioTest(unittest.TestCase):
    def test_second_refund_uses_shared_precedent(self):
        # Same recall norm as the store/agents paths: fullwidth or
        # zero-width-split policy text reads as the ASCII terms and
        # must not be filtered out after store recall hit it, while
        # whole-word boundaries still reject glued/plural forms.
        for surface in ("ｄｕｐｌｉｃａｔｅ refund policy",
                        "dupli\u200bcate refund policy"):
            self.assertTrue(
                _all_terms(surface, ["duplicate", "refund"]), surface)
        self.assertFalse(_all_terms("preduplicate refund policy",
                                    ["duplicate", "refund"]))
        self.assertFalse(_all_terms("duplicate refunds policy",
                                    ["duplicate", "refund"]))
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
        # Invisible-split exclusions read as the bare term and must
        # still block; a negated invisible-split exclusion still
        # states scope. Same invisible-strip as store recall.
        self.assertTrue(_term_present(
            _normalize("perm\u200banent access"), "permanent"))
        self.assertTrue(_term_present(
            _normalize("fr\u00adaud involved"), "fraud"))
        self.assertFalse(_term_present(
            _normalize("not perm\u200banent access"), "permanent"))
        # Homoglyph exclusions (Cyrillic а/о, Greek ο) render as the
        # bare term and must still block; negated form states scope.
        self.assertTrue(_term_present(
            _normalize("perm\u0430nent access"), "permanent"))
        self.assertTrue(_term_present(
            _normalize("fr\u0430ud involved"), "fraud"))
        self.assertTrue(_term_present(
            _normalize("write \u03b1ccess"), "access"))
        self.assertFalse(_term_present(
            _normalize("not perm\u0430nent access"), "permanent"))
        # Diacritic exclusions (precomposed á/à and combining
        # marks) read as the bare term and must still block;
        # negated form still states scope.
        self.assertTrue(_term_present(
            _normalize("perm\u00e1nent access"), "permanent"))
        self.assertTrue(_term_present(
            _normalize("fra\u0300ud involved"), "fraud"))
        self.assertFalse(_term_present(
            _normalize("not perm\u00e1nent access"), "permanent"))
        # Non-decomposing stroke/dotless letters (ı/đ/ŧ/ł) survive
        # NFKD and read as the bare exclusion; must still block,
        # negated form still states scope.
        self.assertTrue(_term_present(
            _normalize("adm\u0131n access"), "admin"))
        self.assertTrue(_term_present(
            _normalize("frau\u0111 involved"), "fraud"))
        self.assertTrue(_term_present(
            _normalize("permanen\u0167 access"), "permanent"))
        self.assertTrue(_term_present(
            _normalize("de\u0142ete records"), "delete"))
        self.assertFalse(_term_present(
            _normalize("not adm\u0131n access"), "admin"))
        # IPA/small-cap Latin lookalikes (ɑ/ŋ/ƒ/ɡ/ʟ/ᴛ/ᴏ) survive
        # NFKC/NFKD and read as the bare exclusion; must still
        # block, negated form still states scope.
        self.assertTrue(_term_present(
            _normalize("perm\u0251nent access"), "permanent"))
        self.assertTrue(_term_present(
            _normalize("admi\u014b access"), "admin"))
        self.assertTrue(_term_present(
            _normalize("\u0192raud involved"), "fraud"))
        self.assertTrue(_term_present(
            _normalize("lo\u0261in page"), "login"))
        self.assertTrue(_term_present(
            _normalize("de\u029fete records"), "delete"))
        self.assertTrue(_term_present(
            _normalize("wri\u1d1be access"), "write"))
        self.assertTrue(_term_present(
            _normalize("st\u1d0f\u029fen card"), "stolen"))
        self.assertFalse(_term_present(
            _normalize("not perm\u0251nent access"), "permanent"))
        # Remaining Cyrillic/Armenian/Coptic/IPA lookalikes
        # (т/м/в/п, տ/ա, ⲧ/ⲗ, ʇ/ɐ/ɛ/ɨ) survive NFKC/NFKD and
        # read as the bare exclusion; must still block, negated
        # form still states scope (probe 2027-01-01 19:38).
        self.assertTrue(_term_present(
            _normalize("permanen\u0442 access"), "permanent"))
        self.assertTrue(_term_present(
            _normalize("ad\u043cin access"), "admin"))
        self.assertTrue(_term_present(
            _normalize("charge\u0432ack filed"), "chargeback"))
        self.assertTrue(_term_present(
            _normalize("refu\u043fd request"), "refund"))
        self.assertTrue(_term_present(
            _normalize("fr\u0561ud involved"), "fraud"))
        self.assertTrue(_term_present(
            _normalize("permanen\u057f access"), "permanent"))
        self.assertTrue(_term_present(
            _normalize("dele\u2ca7e records"), "delete"))
        self.assertTrue(_term_present(
            _normalize("wri\u0287e access"), "write"))
        self.assertTrue(_term_present(
            _normalize("\u0250dmin access"), "admin"))
        self.assertTrue(_term_present(
            _normalize("d\u025blete records"), "delete"))
        self.assertTrue(_term_present(
            _normalize("adm\u0268n access"), "admin"))
        self.assertFalse(_term_present(
            _normalize("not permanen\u0442 access"), "permanent"))
        # Cherokee/Lisu/Armenian/Coptic/IPA lookalikes
        # (Ꭺ/ꓮ/օ/ⲟ/ǝ/ɔ) survive NFKC/NFKD and read as the
        # bare exclusion; must still block, negated form
        # still states scope (probe 2027-01-01 22:44).
        self.assertTrue(_term_present(
            _normalize("perm\u13aanent access"), "permanent"))
        self.assertTrue(_term_present(
            _normalize("\ua4eedmin access"), "admin"))
        self.assertTrue(_term_present(
            _normalize("st\u0585len card"), "stolen"))
        self.assertTrue(_term_present(
            _normalize("l\u2c9fgin page"), "login"))
        self.assertTrue(_term_present(
            _normalize("d\u01ddlete records"), "delete"))
        self.assertTrue(_term_present(
            _normalize("st\u0254len card"), "stolen"))
        self.assertFalse(_term_present(
            _normalize("not perm\u13aanent access"), "permanent"))
        # Encoding-layer copies (HTML entity / percent / literal
        # backslash escape, incl. double-encoded) render as the
        # bare exclusion and must still block; negated encoded
        # form still states scope (probe 2027-01-01 22:47).
        self.assertTrue(_term_present(
            _normalize("perm&#97;nent access"), "permanent"))
        self.assertTrue(_term_present(
            _normalize("perm%61nent access"), "permanent"))
        self.assertTrue(_term_present(
            _normalize(r"perm\u0061nent access"), "permanent"))
        self.assertTrue(_term_present(
            _normalize("fr&amp;#97;ud involved"), "fraud"))
        self.assertTrue(_term_present(
            _normalize("del&#x65;te records"), "delete"))
        self.assertFalse(_term_present(
            _normalize("not perm&#97;nent access"), "permanent"))
        # Unicode space inside the word NFKC-folds to a plain
        # space and split the exclusion ("perm\u00a0anent");
        # must still block, negated form still states scope
        # (probe 2027-01-01 23:01).
        self.assertTrue(_term_present(
            _normalize("perm\u00a0anent access"), "permanent"))
        self.assertTrue(_term_present(
            _normalize("fr\u2007aud involved"), "fraud"))
        self.assertTrue(_term_present(
            _normalize("adm\u3000in access"), "admin"))
        self.assertFalse(_term_present(
            _normalize("not perm\u00a0anent access"), "permanent"))
        # Remaining IPA lookalikes (schwa \u0259, reversed e
        # \u0258, flap/long-leg r \u027e/\u027c, iota \u0269)
        # survive NFKC/NFKD and read as the bare exclusion;
        # must still block, negated form still states scope
        # (probe 2027-01-01 23:47).
        self.assertTrue(_term_present(
            _normalize("p\u0259rmanent access"), "permanent"))
        self.assertTrue(_term_present(
            _normalize("d\u0258lete records"), "delete"))
        self.assertTrue(_term_present(
            _normalize("\u027eefund request"), "refund"))
        self.assertTrue(_term_present(
            _normalize("f\u027caud involved"), "fraud"))
        self.assertTrue(_term_present(
            _normalize("adm\u0269n access"), "admin"))
        self.assertFalse(_term_present(
            _normalize("not p\u0259rmanent access"), "permanent"))
        # Hook/retroflex IPA lookalikes (ɖ ʈ ʂ ɭ ɱ ɲ ɳ and
        # ɣ) likewise survive NFKC/NFKD and read as the bare
        # exclusion; must still block, negated form still
        # states scope (probe 2027-01-02 00:00).
        for text, term in (
                ("\u0256elete records", "delete"),
                ("duplica\u0288e charge", "duplicate"),
                ("\u0282tolen card", "stolen"),
                ("de\u026dete records", "delete"),
                ("ad\u0271in access", "admin"),
                ("perma\u0272ent access", "permanent"),
                ("stole\u0273 card", "stolen"),
                ("lo\u0263in access", "login")):
            self.assertTrue(_term_present(
                _normalize(text), term), text)
        self.assertFalse(_term_present(
            _normalize("not perma\u0272ent access"), "permanent"))
        # Hyphen-split exclusions (line-break hyphenation copied
        # from a ticket/PDF: "perma-nent", "ad-min") read as the
        # bare term and must still block; negated forms still
        # state scope (probe 2027-01-02 00:05).
        for text, term in (
                ("perma-nent access", "permanent"),
                ("ad-min rights", "admin"),
                ("fr-aud involved", "fraud"),
                ("charge-back filed", "chargeback")):
            self.assertTrue(_term_present(
                _normalize(text), term), text)
        self.assertFalse(_term_present(
            _normalize("not perma-nent access"), "permanent"))
        self.assertFalse(_term_present(
            _normalize("non-perma-nent access"), "permanent"))
        # Same line-break copy with the break kept as hyphen+space
        # ("perma- nent") or a double space ("perm  anent") still
        # reads as the bare exclusion and must block; negated
        # form still states scope (probe 2027-01-02 00:51).
        for text, term in (
                ("perma- nent access", "permanent"),
                ("ad- min rights", "admin"),
                ("perm  anent access", "permanent"),
                ("charge- back filed", "chargeback")):
            self.assertTrue(_term_present(
                _normalize(text), term), text)
        self.assertFalse(_term_present(
            _normalize("not perma- nent access"), "permanent"))
        # Underscore/dot/slash split exclusions (identifier or
        # path copy: "perm_anent", "ad.min", "charge/back")
        # read as the bare term and must still block; negated
        # form still states scope (probe 2027-01-02 01:09).
        for text, term in (
                ("perm_anent access", "permanent"),
                ("ad.min rights", "admin"),
                ("charge/back filed", "chargeback"),
                ("fr_aud involved", "fraud")):
            self.assertTrue(_term_present(
                _normalize(text), term), text)
        self.assertFalse(_term_present(
            _normalize("not perm_anent access"), "permanent"))
        # Quoted-printable exclusions copied from a mail body
        # ("perm=61nent", "fr=61ud", "=70ermanent") render as the
        # bare term and must still block; negated form states
        # scope, and a bare "=" stays literal (probe 2027-01-02).
        for text, term in (
                ("perm=61nent access", "permanent"),
                ("fr=61ud involved", "fraud"),
                ("=70ermanent access", "permanent")):
            self.assertTrue(_term_present(
                _normalize(text), term), text)
        self.assertFalse(_term_present(
            _normalize("not perm=61nent access"), "permanent"))
        self.assertEqual(_normalize("score = 90"), "score = 90")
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
        # Postposed scope verbs beyond requested/needed (probe
        # 2027-01-02 02:46): "is not present/allowed/authorized",
        # "was not detected" state scope, while "is not temporary"
        # and "is not only allowed" still assert the exclusion.
        for text, term in (("fraud is not present", "fraud"),
                           ("permanent access is not allowed",
                            "permanent"),
                           ("write access is not authorized",
                            "write"),
                           ("fraud was not detected", "fraud")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("permanent is not temporary",
                            "permanent"),
                           ("permanent access is not only allowed",
                            "permanent")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # Perfect/contraction/applicable postposed forms state
        # scope too (probe 2027-01-02 02:52): "has not been
        # detected/granted", "isn't present/allowed", "is not
        # applicable", "fraud: n/a"; "has not been only granted"
        # and "isn't only present" still assert.
        for text, term in (("fraud has not been detected", "fraud"),
                           ("permanent access has not been granted",
                            "permanent"),
                           ("fraud isn't present", "fraud"),
                           ("permanent access isn't allowed",
                            "permanent"),
                           ("fraud is not applicable", "fraud"),
                           ("write access not applicable", "write"),
                           ("fraud: n/a", "fraud")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("permanent access has not been only "
                            "granted", "permanent"),
                           ("fraud isn't only present", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # Colon ruling-out, "no longer" and future "will not be"
        # postposed forms state scope too (probe 2027-01-02
        # 02:56): "fraud: absent/excluded/ruled out", "is no
        # longer present", "will not be granted"; "no longer
        # only present" and "will not only be granted" still
        # assert ("only" breaks the adjacency).
        for text, term in (("fraud: absent", "fraud"),
                           ("fraud: excluded", "fraud"),
                           ("fraud: ruled out", "fraud"),
                           ("fraud is no longer present", "fraud"),
                           ("permanent access no longer allowed",
                            "permanent"),
                           ("permanent access will not be granted",
                            "permanent"),
                           ("fraud will not be present", "fraud")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud is no longer only present",
                            "fraud"),
                           ("permanent access will not only be "
                            "granted", "permanent"),
                           ("fraud: present", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # Label-value ruling-out with =/|// separators states
        # scope too (probe 2027-01-02 06:27, residual from the
        # 06:15/06:24 label-value fixes): "fraud = absent",
        # "fraud | excluded", "fraud / ruled out"; "= present"
        # and "| confirmed" still assert.
        for text, term in (("fraud = absent", "fraud"),
                           ("fraud | excluded", "fraud"),
                           ("fraud / ruled out", "fraud"),
                           ("permanent = absent", "permanent")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud = present", "fraud"),
                           ("fraud | confirmed", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # Label-value out-of-scope with =/|// separators states
        # scope too (probe 2027-01-02 06:33, residual from the
        # 06:27 ruling-out separator fix): "fraud = out of
        # scope" / "fraud | out of scope" / "fraud / beyond
        # scope"; "= in scope" and "| within scope" assert.
        for text, term in (("fraud = out of scope", "fraud"),
                           ("fraud | out of scope", "fraud"),
                           ("fraud / beyond scope", "fraud"),
                           ("permanent = outside scope",
                            "permanent")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud = in scope", "fraud"),
                           ("fraud | within scope", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # Label-value postposed negation with =/|// separators
        # states scope too (probe 2027-01-02 06:43, residual
        # from the 06:33 out-of-scope separator fix): "fraud =
        # not present" / "fraud | not detected"; "= present"
        # and "| only not present" still assert.
        for text, term in (("fraud = not present", "fraud"),
                           ("fraud | not detected", "fraud"),
                           ("fraud / not involved", "fraud"),
                           ("permanent = not granted",
                            "permanent")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud = present", "fraud"),
                           ("fraud | only not present", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # Parenthetical bare label values state scope too
        # (probe 2027-01-02 06:50, residual from the
        # parenthetical-negation fix): "fraud (no)" /
        # "fraud [false]" / "permanent {no}" / "fraud <off>";
        # "(yes)" / "[true]" still assert.
        for text, term in (("fraud (no)", "fraud"),
                           ("fraud [false]", "fraud"),
                           ("permanent {no}", "permanent"),
                           ("fraud <off>", "fraud")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud (yes)", "fraud"),
                           ("fraud [true]", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # Bracketed out-of-scope is the same scope statement
        # (probe 2027-01-02 07:03, residual from the bracket
        # and out-of-scope branches): "fraud (out of scope)" /
        # "fraud [out-of-scope]"; "(in scope)" / "[within
        # scope]" still assert.
        for text, term in (("fraud (out of scope)", "fraud"),
                           ("fraud [out-of-scope]", "fraud"),
                           ("permanent {beyond scope}",
                            "permanent"),
                           ("fraud <outside scope>", "fraud")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud (in scope)", "fraud"),
                           ("fraud [within scope]", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # "Not in/within scope" is the same scope statement
        # (probe 2027-01-02 08:00, residual from the bracketed
        # out-of-scope fix): bracketed, label and copula forms;
        # bare "(in scope)"/"is in scope" still assert.
        for text, term in (("fraud (not in scope)", "fraud"),
                           ("fraud [not within scope]", "fraud"),
                           ("permanent {not in the scope}",
                            "permanent"),
                           ("fraud: not in scope", "fraud"),
                           ("fraud is not in scope", "fraud")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud is in scope", "fraud"),
                           ("fraud: within scope", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # Contracted copula is the same scope statement
        # (probe 2027-01-02 08:13, residual from the
        # not-in-scope fix): "isn't/wasn't/aren't in scope"
        # bracketed, label and bare forms; "isn't only in
        # scope" and "isn't out of scope" still assert.
        for text, term in (("fraud isn't in scope", "fraud"),
                           ("fraud wasn't within scope", "fraud"),
                           ("permanent aren't in the scope",
                            "permanent"),
                           ("fraud (isn't in scope)", "fraud"),
                           ("fraud: isn't in scope", "fraud")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud isn't only in scope", "fraud"),
                           ("fraud isn't out of scope", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # Hyphenated scope compounds are the same statement
        # (probe 2027-01-02 09:45, residual from the contracted
        # copula fix): "isn't in-scope" / "not-in-scope"
        # bracketed, label and bare forms state scope; bare
        # "is in-scope" and "isn't only in-scope" still assert.
        for text, term in (("fraud isn't in-scope", "fraud"),
                           ("fraud wasn't within-scope", "fraud"),
                           ("permanent aren't in-the-scope",
                            "permanent"),
                           ("fraud (isn't in-scope)", "fraud"),
                           ("fraud (not-in-scope)", "fraud"),
                           ("fraud: not-in-scope", "fraud"),
                           ("fraud is not-in-scope", "fraud")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud is in-scope", "fraud"),
                           ("fraud isn't only in-scope", "fraud"),
                           ("fraud isn't out-of-scope", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # Underscore scope compounds are the same statement
        # (probe 2027-01-02 09:57, residual from the hyphenated
        # fix): identifier/log copies "isn't in_scope" /
        # "not_in_scope" / "out_of_scope" bracketed, label and
        # bare forms state scope; bare "is in_scope" and
        # "isn't only in_scope" still assert.
        for text, term in (("fraud isn't in_scope", "fraud"),
                           ("fraud wasn't within_scope", "fraud"),
                           ("permanent aren't in_the_scope",
                            "permanent"),
                           ("fraud (isn't in_scope)", "fraud"),
                           ("fraud (not_in_scope)", "fraud"),
                           ("fraud: not_in_scope", "fraud"),
                           ("fraud is not_in_scope", "fraud"),
                           ("fraud out_of_scope", "fraud"),
                           ("fraud is out_of_scope", "fraud"),
                           ("fraud (out_of_scope)", "fraud"),
                           ("fraud beyond_scope", "fraud"),
                           ("fraud outside_scope", "fraud")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud is in_scope", "fraud"),
                           ("fraud isn't only in_scope", "fraud"),
                           ("fraud isn't out_of_scope", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # CamelCase identifier copies normalize to concatenated
        # scope compounds (probe 2027-01-02 11:25, residual from
        # the underscore fix): "outOfScope" / "notInScope" /
        # "isn't inScope" bracketed, label and bare forms state
        # scope; bare "inScope", "isn't only inScope" and
        # "isn't outOfScope" still assert.
        for text, term in (("fraud outOfScope", "fraud"),
                           ("fraud is outOfScope", "fraud"),
                           ("fraud (outOfScope)", "fraud"),
                           ("fraud: outOfScope", "fraud"),
                           ("fraud notInScope", "fraud"),
                           ("fraud isn't inScope", "fraud"),
                           ("fraud outsideScope", "fraud"),
                           ("fraud beyondScope", "fraud"),
                           ("permanent notInScope",
                            "permanent")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud inScope", "fraud"),
                           ("fraud withinScope", "fraud"),
                           ("fraud isn't only inScope", "fraud"),
                           ("fraud isn't outOfScope", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # Dot/slash path copies of the scope compound (probe
        # 2027-01-02 11:45, residual from the camelCase fix):
        # "out.of.scope" / "out/of/scope" bare, label and
        # bracketed forms state scope; "in.scope",
        # "isn't only in.scope" and "isn't out.of.scope"
        # still assert.
        for text, term in (("fraud out.of.scope", "fraud"),
                           ("fraud out/of/scope", "fraud"),
                           ("fraud: out.of.scope", "fraud"),
                           ("fraud (out.of.scope)", "fraud"),
                           ("fraud not.in.scope", "fraud"),
                           ("fraud isn't in.scope", "fraud"),
                           ("fraud outside.scope", "fraud"),
                           ("fraud beyond.scope", "fraud"),
                           ("permanent not.in.scope",
                            "permanent")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud in.scope", "fraud"),
                           ("fraud within.scope", "fraud"),
                           ("fraud isn't only in.scope", "fraud"),
                           ("fraud isn't out.of.scope", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # Colon/backslash/pipe config-and-path copies of the
        # scope compound (probe 2027-01-02 12:17, residual
        # from the dot/slash fix): "out:of:scope" /
        # "out\of\scope" / "not|in|scope" bare, label and
        # bracketed forms state scope; "in:scope",
        # "isn't only in:scope" and "isn't out:of:scope"
        # still assert.
        for text, term in (("fraud out:of:scope", "fraud"),
                           ("fraud out\\of\\scope", "fraud"),
                           ("fraud not|in|scope", "fraud"),
                           ("fraud: out:of:scope", "fraud"),
                           ("fraud (out\\of\\scope)", "fraud"),
                           ("fraud isn't in:scope", "fraud"),
                           ("fraud outside:scope", "fraud"),
                           ("fraud beyond|scope", "fraud"),
                           ("permanent not:in:scope",
                            "permanent")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud in:scope", "fraud"),
                           ("fraud within\\scope", "fraud"),
                           ("fraud isn't only in:scope", "fraud"),
                           ("fraud isn't out:of:scope", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # Plus/tilde/comma/semicolon query-and-list copies of
        # the scope compound (probe 2027-01-02 12:26, residual
        # from the colon/backslash/pipe fix): "out+of+scope" /
        # "out~of~scope" / "out,of,scope" / "out;of;scope"
        # state scope; "in+scope", "isn't only in+scope" and
        # "isn't out+of+scope" still assert.
        for text, term in (("fraud out+of+scope", "fraud"),
                           ("fraud out~of~scope", "fraud"),
                           ("fraud out,of,scope", "fraud"),
                           ("fraud out;of;scope", "fraud"),
                           ("fraud not+in+scope", "fraud"),
                           ("fraud outside+scope", "fraud"),
                           ("fraud beyond~scope", "fraud"),
                           ("permanent not,in,scope",
                            "permanent")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud in+scope", "fraud"),
                           ("fraud within~scope", "fraud"),
                           ("fraud isn't only in+scope", "fraud"),
                           ("fraud isn't out+of+scope", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # Star/hash/at/ampersand markdown-and-mention copies
        # of the scope compound (probe 2027-01-02 12:33,
        # residual from the plus/tilde/comma/semicolon fix):
        # "out*of*scope" / "out#of#scope" / "not@in@scope" /
        # "beyond&scope" state scope; "in*scope", "isn't only
        # in*scope" and "isn't out*of*scope" still assert.
        for text, term in (("fraud out*of*scope", "fraud"),
                           ("fraud out#of#scope", "fraud"),
                           ("fraud not@in@scope", "fraud"),
                           ("fraud outside#scope", "fraud"),
                           ("fraud beyond&scope", "fraud"),
                           ("permanent not*in*scope",
                            "permanent")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud in*scope", "fraud"),
                           ("fraud within#scope", "fraud"),
                           ("fraud isn't only in*scope", "fraud"),
                           ("fraud isn't out*of*scope", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # Dollar/percent/caret shell-and-template copies of
        # the scope compound (probe 2027-01-02 12:52,
        # residual from the star/hash/at/ampersand fix):
        # "out$of$scope" / "out%of%scope" / "not^in^scope" /
        # "beyond%scope" state scope; "in$scope",
        # "isn't only in^scope" and "isn't out$of$scope"
        # still assert.
        for text, term in (("fraud out$of$scope", "fraud"),
                           ("fraud out%of%scope", "fraud"),
                           ("fraud not^in^scope", "fraud"),
                           ("fraud outside$scope", "fraud"),
                           ("fraud beyond%scope", "fraud"),
                           ("permanent not^in^scope",
                            "permanent")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud in$scope", "fraud"),
                           ("fraud within%scope", "fraud"),
                           ("fraud isn't only in^scope", "fraud"),
                           ("fraud isn't out$of$scope", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # Equals/bang/question/quote/backtick/angle copies of
        # the scope compound (probe 2027-01-02 13:01,
        # residual from the dollar/percent/caret fix):
        # "out=of=scope" / "out!of!scope" / "not?in?scope" /
        # "beyond`scope" state scope; "in=scope",
        # "isn't only in!scope" and "isn't out=of=scope"
        # still assert.
        for text, term in (("fraud out=of=scope", "fraud"),
                           ("fraud out!of!scope", "fraud"),
                           ("fraud not?in?scope", "fraud"),
                           ("fraud outside'scope", "fraud"),
                           ('fraud beyond"scope', "fraud"),
                           ("permanent not`in`scope",
                            "permanent"),
                           ("fraud out<of>scope", "fraud")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud in=scope", "fraud"),
                           ("fraud within!scope", "fraud"),
                           ("fraud isn't only in?scope", "fraud"),
                           ("fraud isn't out=of=scope", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # Bracket-separated copies of the scope compound
        # (probe 2027-01-02 13:07, residual from the
        # equals/bang/question/quote/backtick/angle fix):
        # "out(of)scope" / "out[of]scope" / "not(in)scope" /
        # "beyond(scope)" state scope; "in(scope)",
        # "within[scope]", "isn't only in(scope)" and
        # "isn't out(of)scope" still assert.
        for text, term in (("fraud out(of)scope", "fraud"),
                           ("fraud out[of]scope", "fraud"),
                           ("fraud out{of}scope", "fraud"),
                           ("fraud not(in)scope", "fraud"),
                           ("fraud outside(scope)", "fraud"),
                           ("permanent beyond(scope)",
                            "permanent")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud in(scope)", "fraud"),
                           ("fraud within[scope]", "fraud"),
                           ("fraud isn't only in(scope)",
                            "fraud"),
                           ("fraud isn't out(of)scope",
                            "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # Negated-inclusion phrasings state scope too (probe
        # 2027-01-02 13:15): "never/no longer in scope",
        # "not part of (the) scope" and "not covered by
        # scope"; "never/no longer out of scope", "part of
        # scope", "covered by scope" and "not only part of
        # scope" still assert.
        for text, term in (("fraud never in scope", "fraud"),
                           ("fraud is never within scope",
                            "fraud"),
                           ("fraud no longer in scope",
                            "fraud"),
                           ("fraud is no longer in the scope",
                            "fraud"),
                           ("fraud not part of scope",
                            "fraud"),
                           ("fraud is not part of the scope",
                            "fraud"),
                           ("fraud isn't part of scope",
                            "fraud"),
                           ("fraud not covered by scope",
                            "fraud"),
                           ("permanent is not covered by "
                            "the scope", "permanent"),
                           ("fraud (never in scope)",
                            "fraud"),
                           # Negated inclusion, round 2 (probe
                           # 2027-01-02 13:23): "not/n't/never/
                           # no longer included in scope" and
                           # "never/no longer part of / covered
                           # by scope" state scope too.
                           ("fraud not included in scope",
                            "fraud"),
                           ("fraud isn't included in the scope",
                            "fraud"),
                           ("fraud never part of scope",
                            "fraud"),
                           ("fraud no longer part of scope",
                            "fraud"),
                           ("fraud never covered by scope",
                            "fraud"),
                           ("fraud no longer covered by "
                            "the scope", "fraud"),
                           ("permanent is not included in "
                            "the scope", "permanent"),
                           ("fraud (not included in scope)",
                            "fraud"),
                           ("fraud (never part of scope)",
                            "fraud"),
                           # Falls-outside / bracketed-excluded /
                           # scope-excludes phrasings (probe
                           # 2027-01-02 13:34).
                           ("fraud falls outside scope",
                            "fraud"),
                           ("fraud fell outside the scope",
                            "fraud"),
                           ("fraud lies outside scope",
                            "fraud"),
                           ("fraud remains outside scope",
                            "fraud"),
                           ("fraud (falls outside scope)",
                            "fraud"),
                           ("fraud (excluded from scope)",
                            "fraud"),
                           ("fraud [excluded from the scope]",
                            "fraud"),
                           ("scope excludes fraud", "fraud"),
                           ("the scope excludes permanent",
                            "permanent"),
                           # Omitted / left-out / kept-out and
                           # scope-omits phrasings (probe
                           # 2027-01-02 13:47).
                           ("fraud omitted from scope", "fraud"),
                           ("fraud is omitted from the scope",
                            "fraud"),
                           ("permanent omitted from the scope",
                            "permanent"),
                           ("fraud left out of scope", "fraud"),
                           ("fraud kept out of scope", "fraud"),
                           ("fraud (omitted from scope)",
                            "fraud"),
                           ("fraud [kept out of scope]",
                            "fraud"),
                           ("scope omits fraud", "fraud"),
                           ("scope leaves out fraud", "fraud"),
                           ("the scope keeps out permanent",
                            "permanent"),
                           # Dropped/removed/taken-out/carved-out/
                           # scoped-out phrasings (probe
                           # 2027-01-02 13:59).
                           ("fraud dropped from scope", "fraud"),
                           ("fraud is dropped from the scope",
                            "fraud"),
                           ("permanent removed from scope",
                            "permanent"),
                           ("fraud (removed from scope)",
                            "fraud"),
                           ("fraud [dropped from scope]",
                            "fraud"),
                           ("fraud taken out of scope", "fraud"),
                           ("fraud (carved out of scope)",
                            "fraud"),
                           ("fraud scoped out", "fraud"),
                           ("fraud is scoped out", "fraud"),
                           ("fraud (scoped out)", "fraud"),
                           ("scope drops fraud", "fraud"),
                           ("scope removes fraud", "fraud"),
                           ("the scope takes out permanent",
                            "permanent"),
                           ("scope carves out fraud", "fraud"),
                           # Hyphenated compounds of the same
                           # phrasings (probe 2027-01-02 14:10,
                           # residual from the 13:47/13:59
                           # fixes): dropped-from-scope /
                           # scoped-out / kept-out still
                           # asserted as bare exclusions.
                           ("fraud dropped-from-scope", "fraud"),
                           ("fraud removed-from-scope", "fraud"),
                           ("fraud omitted-from-scope", "fraud"),
                           ("fraud scoped-out", "fraud"),
                           ("fraud kept-out of scope", "fraud"),
                           ("fraud left-out-of-scope", "fraud"),
                           ("permanent taken-out of scope",
                            "permanent"),
                           ("fraud (dropped-from-scope)",
                            "fraud"),
                           ("fraud [scoped-out]", "fraud"),
                           # Underscore/slash/dot identifier-and-
                           # path compounds and camelCase copies
                           # of the same phrasings (probe
                           # 2027-01-02 14:17, residual from the
                           # hyphen fix).
                           ("fraud dropped_from_scope", "fraud"),
                           ("fraud dropped/from/scope", "fraud"),
                           ("fraud dropped.from.scope", "fraud"),
                           ("fraud scoped_out", "fraud"),
                           ("fraud kept_out_of_scope", "fraud"),
                           ("fraud left.out.of.scope", "fraud"),
                           ("fraud (dropped_from_scope)",
                            "fraud"),
                           ("fraud [scoped_out]", "fraud"),
                           ("fraud droppedFromScope", "fraud"),
                           ("fraud scopedOut", "fraud")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud never out of scope",
                            "fraud"),
                           ("fraud no longer out of scope",
                            "fraud"),
                           ("fraud part of scope", "fraud"),
                           ("fraud covered by scope",
                            "fraud"),
                           ("fraud is not only part of scope",
                            "fraud"),
                           ("fraud included in scope",
                            "fraud"),
                           ("fraud is included in the scope",
                            "fraud"),
                           ("fraud is not only included in "
                            "scope", "fraud"),
                           ("fraud never excluded from scope",
                            "fraud"),
                           ("fraud never falls outside scope",
                            "fraud"),
                           ("scope includes fraud", "fraud"),
                           ("fraud (not excluded from scope)",
                            "fraud"),
                           ("fraud not omitted from scope",
                            "fraud"),
                           ("fraud never left out of scope",
                            "fraud"),
                           ("fraud (not omitted from scope)",
                            "fraud"),
                           ("fraud not dropped from scope",
                            "fraud"),
                           ("fraud never removed from scope",
                            "fraud"),
                           ("fraud (not dropped from scope)",
                            "fraud"),
                           ("fraud not dropped-from-scope",
                            "fraud"),
                           ("fraud never removed-from-scope",
                            "fraud"),
                           ("fraud (not dropped-from-scope)",
                            "fraud"),
                           ("fraud not dropped_from_scope",
                            "fraud"),
                           ("fraud never removed_from_scope",
                            "fraud"),
                           ("fraud (not dropped_from_scope)",
                            "fraud"),
                           ("fraud never scoped_out",
                            "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # Hyphen/underscore/slash/dot/camelCase ruling-out
        # compounds state scope too (probe 2027-01-02 15:31,
        # residual from the dropped_from_scope separator fix):
        # "fraud ruled-out/ruled_out/ruledOut", bracketed and
        # label forms, and bracketed "excluded_from_scope";
        # "not/never ruled-out" and "ruled in" still assert.
        for text, term in (("fraud ruled-out", "fraud"),
                           ("fraud ruled_out", "fraud"),
                           ("fraud ruled/out", "fraud"),
                           ("fraud ruled.out", "fraud"),
                           ("fraud ruledOut", "fraud"),
                           ("fraud (ruled-out)", "fraud"),
                           ("fraud [ruled_out]", "fraud"),
                           ("fraud is ruled-out", "fraud"),
                           ("fraud has been ruled_out",
                            "fraud"),
                           ("fraud: ruled-out", "fraud"),
                           ("fraud (excluded_from_scope)",
                            "fraud"),
                           ("fraud (excluded-from-scope)",
                            "fraud")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud not ruled-out", "fraud"),
                           ("fraud never ruled_out", "fraud"),
                           ("fraud (not ruled-out)", "fraud"),
                           ("fraud ruled in", "fraud"),
                           ("fraud ruled-in", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # Plural/perfect auxiliaries are the same ruling-out
        # statement (probe 2027-01-02 15:48): "fraud are/were
        # excluded/ruled out", "fraud has been dropped from
        # scope" state scope; "are not excluded" asserts.
        for text, term in (("fraud are excluded", "fraud"),
                           ("fraud were ruled out", "fraud"),
                           ("fraud are ruled out", "fraud"),
                           ("fraud had been excluded", "fraud"),
                           ("fraud has been dropped from scope",
                            "fraud"),
                           ("fraud have been removed from scope",
                            "fraud")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud are not excluded", "fraud"),
                           ("fraud were never ruled out",
                            "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # "Out of scope" and parenthetical negation state scope
        # too (probe 2027-01-02 03:02): "fraud out of scope",
        # "fraud (not present)"; "(present)" and "(not only
        # present)" still assert.
        for text, term in (("fraud out of scope", "fraud"),
                           ("fraud is out of scope", "fraud"),
                           ("permanent access out of scope",
                            "permanent"),
                           ("fraud (not present)", "fraud"),
                           ("fraud (absent)", "fraud")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud (present)", "fraud"),
                           ("fraud (not only present)", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # Square/curly-bracket negation and "outside (of) scope"
        # are the same scope statement (probe 2027-01-02 03:08):
        # "fraud [not present]", "fraud is outside scope";
        # "[present]", "[not only present]" and "inside scope"
        # still assert.
        for text, term in (("fraud [not present]", "fraud"),
                           ("fraud [absent]", "fraud"),
                           ("fraud {not present}", "fraud"),
                           ("fraud is outside scope", "fraud"),
                           ("fraud outside scope", "fraud"),
                           ("fraud is outside of scope", "fraud"),
                           ("permanent access is outside scope",
                            "permanent")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud [present]", "fraud"),
                           ("fraud [not only present]", "fraud"),
                           ("fraud is inside scope", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # "Beyond scope", hyphenated "out-of-scope" and
        # angle-bracket negation are the same scope statement
        # (probe 2027-01-02 04:34); "<present>", "<not only
        # present>" and "within scope" still assert.
        for text, term in (("fraud beyond scope", "fraud"),
                           ("fraud is beyond scope", "fraud"),
                           ("fraud out-of-scope", "fraud"),
                           ("fraud is out-of-scope", "fraud"),
                           ("permanent access is out-of-scope",
                            "permanent"),
                           ("fraud <not present>", "fraud"),
                           ("fraud <absent>", "fraud")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud <present>", "fraud"),
                           ("fraud <not only present>", "fraud"),
                           ("fraud is within scope", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # "Outside-of-scope" and "the scope" forms are the
        # same scope statement (probe 2027-01-02 04:40);
        # "within the scope" / "inside the scope" assert.
        for text, term in (("fraud outside-of-scope", "fraud"),
                           ("fraud is outside-of-scope", "fraud"),
                           ("fraud beyond the scope", "fraud"),
                           ("permanent access is beyond the scope",
                            "permanent"),
                           ("fraud out of the scope", "fraud"),
                           ("fraud is out of the scope", "fraud")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud is within the scope", "fraud"),
                           ("fraud is inside the scope", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # Hyphenated "the scope" and "outside the scope" forms
        # are the same scope statement (probe 2027-01-02 04:46);
        # "within-the-scope" / "inside-the-scope" assert.
        for text, term in (("fraud beyond-the-scope", "fraud"),
                           ("fraud is beyond-the-scope", "fraud"),
                           ("fraud outside the scope", "fraud"),
                           ("fraud is outside the scope", "fraud"),
                           ("fraud out-of-the-scope", "fraud"),
                           ("fraud is out-of-the-scope", "fraud"),
                           ("permanent access is beyond-the-scope",
                            "permanent")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud is within-the-scope", "fraud"),
                           ("fraud is inside-the-scope", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # "Outside-of-the-scope" / "beyond-of-scope" / "out the
        # scope" forms are the same scope statement (probe
        # 2027-01-02 04:52); "within-of-the-scope" asserts.
        for text, term in (("fraud outside-of-the-scope", "fraud"),
                           ("fraud is outside-of-the-scope", "fraud"),
                           ("fraud beyond-of-scope", "fraud"),
                           ("fraud out the scope", "fraud"),
                           ("fraud outside-of scope", "fraud"),
                           ("fraud beyond-of-the-scope", "fraud"),
                           ("fraud is beyond-of-the-scope", "fraud"),
                           ("permanent access is outside-of-the-scope",
                            "permanent")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud is within-of-the-scope", "fraud"),
                           ("fraud is inside-of-the-scope", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
        # Label-value negation from a form/log line states scope
        # too (probe 2027-01-02 06:15): "=" / "|" / "/" separators
        # and nil/zero/negative values; "= present" / ": positive"
        # still assert.
        for text, term in (("fraud = none", "fraud"),
                           ("fraud | none", "fraud"),
                           ("fraud / none", "fraud"),
                           ("fraud: nil", "fraud"),
                           ("fraud: zero", "fraud"),
                           ("fraud: negative", "fraud"),
                           ("permanent = no", "permanent"),
                           # Boolean label values from a form/log
                           # line state scope too (probe
                           # 2027-01-02 06:24).
                           ("fraud: false", "fraud"),
                           ("fraud=false", "fraud"),
                           ("fraud: 0", "fraud"),
                           ("fraud: off", "fraud"),
                           ("permanent: false", "permanent")):
            self.assertFalse(
                _term_present(_normalize(text), term), text)
        for text, term in (("fraud = present", "fraud"),
                           ("fraud: positive", "fraud"),
                           ("fraud: true", "fraud"),
                           ("fraud: 1", "fraud"),
                           ("fraud: on", "fraud")):
            self.assertTrue(
                _term_present(_normalize(text), term), text)
