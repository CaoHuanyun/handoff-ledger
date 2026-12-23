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
