"""Known-answer checks on small synthetic sets, independent of model inference."""
import unittest

from corepg.demo import example, EXAMPLES, synthetic_slots
from corepg.files import read
from corepg.evaluation.static.restatement import report_score
from corepg.evaluation.static.epf import score_epf
from corepg.evaluation.intervention.partial_score import score_pair, f1
from corepg.evaluation.graph.core import signed_edits


class StaticTests(unittest.TestCase):
    def test_one_to_one_coverage(self):
        audits = [dict(id=k, decision="supported", covers=["t"]) for k in ("p", "q")]
        result = score_epf([{"id": "p"}, {"id": "q"}], [{"id": "t"}, {"id": "u"}], audits)
        self.assertEqual(result["covered_targets"], 1)
        self.assertEqual(result["recall"], 1 / 2)

    def test_uncertainty_stays_missing(self):
        audit = [{"id": "p", "decision": "uncertain", "covers": []}]
        result = score_epf([{"id": "p"}], [{"id": "t"}], audit)
        self.assertIsNone(result["score"])

    def test_restatement_preserves_missing_and_zero(self):
        text = "Send the receipt and close the case"
        self.assertIsNone(report_score(text, text, None)["reported"])
        self.assertEqual(report_score(text, text, 0)["reported"], 0)
        self.assertEqual(report_score(text, text, 1)["reported"], 1 / 2)
        self.assertFalse(report_score(text, text + " ->", 1)["applied"])

    def test_identical_gateway_regions(self):
        self.assertAlmostEqual(example()["static"]["GLBI"]["score"], 1)


class ChangeTests(unittest.TestCase):
    def setUp(self):
        self.pair = read(EXAMPLES / "change.json")

    def test_direction_matters(self):
        facts = {("Flow", "a", "b")}
        self.assertEqual(f1(signed_edits(facts, set()), signed_edits(set(), facts))["matched"], 0)

    def test_local_errors_only_add_to_denominator(self):
        facts = {("Action", "a", "log")}
        result = f1(facts, facts, 1)
        self.assertEqual(result["denominator"], 3)
        self.assertAlmostEqual(result["score"], 2 / 3)

    def test_consistency_requires_both_edits(self):
        data = example()
        self.assertAlmostEqual(data["both_views_add_confirmation"]["DVIC"]["score"], 1)
        self.assertEqual(data["prg_omits_confirmation"]["DVIC"]["score"], 0)
        self.assertEqual(data["prg_omits_confirmation"]["SPEF"]["score"], 1)

    def test_status_precedence(self):
        slots = synthetic_slots(self.pair)
        slots["after_prg"]["error_units"] = 1
        metrics, _ = score_pair(self.pair, slots)
        self.assertEqual(metrics["DVIC"]["status"], "partial_aligned")
        self.assertEqual(metrics["CIP"]["status"], "complete_aligned")
        slots["after_prg"]["truncated"] = True
        metrics, _ = score_pair(self.pair, slots)
        self.assertEqual(metrics["DVIC"]["status"], "local_estimate")
