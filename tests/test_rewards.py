"""Exercise reward arithmetic without importing training libraries or weights."""
import json
import unittest

from corepg.demo import EXAMPLES
from corepg.files import read
from corepg.rewards.ablations import MODES, PRG_MODES, effective_prg_weights, aggregate_org, ORG_KEYS
from corepg.rewards.fusion import candidate_reward
from corepg.rewards.prg import edge_f1
from corepg.training.org_contract import remap_scores


class RewardTests(unittest.TestCase):
    def test_directed_edges(self):
        self.assertEqual(edge_f1([("Archive", "File")], [("File", "Archive")]), 0)

    def test_suite_names(self):
        modes = read(EXAMPLES.parent / "configs" / "experiments.json")["grpo_modes"]
        self.assertCountEqual(MODES, modes)

    def test_component_normalization(self):
        for mode in PRG_MODES:
            weights = effective_prg_weights(mode)
            self.assertAlmostEqual(sum(weights.values()), 1)
            self.assertEqual(list(weights.values()).count(0), 1)

    def test_org_renormalization(self):
        scores = dict.fromkeys(ORG_KEYS, 1)
        scores["Correctness"] = 0
        self.assertEqual(aggregate_org(scores, "full_minus_org_correctness"), 1)
        self.assertEqual(set(remap_scores([1] * 5)), set(ORG_KEYS))

    def test_format_ablation_keeps_length(self):
        target = read(EXAMPLES / "dual_record.json")["target"]
        completion = json.dumps(target) + " trailing text"
        def scorer(prompt, org):
            return dict.fromkeys(ORG_KEYS, 1)
        full = candidate_reward("test", completion, target, scorer)
        ablated = candidate_reward("test", completion, target, scorer, "full_minus_format")
        self.assertEqual(ablated["length"], full["length"])
        self.assertEqual(ablated["tail"], 0)
        self.assertEqual(ablated["format"], 0)

    def test_prg_only_skips_scorer(self):
        target = read(EXAMPLES / "dual_record.json")["target"]
        result = candidate_reward("test", json.dumps(target), target, None, "prg_only")
        self.assertEqual(result["org"], 0)
        self.assertAlmostEqual(result["prg_reward"], 1)
