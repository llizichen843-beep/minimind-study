#!/usr/bin/env python3
"""scripts/recompute_pretrain_analytics.py 的零依赖测试。

运行（仓库根目录）：python3 -m unittest discover -s tests -v
"""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import recompute_pretrain_analytics as rp  # noqa: E402


class ComputeMetricsTest(unittest.TestCase):
    def setUp(self):
        self.metrics = rp.compute_metrics()

    def test_parameter_ledger_matches_recorded_63_91m(self):
        ledger = self.metrics["parameter_ledger"]
        self.assertEqual(ledger["total_params"], 63_910_656)
        self.assertTrue(ledger["matches_recorded_rounded"])
        self.assertEqual(self.metrics["config"]["intermediate_size"], 2432)

    def test_uniform_loss_and_perplexity(self):
        loss = self.metrics["loss_reference"]
        self.assertAlmostEqual(loss["uniform_cross_entropy_ln_vocab"], math.log(6400), places=6)
        self.assertAlmostEqual(loss["perplexity_at_end"], math.exp(7.0423), places=3)

    def test_training_shape(self):
        shape = self.metrics["training_shape"]
        self.assertEqual(shape["steps_one_epoch"], 60)
        self.assertEqual(shape["positions_per_step_upper_bound"], 8 * 255)

    def test_checkpoint_estimates_and_recorded_gaps(self):
        sizes = self.metrics["checkpoint_sizes"]
        self.assertEqual(sizes["half_weight_estimate_bytes"], 63_910_656 * 2)
        self.assertEqual(sizes["resume_estimate_bytes"], 63_910_656 * 12)
        # 记录值与纯参数估算的差如实保留，不被脚本抹平
        self.assertEqual(sizes["half_weight_recorded_minus_estimate"], 9_862_688)
        self.assertEqual(sizes["resume_recorded_minus_estimate"], 126_434)

    def test_main_writes_deterministic_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "metrics.json"
            self.assertEqual(rp.main(["--output", str(out)]), 0)
            first = out.read_text(encoding="utf-8")
            self.assertEqual(rp.main(["--output", str(out)]), 0)
            self.assertEqual(out.read_text(encoding="utf-8"), first)
            self.assertEqual(json.loads(first)["parameter_ledger"]["total_params"], 63_910_656)


if __name__ == "__main__":
    unittest.main()
