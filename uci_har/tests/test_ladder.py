"""Run with python -m unittest discover -s uci_har/tests."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import har_edge as edge
from evaluate_ladder import choose, select
from har_model import RungA, WideCNN, param_report
from run_fast_track import evaluate_test
from train_ladder import RECIPES
from train_rung_a import train_one


class LadderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_shapes_accounting_and_exports(self):
        sample = torch.randn(4, 9, 128)
        with tempfile.TemporaryDirectory() as directory:
            for model, count, macs in ((RungA(), 4102, 90112),
                                       (WideCNN(), 61414, 184320 + 655360 + 983040 + 18432)):
                model.eval()
                report = param_report(model)
                self.assertEqual(report["total_params"], count)
                self.assertEqual(sum(report["per_layer_params"].values()), count)
                self.assertEqual(sum(edge.mac_counts(model, 128).values()), macs)
                self.assertEqual(model(sample).shape, (4, 6))
                path = Path(directory) / "export.pt"
                edge.save_export(path, model)
                torch.testing.assert_close(edge.load_export(path)(sample), model(sample), atol=0, rtol=0)

    def test_one_cycle_per_batch(self):
        data = {"X": np.random.default_rng(42).normal(size=(17, 9, 128)).astype("float32"),
                "y": np.arange(17, dtype=np.int64) % 6}
        recipe = dict(RECIPES["C_0.003"], batch_size=8, epochs=3)
        _, history = train_one(42, {"train": data, "val": data}, verbose=False,
                               model_factory=WideCNN, recipe=recipe)
        self.assertEqual([row["updates"] for row in history], [3, 6, 9])

    def test_paired_selection_and_ties(self):
        scores = {"B": [.8, .9, .7], "C_0.001": [.82, .92, .72], "C_0.003": [.82, .92, .72]}
        self.assertEqual(choose(scores)["compression_base"], "C_0.001")
        scores["C_0.003"] = [.9, .85, .74]
        decision = choose(scores)
        self.assertEqual(decision["selected_c"], "C_0.003")
        self.assertEqual(decision["compression_base"], "B")

    def test_missing_seed_prevents_lock(self):
        with self.assertRaisesRegex(ValueError, "all matched seeds"):
            select({42: {}, 43: {}})

    def test_cached_predictions_do_not_trigger_new_inference(self):
        split = {"y": np.arange(6), "subject": np.repeat([1, 2], 3)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            with patch("run_fast_track.predict_classes", return_value=split["y"]) as predict:
                first = evaluate_test(None, "B", split, path)
                cached = evaluate_test(None, "B", split, path)
                self.assertEqual(first[1], cached[1])
                predict.assert_called_once()
                split["subject"] = split["subject"][::-1]
                with self.assertRaises(ValueError):
                    evaluate_test(None, "B", split, path)


if __name__ == "__main__":
    unittest.main()
