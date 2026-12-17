"""Regression checks for the matched compression study."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import har_edge as edge
from evaluate_compression import lock_runs, summarize, FIELDS
from har_model import WideCNN, param_report
from train_compression import BACKEND, DENSE, KEEP, METHODS, PRUNED, RECOVERY
from train_rung_a import train_one


class CompressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_noncontiguous_slices_batchnorm_and_exports(self):
        torch.manual_seed(42)
        model = WideCNN().eval()
        x = torch.randn(7, 9, 128)
        with torch.no_grad():
            for layer in model.features:
                if isinstance(layer, nn.BatchNorm1d):
                    layer.weight.uniform_(-1, 1)
                    layer.bias.uniform_(-.2, .2)
                    layer.running_mean.uniform_(-.1, .1)
                    layer.running_var.uniform_(.5, 1.5)
                    layer.num_batches_tracked.fill_(25)
        original = model(x).detach()
        compact, indices, error = edge.prune_wide(model, KEEP, x)
        self.assertEqual([len(v) for v in indices], [20, 40, 60])
        self.assertLessEqual(error, 1e-5)
        self.assertEqual(param_report(compact)["total_params"], 28786)
        self.assertEqual(compact.features[9].num_batches_tracked.item(), 25)
        self.assertTrue(torch.equal(original, model(x)))
        with tempfile.TemporaryDirectory() as tmp:
            for variant, backend in [(compact, None), (edge.classifier_int8(model, BACKEND), BACKEND)]:
                path = Path(tmp) / "inference.pt"
                edge.save_export(path, variant, backend)
                restored = edge.load_export(path)
                torch.testing.assert_close(restored(x), variant(x), atol=0, rtol=0)
                if backend:
                    self.assertEqual(restored.classifier.weight().dtype, torch.qint8)
                    self.assertEqual(restored.features[0].weight.dtype, torch.float32)
        compact.train()(x).sum().backward()
        self.assertTrue(all(p.grad is not None for p in compact.parameters()))

    def test_minimum_and_invalid_ratio(self):
        x = torch.zeros(1, 9, 128)
        model = WideCNN()
        _, selected, _ = edge.prune_wide(model, .01, x)
        self.assertEqual(selected, [list(range(8))] * 3)
        with self.assertRaises(ValueError):
            edge.prune_wide(model, 1.1, x)

    def test_matched_batches_and_cosine_endpoints(self):
        data = {"X": np.random.default_rng(1).normal(size=(17, 9, 128)).astype("float32"),
                "y": np.arange(17, dtype=np.int64) % 6}
        recipe = dict(RECOVERY, epochs=3, batch_size=8)
        orders = []
        for widths in [(32, 64, 96), (20, 40, 60)]:
            batches = []
            model = WideCNN(widths)
            def record(module, inputs):
                if module.training:
                    batches.extend(inputs[0][:, 0, 0].tolist())
            model.register_forward_pre_hook(record)
            _, history = train_one(42, {"train": data, "val": data}, verbose=False,
                                   model_factory=lambda: model, recipe=recipe)
            self.assertEqual(history[0]["lr"], recipe["max_lr"])
            self.assertEqual(history[-1]["lr"], recipe["min_lr"])
            self.assertEqual(history[-1]["updates"], 9)
            orders.append(batches)
        self.assertEqual(len(orders[0]), 51)
        self.assertEqual(*orders)

    def test_decision_requires_both_savings_and_mean_f1(self):
        rows = [dict(method=name, **dict.fromkeys(FIELDS, 1)) for name in METHODS for _ in range(3)]
        pairs = [dict(method=PRUNED, reference=DENSE, delta_pp=d, byte_saving=.25,
                      parameter_saving=.25) for d in (-2, -1, 0)]
        def passes():
            result = summarize(rows, pairs, dict(min_saving=.25, min_mean_delta_pp=-1))
            return result[-1]["pruning_target_met"]
        self.assertTrue(passes())
        pairs[0]["byte_saving"] = .24
        self.assertFalse(passes())
        pairs[0].update(byte_saving=.25, delta_pp=-2.01)
        self.assertFalse(passes())
        with self.assertRaises(ValueError):
            lock_runs({42: {}})


if __name__ == "__main__":
    unittest.main()
