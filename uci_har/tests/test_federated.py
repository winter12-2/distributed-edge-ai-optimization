"""Small CPU tests for HAR partitioning, FedAvg and locked evaluation."""
import csv
import io
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import federated_har as fed
import make_final_tables as tables


class FederatedMathTests(unittest.TestCase):
    def test_partitions(self):
        subjects = np.array([8, 5, 2, 2, 5, 5, 8, 2])
        natural = fed.natural_partition(subjects, [5, 8, 2])
        fed.check_partition(natural, len(subjects))
        self.assertEqual([set(subjects[idx]) for idx in natural], [{2}, {5}, {8}])
        iid = fed.iid_partition(8, 3, 42)
        fed.check_partition(iid, 8)
        self.assertEqual([len(part) for part in iid], [3, 3, 2])
        for a, b in zip(iid, fed.iid_partition(8, 3, 42)):
            np.testing.assert_array_equal(a, b)
        for bad in ([np.array([0, 0])], [np.array([0])], [np.arange(2), np.array([])]):
            with self.assertRaises(ValueError):
                fed.check_partition(bad, 2)

    def test_sample_weighting_and_batchnorm_buffers(self):
        def state(x, count):
            return {"weight": torch.tensor([x]), "running_mean": torch.tensor([2*x]),
                    "num_batches_tracked": torch.tensor(count)}
        base = state(1., 0)
        for quantized in (False, True):
            result = fed.fedavg(base, [state(3., 8), state(7., 2)], [1, 3], quantized)
            self.assertEqual(result["weight"].item(), 6.)
            self.assertEqual(result["running_mean"].item(), 12.)
            self.assertEqual(result["num_batches_tracked"].item(), 8)
        self.assertEqual(base["weight"].item(), 1.)
        with self.assertRaises(ValueError):
            fed.fedavg(base, [base], [0], False)

    def test_quantization_and_payload(self):
        zero = torch.zeros(4)
        torch.testing.assert_close(fed.int8_roundtrip(zero), zero)
        x = torch.tensor([-2., .037, 1.])
        q = fed.int8_roundtrip(x)
        self.assertFalse(torch.equal(q, x))
        self.assertLessEqual((q - x).abs().max().item(), 1 / 127)
        state = {"weight": x, "running_var": zero, "counter": torch.tensor(4)}
        self.assertEqual(fed.payload_bytes(state, False), 7 * 4 + 8)
        self.assertEqual(fed.payload_bytes(state, True), 7 + 2 * 4 + 8)
        self.assertEqual(fed.payload_bytes(fed.WideCNN().state_dict(), False), 247216)


class FederatedReplayTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(tmp)
        self.enterContext(patch.object(fed, "FED_DIR", self.root))
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        self.args = Namespace(seeds=[42], clients=2, rounds=2, local_epochs=1,
                              batch_size=4, lrs=[.01, .03], lr=None, weight_decay=0.)
        rng = np.random.default_rng(123)
        def pool(ids):
            return dict(X=rng.normal(size=(8, 9, 128)).astype("float32"),
                        y=np.arange(8, dtype=np.int64) % 6, subject=np.repeat(ids, 4))
        self.split = dict(train=pool([1, 2]), val=pool([3, 4]), test=pool([5, 6]),
                          manifest=dict(train_participants=[1, 2], val_participants=[3, 4],
                                        test_participants=[5, 6], manifest_sha256="manifest"))
        self.enterContext(patch.object(fed, "load_split", return_value=self.split))
        self.lock = self.root / "evaluation_lock.json"

    def search(self):
        fed.phase_lr(self.args, None)
        self.args.lr = None
        lr = fed.read_json(self.root / "lr_selection.json")["selected_lr"]
        return fed.search_folder(lr, 42)

    def test_lock_precedes_inference_and_replay_skips_training_and_prediction(self):
        source = self.search()
        original = fed.test_eval
        def check_lock(*args, **kwargs):
            self.assertEqual(len(fed.read_json(self.lock)["runs"]), 3)
            return original(*args, **kwargs)
        with patch.object(fed, "test_eval", side_effect=check_lock):
            fed.phase_final(self.args, None)
        self.assertTrue((self.root / "per_participant.csv").is_file())
        self.assertFalse(list(self.root.rglob("*.png")))
        hashes = fed.read_json(self.lock)["runs"]
        self.assertEqual(hashes["natural/42"]["checkpoint_sha256"], fed.digest(source / "model.pt"))
        before = self.lock.read_bytes()
        with patch.object(fed, "run", side_effect=AssertionError), patch.object(
                fed, "predict", side_effect=AssertionError):
            fed.phase_final(self.args, None)
        self.assertEqual(before, self.lock.read_bytes())
        with (self.root / "summary.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 3)
        self.assertAlmostEqual(float(rows[0]["upload_MiB"]), 247216 * 4 / 2**20, places=3)
        self.assertLess(float(rows[2]["upload_MiB"]), float(rows[0]["upload_MiB"]))
        self.assertEqual(rows[2]["download_MiB"], rows[0]["download_MiB"])
        self.args.batch_size += 1
        with self.assertRaisesRegex(ValueError, "lock mismatch"):
            fed.phase_final(self.args, None)
        with self.assertRaises(ValueError):
            fed.phase_lr(self.args, None)
        self.assertEqual(before, self.lock.read_bytes())

    def test_search_settings_and_artifact_validation(self):
        source = self.search()
        self.args.local_epochs = 2
        with self.assertRaisesRegex(ValueError, "settings mismatch"):
            fed.phase_final(self.args, None)
        self.args.local_epochs = 1
        (source / "model.pt").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed training artifact"):
            fed.phase_final(self.args, None)
        self.assertFalse(self.lock.exists())

    def test_tampering_is_rejected_without_retesting(self):
        self.args.lr = .01
        fed.phase_final(self.args, None)
        folder = self.root / "natural" / "seed42"
        with patch.object(fed, "predict", side_effect=AssertionError):
            for filename in ("test_predictions.csv", "model.pt", "history.csv"):
                path = folder / filename
                data = path.read_bytes()
                path.write_bytes(data + b"changed")
                with self.assertRaises(ValueError):
                    fed.phase_final(self.args, None)
                path.write_bytes(data)
            self.split["test"]["X"][0, 0, 0] += 1
            with self.assertRaisesRegex(ValueError, "settings mismatch"):
                fed.phase_final(self.args, None)
            self.split["test"]["subject"][0] = 8
            with self.assertRaisesRegex(ValueError, "Test split mismatch"):
                fed.test_eval(folder, self.split["test"], None, legacy=True)

    def test_unbound_predictions_and_legacy_lock_are_protected(self):
        self.args.lr = .01
        path = self.root / "iid" / "seed42" / "test_predictions.csv"
        path.parent.mkdir(parents=True)
        path.write_text("orphan")
        with self.assertRaisesRegex(ValueError, "Unbound"):
            fed.phase_final(self.args, None)
        self.lock.write_text("{}")
        with self.assertRaisesRegex(ValueError, "Archived"):
            fed.phase_final(self.args, None)
        self.assertEqual(path.read_text(), "orphan")

    def test_incomplete_cache_cannot_trigger_fresh_inference(self):
        self.args.lr = .01
        fed.phase_final(self.args, None)
        folder = self.root / "iid" / "seed42"
        (folder / "test_metrics.json").rename(folder / "misplaced.json")
        with patch.object(fed, "predict", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "Incomplete prediction cache"):
                fed.phase_final(self.args, None)

    @unittest.skipUnless((tables.RES / "final" / "master_results.csv").exists(),
                         "Published tables are absent in a source-only copy")
    def test_published_table_conversion(self):
        with patch.object(tables, "OUT", self.root):
            tables.main()
        with (self.root / "master_results.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        by_name = {r["method"]: r for r in rows}
        self.assertEqual(float(by_name["rung C"]["test_macro_f1"]), 92.75)
        self.assertEqual(float(by_name["fedavg natural"]["test_macro_f1"]), 89.42)
        self.assertEqual(float(by_name["fedavg natural"]["gap_to_rung_c"]), -3.33)
        self.assertEqual(float(by_name["fedavg int8"]["total_mib"]), 150.347)


if __name__ == "__main__":
    unittest.main()
