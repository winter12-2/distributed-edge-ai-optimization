"""Run from the repository root with python -m unittest discover -s reporting/tests."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from reporting.cross_dataset_report import report_cross_dataset, validate


class CrossDatasetReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.out = Path(cls.tmp.name)
        report_cross_dataset(Path(__file__).resolve().parents[2], cls.out)
        cls.tables = cls.out / "tables"
        cls.runs = pd.read_csv(cls.tables / "runs.csv")
        cls.effects = pd.read_csv(cls.tables / "comparisons.csv")

    def test_output_layout(self):
        self.assertEqual({p.name for p in self.out.iterdir()}, {"tables", "figures"})
        self.assertEqual({p.name for p in self.tables.iterdir()},
                         {"runs.csv", "summary.csv", "comparisons.csv", "har_participants.csv"})

    def test_bad_inputs_fail(self):
        sample = self.runs.query("protocol == 'image_sweep'")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate(pd.concat([sample, sample]))
        with self.assertRaisesRegex(ValueError, "Missing matched seed"):
            validate(sample.iloc[1:])
        broken = self.runs.copy()
        broken.loc[broken.protocol == "federated", "upload_mib"] = 0
        with self.assertRaisesRegex(ValueError, "Payload"):
            validate(broken)

    def test_units_and_seed_pairing(self):
        har = self.effects.query("dataset == 'UCI HAR' and category == 'communication'")
        self.assertAlmostEqual(float(har.delta_pp.iloc[0]), -.011624, places=5)
        self.assertAlmostEqual(float(har.total_mib_saving_pct.iloc[0]), 37.48018, places=4)
        self.assertAlmostEqual(float(har.upload_mib_saving_pct.iloc[0]), 74.96036, places=4)
        compact = self.effects.query("dataset == 'UCI HAR' and category == 'recovery'").iloc[0]
        self.assertAlmostEqual(compact.delta_sd_pp, .89226, places=4)
        self.assertAlmostEqual(compact.serialized_bytes_saving_pct, 51.55059, places=4)
        image = self.effects.query("dataset == 'CIFAR-10' and category == 'pruning'").iloc[0]
        self.assertEqual(image.metric, "accuracy")
        self.assertAlmostEqual(image.delta_pp, -4.516667, places=5)

    def test_separate_protocols_and_missing_values(self):
        self.assertTrue(self.runs.query("protocol == 'ram_profile'").score_pct.isna().all())
        self.assertTrue(self.runs.query("protocol == 'image_sweep'").peak_rss_mib.isna().all())
        self.assertTrue(self.effects.query("n_runs == 1").delta_sd_pp.isna().all())
        self.assertEqual(len(self.runs.query("protocol == 'federated'")), 9)
        self.assertEqual(len(pd.read_csv(self.tables / "har_participants.csv")), 81)
        self.assertEqual(len(list((self.out / "figures").glob("*.png"))), 7)
