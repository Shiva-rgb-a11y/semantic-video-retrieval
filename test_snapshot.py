"""Validate the saved controlled experiment, independently of the model."""
import json
import math
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


class SnapshotTests(unittest.TestCase):
    def test_controlled_timing(self):
        baseline = read("stage4/baseline.json")
        final = read("stage4/final.json")
        for key in ("device", "threads", "frames", "index_bytes", "query_ids"):
            self.assertEqual(baseline[key], final[key])
        self.assertEqual(baseline["cache"]["maxsize"], 0)
        self.assertGreater(final["cache"]["hits"], 0)
        for run in (baseline, final):
            self.assertEqual(run["query_ids"], [q["id"] for q in read("queries.json")])
            samples = np.array(run["warm_ms"])
            self.assertEqual(samples.shape, (3, len(run["query_ids"])))
            self.assertTrue((samples > 0).all())
            self.assertAlmostEqual(np.median(samples), run["median_ms"])
            self.assertAlmostEqual(np.percentile(samples, 95), run["p95_ms"])

    def test_answers_and_cache_parity(self):
        answers = read("answers.json")
        self.assertEqual(answers, read("stage4/uncached.json"))
        for query, row in zip(read("queries.json"), answers, strict=True):
            self.assertEqual(row["id"], query["id"])
            if row["status"] == "NOT_FOUND":
                self.assertEqual(set(row), {"id", "status"})
            else:
                self.assertEqual(row["status"], "FOUND")
                self.assertEqual(set(row), {"id", "status", "video_id", "time_s", "score"})
                self.assertTrue(math.isfinite(row["score"]))
                self.assertGreaterEqual(row["time_s"], 0)
