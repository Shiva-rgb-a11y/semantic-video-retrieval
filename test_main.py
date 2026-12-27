from pathlib import Path
import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

import main


class RetrievalTests(unittest.TestCase):
    def test_smoothing_does_not_cross_clip_boundary(self):
        ids = np.array(["a", "a", "b"])
        np.testing.assert_allclose(main.smooth(np.array([0., 0.9, 0.]), ids), [0.3, 0.6, 0.])

    def test_temporal_evidence_stays_in_clip_and_excludes_current_frame(self):
        ids = np.array(["a", "a", "b", "b"])
        def rank(text):
            if "truck" in text:
                return np.array([0.8, 1., 0., 0.6])
            return np.array([0.4, 0.2, 0.9, 0.3])
        after = main.ordered_scores("person after truck", ids, rank)
        before = main.ordered_scores("person before truck", ids, rank)
        np.testing.assert_allclose(after, [-np.inf, 0.5, -np.inf, 0.15])
        np.testing.assert_allclose(before, [0.7, -np.inf, 0.75, -np.inf])

    def test_sample_timestamps(self):
        with tempfile.TemporaryDirectory(dir='.') as directory:
            path = Path(directory) / "renamed.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 7, (64, 64))
            for i in range(14):
                writer.write(np.full((64, 64, 3), i, np.uint8))
            writer.release()
            times = [t for t, _, _ in main.samples(path)]
            np.testing.assert_allclose(times, [0, 4/7, 1, 11/7], atol=0.001)

    def test_search_without_source_videos(self):
        with tempfile.TemporaryDirectory(dir='.') as directory:
            root = Path(directory)
            args = SimpleNamespace(index=root, crop_weight=0.55, temporal=True, smooth=True,
                                   queries=root/"input.json", out=root/"output.json")
            np.savez(root/"frames.npz", ids=["east", "west"], times=[0, 3.5],
                     model=main.MODEL, weights=main.URL,
                     features=np.array([[[1, 0], [1, 0]], [[0, 1], [0, 1]]]))
            args.queries.write_text(json.dumps([{"id": "x", "text": "tree"},
                                               {"id": "y", "text": "road"}]))
            def encode(tokens, normalize):
                return torch.tensor([[0., 1.] if tokens.item() else [1., 0.]])
            model = SimpleNamespace(encode_text=encode)
            with patch.object(main, "load_model", return_value=(model, None)), patch.object(
                main.open_clip, "get_tokenizer", return_value=lambda x: torch.tensor(["tree" in x[0]])
            ):
                main.search(args)
            rows = json.loads(args.out.read_text())
            self.assertEqual([(a["id"], a["video_id"], a["time_s"]) for a in rows],
                             [("x", "west", 3.5), ("y", "east", 0.0)])
            for row in rows:
                self.assertEqual(set(row), {"id", "status", "video_id", "time_s", "score"})
                self.assertEqual(row["status"], "FOUND")


if __name__ == "__main__":
    unittest.main()
