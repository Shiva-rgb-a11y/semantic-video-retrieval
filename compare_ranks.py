"""Compare rank positions of the same frames under two saved score arrays."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def compare(before, after):
    with np.load(before) as a, np.load(after) as b:
        ids, times = a["ids"], a["times"]
        np.testing.assert_array_equal(ids, b["ids"])
        np.testing.assert_array_equal(times, b["times"])
        scores = [a["scores"], b["scores"]]
    results = [json.loads(p.read_text(encoding="utf8")) for p in
               (Path("stage2/baseline.json"), Path("answers.json"))]
    if any(s.shape != (len(results[0]), len(ids)) for s in scores):
        raise ValueError("Mismatched candidate or query count")
    with open("stage2/ranks.csv", "w", newline="", encoding="utf8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["query", "video_id", "time_s", "baseline_rank", "regional_rank"])
        for i, (first, second) in enumerate(zip(*results, strict=True)):
            if first["id"] != second["id"]:
                raise ValueError("Different query order")
            ranks = []
            selected = set()
            for array, answer in zip(scores, (first, second)):
                order = np.argsort(-array[i], kind="stable")
                best = order[0]
                if ids[best] != answer["video_id"] or abs(times[best]-answer["time_s"]) > 1e-5:
                    raise ValueError("Ranking disagrees with saved winner")
                np.testing.assert_allclose(array[i, best], answer["score"], atol=1e-5)
                selected.update(order[:3])
                ranks.append(np.argsort(order) + 1)
            for j in sorted(selected, key=lambda j: ranks[0][j]):
                writer.writerow([first["id"], ids[j], times[j], *[r[j] for r in ranks]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("before")
    parser.add_argument("after")
    args = parser.parse_args()
    compare(args.before, args.after)
