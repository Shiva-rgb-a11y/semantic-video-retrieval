"""Evaluate presence separately from the human review of exact frame timing."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGE = ROOT / "stage3"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def describe(answer):
    if answer["status"] == "NOT_FOUND":
        if set(answer) != {"id", "status"}:
            raise ValueError("Rejected answers must omit candidate details")
        return "NOT_FOUND"
    if (answer["status"] != "FOUND" or
            set(answer) != {"id", "status", "video_id", "score", "time_s"} or
            not math.isfinite(answer["score"]) or not 0 <= answer["time_s"] < 60):
        raise ValueError(f"Invalid result for {answer['id']}")
    return f"{answer['video_id']} {answer['time_s']:g}s"


def main():
    queries = read(ROOT / "queries.json")
    before = read(STAGE / "baseline.json")
    after = read(ROOT / "answers.json")
    labels = read(STAGE / "review.json")
    output = []
    for query, old, new in zip(queries, before, after, strict=True):
        key = query["id"]
        if old["id"] != key or new["id"] != key:
            raise ValueError("Mismatched order")
        split, present, note = labels[key]
        output.append([key, split, present, describe(old), describe(new), note])
    if len(output) != len(labels):
        raise ValueError("Review count mismatch")
    with (STAGE / "comparison.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "split", "present", "baseline", "updated", "visual_review"])
        writer.writerows(output)
    for split in ["calibration", "reserved", "all"]:
        subset = [r for r in output if split in ("all", r[1])]
        for column, name in [(3, "baseline"), (4, "updated")]:
            counts = [sum(r[2] == actual and (r[column] != "NOT_FOUND") == pred
                          for r in subset) for actual, pred in [(1, 1), (0, 1), (0, 0), (1, 0)]]
            print(split, name, "TP FP TN FN", *counts)


if __name__ == "__main__":
    main()
