"""Summarize a complete v4 paired run using its fixed evaluation protocol."""
import argparse
import gzip
import json
import random
from pathlib import Path
from statistics import mean


def summarize(rows, first, count, budget, size, bootstrap_seed):
    rows = sorted(rows, key=lambda r: r["seed"])
    if [r["seed"] for r in rows] != list(range(first, first + count)):
        raise ValueError("missing, duplicate, or unexpected seeds")
    totals = {"learned": 0, "reset": 0, "legacy_base": 0}
    steps = dict.fromkeys(totals, 0)
    differences = []
    for row in rows:
        if row["budget_per_task"] != budget or row["tasks"] != size:
            raise ValueError("unexpected task count or search cap")
        for arm in totals:
            data = row["arms"][arm]
            flags = data["flags"]
            if (len(flags) != size or any(x not in (0, 1) for x in flags)
                    or sum(flags) != data["solved"] or data["search_units"] > budget * size):
                raise ValueError("inconsistent task evidence")
            totals[arm] += sum(flags)
            steps[arm] += data["search_units"]
        differences.append(row["arms"]["learned"]["solved"] - row["arms"]["reset"]["solved"])
    rng = random.Random(bootstrap_seed)
    draws = sorted(mean(rng.choices(differences, k=count)) for _ in range(10000))
    return {"seeds": count, "tasks": count * size, "totals": totals, "search_units": steps,
            "adopted": sum(r["gate"]["accepted"] for r in rows),
            "mean_paired_gain": mean(differences), "ci95": [draws[249], draws[9749]],
            "seeds_better_tied_worse": [sum(d > 0 for d in differences),
                                        differences.count(0), sum(d < 0 for d in differences)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("rows", type=Path)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    opener = gzip.open if args.rows.suffix == ".gz" else open
    with opener(args.rows, "rt", encoding="utf-8-sig") as stream:
        rows = [json.loads(line) for line in stream]
    first = protocol["first_evaluation_seed"]
    result = summarize(rows, first, protocol["evaluation_seeds"], protocol["budget_per_task"],
                       protocol["final_tasks_per_seed"], first)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
