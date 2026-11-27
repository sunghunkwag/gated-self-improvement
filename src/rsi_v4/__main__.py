"""Run a paired transfer experiment with the frozen v3 task generator."""
import argparse
import json

from rsi_v2 import solver as old_solver
from rsi_v2 import substrate as S
from rsi_v3 import evaluate, tasks
from .solver import matches, solve, train


def run(seed, budget):
    with evaluate.sealed():
        learning, batches = tasks.improver_view(seed, 1)
        training_search = S.Meter(len(learning + 2 * batches[0]) * budget)
        checks = S.Meter(10**12)
        start = S.EXEC.n
        library, gate = train(learning, batches[0], budget, training_search, checks)
        if S.EXEC.n - start != training_search.spent + checks.spent:
            raise S.HiddenComputeError("unmetered training")

    rows = evaluate.final_rows(seed, "holdout_ext")
    scores = {}
    base = old_solver.Compiled(old_solver.base_config())
    for arm in ("learned", "reset", "legacy_base"):
        search = S.Meter(len(rows) * budget)
        scoring = S.Meter(10**12)
        start = S.EXEC.n
        flags = []
        for index, row in enumerate(rows):
            public = tasks.PublicTask(row["train"])
            meter = search.child(budget)
            if arm == "legacy_base":
                stream = evaluate.eval_stream(seed, "holdout_ext", index)
                result = old_solver.search(base, public, budget, stream, meter)
                ok = old_solver.check(base, result.program, row["test"], scoring)
            else:
                program = solve(public, library if arm == "learned" else (), meter)
                ok = program is not None and matches(program, row["test"], scoring)
            flags.append(int(ok))
        if S.EXEC.n - start != search.spent + scoring.spent:
            raise S.HiddenComputeError("unmetered evaluation")
        scores[arm] = {"solved": sum(flags), "flags": flags,
                       "search_units": search.spent, "check_units": scoring.spent}
    return {"seed": seed, "budget_per_task": budget, "library": library,
            "gate": gate, "tasks": len(rows), "arms": scores,
            "shared_training_search_units": training_search.spent,
            "shared_training_check_units": checks.spent}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-seed", type=int, default=64000)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--budget", type=int, default=3000)
    args = parser.parse_args()
    if args.seeds < 1 or args.budget < 1:
        parser.error("seeds and budget must be positive")
    for seed in range(args.start_seed, args.start_seed + args.seeds):
        print(json.dumps(run(seed, args.budget), separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
