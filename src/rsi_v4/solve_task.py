"""Solve a JSON list-transformation problem from input/output examples."""
import argparse
import json
from pathlib import Path

from rsi_v2 import substrate as S
from rsi_v2.tasks import PublicTask, ImproverTask
from .solver import solve, train


def byte_list(value):
    if (not isinstance(value, list) or len(value) > S.MAXLEN or
            any(type(x) is not int or not 0 <= x <= 255 for x in value)):
        raise ValueError("expected a list of up to 24 integers in [0, 255]")
    return value


def examples(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected at least one input/output pair")
    return [(byte_list(x), byte_list(y)) for x, y in rows]


def learning_tasks(rows):
    return [ImproverTask({"train": examples(row["train"]), "test": examples(row["test"])})
            for row in rows]


def predict(request, budget):
    if budget < 1:
        raise ValueError("budget must be positive")
    public = PublicTask(examples(request["examples"]))
    inputs = [byte_list(x) for x in request.get("inputs", [])]
    training = learning_tasks(request.get("training", []))
    validation = learning_tasks(request.get("validation", []))
    if bool(training) != bool(validation):
        raise ValueError("supply both training and validation tasks to learn a library")
    training_meter = S.Meter((len(training) + 2 * len(validation)) * budget)
    checks = S.Meter(10**12)
    library, gate = train(training, validation, budget, training_meter, checks)
    meter = S.Meter(budget)
    program = solve(public, library, meter)
    outputs = None
    if program is not None:
        functions = S.fns_of(program)
        outputs = [checks.run(functions, x) for x in inputs]
    return {"program": program, "outputs": outputs, "search_steps": meter.spent,
            "training_search_steps": training_meter.spent, "library": library, "gate": gate}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--budget", type=int, default=3000)
    args = parser.parse_args()
    try:
        request = json.loads(args.file.read_text(encoding="utf-8-sig"))
        print(json.dumps(predict(request, args.budget)))
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
