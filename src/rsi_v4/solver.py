"""Budgeted library learning on the existing byte-list substrate."""
from collections import Counter

from rsi_v2 import substrate as S


PRIMITIVES = tuple((name,) for name in S.NAMES)
MAX_MACROS = 12
MAX_MACRO_LENGTH = 4
MAX_TOKENS = 4
BEAM_WIDTH = 48

# Inverses on the substrate's byte lists of length <= MAXLEN.
INVERSE = {k: S.PRIMS[v] for k, v in (
    ("inc", "dec"), ("dec", "inc"), ("neg", "neg"), ("reverse", "reverse"),
    ("cumsum", "diff"), ("diff", "cumsum"))}
INVERSE["add5"] = lambda xs: [(x - 5) & 255 for x in xs]
INVERSE["rotate"] = lambda xs: xs[-1:] + xs[:-1]


def suffix_index(target, vocabulary, meter):
    """Work backwards through invertible tokens; retain a shortest suffix per state."""
    found = {target: ((), 0)}
    frontier = [target]
    for depth in (1, 2):
        following = []
        for state in frontier:
            for token in vocabulary:
                if not all(op in INVERSE for op in token) or meter.left() < len(token):
                    continue
                value = state
                for op in reversed(token):
                    value = meter.run((INVERSE[op],), value)
                value = tuple(value)
                if value not in found:
                    found[value] = (token + found[state][0], depth)
                    following.append(value)
        frontier = following
    return found


def distance(state, target):
    """Prefer matching positions, then lengths, for the bounded forward beam."""
    return abs(len(state) - len(target)) + sum(a != b for a, b in zip(state, target))


def matches(program, examples, meter):
    """Charge one unit per primitive applied to one example."""
    functions = S.fns_of(program)
    for inputs, expected in examples:
        values = inputs
        for fn in functions:
            values = meter.run((fn,), values)
        if tuple(values) != tuple(expected):
            return False
    return True


def solve(public, macros, meter):
    """Return the first exact program within the budget, or None."""
    if not public.train:
        raise ValueError("at least one public example is required")
    vocabulary = tuple(macros) + PRIMITIVES
    start, target = max(public.train, key=lambda pair: len(pair[1]))
    start, target = tuple(start), tuple(target)
    suffixes = suffix_index(target, vocabulary, meter.child(meter.left() // 6))
    seen = {start}
    frontier = [((), start)]
    try:
        if start in suffixes:
            suffix = suffixes[start][0]
            if matches(suffix, public.train, meter):
                return suffix
        for depth in range(1, MAX_TOKENS + 1):
            following = []
            for prefix, state in frontier:
                for token in vocabulary:
                    value = state
                    for op in token:
                        value = meter.run((S.PRIMS[op],), value)
                    value = tuple(value)
                    program = prefix + token
                    if value in suffixes:
                        suffix, length = suffixes[value]
                        if depth + length <= MAX_TOKENS:
                            candidate = program + suffix
                            if matches(candidate, public.train, meter):
                                return candidate
                    if value not in seen:
                        seen.add(value)
                        following.append((program, value))
            following.sort(key=lambda entry: distance(entry[1], target))
            frontier = following[:BEAM_WIDTH]
            if not frontier:
                break
    except S.BudgetExceeded:
        pass
    return None


def rank_macros(support):
    # Distinct supporting tasks first. Prefer longer fragments on a tie.
    return tuple(sorted(support, key=lambda p: (-support[p], -len(p), p))[:MAX_MACROS])


def checked_solution(task, macros, budget, search_meter, check_meter):
    program = solve(task.public(), macros, search_meter.child(budget))
    if program is not None and task.test and matches(program, task.test, check_meter):
        return program
    return None


def train(tasks, validation, budget, search_meter, check_meter):
    """Learn on TRAIN, then compare the proposed library to an empty one on validation."""
    support = Counter()
    for task in tasks:
        program = checked_solution(task, rank_macros(support), budget, search_meter, check_meter)
        if program is None:
            continue
        fragments = {program[i:i + width]
                     for width in range(2, min(len(program), MAX_MACRO_LENGTH) + 1)
                     for i in range(len(program) - width + 1)}
        support.update(fragments)

    proposed = rank_macros(support)
    validation = tuple(validation)
    scores = []
    for library in ((), proposed):
        solved = sum(checked_solution(task, library, budget, search_meter, check_meter)
                     is not None for task in validation)
        scores.append(solved)
    accepted = scores[1] > scores[0]
    return (proposed if accepted else ()), {
        "proposed": len(proposed), "accepted": accepted,
        "validation_empty": scores[0], "validation_proposed": scores[1],
    }
