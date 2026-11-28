"""Build validated tasks from the seed packages and split them by package.

A seed is a folder of correct source files and their tests. A task is a seed with
one or more injected bugs. Whole packages are held out, so evaluation tasks share
no code with training tasks.

Tasks use the kinds of bug the base model can sometimes fix, one per task. In linear
rollouts it fixed none of the deleted lines, sabotaged settings or wrong defaults,
and almost no task with two or three bugs, which leaves nothing to learn from.
"""

import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from forkworld.tasks import Task
from forkworld.tasks.mutate import Bug, apply, candidates, overlaps
from forkworld.tasks.validate import HASH_SEEDS, breaks_tests, run_tests

SEEDS = Path(__file__).parent / "seeds"
HELDOUT = frozenset({"bank", "gradebook", "parking", "playlist", "router", "scheduler"})
BUG_KINDS = frozenset({"broken_import", "off_by_one", "operator", "swapped_args"})
# Share of each package's tasks with this many bugs.
BUG_MIX = {1: 1.0}


@dataclass(frozen=True)
class Seed:
    name: str
    sources: dict[str, str]
    tests: dict[str, str]


@dataclass(frozen=True)
class Report:
    candidates: int
    valid_singles: int
    tasks: list[Task]


def seed_names() -> list[str]:
    return sorted(path.name for path in SEEDS.iterdir() if any(path.glob("test_*.py")))


def load_seed(name: str) -> Seed:
    files = {path.name: path.read_text() for path in sorted((SEEDS / name).glob("*.py"))}
    tests = {k: v for k, v in files.items() if k.startswith("test_")}
    return Seed(name, {k: v for k, v in files.items() if k not in tests}, tests)


def buggy_files(seed: Seed, bugs: list[Bug]) -> dict[str, str]:
    sources = {
        name: apply(text, [bug for bug in bugs if bug.file == name])
        for name, text in seed.sources.items()
    }
    return {**sources, **seed.tests}


def _spread(singles: list[Bug], count: int, rng: random.Random) -> list[Bug]:
    """Pick up to `count` bugs, rotating through kinds and avoiding repeated lines."""
    by_kind: dict[str, list[Bug]] = {}
    for bug in singles:
        by_kind.setdefault(bug.kind, []).append(bug)
    for bugs in by_kind.values():
        rng.shuffle(bugs)
    chosen: list[Bug] = []
    kinds = sorted(by_kind)
    rng.shuffle(kinds)
    while len(chosen) < count and any(by_kind.values()):
        for kind in kinds:
            while by_kind[kind]:
                bug = by_kind[kind].pop()
                if not any(overlaps(bug, other) for other in chosen):
                    chosen.append(bug)
                    break
            if len(chosen) == count:
                break
    return chosen


def _singles(singles: list[Bug], count: int, rng: random.Random) -> list[Bug]:
    """Pick up to `count` bugs for one-bug tasks, using each line once before any twice."""
    chosen: list[Bug] = []
    rest = singles
    while len(chosen) < count and rest:
        chosen += _spread(rest, count - len(chosen), rng)
        rest = [bug for bug in rest if bug not in chosen]
    return chosen


def _combine(
    seed: Seed, singles: list[Bug], size: int, count: int, rng: random.Random
) -> list[list[Bug]]:
    """Find sets of `size` bugs where fixing any proper part still leaves tests failing."""
    found: list[list[Bug]] = []
    seen: set[frozenset[Bug]] = set()
    for _ in range(count * 30):
        if len(found) == count:
            break
        bugs = _spread(singles, size, rng)
        key = frozenset(bugs)
        if len(bugs) < size or key in seen:
            continue
        seen.add(key)
        # Single bugs are already validated.
        parts = [list(c) for n in range(2, size + 1) for c in combinations(bugs, n)]
        if all(breaks_tests(buggy_files(seed, part)) for part in parts):
            found.append(bugs)
    return found


def build(
    name: str,
    per_package: int,
    random_seed: int,
    pool: ThreadPoolExecutor,
    kinds: frozenset[str] = BUG_KINDS,
    mix: dict[int, float] = BUG_MIX,
) -> Report:
    seed = load_seed(name)
    correct = {**seed.sources, **seed.tests}
    runs = [run_tests(correct, hash_seed) for hash_seed in HASH_SEEDS]
    if not all(run.passed for run in runs):
        raise ValueError(f"{name}: tests fail on the correct source")

    found = [bug for bug in candidates(seed.sources) if bug.kind in kinds]
    keep = pool.map(lambda bug: breaks_tests(buggy_files(seed, [bug])), found)
    singles = [bug for bug, ok in zip(found, keep) if ok]

    rng = random.Random(f"{random_seed}:{name}")
    picked: list[list[Bug]] = []
    for size in sorted(mix, reverse=True):
        if size == 1:
            picked += [[bug] for bug in _singles(singles, per_package - len(picked), rng)]
        else:
            picked += _combine(seed, singles, size, round(per_package * mix[size]), rng)
    picked.sort(key=len)

    tasks = [
        Task(
            id=f"{name}-{index:03d}",
            files=buggy_files(seed, bugs),
            solution=dict(seed.sources),
            n_tests=runs[0].n_tests,
            package=name,
            bugs=tuple(sorted(bugs, key=lambda b: (b.file, b.start))),
        )
        for index, bugs in enumerate(picked)
    ]
    return Report(len(found), len(singles), tasks)


def split(tasks: list[Task]) -> dict[str, list[Task]]:
    return {
        "train": [t for t in tasks if t.package not in HELDOUT],
        "heldout": [t for t in tasks if t.package in HELDOUT],
    }


def describe(tasks: list[Task]) -> dict:
    return {
        "tasks": len(tasks),
        "packages": len({t.package for t in tasks}),
        "bugs_per_task": dict(sorted(Counter(len(t.bugs) for t in tasks).items())),
        "bug_kinds": dict(sorted(Counter(b.kind for t in tasks for b in t.bugs).items())),
    }
