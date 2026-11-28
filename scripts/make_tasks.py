"""Generate, validate and split the tasks. Runs locally and costs nothing.

    uv run python scripts/make_tasks.py

Writes train.jsonl, heldout.jsonl and summary.json to data/tasks/. The same seed
packages and arguments give the same files.
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from forkworld import tasks as task_files
from forkworld.tasks.generate import BUG_KINDS, BUG_MIX, HELDOUT, build, describe, seed_names, split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-package", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("data/tasks"))
    parser.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) - 2, 1))
    args = parser.parse_args()

    names = seed_names()
    if missing := HELDOUT - set(names):
        raise SystemExit(f"held-out packages not found: {sorted(missing)}")

    tasks, packages = [], {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name in names:
            report = build(name, args.per_package, args.seed, pool)
            tasks += report.tasks
            packages[name] = {
                "candidates": report.candidates,
                "valid_singles": report.valid_singles,
                "tasks": len(report.tasks),
            }
            print(f"{name:12} {packages[name]}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    summary = {
        "per_package": args.per_package,
        "seed": args.seed,
        "kinds": sorted(BUG_KINDS),
        "bug_mix": BUG_MIX,
        "packages": packages,
    }
    for part, members in split(tasks).items():
        task_files.save(args.out / f"{part}.jsonl", members)
        summary[part] = describe(members)
        print(part, json.dumps(summary[part]))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
