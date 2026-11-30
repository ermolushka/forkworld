"""Run tree rollouts on Modal, logging events and trajectories to the runs Volume.

    uv run python scripts/run_trees.py --limit 20
    uv run python scripts/run_trees.py --split train --branch-at 0 3 6 --branch-factor 2 --step-budget 60
    uv run python scripts/run_trees.py --status NAME
    uv run python scripts/run_trees.py --resume NAME
    uv run python scripts/run_trees.py --stop NAME
"""

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import modal
from modal.exception import NotFoundError, OutputExpiredError

from forkworld import jobs, policy
from forkworld.agent import MAX_STEPS
from forkworld.tasks import load

LOCAL = Path("runs/trees")


def launch(name: str, *args) -> None:
    with modal.enable_output():
        jobs.app.deploy()
    function = modal.Function.from_name(jobs.app.name, jobs.TREE_FUNCTION)
    call = function.spawn(name, *args)
    folder = LOCAL / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "call_id").write_text(call.object_id)
    print(f"started {name}. It runs on Modal; you can close this machine.")
    print(f"progress: uv run python scripts/run_trees.py --status {name}")
    print(f"logs:     uv run modal app logs {jobs.app.name}")


def start(args: argparse.Namespace) -> None:
    tasks = load(args.tasks_dir / f"{args.split}.jsonl")
    if args.limit:
        tasks = random.Random(args.seed).sample(tasks, args.limit)
    config = {
        "split": args.split,
        "tasks": len(tasks),
        "branch_at": args.branch_at,
        "branch_factor": args.branch_factor,
        "max_steps": args.max_steps,
        "step_budget": args.step_budget,
        "model": args.model,
        "revision": policy.MODELS[args.model],
        "sampling": policy.SAMPLING,
        "max_tokens": args.max_tokens,
        "pool": args.pool,
        "seed": args.seed,
        "keep_snapshots": args.keep_snapshots,
    }
    name = f"{time.strftime('%Y%m%d-%H%M%S')}-{args.split}"
    launch(name, config, "".join(json.dumps(asdict(task)) + "\n" for task in tasks))


def call_of(name: str) -> modal.FunctionCall:
    path = LOCAL / name / "call_id"
    if not path.exists():
        raise SystemExit(f"no record of a run called {name} on this machine")
    return modal.FunctionCall.from_id(path.read_text().strip())


def state_of(call: modal.FunctionCall, wait: float) -> str:
    try:
        call.get(timeout=wait)
    except TimeoutError:
        return "running"
    except OutputExpiredError:
        return "ended"
    except Exception as error:
        return f"failed: {type(error).__name__}: {error}"
    return "done"


def download(name: str) -> Path:
    volume = modal.Volume.from_name(jobs.VOLUME)
    folder = LOCAL / name
    try:
        entries = list(volume.iterdir(name, recursive=True))
    except (NotFoundError, FileNotFoundError):
        return folder
    for entry in entries:
        if entry.type.name != "FILE":
            continue
        target = LOCAL / entry.path
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as file:
            for chunk in volume.read_file(entry.path):
                file.write(chunk)
    return folder


def report(summary: dict) -> None:
    total = summary["config"]["tasks"]
    results = summary.get("results", {})
    if results:
        print(
            f"trees: {results['trees']}/{total}, "
            f"pass@tree {results['trees_with_solve']}/{results['trees']} = {results['tree_solve_rate']:.1%}, "
            f"leaves {results['leaves_solved']}/{results['leaves_scored']} = {results['leaf_solve_rate']:.1%}"
        )
        print(
            f"branch_points: {results['branch_points']}, "
            f"mixed: {results['mixed_branch_points']} ({results['mixed_branch_rate']:.1%}), "
            f"prefix_reuse: {results['prefix_reuse']:.1%} ({results['steps_saved']} steps saved)"
        )
        print(f"snapshots: created={results['snapshots_created']}, deleted={results['snapshots_deleted']}")
    print(f"estimated cost: {summary['estimated_usd']}")


def status(name: str, wait: bool) -> None:
    call = call_of(name)
    state = state_of(call, 0)
    while wait and state == "running":
        state = state_of(call, 60)
    folder = download(name)
    print(f"{name}: {state}")
    if (folder / "summary.json").exists():
        report(json.loads((folder / "summary.json").read_text()))
        print(f"files in {folder}")
    else:
        print("nothing saved yet")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--status", metavar="NAME")
    action.add_argument("--resume", metavar="NAME")
    action.add_argument("--stop", metavar="NAME")
    parser.add_argument("--wait", action="store_true", help="with --status, wait for the end")
    parser.add_argument("--split", default="train", choices=["train", "heldout"])
    parser.add_argument("--tasks-dir", type=Path, default=Path("data/tasks"))
    parser.add_argument("--limit", type=int, help="random subset of this many tasks")
    parser.add_argument("--branch-at", nargs="+", type=int, default=[0, 3, 6])
    parser.add_argument("--branch-factor", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--step-budget", type=int, default=60)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--pool", type=int, default=24, help="sandboxes alive at once")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B", choices=list(policy.MODELS))
    parser.add_argument("--keep-snapshots", action="store_true")
    args = parser.parse_args()

    if args.status:
        status(args.status, args.wait)
    elif args.resume:
        if state_of(call_of(args.resume), 0) == "running":
            raise SystemExit(f"{args.resume} is still running")
        launch(args.resume)
    elif args.stop:
        call_of(args.stop).cancel()
        print(f"asked Modal to stop {args.stop}")
    else:
        start(args)


if __name__ == "__main__":
    main()
