"""Smoke test: can a small model use the tools and solve any tasks?

    uv run python scripts/smoke_test.py --samples 4
    uv run python scripts/smoke_test.py --models Qwen/Qwen3-0.6B --tasks 2 --samples 1
    uv run python scripts/smoke_test.py --models Qwen/Qwen3-1.7B --configs hot norepeat

A config is a system prompt plus sampling settings. All configs for a model share one
GPU session.

Writes trajectories and a summary to runs/smoke/<timestamp>/. Each episode is saved
as soon as it is scored. The model stops if this machine sleeps, so on macOS prefix
the command with `caffeinate -i`.
"""

import argparse
import json
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import modal

from forkworld import policy
from forkworld.agent import SYSTEM, TOOLS, Episode
from forkworld.ledger import Ledger
from forkworld.score import score
from forkworld.tasks.smoke import TASKS
from forkworld.world import APP_NAME, World

NO_REPEAT = SYSTEM + (
    " After a test failure, read the source and change it with write_file before running"
    " the tests again. Never repeat a call you have already made unless a file has changed."
)
CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
CARD = dict(temperature=0.7, top_p=0.8, top_k=20)  # model card, non-thinking mode
HOT = dict(temperature=1.0, top_p=0.95, top_k=50)
HOTTER = policy.SAMPLING  # the rollout default
CONFIGS = {
    "baseline": (SYSTEM, CARD),
    "hot": (SYSTEM, HOT),
    "hotter": (SYSTEM, HOTTER),
    "norepeat": (NO_REPEAT, CARD),
    "hot-norepeat": (NO_REPEAT, HOT),
    "hotter-norepeat": (NO_REPEAT, HOTTER),
}


@dataclass
class Run:
    sample: int
    episode: Episode
    sources: dict[str, str] | None = None
    solved: bool | None = None  # None means it could not be scored
    cut_off: int = 0  # replies that hit the token limit


def finish_world(run: Run) -> None:
    """Collect the agent's source files, then stop the sandbox."""
    episode = run.episode
    try:
        sources = {}
        for name in episode.task.source_files:
            try:
                sources[name] = episode.world.read_source(name)
            except Exception as error:  # the agent may have deleted or broken the file
                episode.errors.append(f"could not read {name}: {type(error).__name__}")
        run.sources = sources
    finally:
        episode.world.close()


def advance(run: Run, reply: dict) -> None:
    episode = run.episode
    episode.output_tokens += reply["output_tokens"]
    run.cut_off += reply["finish"] == "length"
    try:
        if reply["finish"] == "context_overflow":
            episode.done = "context overflow"
        else:
            episode.step(reply["text"])
    except Exception as error:  # a dead sandbox ends this episode only
        episode.done = "sandbox error"
        episode.errors.append(f"sandbox error: {type(error).__name__}: {error}")
    if episode.done:
        finish_world(run)


def record(run: Run) -> str:
    episode = run.episode
    return json.dumps(
        {
            "task": episode.task.id, "sample": run.sample, "solved": run.solved,
            "done": episode.done, "turns": episode.turns, "errors": episode.errors,
            "sources": run.sources, "messages": episode.messages,
        }
    )  # fmt: skip


def run_config(
    model, config: str, args, sandbox_app, ledger: Ledger,
    threads: ThreadPoolExecutor, path: Path,
) -> list[Run]:  # fmt: skip
    system, sampling = CONFIGS[config]
    jobs = [(task, sample) for sample in range(args.samples) for task in TASKS[: args.tasks]]
    runs: list[Run] = []
    worlds: list[World] = []

    def start(job) -> Run:
        task, sample = job
        world = World.create(sandbox_app, task.files, ledger=ledger)
        worlds.append(world)
        return Run(sample, Episode(task, world, max_steps=args.max_steps, system=system))

    lock = threading.Lock()
    scorers = ThreadPoolExecutor(max_workers=args.pool)  # scoring does not hold up the GPU
    grading = []

    def grade(run: Run) -> None:
        try:
            run.solved = score(sandbox_app, run.episode.task, run.sources or {}, ledger)
        except Exception as error:
            run.episode.errors.append(f"scoring error: {type(error).__name__}: {error}")
        with lock, path.open("a") as file:
            file.write(record(run) + "\n")

    try:
        for offset in range(0, len(jobs), args.pool):
            batch = list(threads.map(start, jobs[offset : offset + args.pool]))
            runs += batch
            for step in range(args.max_steps):
                active = [run for run in batch if not run.episode.done]
                if not active:
                    break
                replies = model.generate.remote(
                    [run.episode.messages for run in active], TOOLS,
                    max_tokens=args.max_tokens, seed=args.seed + 10_000 * step + offset,
                    **sampling,
                )  # fmt: skip
                list(threads.map(advance, active, replies))
                grading += [scorers.submit(grade, r) for r in active if r.episode.done]
                print(f"  {config}: episodes {offset}+ step {step + 1}: {len(active)} active", flush=True)
    finally:
        for world in worlds:
            world.close()
        for future in grading:
            future.result()
        scorers.shutdown()
    return runs


def outcomes(records: list[dict]) -> dict:
    """Per-task spread of results, and episodes stuck repeating one call."""
    scored = [r for r in records if r["solved"] is not None]
    total = Counter(r["task"] for r in scored)
    solved = Counter(r["task"] for r in scored if r["solved"])
    looped = wrote_nothing = 0
    for r in scored:
        replies = [m["content"] for m in r["messages"] if m["role"] == "assistant"]
        calls = [c for reply in replies for c in CALL.findall(reply)]
        if r["done"] == "step limit" and calls and Counter(calls).most_common(1)[0][1] >= 5:
            looped += 1
            wrote_nothing += not any("write_file" in c for c in calls)
    return {
        "scored": len(scored),
        "solved": sum(solved.values()),
        "solve_rate": round(sum(solved.values()) / max(len(scored), 1), 3),
        "tasks_all_solved": sum(solved[t] == total[t] for t in total),
        "tasks_mixed": sorted(t for t in total if 0 < solved[t] < total[t]),
        "tasks_never_solved": sum(solved[t] == 0 for t in total),
        "looped": looped,
        "looped_without_write": wrote_nothing,
    }


def summarize(runs: list[Run]) -> dict:
    episodes = [run.episode for run in runs]
    turns = sum(e.turns for e in episodes)
    return {
        "episodes": len(runs),
        "tasks_solved_at_least_once": sorted({r.episode.task.id for r in runs if r.solved}),
        "turns": turns,
        "valid_tool_call_turns": sum(e.valid_turns for e in episodes),
        "replies_cut_off": sum(run.cut_off for run in runs),
        "output_tokens": sum(e.output_tokens for e in episodes),
        "end_reasons": dict(Counter(e.done for e in episodes)),
        "tools_used": dict(Counter(t for e in episodes for t in e.tools_used)),
        "top_errors": dict(Counter(x for e in episodes for x in e.errors).most_common(8)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(policy.MODELS), choices=list(policy.MODELS))
    parser.add_argument("--configs", nargs="+", default=["hotter"], choices=list(CONFIGS))
    parser.add_argument("--tasks", type=int, default=len(TASKS))
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--pool", type=int, default=40, help="sandboxes alive at once")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out = Path("runs/smoke") / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    ledger = Ledger(out / "ledger.jsonl")
    sandbox_app = modal.App.lookup(APP_NAME, create_if_missing=True)
    summary = {"args": vars(args), "models": {}}

    with modal.enable_output(), ThreadPoolExecutor(max_workers=args.pool) as threads:
        for name in args.models:
            with policy.app.run():
                model = policy.Policy(model=name, revision=policy.MODELS[name])
                gpu_start = time.time()
                try:
                    model.ready.remote()
                    print(f"{name}: model ready after {time.time() - gpu_start:.0f}s", flush=True)
                    for config in args.configs:
                        path = out / f"{name.split('/')[-1]}-{config}.jsonl"
                        runs = run_config(
                            model, config, args, sandbox_app, ledger, threads, path
                        )
                        records = [json.loads(line) for line in path.read_text().splitlines()]
                        result = summarize(runs) | outcomes(records)
                        summary["models"].setdefault(name, {})[config] = result
                        (out / "summary.json").write_text(json.dumps(summary, indent=2))
                        print(json.dumps({config: outcomes(records)}), flush=True)
                finally:
                    seconds = time.time() - gpu_start
                    ledger.record("function", name, seconds, policy.CPU, policy.MEMORY, policy.GPU)
                    summary["estimated_usd"] = {k: round(v, 4) for k, v in ledger.totals.items()}
                    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"estimated cost ${ledger.total:.3f}; results in {out}")


if __name__ == "__main__":
    main()
