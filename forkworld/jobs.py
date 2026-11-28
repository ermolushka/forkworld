"""Rollout runs controlled by a Modal Function, so they do not depend on a laptop.

A run is a folder on the `forkworld-runs` Volume:

    config.json, tasks.jsonl                what to run
    summary.json                            state, solve rates and estimated cost
    ledger.jsonl                            cost entries
    <variant>/episodes.jsonl                outcome and conversation of each episode
    <variant>/trajectories-*.jsonl.gz       token IDs and logprobs of each reply

Episodes are committed as they finish. A run that restarts, because Modal preempted
the Function or because it was resumed, skips the episodes already scored.
"""

import gzip
import json
import threading
import time
from collections.abc import Callable
from pathlib import Path

import modal

from forkworld import policy
from forkworld.agent import TOOLS
from forkworld.ledger import Ledger
from forkworld.rollout import SPEC, retry, rollout, summarize
from forkworld.score import score
from forkworld.tasks import Task, load
from forkworld.world import APP_NAME, World

# name -> what differs from the defaults
VARIANTS: dict[str, dict] = {
    "default": {},
    "no-edit": {"without": ["edit_file"]},
    "t1.0": {"temperature": 1.0},
    "t0.7": {"temperature": 0.7},
}

FUNCTION = "run_rollouts"
VOLUME = "forkworld-runs"
CPU = 2.0
MEMORY = 4 * 1024  # MiB
TIMEOUT = 6 * 3600
SAVE_EVERY = 30  # seconds between summaries and Volume commits

app = policy.app
runs = modal.Volume.from_name(VOLUME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("modal==1.6.4")
    .add_local_python_source("forkworld")
)


def read_records(path: Path) -> list[dict]:
    """The latest record of each episode."""
    latest = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:  # cut off when a container stopped
                continue
            latest[record["task"], record["sample"]] = record
    return list(latest.values())


def costs(path: Path) -> dict[str, float]:
    """Estimated dollars of each kind in a ledger, over every session of a run."""
    totals: dict[str, float] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            totals[entry["kind"]] = totals.get(entry["kind"], 0.0) + entry["usd"]
    return {kind: round(usd, 4) for kind, usd in totals.items()}


def write_summary(folder: Path, state: str) -> dict:
    config = json.loads((folder / "config.json").read_text())
    variants = {}
    for name in config["variants"]:
        if records := read_records(folder / name / "episodes.jsonl"):
            variants[name] = summarize(records)
    summary = {
        "state": state,
        "config": config,
        "variants": variants,
        "estimated_usd": costs(folder / "ledger.jsonl"),
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_variants(
    folder: Path,
    generate: Callable[..., list[dict]],  # conversations, seeds, tools, temperature
    start: Callable[[Task], object],
    grade: Callable[[Task, dict[str, str]], bool],
    commit: Callable[[], None] = lambda: None,
    log: Callable[[str], None] = print,
) -> None:
    """Run every episode of a run folder that has not been scored yet."""
    config = json.loads((folder / "config.json").read_text())
    tasks = load(folder / "tasks.jsonl")
    session = time.strftime("%Y%m%d-%H%M%S")
    for name in config["variants"]:
        variant = VARIANTS[name]
        tools = [t for t in TOOLS if t["function"]["name"] not in variant.get("without", [])]
        temperature = variant.get("temperature", policy.SAMPLING["temperature"])
        out = folder / name
        out.mkdir(exist_ok=True)
        episodes = out / "episodes.jsonl"
        scored = {
            (r["task"], r["sample"]) for r in read_records(episodes) if r["solved"] is not None
        }
        jobs = [
            (task, sample)
            for sample in range(config["samples"])
            for task in tasks
            if (task.id, sample) not in scored
        ]
        if not jobs:
            continue
        if episodes.exists() and not episodes.read_bytes().endswith(b"\n"):
            with episodes.open("a") as file:
                file.write("\n")  # keep a cut-off line apart from the next record
        # One file per session, so a cut-off write cannot corrupt a later session.
        trajectories = out / f"trajectories-{session}.jsonl.gz"
        saved_at = time.time()

        def save(record: dict, trajectory: dict) -> None:
            nonlocal saved_at
            with episodes.open("a") as file:
                file.write(json.dumps(record) + "\n")
            with trajectories.open("ab") as file:
                file.write(gzip.compress((json.dumps(trajectory) + "\n").encode()))
            if time.time() - saved_at >= SAVE_EVERY:
                write_summary(folder, "running")
                commit()
                saved_at = time.time()

        log(f"{name}: {len(jobs)} episodes to run, {len(scored)} already scored")
        rollout(
            jobs,
            generate=lambda conversations, seeds: generate(conversations, seeds, tools, temperature),
            start=start,
            score=grade,
            on_done=save,
            pool=config["pool"],
            max_steps=config["max_steps"],
            seed=config["seed"],
            log=lambda line, name=name: log(f"{name}: {line}"),
        )
        write_summary(folder, "running")
        commit()


@app.function(
    image=image,
    cpu=CPU,
    memory=MEMORY,
    volumes={"/runs": runs},
    timeout=TIMEOUT,
    max_containers=1,
)
def run_rollouts(name: str, config: dict | None = None, tasks: str | None = None) -> dict:
    """Start the run `name` from `config` and `tasks`, or resume it if it exists."""
    runs.reload()
    folder = Path("/runs") / name
    if not (folder / "config.json").exists():
        if config is None or tasks is None:
            raise ValueError(f"no run called {name}")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "tasks.jsonl").write_text(tasks)
        (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        runs.commit()
    config = json.loads((folder / "config.json").read_text())

    ledger = Ledger(folder / "ledger.jsonl")
    sandboxes = modal.App.lookup(APP_NAME, create_if_missing=True)
    # Creating a sandbox from a Function has been refused for a couple of minutes
    # before, so check that it works before paying for a GPU.
    retry(lambda: World.create(sandboxes, {}, ledger=ledger).close(), attempts=7)

    model = policy.Policy(model=config["model"], revision=config["revision"])

    def generate(conversations, seeds, tools, temperature) -> list[dict]:
        return retry(
            lambda: model.generate.remote(
                conversations, tools, seeds,
                max_tokens=config["max_tokens"], temperature=temperature,
            )  # fmt: skip
        )

    state = "stopped"
    lock = threading.Lock()  # one commit at a time

    def commit() -> None:
        with lock:
            runs.commit()

    started = time.time()
    try:
        model.ready.remote()
        print(f"model ready after {time.time() - started:.0f}s", flush=True)
        run_variants(
            folder,
            generate,
            start=lambda task: World.create(sandboxes, task.files, SPEC, ledger),
            grade=lambda task, sources: score(sandboxes, task, sources, ledger),
            commit=commit,
            log=lambda line: print(line, flush=True),
        )
        state = "done"
    finally:
        # The GPU is charged for about as long as this Function waits on it.
        seconds = time.time() - started
        ledger.record("function", config["model"], seconds, policy.CPU, policy.MEMORY, policy.GPU)
        ledger.record("function", "controller", seconds, CPU, MEMORY)
        summary = write_summary(folder, state)
        commit()
    return summary
