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
from forkworld.agent import MAX_STEPS, TOOLS
from forkworld.curve import CurveConfig, run_success_curve
from forkworld.ledger import Ledger
from forkworld.rollout import SPEC, retry, rollout, summarize
from forkworld.score import score
from forkworld.tasks import Task, load
from forkworld.tree import TreeConfig, run_trees, summarize_trees
from forkworld.whatif import WhatIfConfig, run_whatif_fork
from forkworld.world import APP_NAME, World, delete_snapshot

# name -> what differs from the defaults
VARIANTS: dict[str, dict] = {
    "default": {},
    "no-edit": {"without": ["edit_file"]},
    "t1.0": {"temperature": 1.0},
    "t0.7": {"temperature": 0.7},
}

FUNCTION = "run_rollouts"
TREE_FUNCTION = "run_trees"
CURVE_FUNCTION = "run_curve"
WHATIF_FUNCTION = "run_whatif"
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
    nonpreemptible=True,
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


def read_tree_records(path: Path) -> list[dict]:
    """The latest record of each completed tree."""
    latest = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            latest[record["task"]] = record
    return list(latest.values())


def write_tree_summary(folder: Path, state: str) -> dict:
    config = json.loads((folder / "config.json").read_text())
    records = read_tree_records(folder / "trees.jsonl")
    summary = {
        "state": state,
        "config": config,
        "results": summarize_trees(records) if records else {},
        "estimated_usd": costs(folder / "ledger.jsonl"),
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_tree_jobs(
    folder: Path,
    generate: Callable[..., list[dict]],  # conversations, seeds, tools, temperature
    start: Callable[[Task], object],
    snapshot: Callable[[object, int], object],
    fork: Callable[[object], object],
    grade: Callable[[Task, dict[str, str]], bool],
    remove_snapshot: Callable[[object], None] | None = None,
    commit: Callable[[], None] = lambda: None,
    log: Callable[[str], None] = print,
) -> None:
    """Run every tree in a run folder that has not completed yet."""
    config = json.loads((folder / "config.json").read_text())
    tasks = load(folder / "tasks.jsonl")
    session = time.strftime("%Y%m%d-%H%M%S")

    trees_path = folder / "trees.jsonl"
    done_tasks = {r["task"] for r in read_tree_records(trees_path) if r.get("metrics", {}).get("leaves_scored", 0) > 0}
    remaining = [t for t in tasks if t.id not in done_tasks]
    if not remaining:
        return

    if trees_path.exists() and not trees_path.read_bytes().endswith(b"\n"):
        with trees_path.open("a") as file:
            file.write("\n")

    events_dir = folder / "events"
    events_dir.mkdir(exist_ok=True)
    trajectories = folder / f"trajectories-{session}.jsonl.gz"
    snapshots_log = folder / "snapshots.jsonl"
    temperature = config.get("sampling", {}).get("temperature", policy.SAMPLING["temperature"])
    tree_cfg = TreeConfig(
        branch_at=tuple(config["branch_at"]),
        branch_factor=config["branch_factor"],
        max_steps=config["max_steps"],
        step_budget=config["step_budget"],
        pool=config["pool"],
        keep_snapshots=config.get("keep_snapshots", False),
    )
    saved_at = time.time()

    def on_event(tree_id: str, event: dict) -> None:
        safe_id = tree_id.replace("/", "__")
        with (events_dir / f"{safe_id}.jsonl").open("a") as file:
            file.write(json.dumps(event) + "\n")
        if event.get("type") == "node_update" and "snapshot_id" in event:
            with snapshots_log.open("a") as file:
                file.write(
                    json.dumps(
                        {
                            "tree_id": tree_id,
                            "node_id": event["node_id"],
                            "snapshot_id": event["snapshot_id"],
                            "t": event["t"],
                        }
                    )
                    + "\n"
                )

    def on_tree_done(record: dict, trajectory: dict) -> None:
        nonlocal saved_at
        with trees_path.open("a") as file:
            file.write(json.dumps(record) + "\n")
        with trajectories.open("ab") as file:
            file.write(gzip.compress((json.dumps(trajectory) + "\n").encode()))
        if time.time() - saved_at >= SAVE_EVERY:
            write_tree_summary(folder, "running")
            commit()
            saved_at = time.time()

    log(f"trees: {len(remaining)} tasks to run, {len(done_tasks)} already done")
    run_trees(
        remaining,
        generate=lambda conversations, seeds: generate(conversations, seeds, TOOLS, temperature),
        start=start,
        snapshot=snapshot,
        fork=fork,
        score=grade,
        delete_snapshot=remove_snapshot,
        on_event=on_event,
        on_tree_done=on_tree_done,
        config=tree_cfg,
        seed=config["seed"],
        log=log,
    )
    write_tree_summary(folder, "running")
    commit()


@app.function(
    name=TREE_FUNCTION,
    image=image,
    cpu=CPU,
    memory=MEMORY,
    volumes={"/runs": runs},
    timeout=TIMEOUT,
    max_containers=1,
    nonpreemptible=True,
)
def run_trees_modal(name: str, config: dict | None = None, tasks: str | None = None) -> dict:
    """Start the tree run `name` from `config` and `tasks`, or resume it if it exists."""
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
    lock = threading.Lock()

    def commit() -> None:
        with lock:
            runs.commit()

    started = time.time()
    try:
        model.ready.remote()
        print(f"model ready after {time.time() - started:.0f}s", flush=True)
        run_tree_jobs(
            folder,
            generate,
            start=lambda task: World.create(sandboxes, task.files, SPEC, ledger),
            snapshot=lambda world, ttl: world.snapshot(ttl=ttl),
            fork=lambda snap: World.fork(sandboxes, snap, SPEC, ledger),
            grade=lambda task, sources: score(sandboxes, task, sources, ledger),
            remove_snapshot=delete_snapshot,
            commit=commit,
            log=lambda line: print(line, flush=True),
        )
        state = "done"
    finally:
        seconds = time.time() - started
        ledger.record("function", config["model"], seconds, policy.CPU, policy.MEMORY, policy.GPU)
        ledger.record("function", "controller", seconds, CPU, MEMORY)
        summary = write_tree_summary(folder, state)
        commit()
    return summary


def _load_task_by_id(folder: Path, task_id: str) -> Task:
    tasks = load(folder / "tasks.jsonl")
    for task in tasks:
        if task.id == task_id:
            return task
    raise ValueError(f"task {task_id!r} not found in {folder / 'tasks.jsonl'}")


def _load_tree_events(folder: Path, tree_id: str) -> list[dict]:
    safe_id = tree_id.replace("/", "__")
    path = folder / "events" / f"{safe_id}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"no event log for tree {tree_id!r}")
    events: list[dict] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def run_curve_job(
    folder: Path,
    tree_id: str,
    leaf_id: str,
    curve_id: str,
    options: dict | None,
    generate: Callable[..., list[dict]],
    start: Callable[[Task], object],
    snapshot: Callable[[object, int], object],
    fork: Callable[[object], object],
    grade: Callable[[Task, dict[str, str]], bool],
    remove_snapshot: Callable[[object], None] | None = None,
    commit: Callable[[], None] = lambda: None,
    log: Callable[[str], None] = print,
) -> dict:
    """Compute a success curve for `(tree_id, leaf_id)` and persist events + summary."""
    config = json.loads((folder / "config.json").read_text())
    events = _load_tree_events(folder, tree_id)
    start_ev = next((e for e in events if e.get("type") == "tree_start"), {})
    task_id = start_ev.get("task") or tree_id
    task = _load_task_by_id(folder, task_id)

    opts = options or {}
    curve_cfg = CurveConfig(
        rollouts_per_step=int(opts.get("rollouts_per_step", 4)),
        anchors=int(opts.get("anchors", 4)),
        bisect_rounds=int(opts.get("bisect_rounds", 2)),
        max_steps=int(opts.get("max_steps", config.get("max_steps", MAX_STEPS))),
        pool=int(opts.get("pool", config.get("pool", 24))),
        min_drop=float(opts.get("min_drop", 0.05)),
    )
    temperature = config.get("sampling", {}).get("temperature", policy.SAMPLING["temperature"])
    seed = int(opts.get("seed", config.get("seed", 0)))

    curves_dir = folder / "curves"
    curves_dir.mkdir(exist_ok=True)
    jsonl_path = curves_dir / f"{curve_id}.jsonl"
    json_path = curves_dir / f"{curve_id}.json"

    event_lock = threading.Lock()
    last_commit = 0.0

    def on_event(event: dict) -> None:
        nonlocal last_commit
        payload = {"curve_id": curve_id, "tree_id": tree_id, **event}
        with event_lock:
            with jsonl_path.open("a") as file:
                file.write(json.dumps(payload) + "\n")
            now = time.time()
            if event.get("type") in {"curve_point", "curve_done"} or now - last_commit >= 2.0:
                commit()
                last_commit = now

    try:
        result = run_success_curve(
            task,
            events,
            leaf_id,
            generate=lambda convs, seeds: generate(convs, seeds, TOOLS, temperature),
            start=start,
            snapshot=snapshot,
            fork=fork,
            score=grade,
            delete_snapshot=remove_snapshot,
            on_event=on_event,
            config=curve_cfg,
            seed=seed,
            log=log,
        )
        record = {"curve_id": curve_id, "tree_id": tree_id, "status": "done", **result}
        json_path.write_text(json.dumps(record, indent=2) + "\n")
        commit()
        return record
    except Exception as error:
        err_ev = {
            "type": "curve_error",
            "curve_id": curve_id,
            "tree_id": tree_id,
            "error": f"{type(error).__name__}: {error}",
            "t": time.time(),
        }
        with event_lock:
            with jsonl_path.open("a") as file:
                file.write(json.dumps(err_ev) + "\n")
        commit()
        raise


def run_whatif_job(
    folder: Path,
    tree_id: str,
    node_id: str,
    fork_id: str,
    options: dict | None,
    generate: Callable[..., list[dict]],
    start: Callable[[Task], object],
    snapshot: Callable[[object, int], object],
    fork: Callable[[object], object],
    grade: Callable[[Task, dict[str, str]], bool],
    remove_snapshot: Callable[[object], None] | None = None,
    commit: Callable[[], None] = lambda: None,
    log: Callable[[str], None] = print,
) -> dict:
    """Execute a what-if fork from `(tree_id, node_id)` and persist events."""
    config = json.loads((folder / "config.json").read_text())
    events = _load_tree_events(folder, tree_id)
    start_ev = next((e for e in events if e.get("type") == "tree_start"), {})
    task_id = start_ev.get("task") or tree_id
    task = _load_task_by_id(folder, task_id)

    opts = options or {}
    whatif_cfg = WhatIfConfig(
        mode=str(opts.get("mode", "hint")),
        hint=str(opts.get("hint", "")),
        action=str(opts.get("action", "")),
        samples=int(opts.get("samples", 2)),
        max_steps=int(opts.get("max_steps", config.get("max_steps", MAX_STEPS))),
        pool=int(opts.get("pool", config.get("pool", 24))),
    )
    temperature = config.get("sampling", {}).get("temperature", policy.SAMPLING["temperature"])
    seed = int(opts.get("seed", config.get("seed", 0)))

    safe_tree_id = tree_id.replace("/", "__")
    whatif_dir = folder / "whatif" / safe_tree_id
    whatif_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = whatif_dir / f"{fork_id}.jsonl"

    event_lock = threading.Lock()
    last_commit = 0.0

    def on_event(event: dict) -> None:
        nonlocal last_commit
        payload = {"tree_id": tree_id, "fork_id": fork_id, **event}
        with event_lock:
            with jsonl_path.open("a") as file:
                file.write(json.dumps(payload) + "\n")
            now = time.time()
            if event.get("type") == "whatif_done" or now - last_commit >= 2.0:
                commit()
                last_commit = now

    try:
        result = run_whatif_fork(
            task,
            events,
            node_id,
            fork_id,
            generate=lambda convs, seeds: generate(convs, seeds, TOOLS, temperature),
            start=start,
            snapshot=snapshot,
            fork=fork,
            score=grade,
            delete_snapshot=remove_snapshot,
            on_event=on_event,
            config=whatif_cfg,
            seed=seed,
            log=log,
        )
        commit()
        return result
    except Exception as error:
        err_ev = {
            "type": "whatif_error",
            "tree_id": tree_id,
            "fork_id": fork_id,
            "error": f"{type(error).__name__}: {error}",
            "t": time.time(),
        }
        with event_lock:
            with jsonl_path.open("a") as file:
                file.write(json.dumps(err_ev) + "\n")
        commit()
        raise


def _modal_runner_context(folder: Path):
    config = json.loads((folder / "config.json").read_text())
    ledger = Ledger(folder / "ledger.jsonl")
    sandboxes = modal.App.lookup(APP_NAME, create_if_missing=True)
    retry(lambda: World.create(sandboxes, {}, ledger=ledger).close(), attempts=7)
    model = policy.Policy(model=config["model"], revision=config["revision"])

    def generate(conversations, seeds, tools, temperature) -> list[dict]:
        return retry(
            lambda: model.generate.remote(
                conversations, tools, seeds,
                max_tokens=config["max_tokens"], temperature=temperature,
            )  # fmt: skip
        )

    return config, ledger, sandboxes, model, generate


@app.function(
    name=CURVE_FUNCTION,
    image=image,
    cpu=CPU,
    memory=MEMORY,
    volumes={"/runs": runs},
    timeout=900,
)
def run_curve_modal(
    run_id: str,
    tree_id: str,
    leaf_id: str,
    curve_id: str,
    options: dict | None = None,
) -> dict:
    """Run a success curve on Modal for `(run_id, tree_id, leaf_id)`."""
    runs.reload()
    folder = Path("/runs") / run_id
    config, ledger, sandboxes, model, generate = _modal_runner_context(folder)
    lock = threading.Lock()

    def commit() -> None:
        with lock:
            runs.commit()

    started = time.time()
    try:
        model.ready.remote()
        return run_curve_job(
            folder,
            tree_id,
            leaf_id,
            curve_id,
            options,
            generate=generate,
            start=lambda task: World.create(sandboxes, task.files, SPEC, ledger),
            snapshot=lambda world, ttl: world.snapshot(ttl=ttl),
            fork=lambda snap: World.fork(sandboxes, snap, SPEC, ledger),
            grade=lambda task, sources: score(sandboxes, task, sources, ledger),
            remove_snapshot=delete_snapshot,
            commit=commit,
            log=lambda line: print(line, flush=True),
        )
    finally:
        seconds = time.time() - started
        ledger.record("function", config["model"], seconds, policy.CPU, policy.MEMORY, policy.GPU)
        ledger.record("function", "controller", seconds, CPU, MEMORY)
        commit()


@app.function(
    name=WHATIF_FUNCTION,
    image=image,
    cpu=CPU,
    memory=MEMORY,
    volumes={"/runs": runs},
    timeout=900,
)
def run_whatif_modal(
    run_id: str,
    tree_id: str,
    node_id: str,
    fork_id: str,
    options: dict | None = None,
) -> dict:
    """Run a what-if fork on Modal for `(run_id, tree_id, node_id)`."""
    runs.reload()
    folder = Path("/runs") / run_id
    config, ledger, sandboxes, model, generate = _modal_runner_context(folder)
    lock = threading.Lock()

    def commit() -> None:
        with lock:
            runs.commit()

    started = time.time()
    try:
        model.ready.remote()
        return run_whatif_job(
            folder,
            tree_id,
            node_id,
            fork_id,
            options,
            generate=generate,
            start=lambda task: World.create(sandboxes, task.files, SPEC, ledger),
            snapshot=lambda world, ttl: world.snapshot(ttl=ttl),
            fork=lambda snap: World.fork(sandboxes, snap, SPEC, ledger),
            grade=lambda task, sources: score(sandboxes, task, sources, ledger),
            remove_snapshot=delete_snapshot,
            commit=commit,
            log=lambda line: print(line, flush=True),
        )
    finally:
        seconds = time.time() - started
        ledger.record("function", config["model"], seconds, policy.CPU, policy.MEMORY, policy.GPU)
        ledger.record("function", "controller", seconds, CPU, MEMORY)
        commit()
