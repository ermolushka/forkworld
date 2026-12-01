"""Modal Function entrypoint for single-GPU linear/tree GRPO training."""

import json
import threading
import time
from pathlib import Path

import modal

from forkworld.ledger import Ledger
from forkworld.rollout import retry
from forkworld.score import score
from forkworld.tasks import load
from forkworld.train.config import TrainConfig
from forkworld.train.grpo import LocalPolicyTrainer
from forkworld.train.loop import _costs, run_training_loop
from forkworld.world import APP_NAME as SANDBOX_APP, SandboxSpec, World, delete_snapshot

TRAIN_SPEC = SandboxSpec(timeout=3600, idle_timeout=1800)

APP_NAME = "forkworld-train"
FUNCTION = "train_arm"
VOLUME = "forkworld-runs"
CACHE_VOLUME = "forkworld-hf-cache"
GPU = "L40S"
CPU = 4.0
MEMORY = 32 * 1024  # MiB
TIMEOUT = 12 * 3600

app = modal.App(APP_NAME)
runs = modal.Volume.from_name(VOLUME, create_if_missing=True)
cache = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5",
        "transformers>=4.51,<5",
        "peft>=0.14",
        "accelerate>=1.3",
        "safetensors>=0.4",
        "modal==1.6.4",
    )
    .env(
        {
            "HF_HOME": "/cache/huggingface",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_python_source("forkworld")
)


@app.function(
    name=FUNCTION,
    image=image,
    gpu=GPU,
    cpu=CPU,
    memory=MEMORY,
    volumes={"/cache": cache, "/runs": runs},
    timeout=TIMEOUT,
    retries=modal.Retries(max_retries=3, initial_delay=10.0),
)
def train_arm(
    run_name: str,
    config_dict: dict | None = None,
    train_tasks_jsonl: str | None = None,
    eval_tasks_jsonl: str | None = None,
) -> dict:
    """Run or resume a single training arm on Modal, persisting state to `forkworld-runs`."""
    runs.reload()
    folder = Path("/runs") / run_name
    folder.mkdir(parents=True, exist_ok=True)

    cfg_path = folder / "config.json"
    if config_dict is not None and not cfg_path.exists():
        cfg_path.write_text(json.dumps(config_dict, indent=2) + "\n")
    if not cfg_path.exists():
        raise ValueError(f"no config.json found for run {run_name}")
    config = TrainConfig.from_dict(json.loads(cfg_path.read_text()))

    train_path = folder / "train_tasks.jsonl"
    eval_path = folder / "eval_tasks.jsonl"
    if train_tasks_jsonl is not None and not train_path.exists():
        train_path.write_text(train_tasks_jsonl)
    if eval_tasks_jsonl is not None and not eval_path.exists():
        eval_path.write_text(eval_tasks_jsonl)

    train_tasks = load(train_path)
    eval_tasks = load(eval_path) if eval_path.exists() else []
    runs.commit()

    ledger = Ledger(folder / "ledger.jsonl")
    sandboxes = modal.App.lookup(SANDBOX_APP, create_if_missing=True)
    retry(lambda: World.create(sandboxes, {}, ledger=ledger).close(), attempts=7)

    lock = threading.Lock()

    def commit() -> None:
        with lock:
            runs.commit()

    started = time.time()
    summary: dict = {}
    try:
        trainer = LocalPolicyTrainer(config)
        cache.commit()
        print(
            f"trainer ready ({config.model}, arm={config.arm}) after {time.time() - started:.0f}s",
            flush=True,
        )
        summary = run_training_loop(
            folder,
            config,
            train_tasks,
            eval_tasks,
            trainer,
            start=lambda task: World.create(sandboxes, task.files, TRAIN_SPEC, ledger),
            snapshot=lambda world, ttl: world.snapshot(ttl=ttl),
            fork=lambda snap: World.fork(sandboxes, snap, TRAIN_SPEC, ledger),
            grade=lambda task, sources: score(sandboxes, task, sources, ledger),
            remove_snapshot=delete_snapshot,
            commit=commit,
            log=lambda line: print(line, flush=True),
        )
    finally:
        seconds = time.time() - started
        ledger.record("function", config.model, seconds, CPU, MEMORY, gpu=GPU)
        summary_path = folder / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            summary["estimated_usd"] = _costs(folder / "ledger.jsonl")
            summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        commit()
    return summary
