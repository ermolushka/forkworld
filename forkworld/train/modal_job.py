"""Modal Function entrypoint for single-GPU linear/tree GRPO training."""

import json
import threading
import time
from pathlib import Path

import modal

from forkworld.agent import TOOLS
from forkworld.ledger import Ledger
from forkworld.rollout import retry, rollout
from forkworld.score import score
from forkworld.tasks import load
from forkworld.train.config import TrainConfig
from forkworld.train.grpo import LocalPolicyTrainer
from forkworld.train.loop import _append_jsonl, _costs, run_training_loop, summarize_eval
from forkworld.world import APP_NAME as SANDBOX_APP, SandboxSpec, World, delete_snapshot

TRAIN_SPEC = SandboxSpec(timeout=3600, idle_timeout=1800)

APP_NAME = "forkworld-train"
FUNCTION = "train_arm"
EVAL_FUNCTION = "eval_checkpoint"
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


@app.function(
    name=EVAL_FUNCTION,
    image=image,
    gpu=GPU,
    cpu=CPU,
    memory=MEMORY,
    volumes={"/cache": cache, "/runs": runs},
    timeout=4 * 3600,
    retries=modal.Retries(max_retries=2, initial_delay=10.0),
)
def eval_checkpoint(
    eval_name: str,
    eval_tasks_jsonl: str,
    checkpoint_subpath: str | None = None,
    model: str = "Qwen/Qwen3-1.7B",
    revision: str = "",
    samples: int = 1,
    temperature: float = 0.0,
    max_tokens: int = 512,
    max_steps: int = 15,
    pool: int = 24,
    seed: int = 0,
) -> dict:
    """Evaluate a base model or saved LoRA checkpoint on Modal, persisting results to `forkworld-runs`."""
    runs.reload()
    folder = Path("/runs/evals") / eval_name
    folder.mkdir(parents=True, exist_ok=True)

    cfg = TrainConfig(
        arm="linear",
        model=model,
        revision=revision,
        max_tokens=max_tokens,
        max_steps=max_steps,
        pool=pool,
        seed=seed,
        eval_temperature=temperature,
        eval_samples=samples,
    )
    (folder / "config.json").write_text(
        json.dumps(
            {
                "eval_name": eval_name,
                "checkpoint_subpath": checkpoint_subpath,
                "model": cfg.model,
                "revision": cfg.revision,
                "samples": samples,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "max_steps": max_steps,
                "pool": pool,
                "seed": seed,
            },
            indent=2,
        )
        + "\n"
    )
    eval_path = folder / "eval_tasks.jsonl"
    if not eval_path.exists():
        eval_path.write_text(eval_tasks_jsonl)
    tasks = load(eval_path)
    runs.commit()

    ledger = Ledger(folder / "ledger.jsonl")
    sandboxes = modal.App.lookup(SANDBOX_APP, create_if_missing=True)
    retry(lambda: World.create(sandboxes, {}, ledger=ledger).close(), attempts=7)

    lock = threading.Lock()
    records_path = folder / "records.jsonl"
    if records_path.exists():
        records_path.unlink()

    def commit() -> None:
        with lock:
            runs.commit()

    started = time.time()
    records: list[dict] = []
    summary: dict = {}
    try:
        trainer = LocalPolicyTrainer(cfg)
        cache.commit()
        if checkpoint_subpath:
            ckpt_dir = Path("/runs") / checkpoint_subpath
            adapter_file = ckpt_dir / "adapter" / "adapter_model.safetensors"
            if not adapter_file.exists():
                raise FileNotFoundError(f"checkpoint adapter not found: {adapter_file}")
            trainer.load_checkpoint(ckpt_dir)
            print(f"loaded checkpoint {checkpoint_subpath}", flush=True)

        jobs = [(task, s) for task in tasks for s in range(samples)]

        def on_done(rec: dict, _traj: dict) -> None:
            with lock:
                records.append(rec)
                _append_jsonl(records_path, rec)
                if len(records) % 20 == 0:
                    runs.commit()

        rollout(
            jobs,
            generate=lambda convs, seeds: trainer.generate(
                convs,
                TOOLS,
                seeds,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=cfg.top_p,
                top_k=cfg.top_k,
            ),
            start=lambda task: World.create(sandboxes, task.files, TRAIN_SPEC, ledger),
            score=lambda task, sources: score(sandboxes, task, sources, ledger),
            on_done=on_done,
            pool=pool,
            max_steps=max_steps,
            seed=seed,
            log=lambda line: print(line, flush=True),
        )
    finally:
        seconds = time.time() - started
        ledger.record("function", cfg.model, seconds, CPU, MEMORY, gpu=GPU)
        summary = summarize_eval(
            records,
            checkpoint=checkpoint_subpath,
            elapsed_s=seconds,
            estimated_usd=_costs(folder / "ledger.jsonl"),
        )
        (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        commit()
    return summary
