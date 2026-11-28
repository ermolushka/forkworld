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
import time
from pathlib import Path

import modal

from forkworld import policy
from forkworld.agent import SYSTEM, TOOLS
from forkworld.ledger import Ledger
from forkworld.rollout import SPEC, rollout, summarize
from forkworld.score import score
from forkworld.tasks.smoke import TASKS
from forkworld.world import APP_NAME, World

NO_REPEAT = SYSTEM + (
    " After a test failure, read the source and change it with write_file before running"
    " the tests again. Never repeat a call you have already made unless a file has changed."
)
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


def run_config(model, config: str, args, sandbox_app, ledger: Ledger, path: Path) -> list[dict]:
    system, sampling = CONFIGS[config]

    def save(record: dict, _trajectory: dict) -> None:
        with path.open("a") as file:
            file.write(json.dumps(record) + "\n")

    return rollout(
        [(task, sample) for sample in range(args.samples) for task in TASKS[: args.tasks]],
        generate=lambda conversations, seeds: model.generate.remote(
            conversations, TOOLS, seeds, max_tokens=args.max_tokens, **sampling
        ),
        start=lambda task: World.create(sandbox_app, task.files, SPEC, ledger),
        score=lambda task, sources: score(sandbox_app, task, sources, ledger),
        on_done=save,
        pool=args.pool,
        max_steps=args.max_steps,
        system=system,
        seed=args.seed,
        log=lambda line: print(f"  {config}: {line}", flush=True),
    )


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

    with modal.enable_output():
        for name in args.models:
            with policy.app.run():
                model = policy.Policy(model=name, revision=policy.MODELS[name])
                gpu_start = time.time()
                try:
                    model.ready.remote()
                    print(f"{name}: model ready after {time.time() - gpu_start:.0f}s", flush=True)
                    for config in args.configs:
                        path = out / f"{name.split('/')[-1]}-{config}.jsonl"
                        records = run_config(model, config, args, sandbox_app, ledger, path)
                        result = summarize(records)
                        summary["models"].setdefault(name, {})[config] = result
                        (out / "summary.json").write_text(json.dumps(summary, indent=2))
                        print(json.dumps({config: result["solve_rate"]}), flush=True)
                finally:
                    seconds = time.time() - gpu_start
                    ledger.record("function", name, seconds, policy.CPU, policy.MEMORY, policy.GPU)
                    summary["estimated_usd"] = {k: round(v, 4) for k, v in ledger.totals.items()}
                    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"estimated cost ${ledger.total:.3f}; results in {out}")


if __name__ == "__main__":
    main()
