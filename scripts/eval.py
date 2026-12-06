"""Launch, monitor, and download remote Modal checkpoint evaluations.

    uv run python scripts/eval.py --compare-gate-c
    uv run python scripts/eval.py --checkpoint 20261203-122138-gate-c-tree/checkpoint
    uv run python scripts/eval.py --status NAME
    uv run python scripts/eval.py --download NAME
    uv run python scripts/eval.py --stop NAME
"""

import argparse
import json
import time
from pathlib import Path

import modal
from modal.exception import NotFoundError, OutputExpiredError

from forkworld.train import modal_job

LOCAL = Path("runs/evals")


def _deploy() -> modal.Function:
    with modal.enable_output():
        modal_job.app.deploy()
    return modal.Function.from_name(modal_job.APP_NAME, modal_job.EVAL_FUNCTION)


def _spawn(
    function: modal.Function,
    name: str,
    eval_tasks_jsonl: str,
    *,
    checkpoint_subpath: str | None = None,
    samples: int = 1,
    temperature: float = 0.0,
    max_tokens: int = 512,
    seed: int = 0,
) -> modal.FunctionCall:
    call = function.spawn(
        eval_name=name,
        eval_tasks_jsonl=eval_tasks_jsonl,
        checkpoint_subpath=checkpoint_subpath,
        samples=samples,
        temperature=temperature,
        max_tokens=max_tokens,
        seed=seed,
    )
    folder = LOCAL / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "call_id").write_text(call.object_id)
    print(f"started {name} (call_id={call.object_id}). It runs on Modal; you can close this machine.")
    print(f"  status:   uv run python scripts/eval.py --status {name}")
    print(f"  download: uv run python scripts/eval.py --download {name}")
    print(f"  logs:     uv run modal app logs {modal_job.APP_NAME}")
    return call


def call_of(name: str) -> modal.FunctionCall:
    path = LOCAL / name / "call_id"
    if not path.exists():
        raise SystemExit(f"no record of an eval run called {name} on this machine")
    return modal.FunctionCall.from_id(path.read_text().strip())


def state_of(call: modal.FunctionCall, wait: float = 0) -> str:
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
    volume = modal.Volume.from_name(modal_job.VOLUME)
    folder = LOCAL / name
    remote_prefix = f"evals/{name}"
    try:
        entries = list(volume.iterdir(remote_prefix, recursive=True))
    except (NotFoundError, FileNotFoundError):
        return folder
    for entry in entries:
        if entry.type.name != "FILE":
            continue
        rel = entry.path[len("evals/") :] if entry.path.startswith("evals/") else entry.path
        target = LOCAL / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as file:
            for chunk in volume.read_file(entry.path):
                file.write(chunk)
    return folder


def status(name: str, wait: bool = False) -> None:
    call = call_of(name)
    state = state_of(call, 0)
    if state == "running" and wait:
        print(f"{name}: running; waiting...")
        state = state_of(call, 4 * 3600)
    print(f"{name}: {state}")
    folder = download(name)
    summary_path = folder / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        print(
            f"  checkpoint={summary.get('checkpoint') or 'base'} "
            f"solve_rate={summary.get('solve_rate')} ({summary.get('solved')}/{summary.get('episodes')}) "
            f"pass_at_k={summary.get('pass_at_k')} mean_turns_solved={summary.get('mean_turns_solved')}"
        )
        print(f"  estimated_usd={summary.get('estimated_usd')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch and manage Modal checkpoint evaluations")
    parser.add_argument("--name", help="Custom eval run name (default: timestamped)")
    parser.add_argument(
        "--checkpoint",
        help="Relative checkpoint path on forkworld-runs volume (omit for base model)",
    )
    parser.add_argument("--tasks", type=Path, default=Path("data/tasks/heldout.jsonl"))
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--compare-gate-c",
        action="store_true",
        help="Evaluate base, Dec 3 gate-c-linear, and Dec 3 gate-c-tree on heldout.jsonl",
    )
    parser.add_argument("--wait", action="store_true", help="Wait for completion and download results")
    parser.add_argument("--status", metavar="NAME")
    parser.add_argument("--download", metavar="NAME")
    parser.add_argument("--stop", metavar="NAME")
    args = parser.parse_args()

    if args.status:
        status(args.status, wait=args.wait)
        return
    if args.download:
        folder = download(args.download)
        print(f"downloaded eval results to {folder}")
        return
    if args.stop:
        call_of(args.stop).cancel()
        print(f"stopped {args.stop}")
        return

    eval_tasks_jsonl = args.tasks.read_text()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    fn = _deploy()

    if args.compare_gate_c:
        targets = [
            (f"{stamp}-eval-base", None),
            (f"{stamp}-eval-gate-c-linear", "20261203-122138-gate-c-linear/checkpoint"),
            (f"{stamp}-eval-gate-c-tree", "20261203-122138-gate-c-tree/checkpoint"),
        ]
        for run_name, ckpt in targets:
            _spawn(
                fn,
                run_name,
                eval_tasks_jsonl,
                checkpoint_subpath=ckpt,
                samples=args.samples,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                seed=args.seed,
            )
        return

    run_name = args.name or f"{stamp}-eval-{'ckpt' if args.checkpoint else 'base'}"
    _spawn(
        fn,
        run_name,
        eval_tasks_jsonl,
        checkpoint_subpath=args.checkpoint,
        samples=args.samples,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )
    if args.wait:
        status(run_name, wait=True)


if __name__ == "__main__":
    main()
