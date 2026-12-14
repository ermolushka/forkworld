"""Launch, monitor, resume, and download Modal training runs.

    uv run python scripts/train.py --preset smoke_tree --wait
    uv run python scripts/train.py --preset gate_c_both
    uv run python scripts/train.py --status NAME
    uv run python scripts/train.py --download NAME
    uv run python scripts/train.py --resume NAME
    uv run python scripts/train.py --stop NAME
"""

import argparse
import json
import time
from pathlib import Path

import modal
from modal.exception import NotFoundError, OutputExpiredError

from forkworld.train import modal_job
from forkworld.train.config import TrainConfig, preset_config

LOCAL = Path("runs/train")


def _deploy() -> modal.Function:
    with modal.enable_output():
        modal_job.app.deploy()
    return modal.Function.from_name(modal_job.APP_NAME, modal_job.FUNCTION)


def _spawn(
    function: modal.Function,
    name: str,
    config: TrainConfig | None = None,
    train_jsonl: str | None = None,
    eval_jsonl: str | None = None,
) -> modal.FunctionCall:
    call = function.spawn(
        name,
        config.to_dict() if config is not None else None,
        train_jsonl,
        eval_jsonl,
    )
    folder = LOCAL / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "call_id").write_text(call.object_id)
    print(f"started {name} (call_id={call.object_id}). It runs on Modal; you can close this machine.")
    print(f"  status:   uv run python scripts/train.py --status {name}")
    print(f"  download: uv run python scripts/train.py --download {name}")
    print(f"  logs:     uv run modal app logs {modal_job.APP_NAME}")
    return call


def call_of(name: str) -> modal.FunctionCall:
    path = LOCAL / name / "call_id"
    if not path.exists():
        raise SystemExit(f"no record of a training run called {name} on this machine")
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
    try:
        entries = list(volume.iterdir(name, recursive=True))
    except (NotFoundError, FileNotFoundError):
        return folder
    for entry in entries:
        if entry.type.name != "FILE":
            continue
        # Skip heavy checkpoint weight binaries unless requested; keep metrics/eval/summary/ledger.
        if "/checkpoint/" in entry.path or "/checkpoints/" in entry.path:
            continue
        target = LOCAL / entry.path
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
        state = state_of(call, 12 * 3600)
    print(f"{name}: {state}")
    folder = download(name)
    summary_path = folder / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        print(
            f"  arm={summary.get('arm')} steps={summary.get('completed_steps')}/{summary.get('num_steps')} "
            f"latest_eval={summary.get('latest_eval_solve_rate')} best_eval={summary.get('best_eval_solve_rate')}"
        )
        print(f"  estimated_usd={summary.get('estimated_usd')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch and manage Modal training runs")
    parser.add_argument(
        "--preset",
        choices=[
            "smoke_tree",
            "smoke_linear",
            "gate_c_tree",
            "gate_c_linear",
            "gate_c_both",
            "main_linear",
            "main_tree",
            "main_tree_undamped",
            "main_tree_hybrid",
            "main_both",
            "overfit_linear",
            "overfit_tree",
            "overfit_both",
            "overfit_rft",
        ],
    )
    parser.add_argument("--arm", choices=["linear", "tree"], default="tree")
    parser.add_argument("--name", help="Custom run name (default: timestamped)")
    parser.add_argument("--num-steps", type=int)
    parser.add_argument("--tasks-per-step", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tasks-dir", type=Path, default=Path("data/tasks"))
    parser.add_argument("--wait", action="store_true", help="Wait for completion and download results")
    parser.add_argument("--status", metavar="NAME")
    parser.add_argument("--download", metavar="NAME")
    parser.add_argument("--resume", metavar="NAME")
    parser.add_argument("--stop", metavar="NAME")
    args = parser.parse_args()

    if args.status:
        status(args.status, wait=args.wait)
        return
    if args.download:
        folder = download(args.download)
        print(f"downloaded logs/metrics to {folder}")
        return
    if args.stop:
        call_of(args.stop).cancel()
        print(f"stopped {args.stop}")
        return
    if args.resume:
        fn = _deploy()
        call = _spawn(fn, args.resume)
        if args.wait:
            status(args.resume, wait=True)
        else:
            _ = call
        return

    if args.preset in ("overfit_linear", "overfit_tree", "overfit_both", "overfit_rft"):
        overfit_jsonl = (args.tasks_dir / "overfit.jsonl").read_text()
        train_jsonl = overfit_jsonl
        eval_jsonl = overfit_jsonl
    else:
        train_jsonl = (args.tasks_dir / "train.jsonl").read_text()
        eval_path = args.tasks_dir / "heldout.jsonl"
        eval_jsonl = eval_path.read_text() if eval_path.exists() else None

    stamp = time.strftime("%Y%m%d-%H%M%S")
    fn = _deploy()

    if args.preset == "gate_c_both":
        linear_cfg = preset_config("gate_c_linear")
        tree_cfg = preset_config("gate_c_tree")
        _spawn(fn, f"{stamp}-gate-c-linear", linear_cfg, train_jsonl, eval_jsonl)
        _spawn(fn, f"{stamp}-gate-c-tree", tree_cfg, train_jsonl, eval_jsonl)
        return

    if args.preset == "main_both":
        linear_cfg = preset_config("main_linear")
        tree_cfg = preset_config("main_tree")
        _spawn(fn, f"{stamp}-main-linear", linear_cfg, train_jsonl, eval_jsonl)
        _spawn(fn, f"{stamp}-main-tree", tree_cfg, train_jsonl, eval_jsonl)
        return

    if args.preset == "overfit_both":
        linear_cfg = preset_config("overfit_linear")
        tree_cfg = preset_config("overfit_tree")
        _spawn(fn, f"{stamp}-overfit-linear", linear_cfg, train_jsonl, eval_jsonl)
        _spawn(fn, f"{stamp}-overfit-tree", tree_cfg, train_jsonl, eval_jsonl)
        return

    if args.preset:
        cfg = preset_config(args.preset)
        run_name = args.name or f"{stamp}-{args.preset.replace('_', '-')}"
    else:
        kwargs: dict = {"arm": args.arm, "seed": args.seed}
        if args.num_steps is not None:
            kwargs["num_steps"] = args.num_steps
        if args.tasks_per_step is not None:
            kwargs["tasks_per_step"] = args.tasks_per_step
        cfg = TrainConfig(**kwargs)
        run_name = args.name or f"{stamp}-{args.arm}"

    _spawn(fn, run_name, cfg, train_jsonl, eval_jsonl)
    if args.wait:
        status(run_name, wait=True)


if __name__ == "__main__":
    main()
