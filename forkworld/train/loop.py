"""Arm-agnostic training, evaluation, and checkpointing loop."""

import json
import random
import time
from collections.abc import Callable
from pathlib import Path

from forkworld.agent import TOOLS
from forkworld.rollout import rollout, summarize
from forkworld.tasks import Task
from forkworld.tree import TreeConfig, run_trees, summarize_trees
from forkworld.train.advantages import advantage_stats, linear_advantages, tree_advantages
from forkworld.train.config import TrainConfig


def sample_task_batch(
    tasks: list[Task],
    step: int,
    batch_size: int,
    seed: int,
) -> list[Task]:
    """Deterministically sample `batch_size` tasks for `step`, shuffling per epoch."""
    if not tasks:
        return []
    n = len(tasks)
    take = min(batch_size, n)
    start_idx = step * take
    epoch = start_idx // n
    offset = start_idx % n

    def shuffled_epoch(ep: int) -> list[Task]:
        copy = list(tasks)
        random.Random(seed + ep * 1009).shuffle(copy)
        return copy

    pool = shuffled_epoch(epoch)
    batch = pool[offset : offset + take]
    if len(batch) < take:
        batch.extend(shuffled_epoch(epoch + 1)[: take - len(batch)])
    return batch


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _append_jsonl(path: Path, row: dict) -> None:
    with path.open("a") as file:
        file.write(json.dumps(row) + "\n")


def _costs(path: Path) -> dict[str, float]:
    totals: dict[str, float] = {}
    for entry in _read_jsonl(path):
        kind = entry.get("kind", "unknown")
        totals[kind] = round(totals.get(kind, 0.0) + float(entry.get("usd", 0.0)), 4)
    return totals


def _run_eval(
    step_label: int,
    eval_tasks: list[Task],
    config: TrainConfig,
    trainer,
    start: Callable[[Task], object],
    grade: Callable[[Task, dict[str, str]], bool],
    log: Callable[[str], None],
) -> dict:
    subset = eval_tasks[: config.eval_tasks]
    jobs = [(task, s) for task in subset for s in range(config.eval_samples)]
    t0 = time.time()
    records = rollout(
        jobs,
        generate=lambda convs, seeds: trainer.generate(
            convs,
            TOOLS,
            seeds,
            max_tokens=config.max_tokens,
            temperature=config.eval_temperature,
            top_p=config.top_p,
            top_k=config.top_k,
        ),
        start=start,
        score=grade,
        pool=config.pool,
        max_steps=config.max_steps,
        seed=config.seed + 100_000 + step_label,
        log=log,
    )
    summary = summarize(records)
    return {
        "step": step_label,
        "solve_rate": summary["solve_rate"],
        "solved": summary["solved"],
        "episodes": summary["episodes"],
        "unscored": summary["unscored"],
        "tasks": summary["tasks"],
        "tasks_mixed": len(summary["tasks_mixed"]),
        "turns": summary["turns"],
        "elapsed_s": round(time.time() - t0, 1),
        "t": time.time(),
    }


def summarize_eval(
    records: list[dict],
    *,
    checkpoint: str | None,
    elapsed_s: float,
    estimated_usd: dict,
) -> dict:
    """Summarize standalone checkpoint evaluation records."""
    summary = summarize(records)
    scored = [r for r in records if r.get("solved") is not None]
    solved_turns = [r["turns"] for r in scored if r.get("solved")]
    all_turns = [r["turns"] for r in records if "turns" in r]
    tasks_solved_any = summary["tasks_all_solved"] + len(summary["tasks_mixed"])
    return {
        **summary,
        "checkpoint": checkpoint,
        "pass_at_k": round(tasks_solved_any / max(summary["tasks"], 1), 3),
        "mean_turns_solved": round(sum(solved_turns) / len(solved_turns), 2) if solved_turns else None,
        "mean_turns_all": round(sum(all_turns) / len(all_turns), 2) if all_turns else None,
        "elapsed_s": round(elapsed_s, 1),
        "estimated_usd": estimated_usd,
    }


def _write_summary(folder: Path, state: str, config: TrainConfig) -> dict:
    metrics = _read_jsonl(folder / "metrics.jsonl")
    evals = _read_jsonl(folder / "eval.jsonl")
    latest_step = metrics[-1]["step"] + 1 if metrics else 0
    best_eval = max((e["solve_rate"] for e in evals), default=None)
    latest_eval = evals[-1]["solve_rate"] if evals else None
    summary = {
        "state": state,
        "arm": config.arm,
        "completed_steps": latest_step,
        "num_steps": config.num_steps,
        "config": config.to_dict(),
        "latest_eval_solve_rate": latest_eval,
        "best_eval_solve_rate": best_eval,
        "evals": evals,
        "latest_metrics": metrics[-1] if metrics else None,
        "estimated_usd": _costs(folder / "ledger.jsonl"),
        "updated_at": time.time(),
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_training_loop(
    folder: Path,
    config: TrainConfig,
    train_tasks: list[Task],
    eval_tasks: list[Task],
    trainer,
    start: Callable[[Task], object],
    snapshot: Callable[[object, int], object],
    fork: Callable[[object], object],
    grade: Callable[[Task, dict[str, str]], bool],
    remove_snapshot: Callable[[object], None] | None = None,
    commit: Callable[[], None] = lambda: None,
    log: Callable[[str], None] = print,
) -> dict:
    """Run linear or tree GRPO training with periodic held-out eval and checkpoint resume."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(config.to_dict(), indent=2) + "\n")

    ckpt_dir = folder / "checkpoint"
    state_path = ckpt_dir / "state.json"
    metrics_path = folder / "metrics.jsonl"
    eval_path = folder / "eval.jsonl"

    start_step = 0
    if state_path.exists():
        state = json.loads(state_path.read_text())
        trainer.load_checkpoint(ckpt_dir)
        start_step = int(state["step"]) + 1
        log(f"resumed {config.arm} from step {start_step}")

    existing_evals = {e["step"] for e in _read_jsonl(eval_path)}
    if eval_tasks and config.eval_every > 0 and start_step == 0 and 0 not in existing_evals:
        log("running base eval (step 0)...")
        eval_row = _run_eval(0, eval_tasks, config, trainer, start, grade, log)
        _append_jsonl(eval_path, eval_row)
        log(f"eval step 0: solve_rate={eval_row['solve_rate']:.1%} ({eval_row['solved']}/{eval_row['episodes']})")
        _write_summary(folder, "running", config)
        commit()

    def generate_fn(convs: list[list[dict]], seeds: list[int]) -> list[dict]:
        return trainer.generate(
            convs,
            TOOLS,
            seeds,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
            top_k=config.top_k,
        )

    for step in range(start_step, config.num_steps):
        step_t0 = time.time()
        batch_tasks = sample_task_batch(train_tasks, step, config.tasks_per_step, config.seed)

        rollout_t0 = time.time()
        if config.arm == "linear":
            jobs = [(task, s) for task in batch_tasks for s in range(config.samples_per_task)]
            records: list[dict] = []
            trajs: list[dict] = []
            rollout(
                jobs,
                generate=generate_fn,
                start=start,
                score=grade,
                on_done=lambda rec, traj: (records.append(rec), trajs.append(traj)),
                pool=config.pool,
                max_steps=config.max_steps,
                seed=config.seed + step * 1000,
                log=log,
            )
            samples = linear_advantages(records, trajs, positive_only=config.positive_only)
            rollout_summary = summarize(records)
            rollout_stats = {
                "solve_rate": rollout_summary["solve_rate"],
                "solved": rollout_summary["solved"],
                "episodes": rollout_summary["episodes"],
                "tasks_mixed": len(rollout_summary["tasks_mixed"]),
                "steps_used": rollout_summary["turns"],
            }
        else:
            tree_records: list[dict] = []
            tree_trajs: list[dict] = []
            tree_cfg = TreeConfig(
                branch_at=config.branch_at,
                branch_factor=config.branch_factor,
                max_steps=config.max_steps,
                step_budget=config.step_budget,
                pool=config.pool,
                keep_snapshots=False,
            )
            run_trees(
                batch_tasks,
                generate=generate_fn,
                start=start,
                snapshot=snapshot,
                fork=fork,
                score=grade,
                delete_snapshot=remove_snapshot,
                on_tree_done=lambda rec, traj: (tree_records.append(rec), tree_trajs.append(traj)),
                config=tree_cfg,
                seed=config.seed + step * 1000,
                log=log,
            )
            samples = tree_advantages(
                tree_records,
                tree_trajs,
                positive_only=config.positive_only,
                global_adv_weight=config.global_adv_weight,
            )
            tree_summary = summarize_trees(tree_records)
            rollout_stats = {
                "tree_solve_rate": tree_summary["tree_solve_rate"],
                "leaf_solve_rate": tree_summary["leaf_solve_rate"],
                "leaves_solved": tree_summary["leaves_solved"],
                "leaves_scored": tree_summary["leaves_scored"],
                "mixed_branch_points": tree_summary["mixed_branch_points"],
                "mixed_branch_rate": tree_summary["mixed_branch_rate"],
                "steps_used": tree_summary["steps_used"],
                "prefix_reuse": tree_summary["prefix_reuse"],
            }
        rollout_s = round(time.time() - rollout_t0, 1)

        adv_info = advantage_stats(samples)
        update_t0 = time.time()
        update_metrics = trainer.update(samples, seed=config.seed + step)
        update_s = round(time.time() - update_t0, 1)

        step_row = {
            "step": step,
            "arm": config.arm,
            "rollout": rollout_stats,
            "advantages": adv_info,
            "update": update_metrics,
            "rollout_s": rollout_s,
            "update_s": update_s,
            "step_s": round(time.time() - step_t0, 1),
            "t": time.time(),
        }
        _append_jsonl(metrics_path, step_row)
        log(
            f"step {step + 1}/{config.num_steps} [{config.arm}] "
            f"samples={adv_info['num_samples']} tokens={adv_info['num_tokens']} "
            f"loss={update_metrics.get('total_loss', 0.0):.4f} "
            f"kl={update_metrics.get('kl', 0.0):.4f} "
            f"({rollout_s}s rollout, {update_s}s update)"
        )

        is_last = step == config.num_steps - 1
        should_ckpt = is_last or (
            config.checkpoint_every > 0 and (step + 1) % config.checkpoint_every == 0
        )
        if should_ckpt:
            trainer.save_checkpoint(ckpt_dir)
            state_path.write_text(
                json.dumps({"step": step, "arm": config.arm, "updated_at": time.time()}) + "\n"
            )

        should_eval = eval_tasks and (
            is_last or (config.eval_every > 0 and (step + 1) % config.eval_every == 0)
        )
        if should_eval:
            eval_row = _run_eval(step + 1, eval_tasks, config, trainer, start, grade, log)
            _append_jsonl(eval_path, eval_row)
            log(
                f"eval step {step + 1}: solve_rate={eval_row['solve_rate']:.1%} "
                f"({eval_row['solved']}/{eval_row['episodes']})"
            )
            milestone_dir = folder / "checkpoints" / f"step-{step + 1:04d}"
            trainer.save_checkpoint(milestone_dir)

        _write_summary(folder, "done" if is_last else "running", config)
        commit()

    return _write_summary(folder, "done", config)
