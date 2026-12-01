"""Success curve estimation: probe anchor depths and bisect the collapse point."""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

from modal.exception import SandboxFilesystemError

from forkworld.agent import MAX_STEPS, NUDGE, SYSTEM, execute, parse_tool_calls
from forkworld.replay import (
    apply_call_to_sources,
    apply_step_to_world,
    extract_path,
    reconstruct_messages,
    wilson_interval,
)
from forkworld.rollout import retry
from forkworld.tasks import Task
from forkworld.tree import node_seed


@dataclass(frozen=True)
class CurveConfig:
    rollouts_per_step: int = 4
    anchors: int = 4
    bisect_rounds: int = 2
    max_steps: int = MAX_STEPS
    pool: int = 24
    snapshot_ttl: int = 3600
    min_drop: float = 0.05


def anchor_depths(length: int, anchors: int) -> list[int]:
    """Return sorted unique anchor depths in `[0, length - 1]`."""
    if length <= 0 or anchors <= 1:
        return [0]
    if length <= anchors:
        return list(range(length))
    return sorted({round(i * (length - 1) / (anchors - 1)) for i in range(anchors)})


def pick_bisect_step(points: dict[int, dict], min_drop: float = 0.05) -> int | None:
    """Pick the midpoint of the adjacent probed interval with the largest drop."""
    ds = sorted(points)
    best_key: tuple[float, int, int] | None = None
    best_mid: int | None = None

    for d_lo, d_hi in zip(ds, ds[1:]):
        if d_hi - d_lo <= 1:
            continue
        drop = points[d_lo]["rate"] - points[d_hi]["rate"]
        key = (drop, d_hi - d_lo, -d_lo)
        if best_key is None or key > best_key:
            best_key = key
            best_mid = (d_lo + d_hi) // 2

    if best_key is None or best_key[0] < min_drop:
        return None
    return best_mid


def detect_collapse(points: dict[int, dict], path: list[dict]) -> dict | None:
    """Return the adjacent interval with the largest positive drop in success rate."""
    ds = sorted(points)
    best_drop = 0.0
    best_pair: tuple[int, int] | None = None

    for d_lo, d_hi in zip(ds, ds[1:]):
        drop = points[d_lo]["rate"] - points[d_hi]["rate"]
        if drop > best_drop:
            best_drop = drop
            best_pair = (d_lo, d_hi)

    if best_pair is None or best_drop <= 0.0:
        return None

    d_lo, d_hi = best_pair
    from_nid = path[d_lo]["node_id"] if 0 <= d_lo < len(path) else None
    to_nid = path[d_hi]["node_id"] if 0 <= d_hi < len(path) else None
    return {
        "from_depth": d_lo,
        "to_depth": d_hi,
        "from_node_id": from_nid,
        "to_node_id": to_nid,
        "from_rate": points[d_lo]["rate"],
        "to_rate": points[d_hi]["rate"],
        "drop": round(best_drop, 4),
    }


@dataclass
class _ProbeBranch:
    probe_depth: int
    rollout_idx: int
    depth: int
    world: object
    messages: list[dict]
    sources: dict[str, str]
    done: str | None = None
    collected_sources: dict[str, str] | None = None


def _collect_sources(task: Task, world: object, errors: list[str]) -> dict[str, str] | None:
    sources: dict[str, str] = {}
    for name in task.source_files:
        try:
            sources[name] = world.read_source(name)
        except (SandboxFilesystemError, UnicodeDecodeError) as error:
            errors.append(f"could not read {name}: {type(error).__name__}")
        except Exception as error:
            errors.append(f"sandbox error: {type(error).__name__}: {error}")
            return None
    return sources


def run_success_curve(
    task: Task,
    events: list[dict],
    leaf_id: str,
    generate: Callable[[list[list[dict]], list[int]], list[dict]],
    start: Callable[[Task], object],
    snapshot: Callable[[object, int], object],
    fork: Callable[[object], object],
    score: Callable[[Task, dict[str, str]], bool],
    delete_snapshot: Callable[[object], None] | None = None,
    on_event: Callable[[dict], None] | None = None,
    *,
    config: CurveConfig = CurveConfig(),
    system: str = SYSTEM,
    seed: int = 0,
    log: Callable[[str], None] = lambda _line: None,
) -> dict:
    """Estimate `p(success | prefix at step d)` via anchor probing and bisection."""
    path = extract_path(events, leaf_id)
    max_depth = len(path) - 1
    msgs_at = reconstruct_messages(task, path, system)
    path_node_ids = [n["node_id"] for n in path]

    all_worlds: list[object] = []
    snapshots: dict[int, object] = {}
    snapshots_created = 0
    snapshots_deleted = 0
    steps_used = 0
    errors: list[str] = []
    points: dict[int, dict] = {}
    sources_at: dict[int, dict[str, str]] = {
        0: {k: task.files[k] for k in task.source_files if k in task.files}
    }

    def emit(event: dict) -> None:
        if on_event is not None:
            on_event(event)

    def close_world(world: object) -> None:
        try:
            world.close()
        except Exception as error:
            errors.append(f"close error: {type(error).__name__}: {error}")

    emit(
        {
            "type": "curve_start",
            "task": task.id,
            "leaf_id": leaf_id,
            "path_node_ids": path_node_ids,
            "max_depth": max_depth,
            "config": asdict(config),
            "t": time.time(),
        }
    )

    if max_depth > 0 and path[-1].get("solved") is not None:
        solved_val = 1 if path[-1]["solved"] else 0
        ci_low, ci_high = wilson_interval(solved_val, 1)
        pt = {
            "depth": max_depth,
            "node_id": path[-1]["node_id"],
            "source": "leaf",
            "solved": solved_val,
            "total": 1,
            "rate": float(solved_val),
            "ci_low": ci_low,
            "ci_high": ci_high,
        }
        points[max_depth] = pt
        emit({"type": "curve_point", **pt, "t": time.time()})

    raw_anchors = anchor_depths(max_depth + 1, config.anchors)
    probe_anchors = [d for d in raw_anchors if d not in points]
    if not probe_anchors and 0 not in points:
        probe_anchors = [0]

    def eval_depths(depths_to_probe: list[int], workers: ThreadPoolExecutor) -> None:
        nonlocal steps_used
        if not depths_to_probe:
            return

        def make_branch(args: tuple[int, int]) -> _ProbeBranch | None:
            d, r_idx = args
            try:
                w = retry(lambda s=snapshots[d]: fork(s))
                all_worlds.append(w)
            except Exception as error:
                errors.append(f"fork error at d={d}: {type(error).__name__}: {error}")
                return None
            return _ProbeBranch(
                probe_depth=d,
                rollout_idx=r_idx,
                depth=d,
                world=w,
                messages=list(msgs_at[d]),
                sources=dict(sources_at[d]),
            )

        jobs = [(d, r) for d in depths_to_probe for r in range(config.rollouts_per_step)]
        active: list[_ProbeBranch] = [b for b in workers.map(make_branch, jobs) if b is not None]
        finished: list[_ProbeBranch] = []

        while active:
            step_branches = [b for b in active if b.depth < config.max_steps]
            at_limit = [b for b in active if b.depth >= config.max_steps]
            for b in at_limit:
                b.done = "step limit"
                b.collected_sources = _collect_sources(task, b.world, errors)
                close_world(b.world)
                finished.append(b)

            if not step_branches:
                break

            next_active: list[_ProbeBranch] = []
            for offset in range(0, len(step_branches), max(config.pool, 1)):
                chunk = step_branches[offset : offset + max(config.pool, 1)]
                convs = [b.messages for b in chunk]
                seeds = [
                    node_seed(seed, task.id, f"curve:d{b.probe_depth}:r{b.rollout_idx}:s{b.depth}")
                    for b in chunk
                ]
                replies = generate(convs, seeds)
                if len(replies) != len(chunk):
                    raise RuntimeError(f"{len(replies)} replies for {len(chunk)} conversations")
                steps_used += len(chunk)

                def step_one(b: _ProbeBranch, reply: dict) -> None:
                    if reply["finish"] == "context_overflow":
                        b.done = "context overflow"
                        b.collected_sources = _collect_sources(task, b.world, errors)
                        close_world(b.world)
                        return

                    messages = list(b.messages)
                    sources = dict(b.sources)
                    messages.append({"role": "assistant", "content": reply["text"]})
                    calls, call_errors = parse_tool_calls(reply["text"])
                    errors.extend(call_errors)
                    submitted = False

                    try:
                        for call in calls:
                            if call.name == "submit":
                                submitted = True
                                break
                            output = execute(b.world, call)
                            sources = apply_call_to_sources(sources, call, output)
                            messages.append({"role": "tool", "content": output})
                        if not submitted:
                            for err in call_errors:
                                messages.append({"role": "user", "content": f"Invalid tool call: {err}"})
                            if not calls and not call_errors:
                                messages.append({"role": "user", "content": NUDGE})
                    except Exception as error:
                        b.done = "sandbox error"
                        errors.append(f"sandbox error: {type(error).__name__}: {error}")

                    b.depth += 1
                    b.messages = messages
                    b.sources = sources
                    if b.done is None:
                        if submitted:
                            b.done = "submitted"
                        elif b.depth >= config.max_steps:
                            b.done = "step limit"

                    if b.done is not None:
                        if b.done != "sandbox error":
                            b.collected_sources = _collect_sources(task, b.world, errors)
                        close_world(b.world)

                list(workers.map(step_one, chunk, replies))
                for b in chunk:
                    if b.done is not None:
                        finished.append(b)
                    else:
                        next_active.append(b)
            active = next_active

        def grade_one(b: _ProbeBranch) -> tuple[int, bool]:
            if b.collected_sources is None:
                return (b.probe_depth, False)
            try:
                ok = bool(retry(lambda s=b.collected_sources: score(task, s)))
            except Exception as error:
                errors.append(f"scoring error: {type(error).__name__}: {error}")
                ok = False
            return (b.probe_depth, ok)

        outcomes: dict[int, list[bool]] = {d: [] for d in depths_to_probe}
        for d, ok in workers.map(grade_one, finished):
            outcomes[d].append(ok)

        for d in depths_to_probe:
            res = outcomes[d]
            total = len(res)
            solved_cnt = sum(1 for x in res if x)
            rate = round(solved_cnt / total, 4) if total > 0 else 0.0
            ci_low, ci_high = wilson_interval(solved_cnt, total)
            pt = {
                "depth": d,
                "node_id": path[d]["node_id"],
                "source": "probe",
                "solved": solved_cnt,
                "total": total,
                "rate": rate,
                "ci_low": ci_low,
                "ci_high": ci_high,
            }
            points[d] = pt
            emit({"type": "curve_point", **pt, "t": time.time()})
            log(f"curve d={d} ({path[d]['node_id']}): {solved_cnt}/{total} ({rate:.1%})")

    try:
        max_anchor = max(probe_anchors) if probe_anchors else 0
        replay_world = retry(lambda: start(task))
        all_worlds.append(replay_world)
        try:
            cur_sources = dict(sources_at[0])
            for d in range(max_anchor + 1):
                if d > 0:
                    cur_sources = apply_step_to_world(replay_world, path[d], cur_sources, task=task)
                    sources_at[d] = dict(cur_sources)
                if d in probe_anchors:
                    snapshots[d] = retry(lambda: snapshot(replay_world, config.snapshot_ttl))
                    snapshots_created += 1
        finally:
            close_world(replay_world)

        with ThreadPoolExecutor(max(config.pool, 1)) as workers:
            eval_depths(probe_anchors, workers)

            for _ in range(config.bisect_rounds):
                d_mid = pick_bisect_step(points, config.min_drop)
                if d_mid is None or d_mid in points:
                    break

                candidates = [d for d in snapshots if d < d_mid]
                if candidates:
                    d_lo = max(candidates)
                    helper = retry(lambda s=snapshots[d_lo]: fork(s))
                else:
                    d_lo = 0
                    helper = retry(lambda: start(task))
                all_worlds.append(helper)
                try:
                    cur_sources = dict(sources_at[d_lo])
                    for d in range(d_lo + 1, d_mid + 1):
                        cur_sources = apply_step_to_world(helper, path[d], cur_sources, task=task)
                        sources_at[d] = dict(cur_sources)
                    snapshots[d_mid] = retry(lambda: snapshot(helper, config.snapshot_ttl))
                    snapshots_created += 1
                finally:
                    close_world(helper)

                eval_depths([d_mid], workers)
    finally:
        for w in all_worlds:
            close_world(w)
        if delete_snapshot is not None:
            for snap in snapshots.values():
                try:
                    delete_snapshot(snap)
                    snapshots_deleted += 1
                except Exception as error:
                    errors.append(f"snapshot delete error: {type(error).__name__}: {error}")

    collapse = detect_collapse(points, path)
    sorted_points = [points[d] for d in sorted(points)]
    metrics = {
        "points_probed": len(sorted_points),
        "steps_used": steps_used,
        "snapshots_created": snapshots_created,
        "snapshots_deleted": snapshots_deleted,
        "errors": errors,
    }
    emit(
        {
            "type": "curve_done",
            "task": task.id,
            "leaf_id": leaf_id,
            "points": sorted_points,
            "collapse": collapse,
            "metrics": metrics,
            "t": time.time(),
        }
    )
    return {
        "task": task.id,
        "leaf_id": leaf_id,
        "path_node_ids": path_node_ids,
        "points": sorted_points,
        "collapse": collapse,
        "metrics": metrics,
    }
