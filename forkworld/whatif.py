"""What-if fork execution: branch from any node with a user hint or edited action."""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from modal.exception import SandboxFilesystemError

from forkworld.agent import MAX_STEPS, NUDGE, SYSTEM, execute, parse_tool_calls
from forkworld.replay import (
    apply_call_to_sources,
    apply_step_to_world,
    extract_path,
    rebuild_nodes,
    reconstruct_messages,
)
from forkworld.rollout import retry
from forkworld.tasks import Task
from forkworld.tree import _unified_diff, node_seed


@dataclass(frozen=True)
class WhatIfConfig:
    mode: str = "hint"  # "hint" | "edit_action"
    hint: str = ""
    action: str = ""
    samples: int = 2
    max_steps: int = MAX_STEPS
    pool: int = 24
    snapshot_ttl: int = 3600

    def __post_init__(self) -> None:
        if self.mode not in {"hint", "edit_action"}:
            raise ValueError(f"invalid what-if mode: {self.mode!r}")
        if self.samples < 1:
            raise ValueError(f"samples must be >= 1, got {self.samples}")


@dataclass
class _WhatIfBranch:
    node_id: str
    depth: int
    world: object
    messages: list[dict]
    sources: dict[str, str]
    done: str | None = None
    collected_sources: dict[str, str] | None = None
    leaf_node_id: str | None = None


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


def run_whatif_fork(
    task: Task,
    events: list[dict],
    target_node_id: str,
    fork_id: str,
    generate: Callable[[list[list[dict]], list[int]], list[dict]],
    start: Callable[[Task], object],
    snapshot: Callable[[object, int], object],
    fork: Callable[[object], object],
    score: Callable[[Task, dict[str, str]], bool],
    delete_snapshot: Callable[[object], None] | None = None,
    on_event: Callable[[dict], None] | None = None,
    *,
    config: WhatIfConfig = WhatIfConfig(),
    system: str = SYSTEM,
    seed: int = 0,
    log: Callable[[str], None] = lambda _line: None,
) -> dict:
    """Fork from a node in an existing tree with a hint or edited action."""
    all_nodes = rebuild_nodes(events)
    if target_node_id not in all_nodes:
        raise KeyError(f"node not found: {target_node_id}")

    target_node = all_nodes[target_node_id]
    if config.mode == "edit_action" and target_node.get("parent_id") is not None:
        fork_from_node_id = str(target_node["parent_id"])
    else:
        fork_from_node_id = target_node_id

    path = extract_path(events, fork_from_node_id)
    msgs_at = reconstruct_messages(task, path, system)
    base_messages = list(msgs_at[-1])
    base_depth = int(path[-1].get("depth", len(path) - 1))
    effective_max_steps = max(config.max_steps, base_depth + 6)

    next_idx = 0

    def alloc_id() -> str:
        nonlocal next_idx
        nid = f"{fork_id}_n{next_idx}"
        next_idx += 1
        return nid

    def emit(event: dict) -> None:
        if on_event is not None:
            on_event(event)

    all_worlds: list[object] = []
    snapshots: list[object] = []
    snapshots_created = 0
    snapshots_deleted = 0
    steps_used = 0
    errors: list[str] = []

    def close_world(world: object) -> None:
        try:
            world.close()
        except Exception as error:
            errors.append(f"close error: {type(error).__name__}: {error}")

    emit(
        {
            "type": "whatif_start",
            "fork_id": fork_id,
            "task": task.id,
            "mode": config.mode,
            "target_node_id": target_node_id,
            "fork_from_node_id": fork_from_node_id,
            "hint": config.hint,
            "action": config.action,
            "samples": config.samples,
            "t": time.time(),
        }
    )

    def apply_reply_text(
        branch: _WhatIfBranch,
        reply_text: str,
        tokens: int = 0,
        extra_fields: dict | None = None,
    ) -> None:
        nonlocal steps_used
        steps_used += 1
        child_id = alloc_id()
        messages = list(branch.messages)
        sources = dict(branch.sources)
        messages.append({"role": "assistant", "content": reply_text})

        calls, call_errors = parse_tool_calls(reply_text)
        errors.extend(call_errors)
        observations: list[str] = []
        submitted = False

        try:
            for call in calls:
                if call.name == "submit":
                    submitted = True
                    observations.append("submitted")
                    break
                output = execute(branch.world, call)
                observations.append(output)
                sources = apply_call_to_sources(sources, call, output)
                messages.append({"role": "tool", "content": output})
            if not submitted:
                for err in call_errors:
                    msg = f"Invalid tool call: {err}"
                    observations.append(msg)
                    messages.append({"role": "user", "content": msg})
                if not calls and not call_errors:
                    errors.append("no tool call")
                    observations.append(NUDGE)
                    messages.append({"role": "user", "content": NUDGE})
        except Exception as error:
            branch.done = "sandbox error"
            err_msg = f"sandbox error: {type(error).__name__}: {error}"
            errors.append(err_msg)
            observations.append(err_msg)

        obs_text = "\n".join(observations)
        diff_text = _unified_diff(branch.sources, sources)
        node = {
            "type": "node",
            "node_id": child_id,
            "parent_id": branch.node_id,
            "depth": branch.depth + 1,
            "action": reply_text,
            "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in calls],
            "observation": obs_text,
            "observation_summary": " ".join(obs_text.split())[:200],
            "diff": diff_text,
            "status": "running",
            "reward": None,
            "solved": None,
            "snapshot_id": None,
            "tokens": tokens,
            "whatif_id": fork_id,
            "t": time.time(),
        }
        if extra_fields:
            node.update(extra_fields)
        emit(node)

        branch.node_id = child_id
        branch.depth += 1
        branch.messages = messages
        branch.sources = sources
        if branch.done is None:
            if submitted:
                branch.done = "submitted"
            elif branch.depth >= effective_max_steps:
                branch.done = "step limit"

    finished: list[_WhatIfBranch] = []

    try:
        restored = retry(lambda: start(task))
        all_worlds.append(restored)
        sources = {k: task.files[k] for k in task.source_files if k in task.files}
        for node in path[1:]:
            sources = apply_step_to_world(restored, node, sources, task=task)

        active: list[_WhatIfBranch] = []
        if config.mode == "hint":
            hint_text = config.hint.strip()
            if hint_text:
                base_messages.append({"role": "user", "content": f"Hint: {hint_text}"})
            branch0 = _WhatIfBranch(
                node_id=fork_from_node_id,
                depth=base_depth,
                world=restored,
                messages=list(base_messages),
                sources=dict(sources),
            )
            active.append(branch0)
            if config.samples > 1:
                snap = retry(lambda: snapshot(restored, config.snapshot_ttl))
                snapshots.append(snap)
                snapshots_created += 1
                for _ in range(config.samples - 1):
                    w = retry(lambda s=snap: fork(s))
                    all_worlds.append(w)
                    active.append(
                        _WhatIfBranch(
                            node_id=fork_from_node_id,
                            depth=base_depth,
                            world=w,
                            messages=list(base_messages),
                            sources=dict(sources),
                        )
                    )
        else:
            branch0 = _WhatIfBranch(
                node_id=fork_from_node_id,
                depth=base_depth,
                world=restored,
                messages=list(base_messages),
                sources=dict(sources),
            )
            apply_reply_text(
                branch0,
                config.action,
                tokens=0,
                extra_fields={"whatif_mode": "edit_action"},
            )
            if branch0.done is not None:
                if branch0.done != "sandbox error":
                    branch0.collected_sources = _collect_sources(task, branch0.world, errors)
                close_world(branch0.world)
                branch0.leaf_node_id = branch0.node_id
                finished.append(branch0)
            else:
                active.append(branch0)
                if config.samples > 1:
                    snap = retry(lambda: snapshot(restored, config.snapshot_ttl))
                    snapshots.append(snap)
                    snapshots_created += 1
                    for _ in range(config.samples - 1):
                        w = retry(lambda s=snap: fork(s))
                        all_worlds.append(w)
                        active.append(
                            _WhatIfBranch(
                                node_id=branch0.node_id,
                                depth=branch0.depth,
                                world=w,
                                messages=list(branch0.messages),
                                sources=dict(branch0.sources),
                            )
                        )

        with ThreadPoolExecutor(max(config.pool, 1)) as workers:
            while active:
                next_active: list[_WhatIfBranch] = []
                for offset in range(0, len(active), max(config.pool, 1)):
                    chunk = active[offset : offset + max(config.pool, 1)]
                    convs = [b.messages for b in chunk]
                    seeds = [
                        node_seed(seed, task.id, f"{fork_id}:idx{i}:d{b.depth}")
                        for i, b in enumerate(chunk)
                    ]
                    replies = generate(convs, seeds)
                    if len(replies) != len(chunk):
                        raise RuntimeError(f"{len(replies)} replies for {len(chunk)} conversations")

                    def step_branch(b: _WhatIfBranch, reply: dict) -> None:
                        if reply["finish"] == "context_overflow":
                            b.done = "context overflow"
                            b.collected_sources = _collect_sources(task, b.world, errors)
                            close_world(b.world)
                            b.leaf_node_id = b.node_id
                            return
                        apply_reply_text(b, reply["text"], tokens=reply.get("output_tokens", 0))
                        if b.done is not None:
                            if b.done != "sandbox error":
                                b.collected_sources = _collect_sources(task, b.world, errors)
                            close_world(b.world)
                            b.leaf_node_id = b.node_id

                    list(workers.map(step_branch, chunk, replies))
                    for b in chunk:
                        if b.done is not None:
                            finished.append(b)
                        else:
                            next_active.append(b)
                active = next_active

            def grade_branch(b: _WhatIfBranch) -> bool:
                solved: bool | None = None
                if b.collected_sources is not None:
                    try:
                        solved = bool(retry(lambda s=b.collected_sources: score(task, s)))
                    except Exception as error:
                        errors.append(f"scoring error: {type(error).__name__}: {error}")
                reward = 1.0 if solved is True else (0.0 if solved is False else None)
                status = "success" if solved is True else ("failed" if solved is False else "error")
                emit(
                    {
                        "type": "node_update",
                        "node_id": b.leaf_node_id or b.node_id,
                        "whatif_id": fork_id,
                        "status": status,
                        "done": b.done,
                        "reward": reward,
                        "solved": solved,
                        "t": time.time(),
                    }
                )
                return bool(solved is True)

            solved_flags = list(workers.map(grade_branch, finished))
    finally:
        for w in all_worlds:
            close_world(w)
        if delete_snapshot is not None:
            for snap in snapshots:
                try:
                    delete_snapshot(snap)
                    snapshots_deleted += 1
                except Exception as error:
                    errors.append(f"snapshot delete error: {type(error).__name__}: {error}")

    leaves_scored = len(finished)
    leaves_solved = sum(1 for x in solved_flags if x) if finished else 0
    summary = {
        "fork_id": fork_id,
        "task": task.id,
        "mode": config.mode,
        "target_node_id": target_node_id,
        "fork_from_node_id": fork_from_node_id,
        "leaves_scored": leaves_scored,
        "leaves_solved": leaves_solved,
        "any_solved": leaves_solved > 0,
        "steps_used": steps_used,
        "snapshots_created": snapshots_created,
        "snapshots_deleted": snapshots_deleted,
        "errors": errors,
    }
    emit({"type": "whatif_done", **summary, "t": time.time()})
    log(f"whatif {fork_id}: {leaves_solved}/{leaves_scored} solved, {steps_used} steps")
    return summary
