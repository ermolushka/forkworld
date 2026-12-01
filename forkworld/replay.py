"""Shared trajectory, message reconstruction, and filesystem restoration helpers."""

from __future__ import annotations

import math

from forkworld.agent import NUDGE, SYSTEM, Call, execute, parse_tool_calls
from forkworld.tasks import Task

MUTATING_TOOLS = frozenset({"write_file", "edit_file", "bash"})


def rebuild_nodes(events: list[dict]) -> dict[str, dict]:
    """Rebuild node dicts from `node` and `node_update` events."""
    nodes: dict[str, dict] = {}
    for ev in events:
        etype = ev.get("type")
        if etype == "node":
            nid = ev.get("node_id")
            if isinstance(nid, str):
                nodes[nid] = dict(ev)
        elif etype == "node_update":
            nid = ev.get("node_id")
            if isinstance(nid, str) and nid in nodes:
                for k, v in ev.items():
                    if k not in {"type", "tree_id", "node_id"}:
                        nodes[nid][k] = v
    return nodes


def extract_path(events: list[dict], target_node_id: str) -> list[dict]:
    """Return `[n0, ..., target_node_id]` by walking `parent_id` from target to root."""
    nodes = rebuild_nodes(events)
    if target_node_id not in nodes:
        raise KeyError(f"node not found: {target_node_id}")

    path: list[dict] = []
    seen: set[str] = set()
    cur_id: str | None = target_node_id
    while cur_id is not None:
        if cur_id in seen:
            raise ValueError(f"cycle detected at node {cur_id}")
        if cur_id not in nodes:
            raise KeyError(f"missing ancestor node: {cur_id}")
        seen.add(cur_id)
        node = nodes[cur_id]
        path.append(node)
        cur_id = node.get("parent_id")

    path.reverse()
    return path


def init_messages(task: Task, system: str = SYSTEM) -> list[dict]:
    """Initial system + user prompt for a task, matching `tree.py`."""
    listing = "\n".join(sorted(task.files))
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Files in /workspace:\n{listing}\n\nFix the failing tests."},
    ]


def reconstruct_messages(
    task: Task,
    path: list[dict],
    system: str = SYSTEM,
) -> list[list[dict]]:
    """Return one `messages` conversation list per node in `path`."""
    if not path:
        return []

    messages = init_messages(task, system)
    result: list[list[dict]] = [list(messages)]

    for node in path[1:]:
        action = node.get("action")
        if action:
            messages.append({"role": "assistant", "content": action})
            calls, errors = parse_tool_calls(action)
            non_submit = [c for c in calls if c.name != "submit"]
            obs_text = node.get("observation")
            if non_submit:
                if len(non_submit) == 1 and isinstance(obs_text, str):
                    messages.append({"role": "tool", "content": obs_text})
                elif isinstance(obs_text, str) and obs_text:
                    lines = obs_text.split("\n")
                    if len(lines) == len(non_submit):
                        for line in lines:
                            messages.append({"role": "tool", "content": line})
                    else:
                        messages.append({"role": "tool", "content": obs_text})
                else:
                    for _ in non_submit:
                        messages.append({"role": "tool", "content": ""})
            if not any(c.name == "submit" for c in calls):
                for error in errors:
                    messages.append({"role": "user", "content": f"Invalid tool call: {error}"})
                if not calls and not errors:
                    messages.append({"role": "user", "content": NUDGE})
        result.append(list(messages))

    return result


def _calls_from_node(node: dict) -> list[Call]:
    action = node.get("action")
    if isinstance(action, str) and action:
        calls, _ = parse_tool_calls(action)
        if calls:
            return calls
    raw_calls = node.get("tool_calls") or []
    calls = []
    for item in raw_calls:
        name = item.get("name")
        args = item.get("arguments") or {}
        if isinstance(name, str) and isinstance(args, dict):
            calls.append(Call(name=name, arguments={str(k): str(v) for k, v in args.items()}))
    return calls


def apply_call_to_sources(
    sources: dict[str, str],
    call: Call,
    output: str,
) -> dict[str, str]:
    """Update in-memory source map after a `write_file` or `edit_file` call."""
    updated = dict(sources)
    if call.name == "write_file" and output.startswith("wrote "):
        path = call.arguments.get("path", "")
        if path in updated:
            updated[path] = call.arguments.get("content", "")
    elif call.name == "edit_file" and output.startswith("edited "):
        path = call.arguments.get("path", "")
        if path in updated:
            updated[path] = updated[path].replace(
                call.arguments.get("old", ""),
                call.arguments.get("new", ""),
            )
    return updated


def apply_step_to_world(
    world: object,
    node: dict,
    sources: dict[str, str],
    task: Task | None = None,
) -> dict[str, str]:
    """Replay state-mutating calls (`write_file`, `edit_file`, `bash`) from `node`."""
    updated = dict(sources)
    ran_bash = False
    for call in _calls_from_node(node):
        if call.name not in MUTATING_TOOLS:
            continue
        output = execute(world, call)
        if call.name in {"write_file", "edit_file"}:
            updated = apply_call_to_sources(updated, call, output)
        elif call.name == "bash":
            ran_bash = True

    if ran_bash and task is not None:
        for name in task.source_files:
            try:
                updated[name] = world.read_source(name)
            except Exception:
                pass
    return updated


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval `(low, high)` rounded to 4 decimals."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    low = max(0.0, round(center - half, 4))
    high = min(1.0, round(center + half, 4))
    return (low, high)
