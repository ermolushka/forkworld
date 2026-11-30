"""Data loading, event parsing, and diff computation for the Forkworld viewer."""

from __future__ import annotations

import difflib
import json
from pathlib import Path

from forkworld.tree import compute_tree_values, tree_metrics


def validate_segment(value: str) -> str:
    """Validate a single URL path segment against traversal or empty values."""
    if not value or value in {".", ".."} or "/" in value or "\\" in value or "\x00" in value:
        raise ValueError(f"invalid path segment: {value!r}")
    return value


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _unified_diff(before: dict[str, str], after: dict[str, str]) -> str:
    parts: list[str] = []
    for path in sorted(set(before) | set(after)):
        old = before.get(path, "")
        new = after.get(path, "")
        if old == new:
            continue
        diff = difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
        )
        parts.append("".join(diff))
    return "".join(parts)


def _is_tree_run_dir(run_dir: Path) -> bool:
    if not run_dir.is_dir():
        return False
    if (run_dir / "trees.jsonl").is_file():
        return True
    events_dir = run_dir / "events"
    return events_dir.is_dir() and any(events_dir.glob("*.jsonl"))


def list_runs(runs_dir: Path) -> list[dict]:
    """List tree runs in `runs_dir`, sorted newest-first by run_id."""
    if not runs_dir.is_dir():
        return []
    runs: list[dict] = []
    for run_dir in sorted(runs_dir.iterdir(), key=lambda p: p.name, reverse=True):
        if not _is_tree_run_dir(run_dir):
            continue
        summary = _read_json(run_dir / "summary.json") or {}
        config = _read_json(run_dir / "config.json") or summary.get("config") or {}
        results = summary.get("results") or {}
        events_dir = run_dir / "events"
        event_files = len(list(events_dir.glob("*.jsonl"))) if events_dir.is_dir() else 0
        runs.append(
            {
                "run_id": run_dir.name,
                "state": summary.get("state", "unknown"),
                "model": config.get("model"),
                "tasks": config.get("tasks"),
                "branch_at": config.get("branch_at", []),
                "branch_factor": config.get("branch_factor"),
                "step_budget": config.get("step_budget"),
                "max_steps": config.get("max_steps"),
                "trees_done": results.get("trees", event_files),
                "trees_with_solve": results.get("trees_with_solve"),
                "tree_solve_rate": results.get("tree_solve_rate"),
                "mixed_branch_points": results.get("mixed_branch_points"),
                "branch_points": results.get("branch_points"),
                "prefix_reuse": results.get("prefix_reuse"),
                "estimated_usd": summary.get("estimated_usd"),
            }
        )
    return runs


def load_events(run_dir: Path, tree_id: str) -> tuple[list[dict], bool]:
    """Load events for one tree from `events/{tree_id}.jsonl`, skipping truncated lines."""
    validate_segment(tree_id)
    path = run_dir / "events" / f"{tree_id}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"no event log for tree {tree_id}")
    events: list[dict] = []
    is_done = False
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        events.append(event)
        if event.get("type") == "tree_done":
            is_done = True
    return events, is_done


def _read_trees_jsonl(path: Path) -> dict[str, dict]:
    records: dict[str, dict] = {}
    if not path.is_file():
        return records
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        task_id = rec.get("task")
        if task_id:
            records[task_id] = rec
    return records


def _summarize_from_events(tree_id: str, events: list[dict], record: dict | None) -> dict:
    start_ev = next((e for e in events if e.get("type") == "tree_start"), {})
    done_ev = next((e for e in reversed(events) if e.get("type") == "tree_done"), None)
    nodes: dict[str, dict] = {}
    for ev in events:
        etype = ev.get("type")
        if etype == "node":
            nodes[ev["node_id"]] = dict(ev)
        elif etype == "node_update":
            nid = ev.get("node_id")
            if nid in nodes:
                for k, v in ev.items():
                    if k not in {"type", "tree_id", "node_id"}:
                        nodes[nid][k] = v

    metrics = (done_ev or {}).get("metrics") or (record or {}).get("metrics")
    if metrics is None:
        values, _ = compute_tree_values(nodes)
        metrics = tree_metrics(nodes, values, 0, 0)

    return {
        "tree_id": tree_id,
        "task": start_ev.get("task") or (record or {}).get("task") or tree_id,
        "package": start_ev.get("package") or (record or {}).get("package") or "",
        "bugs": start_ev.get("bugs") if "bugs" in start_ev else (record or {}).get("bugs", []),
        "status": "done" if (done_ev is not None or record is not None) else "running",
        "any_solved": bool(metrics.get("any_solved", False)),
        "leaves_solved": metrics.get("leaves_solved", 0),
        "leaves_scored": metrics.get("leaves_scored", 0),
        "branch_points": metrics.get("branch_points", 0),
        "mixed_branch_points": metrics.get("mixed_branch_points", 0),
        "steps_used": metrics.get("steps_used", 0),
        "steps_saved": metrics.get("steps_saved", 0),
        "prefix_reuse": metrics.get("prefix_reuse", 0.0),
        "event_count": len(events),
    }


def list_trees(run_dir: Path) -> list[dict]:
    """List all trees in `run_dir`, sorted by mixed branch points, solved, and tree_id."""
    records = _read_trees_jsonl(run_dir / "trees.jsonl")
    events_dir = run_dir / "events"
    seen: set[str] = set()
    trees: list[dict] = []

    if events_dir.is_dir():
        for ev_path in sorted(events_dir.glob("*.jsonl")):
            tree_id = ev_path.stem
            seen.add(tree_id)
            events, _ = load_events(run_dir, tree_id)
            trees.append(_summarize_from_events(tree_id, events, records.get(tree_id)))

    for tree_id, rec in records.items():
        if tree_id in seen:
            continue
        metrics = rec.get("metrics") or {}
        trees.append(
            {
                "tree_id": tree_id,
                "task": rec.get("task", tree_id),
                "package": rec.get("package", ""),
                "bugs": rec.get("bugs", []),
                "status": "done",
                "any_solved": bool(metrics.get("any_solved", False)),
                "leaves_solved": metrics.get("leaves_solved", 0),
                "leaves_scored": metrics.get("leaves_scored", 0),
                "branch_points": metrics.get("branch_points", 0),
                "mixed_branch_points": metrics.get("mixed_branch_points", 0),
                "steps_used": metrics.get("steps_used", 0),
                "steps_saved": metrics.get("steps_saved", 0),
                "prefix_reuse": metrics.get("prefix_reuse", 0.0),
                "event_count": 0,
            }
        )

    trees.sort(key=lambda t: (-t["mixed_branch_points"], -int(t["any_solved"]), t["tree_id"]))
    return trees


def load_task_files(run_dir: Path, task_id: str) -> dict[str, str] | None:
    """Load initial files for `task_id` from `tasks.jsonl`, or None if unavailable."""
    tasks_path = run_dir / "tasks.jsonl"
    if not tasks_path.is_file():
        return None
    for line in tasks_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("id") == task_id and isinstance(rec.get("files"), dict):
            return rec["files"]
    return None


def reconstruct_sources(events: list[dict], initial_files: dict[str, str]) -> dict[str, dict[str, str]]:
    """Replay `node` events to reconstruct workspace source files at each node."""
    sources: dict[str, dict[str, str]] = {}
    for ev in events:
        if ev.get("type") != "node":
            continue
        nid = ev["node_id"]
        parent_id = ev.get("parent_id")
        if parent_id is None:
            sources[nid] = dict(initial_files)
            continue
        updated = dict(sources.get(parent_id, initial_files))
        for call in ev.get("tool_calls") or []:
            name = call.get("name")
            args = call.get("arguments") or {}
            path = args.get("path")
            if not isinstance(path, str) or path not in updated:
                continue
            if name == "write_file" and isinstance(args.get("content"), str):
                updated[path] = args["content"]
            elif name == "edit_file":
                old = args.get("old")
                new = args.get("new")
                if (
                    isinstance(old, str)
                    and isinstance(new, str)
                    and old
                    and old != new
                    and updated[path].count(old) == 1
                ):
                    updated[path] = updated[path].replace(old, new)
        sources[nid] = updated
    return sources


def compute_node_diffs(
    events: list[dict],
    node_id: str,
    other_id: str | None = None,
    initial_files: dict[str, str] | None = None,
) -> dict:
    """Compute step diff, cumulative root diff, and sibling diff for `node_id`."""
    nodes: dict[str, dict] = {}
    children: dict[str, list[str]] = {}
    for ev in events:
        etype = ev.get("type")
        if etype == "node":
            nid = ev["node_id"]
            nodes[nid] = dict(ev)
            children.setdefault(nid, [])
            pid = ev.get("parent_id")
            if pid is not None:
                children.setdefault(pid, []).append(nid)
        elif etype == "node_update":
            nid = ev.get("node_id")
            if nid in nodes:
                for k, v in ev.items():
                    if k not in {"type", "tree_id", "node_id"}:
                        nodes[nid][k] = v

    if node_id not in nodes:
        raise KeyError(f"node not found: {node_id}")

    node = nodes[node_id]
    parent_id = node.get("parent_id")
    direct_siblings = [
        cid for cid in children.get(parent_id, []) if cid != node_id
    ] if parent_id is not None else []

    branch_siblings: list[str] = []
    if not direct_siblings:
        cur = parent_id
        child_on_path = node_id
        while cur is not None:
            kids = children.get(cur, [])
            if len(kids) >= 2:
                branch_siblings = [k for k in kids if k != child_on_path]
                break
            child_on_path = cur
            cur = nodes[cur].get("parent_id") if cur in nodes else None

    if other_id is not None and other_id not in nodes:
        other_id = None

    sources = reconstruct_sources(events, initial_files) if initial_files is not None else None
    from_root_diff = ""
    if sources is not None and initial_files is not None and node_id in sources:
        from_root_diff = _unified_diff(initial_files, sources[node_id])

    sibling_diff = ""
    if sources is not None and other_id is not None and other_id in sources and node_id in sources:
        sibling_diff = _unified_diff(sources[other_id], sources[node_id])

    return {
        "node_id": node_id,
        "parent_id": parent_id,
        "other_id": other_id,
        "direct_siblings": direct_siblings,
        "branch_siblings": branch_siblings,
        "step_diff": node.get("diff", ""),
        "from_root_diff": from_root_diff,
        "sibling_diff": sibling_diff,
        "other_step_diff": nodes[other_id].get("diff", "") if other_id else "",
    }
