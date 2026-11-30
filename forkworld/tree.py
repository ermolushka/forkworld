"""Tree rollouts: fork worlds at chosen steps, track events, and assign sibling advantage.

Like `rollout.py`, the caller supplies the model, world lifecycle, and scorer as
functions, so the entire tree loop runs in unit tests without Modal.
"""

import difflib
import hashlib
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Lock

from modal.exception import SandboxFilesystemError

from forkworld.agent import MAX_STEPS, NUDGE, SYSTEM, Call, execute, parse_tool_calls
from forkworld.rollout import TOKEN_KEYS, retry
from forkworld.tasks import Task

SUMMARY_LIMIT = 200


@dataclass(frozen=True)
class TreeConfig:
    branch_at: tuple[int, ...] = (0, 3, 6)
    branch_factor: int = 2
    max_steps: int = MAX_STEPS
    step_budget: int = 60
    pool: int = 24
    snapshot_ttl: int = 3600
    keep_snapshots: bool = False


def node_seed(seed: int, task_id: str, node_id: str) -> int:
    """Deterministic sampling seed for a tree node."""
    key = f"{seed}:{task_id}:{node_id}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4])


def _truncate(text: str, limit: int = SUMMARY_LIMIT) -> str:
    line = " ".join(text.split())
    if len(line) <= limit:
        return line
    return line[: limit - 3] + "..."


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


def compute_tree_values(
    nodes: dict[str, dict],
) -> tuple[dict[str, float | None], dict[str, float | None]]:
    """Compute subtree values V(n) and leave-one-out sibling advantages A(n).

    At any parent with >= 2 scored children S, each c in S receives:
        A(c) = V(c) - mean(V(s) for s in S if s != c)
    Non-branching descendants inherit their ancestor's advantage until the next
    branch point. The shared trunk above the first branch point keeps None.
    """
    children: dict[str, list[str]] = {nid: [] for nid in nodes}
    roots: list[str] = []
    for nid, node in nodes.items():
        parent_id = node.get("parent_id")
        if parent_id is None:
            roots.append(nid)
        elif parent_id in children:
            children[parent_id].append(nid)

    values: dict[str, float | None] = {}

    def calc_value(nid: str) -> float | None:
        kids = children[nid]
        if not kids:
            val = nodes[nid].get("reward")
            values[nid] = float(val) if val is not None else None
            return values[nid]
        kid_vals = [v for kid in kids if (v := calc_value(kid)) is not None]
        values[nid] = sum(kid_vals) / len(kid_vals) if kid_vals else None
        return values[nid]

    for root in roots:
        calc_value(root)

    advantages: dict[str, float | None] = {nid: None for nid in nodes}

    def assign_advantage(nid: str, inherited: float | None) -> None:
        advantages[nid] = inherited
        scored_kids = [kid for kid in children[nid] if values.get(kid) is not None]
        if len(scored_kids) >= 2:
            total = sum(values[kid] for kid in scored_kids)  # type: ignore[misc]
            n = len(scored_kids)
            for kid in scored_kids:
                v_kid = values[kid]
                assert v_kid is not None
                adv = v_kid - (total - v_kid) / (n - 1)
                assign_advantage(kid, adv)
        else:
            for kid in scored_kids:
                assign_advantage(kid, inherited)

    for root in roots:
        assign_advantage(root, None)

    return values, advantages


def tree_metrics(
    nodes: dict[str, dict],
    values: dict[str, float | None],
    snapshots_created: int,
    snapshots_deleted: int,
) -> dict:
    """Compute summary metrics for one completed tree."""
    children: dict[str, list[str]] = {nid: [] for nid in nodes}
    for nid, node in nodes.items():
        parent_id = node.get("parent_id")
        if parent_id in children:
            children[parent_id].append(nid)

    leaves = [nid for nid, kids in children.items() if not kids]
    scored_leaves = [nid for nid in leaves if nodes[nid].get("solved") is not None]
    solved_leaves = [nid for nid in scored_leaves if nodes[nid].get("solved") is True]
    pruned_leaves = [nid for nid in leaves if nodes[nid].get("status") == "pruned"]
    unscored_leaves = [
        nid for nid in leaves if nodes[nid].get("solved") is None and nodes[nid].get("status") != "pruned"
    ]

    branch_points = 0
    mixed_branch_points = 0
    for nid, kids in children.items():
        kid_vals = [values[k] for k in kids if values.get(k) is not None]
        if len(kid_vals) >= 2:
            branch_points += 1
            if min(kid_vals) < max(kid_vals):  # type: ignore[type-var]
                mixed_branch_points += 1

    steps_used = sum(
        1 for n in nodes.values() if n.get("parent_id") is not None and n.get("action") is not None
    )
    equivalent_linear_steps = sum(nodes[nid]["depth"] for nid in scored_leaves)
    steps_saved = max(0, equivalent_linear_steps - steps_used)
    prefix_reuse = round(steps_saved / equivalent_linear_steps, 4) if equivalent_linear_steps > 0 else 0.0

    return {
        "leaves_scored": len(scored_leaves),
        "leaves_solved": len(solved_leaves),
        "leaves_unscored": len(unscored_leaves),
        "leaves_pruned": len(pruned_leaves),
        "any_solved": bool(solved_leaves),
        "branch_points": branch_points,
        "mixed_branch_points": mixed_branch_points,
        "steps_used": steps_used,
        "equivalent_linear_steps": equivalent_linear_steps,
        "steps_saved": steps_saved,
        "prefix_reuse": prefix_reuse,
        "snapshots_created": snapshots_created,
        "snapshots_deleted": snapshots_deleted,
    }


@dataclass
class _Branch:
    node_id: str
    depth: int
    world: object
    messages: list[dict]
    sources: dict[str, str]
    branched: bool = False
    owns_node: bool = True
    done: str | None = None
    collected_sources: dict[str, str] | None = None


@dataclass
class _TreeState:
    tree_id: str
    task: Task
    nodes: dict[str, dict] = field(default_factory=dict)
    trajectories: dict[str, dict] = field(default_factory=dict)
    active: list[_Branch] = field(default_factory=list)
    snapshots: list = field(default_factory=list)
    snapshots_created: int = 0
    snapshots_deleted: int = 0
    steps_used: int = 0
    tools_used: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    end_reasons: list[str] = field(default_factory=list)
    grading: list[Future] = field(default_factory=list)
    _next_id: int = 0

    def alloc_id(self) -> str:
        nid = f"n{self._next_id}"
        self._next_id += 1
        return nid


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


def _apply_call_to_sources(
    sources: dict[str, str],
    call: Call,
    output: str,
) -> dict[str, str]:
    updated = dict(sources)
    if call.name == "write_file" and output.startswith("wrote "):
        path = call.arguments["path"]
        if path in updated:
            updated[path] = call.arguments["content"]
    elif call.name == "edit_file" and output.startswith("edited "):
        path = call.arguments["path"]
        if path in updated:
            updated[path] = updated[path].replace(call.arguments["old"], call.arguments["new"])
    return updated


def run_trees(
    tasks: list[Task],
    generate: Callable[[list[list[dict]], list[int]], list[dict]],
    start: Callable[[Task], object],
    snapshot: Callable[[object, int], object],
    fork: Callable[[object], object],
    score: Callable[[Task, dict[str, str]], bool],
    delete_snapshot: Callable[[object], None] | None = None,
    on_event: Callable[[str, dict], None] | None = None,
    on_tree_done: Callable[[dict, dict], None] | None = None,
    *,
    config: TreeConfig = TreeConfig(),
    system: str = SYSTEM,
    seed: int = 0,
    log: Callable[[str], None] = lambda _line: None,
) -> list[dict]:
    """Run tree rollouts for every task, bounded by `config.step_budget` and `config.pool`."""
    pending = deque(tasks)
    active_trees: dict[str, _TreeState] = {}
    all_worlds: list = []
    records: list[dict] = []
    lock = Lock()

    def branch_peak(depth: int, branched: bool) -> int:
        if config.branch_factor < 2:
            return 1
        future = sum(
            1
            for d in config.branch_at
            if d < config.max_steps and (d > depth or (d == depth and not branched))
        )
        return config.branch_factor ** future

    def tree_peak(tree: _TreeState) -> int:
        if not tree.active:
            return 0
        remaining = max(0, config.step_budget - tree.steps_used)
        return min(
            sum(branch_peak(b.depth, b.branched) for b in tree.active),
            max(len(tree.active), remaining),
        )

    new_tree_peak = min(branch_peak(0, False), max(1, config.step_budget))

    def emit(tree_id: str, event: dict) -> None:
        if on_event:
            with lock:
                on_event(tree_id, event)

    def close_world(world: object, errors: list[str]) -> None:
        try:
            world.close()
        except Exception as error:
            errors.append(f"close error: {type(error).__name__}: {error}")

    def cleanup_snapshots(tree: _TreeState) -> None:
        if config.keep_snapshots or delete_snapshot is None:
            return
        for snap in tree.snapshots:
            try:
                delete_snapshot(snap)
                tree.snapshots_deleted += 1
            except Exception as error:
                tree.errors.append(f"snapshot delete error: {type(error).__name__}: {error}")
        tree.snapshots.clear()

    def init_messages(task: Task) -> list[dict]:
        listing = "\n".join(sorted(task.files))
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Files in /workspace:\n{listing}\n\nFix the failing tests."},
        ]

    def open_tree(task: Task) -> _TreeState:
        tree = _TreeState(tree_id=task.id, task=task)
        root_id = tree.alloc_id()
        initial_sources = {k: task.files[k] for k in task.source_files if k in task.files}
        emit(
            tree.tree_id,
            {
                "type": "tree_start",
                "tree_id": tree.tree_id,
                "task": task.id,
                "package": task.package,
                "bugs": [b.kind for b in task.bugs],
                "t": time.time(),
            },
        )
        try:
            world = retry(lambda: start(task))
            all_worlds.append(world)
            root_node = {
                "node_id": root_id,
                "parent_id": None,
                "depth": 0,
                "action": None,
                "observation_summary": "",
                "status": "running",
                "reward": None,
                "solved": None,
                "snapshot_id": None,
                "tokens": 0,
                "t": time.time(),
            }
            tree.nodes[root_id] = root_node
            tree.active.append(
                _Branch(
                    node_id=root_id,
                    depth=0,
                    world=world,
                    messages=init_messages(task),
                    sources=initial_sources,
                )
            )
            emit(tree.tree_id, {"type": "node", "tree_id": tree.tree_id, **root_node})
        except Exception as error:
            tree.errors.append(f"sandbox error: {type(error).__name__}: {error}")
            tree.end_reasons.append("sandbox error")
            root_node = {
                "node_id": root_id,
                "parent_id": None,
                "depth": 0,
                "action": None,
                "observation_summary": "",
                "status": "error",
                "done": "sandbox error",
                "reward": None,
                "solved": None,
                "snapshot_id": None,
                "tokens": 0,
                "t": time.time(),
            }
            tree.nodes[root_id] = root_node
            emit(tree.tree_id, {"type": "node", "tree_id": tree.tree_id, **root_node})
        return tree

    def finish_branch(tree: _TreeState, branch: _Branch, graders: ThreadPoolExecutor) -> None:
        tree.end_reasons.append(branch.done or "unknown")
        if not branch.owns_node:
            leaf_id = tree.alloc_id()
            leaf_node = {
                "node_id": leaf_id,
                "parent_id": branch.node_id,
                "depth": branch.depth,
                "action": None,
                "observation_summary": "",
                "status": "running",
                "reward": None,
                "solved": None,
                "snapshot_id": None,
                "tokens": 0,
                "t": time.time(),
            }
            tree.nodes[leaf_id] = leaf_node
            emit(tree.tree_id, {"type": "node", "tree_id": tree.tree_id, **leaf_node})
            branch.node_id = leaf_id
            branch.owns_node = True
        if branch.depth == 0 and branch.done == "budget":
            close_world(branch.world, tree.errors)
            node = tree.nodes[branch.node_id]
            node["status"] = "pruned"
            node["done"] = "budget"
            node["solved"] = None
            node["reward"] = None
            emit(
                tree.tree_id,
                {
                    "type": "node_update",
                    "tree_id": tree.tree_id,
                    "node_id": branch.node_id,
                    "status": "pruned",
                    "done": "budget",
                    "reward": None,
                    "t": time.time(),
                },
            )
            return

        if branch.done != "sandbox error":
            try:
                branch.collected_sources = _collect_sources(tree.task, branch.world, tree.errors)
            finally:
                close_world(branch.world, tree.errors)
        else:
            close_world(branch.world, tree.errors)

        def grade() -> None:
            solved: bool | None = None
            if branch.collected_sources is not None:
                try:
                    solved = retry(lambda: score(tree.task, branch.collected_sources))
                except Exception as error:
                    tree.errors.append(f"scoring error: {type(error).__name__}: {error}")
            reward = 1.0 if solved is True else (0.0 if solved is False else None)
            status = "success" if solved is True else ("failed" if solved is False else "error")
            node = tree.nodes[branch.node_id]
            node["solved"] = solved
            node["reward"] = reward
            node["status"] = status
            node["done"] = branch.done
            if branch.node_id in tree.trajectories:
                tree.trajectories[branch.node_id]["reward"] = reward
            emit(
                tree.tree_id,
                {
                    "type": "node_update",
                    "tree_id": tree.tree_id,
                    "node_id": branch.node_id,
                    "status": status,
                    "done": branch.done,
                    "reward": reward,
                    "t": time.time(),
                },
            )

        tree.grading.append(graders.submit(grade))

    def finalize_tree(tree: _TreeState) -> None:
        for future in tree.grading:
            future.result()
        values, advantages = compute_tree_values(tree.nodes)
        for nid, node in tree.nodes.items():
            node["value"] = values[nid]
            node["advantage"] = advantages[nid]
            if nid in tree.trajectories:
                tree.trajectories[nid]["value"] = values[nid]
                tree.trajectories[nid]["advantage"] = advantages[nid]
        cleanup_snapshots(tree)
        metrics = tree_metrics(tree.nodes, values, tree.snapshots_created, tree.snapshots_deleted)
        emit(
            tree.tree_id,
            {
                "type": "tree_done",
                "tree_id": tree.tree_id,
                "values": values,
                "advantages": advantages,
                "metrics": metrics,
                "t": time.time(),
            },
        )
        record = {
            "tree_id": tree.tree_id,
            "task": tree.task.id,
            "package": tree.task.package,
            "bugs": [b.kind for b in tree.task.bugs],
            "metrics": metrics,
            "end_reasons": tree.end_reasons,
            "tools_used": tree.tools_used,
            "errors": tree.errors,
            "nodes": tree.nodes,
        }
        trajectory = {
            "tree_id": tree.tree_id,
            "task": tree.task.id,
            "nodes": tree.trajectories,
        }
        with lock:
            records.append(record)
            if on_tree_done:
                on_tree_done(record, trajectory)

    def expand_branches(tree: _TreeState, workers: ThreadPoolExecutor) -> None:
        new_active: list[_Branch] = []
        extra_budget = (config.step_budget - tree.steps_used) - len(tree.active)
        for branch in tree.active:
            if (
                branch.depth in config.branch_at
                and not branch.branched
                and config.branch_factor >= 2
                and extra_budget >= 1
            ):
                extra_forks = min(config.branch_factor - 1, extra_budget)
                extra_budget -= extra_forks
                branch.branched = True
                try:
                    snap = retry(lambda: snapshot(branch.world, config.snapshot_ttl))
                except Exception as error:
                    tree.errors.append(f"snapshot error: {type(error).__name__}: {error}")
                    new_active.append(branch)
                    continue
                snap_id = getattr(snap, "object_id", str(snap))
                tree.snapshots.append(snap)
                tree.snapshots_created += 1
                tree.nodes[branch.node_id]["snapshot_id"] = snap_id
                emit(
                    tree.tree_id,
                    {
                        "type": "node_update",
                        "tree_id": tree.tree_id,
                        "node_id": branch.node_id,
                        "snapshot_id": snap_id,
                        "t": time.time(),
                    },
                )
                branch.owns_node = False
                new_active.append(branch)

                def do_fork(_idx: int, s=snap) -> tuple[object | None, str | None]:
                    try:
                        w = retry(lambda: fork(s))
                        all_worlds.append(w)
                        return w, None
                    except Exception as error:
                        return None, f"fork error: {type(error).__name__}: {error}"

                for w, err in workers.map(do_fork, range(extra_forks)):
                    if w is not None:
                        new_active.append(
                            _Branch(
                                node_id=branch.node_id,
                                depth=branch.depth,
                                world=w,
                                messages=list(branch.messages),
                                sources=dict(branch.sources),
                                branched=True,
                                owns_node=False,
                            )
                        )
                    else:
                        if err:
                            tree.errors.append(err)
                        fail_id = tree.alloc_id()
                        fail_node = {
                            "node_id": fail_id,
                            "parent_id": branch.node_id,
                            "depth": branch.depth,
                            "action": None,
                            "observation_summary": err or "fork failed",
                            "status": "error",
                            "done": "sandbox error",
                            "reward": None,
                            "solved": None,
                            "snapshot_id": None,
                            "tokens": 0,
                            "t": time.time(),
                        }
                        tree.nodes[fail_id] = fail_node
                        tree.end_reasons.append("sandbox error")
                        emit(tree.tree_id, {"type": "node", "tree_id": tree.tree_id, **fail_node})
            else:
                new_active.append(branch)
        tree.active = new_active

    def advance_branch(
        tree: _TreeState, branch: _Branch, child_id: str, reply: dict, graders: ThreadPoolExecutor
    ) -> None:
        if reply["finish"] == "context_overflow":
            branch.done = "context overflow"
            finish_branch(tree, branch, graders)
            return

        messages = list(branch.messages)
        sources = dict(branch.sources)
        messages.append({"role": "assistant", "content": reply["text"]})

        calls, errors = parse_tool_calls(reply["text"])
        tree.errors.extend(errors)
        observations: list[str] = []
        submitted = False

        try:
            for call in calls:
                tree.tools_used.append(call.name)
                if call.name == "submit":
                    submitted = True
                    observations.append("submitted")
                    break
                output = execute(branch.world, call)
                observations.append(output)
                sources = _apply_call_to_sources(sources, call, output)
                messages.append({"role": "tool", "content": output})
            if not submitted:
                for error in errors:
                    msg = f"Invalid tool call: {error}"
                    observations.append(msg)
                    messages.append({"role": "user", "content": msg})
                if not calls and not errors:
                    tree.errors.append("no tool call")
                    observations.append(NUDGE)
                    messages.append({"role": "user", "content": NUDGE})
        except Exception as error:
            branch.done = "sandbox error"
            err_msg = f"sandbox error: {type(error).__name__}: {error}"
            tree.errors.append(err_msg)
            observations.append(err_msg)

        obs_text = "\n".join(observations)
        diff_text = _unified_diff(branch.sources, sources)
        node = {
            "node_id": child_id,
            "parent_id": branch.node_id,
            "depth": branch.depth + 1,
            "action": reply["text"],
            "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in calls],
            "observation": obs_text,
            "observation_summary": _truncate(obs_text),
            "diff": diff_text,
            "status": "running",
            "reward": None,
            "solved": None,
            "snapshot_id": None,
            "tokens": reply.get("output_tokens", 0),
            "t": time.time(),
        }
        tree.nodes[child_id] = node
        tree.trajectories[child_id] = {
            "parent_id": branch.node_id,
            "depth": branch.depth + 1,
            **{key: reply[key] for key in TOKEN_KEYS if key in reply},
        }
        emit(tree.tree_id, {"type": "node", "tree_id": tree.tree_id, **node})

        branch.node_id = child_id
        branch.depth += 1
        branch.messages = messages
        branch.sources = sources
        branch.branched = False
        branch.owns_node = True

        if branch.done is None:
            if submitted:
                branch.done = "submitted"
            elif branch.depth >= config.max_steps:
                branch.done = "step limit"

        if branch.done is not None:
            finish_branch(tree, branch, graders)

    with ThreadPoolExecutor(max(config.pool, 1)) as workers, ThreadPoolExecutor(max(config.pool, 1)) as graders:
        try:
            while pending or active_trees:
                reserved = sum(tree_peak(t) for t in active_trees.values())
                new_tasks: list[Task] = []
                while pending and (
                    (not active_trees and not new_tasks) or reserved + new_tree_peak <= config.pool
                ):
                    new_tasks.append(pending.popleft())
                    reserved += new_tree_peak
                if new_tasks:
                    for tree in workers.map(open_tree, new_tasks):
                        if tree.active:
                            active_trees[tree.tree_id] = tree
                        else:
                            finalize_tree(tree)

                if not active_trees:
                    continue

                for tree in list(active_trees.values()):
                    expand_branches(tree, workers)

                step_items: list[tuple[_TreeState, _Branch, str]] = []
                for tree in list(active_trees.values()):
                    remaining = config.step_budget - tree.steps_used
                    if remaining <= 0:
                        for branch in tree.active:
                            branch.done = "budget"
                            finish_branch(tree, branch, graders)
                        tree.active = []
                        continue
                    take = min(remaining, len(tree.active))
                    for branch in tree.active[:take]:
                        step_items.append((tree, branch, tree.alloc_id()))
                        tree.steps_used += 1

                if step_items:
                    for offset in range(0, len(step_items), max(config.pool, 1)):
                        chunk = step_items[offset : offset + max(config.pool, 1)]
                        convs = [b.messages for _, b, _ in chunk]
                        seeds = [node_seed(seed, t.task.id, nid) for t, _, nid in chunk]
                        asked = time.time()
                        replies = generate(convs, seeds)
                        answered = time.time()
                        if len(replies) != len(chunk):
                            raise RuntimeError(f"{len(replies)} replies for {len(chunk)} conversations")
                        list(
                            workers.map(
                                lambda item, rep: advance_branch(item[0], item[1], item[2], rep, graders),
                                chunk,
                                replies,
                            )
                        )
                        log(
                            f"{len(records)}/{len(tasks)} trees done, {len(active_trees)} active; "
                            f"model {answered - asked:.1f}s, tools {time.time() - answered:.1f}s"
                        )

                for tree_id in list(active_trees):
                    tree = active_trees[tree_id]
                    tree.active = [b for b in tree.active if b.done is None]
                    if not tree.active:
                        finalize_tree(tree)
                        del active_trees[tree_id]
        finally:
            for world in all_worlds:
                try:
                    world.close()
                except Exception as error:
                    log(f"close error: {type(error).__name__}: {error}")
            if not config.keep_snapshots and delete_snapshot is not None:
                for tree in active_trees.values():
                    cleanup_snapshots(tree)
            for tree in active_trees.values():
                for future in tree.grading:
                    future.result()

    return records


def summarize_trees(records: list[dict]) -> dict:
    """Aggregate tree rollout metrics across completed trees."""
    n = len(records)
    trees_with_solve = sum(1 for r in records if r["metrics"]["any_solved"])
    leaves_scored = sum(r["metrics"]["leaves_scored"] for r in records)
    leaves_solved = sum(r["metrics"]["leaves_solved"] for r in records)
    leaves_unscored = sum(r["metrics"]["leaves_unscored"] for r in records)
    leaves_pruned = sum(r["metrics"]["leaves_pruned"] for r in records)
    branch_points = sum(r["metrics"]["branch_points"] for r in records)
    mixed_branch_points = sum(r["metrics"]["mixed_branch_points"] for r in records)
    steps_used = sum(r["metrics"]["steps_used"] for r in records)
    equiv_steps = sum(r["metrics"]["equivalent_linear_steps"] for r in records)
    steps_saved = sum(r["metrics"]["steps_saved"] for r in records)
    snapshots_created = sum(r["metrics"]["snapshots_created"] for r in records)
    snapshots_deleted = sum(r["metrics"]["snapshots_deleted"] for r in records)

    by_bug_kind: dict[str, dict] = {}
    by_package: dict[str, dict] = {}
    end_reasons: dict[str, int] = {}
    tools_used: dict[str, int] = {}
    top_errors: dict[str, int] = {}

    for r in records:
        solved = 1 if r["metrics"]["any_solved"] else 0
        for kind in set(r["bugs"]):
            grp = by_bug_kind.setdefault(kind, {"trees": 0, "solved": 0})
            grp["trees"] += 1
            grp["solved"] += solved
        pkg = by_package.setdefault(r["package"], {"trees": 0, "solved": 0})
        pkg["trees"] += 1
        pkg["solved"] += solved
        for reason in r.get("end_reasons", []):
            end_reasons[reason] = end_reasons.get(reason, 0) + 1
        for tool in r.get("tools_used", []):
            tools_used[tool] = tools_used.get(tool, 0) + 1
        for err in r.get("errors", []):
            top_errors[err] = top_errors.get(err, 0) + 1

    for grp in (*by_bug_kind.values(), *by_package.values()):
        grp["tree_solve_rate"] = round(grp["solved"] / max(grp["trees"], 1), 3)

    sorted_errors = dict(sorted(top_errors.items(), key=lambda kv: -kv[1])[:8])

    return {
        "trees": n,
        "trees_with_solve": trees_with_solve,
        "tree_solve_rate": round(trees_with_solve / max(n, 1), 3),
        "leaves_scored": leaves_scored,
        "leaves_solved": leaves_solved,
        "leaf_solve_rate": round(leaves_solved / max(leaves_scored, 1), 3),
        "leaves_unscored": leaves_unscored,
        "leaves_pruned": leaves_pruned,
        "branch_points": branch_points,
        "mixed_branch_points": mixed_branch_points,
        "mixed_branch_rate": round(mixed_branch_points / max(branch_points, 1), 3),
        "steps_used": steps_used,
        "equivalent_linear_steps": equiv_steps,
        "steps_saved": steps_saved,
        "prefix_reuse": round(steps_saved / max(equiv_steps, 1), 4),
        "snapshots_created": snapshots_created,
        "snapshots_deleted": snapshots_deleted,
        "by_bug_kind": dict(sorted(by_bug_kind.items())),
        "by_package": dict(sorted(by_package.items())),
        "end_reasons": end_reasons,
        "tools_used": tools_used,
        "top_errors": sorted_errors,
    }
