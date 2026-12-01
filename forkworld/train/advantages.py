"""Advantage computation for linear GRPO and sibling-advantage tree GRPO."""

from dataclasses import dataclass

from forkworld.tree import compute_tree_values

ADV_EPS = 1e-8


@dataclass(frozen=True)
class TurnSample:
    """One model-generated turn paired with its scalar advantage."""

    task_id: str
    item_id: str
    prompt_ids: tuple[int, ...]
    token_ids: tuple[int, ...]
    advantage: float


def _make_sample(task_id: str, item_id: str, turn: dict, advantage: float) -> TurnSample | None:
    if abs(advantage) <= ADV_EPS:
        return None
    if turn.get("finish") == "context_overflow":
        return None
    prompt_ids = turn.get("prompt_ids") or ()
    token_ids = turn.get("token_ids") or ()
    if not prompt_ids or not token_ids:
        return None
    return TurnSample(
        task_id=task_id,
        item_id=item_id,
        prompt_ids=tuple(prompt_ids),
        token_ids=tuple(token_ids),
        advantage=float(advantage),
    )


def linear_advantages(records: list[dict], trajectories: list[dict]) -> list[TurnSample]:
    """Compute leave-one-out group advantages per task for linear episodes."""
    traj_by_key: dict[tuple[str, int], dict] = {
        (t["task"], int(t["sample"])): t for t in trajectories
    }
    by_task: dict[str, list[dict]] = {}
    for rec in records:
        if rec.get("solved") is None:
            continue
        by_task.setdefault(rec["task"], []).append(rec)

    samples: list[TurnSample] = []
    for task_id, group in by_task.items():
        if len(group) < 2:
            continue
        rewards = [1.0 if r["solved"] else 0.0 for r in group]
        total = sum(rewards)
        n = len(group)
        for rec, r_i in zip(group, rewards):
            adv = r_i - (total - r_i) / (n - 1)
            if abs(adv) <= ADV_EPS:
                continue
            sample_idx = int(rec["sample"])
            traj = traj_by_key.get((task_id, sample_idx))
            if not traj:
                continue
            for turn_idx, turn in enumerate(traj.get("turns", ())):
                item = _make_sample(task_id, f"s{sample_idx}:t{turn_idx}", turn, adv)
                if item is not None:
                    samples.append(item)
    return samples


def tree_advantages(tree_records: list[dict], tree_trajectories: list[dict]) -> list[TurnSample]:
    """Compute sibling-advantage TurnSamples for completed trees, without duplicating shared prefixes.

    Every node from a branch child to the next branch point gets the leave-one-out sibling
    advantage from `compute_tree_values`. Nodes on the shared trunk above the first branch
    point (where sibling advantage is None) receive the across-tree leave-one-out group
    advantage when >= 2 trees for the same task have scored root values; otherwise 0.0.
    """
    traj_by_tree: dict[str, dict] = {}
    for traj in tree_trajectories:
        key = traj.get("tree_id") or traj["task"]
        traj_by_tree[key] = traj

    computed: list[tuple[dict, dict[str, float | None], dict[str, float | None], float | None]] = []
    by_task: dict[str, list[tuple[int, float]]] = {}

    for rec in tree_records:
        nodes = rec.get("nodes") or {}
        if not nodes:
            continue
        values, advantages = compute_tree_values(nodes)
        root_ids = [nid for nid, node in nodes.items() if node.get("parent_id") is None]
        root_val = values.get(root_ids[0]) if root_ids else None
        idx = len(computed)
        computed.append((rec, values, advantages, root_val))
        if root_val is not None:
            by_task.setdefault(rec["task"], []).append((idx, root_val))

    trunk_advantages: dict[int, float] = {}
    for entries in by_task.values():
        if len(entries) < 2:
            continue
        total = sum(v for _, v in entries)
        m = len(entries)
        for idx, v in entries:
            trunk_advantages[idx] = v - (total - v) / (m - 1)

    samples: list[TurnSample] = []
    for idx, (rec, _values, advantages, _root_val) in enumerate(computed):
        tree_id = rec.get("tree_id") or rec["task"]
        traj = traj_by_tree.get(tree_id)
        if not traj:
            continue
        trunk_adv = trunk_advantages.get(idx, 0.0)
        node_trajs = traj.get("nodes", {})
        for node_id, node_traj in node_trajs.items():
            adv = advantages.get(node_id)
            if adv is None:
                adv = trunk_adv
            item = _make_sample(rec["task"], f"{tree_id}:{node_id}", node_traj, adv)
            if item is not None:
                samples.append(item)
    return samples


def advantage_stats(samples: list[TurnSample]) -> dict:
    """Summarize advantage distribution and token counts for logging."""
    if not samples:
        return {
            "num_samples": 0,
            "num_tokens": 0,
            "pos_samples": 0,
            "neg_samples": 0,
            "mean_abs_adv": 0.0,
            "max_abs_adv": 0.0,
        }
    abs_advs = [abs(s.advantage) for s in samples]
    return {
        "num_samples": len(samples),
        "num_tokens": sum(len(s.token_ids) for s in samples),
        "pos_samples": sum(1 for s in samples if s.advantage > 0),
        "neg_samples": sum(1 for s in samples if s.advantage < 0),
        "mean_abs_adv": round(sum(abs_advs) / len(abs_advs), 4),
        "max_abs_adv": round(max(abs_advs), 4),
    }
