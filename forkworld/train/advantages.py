"""Advantage computation for linear GRPO and sibling-advantage tree GRPO."""

from dataclasses import dataclass, replace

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
    weight: float = 1.0


def _make_sample(
    task_id: str,
    item_id: str,
    turn: dict,
    advantage: float,
    weight: float = 1.0,
) -> TurnSample | None:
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
        weight=float(weight),
    )


def linear_advantages(
    records: list[dict],
    trajectories: list[dict],
    positive_only: bool = False,
) -> list[TurnSample]:
    """Compute leave-one-out group advantages (or RFT positive-only advantages) for linear episodes."""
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
        if positive_only:
            for rec in group:
                if rec.get("solved") is not True:
                    continue
                sample_idx = int(rec["sample"])
                traj = traj_by_key.get((task_id, sample_idx))
                if not traj:
                    continue
                ep_samples: list[TurnSample] = []
                for turn_idx, turn in enumerate(traj.get("turns", ())):
                    item = _make_sample(task_id, f"s{sample_idx}:t{turn_idx}", turn, 1.0)
                    if item is not None:
                        ep_samples.append(item)
                ep_tokens = sum(len(s.token_ids) for s in ep_samples)
                if ep_tokens > 0:
                    w = 1.0 / ep_tokens
                    samples.extend(replace(s, weight=w) for s in ep_samples)
            continue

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
            ep_samples = []
            for turn_idx, turn in enumerate(traj.get("turns", ())):
                item = _make_sample(task_id, f"s{sample_idx}:t{turn_idx}", turn, adv)
                if item is not None:
                    ep_samples.append(item)
            ep_tokens = sum(len(s.token_ids) for s in ep_samples)
            if ep_tokens > 0:
                w = 1.0 / ep_tokens
                samples.extend(replace(s, weight=w) for s in ep_samples)
    return samples


def _segment_roots(nodes: dict[str, dict], values: dict[str, float | None]) -> dict[str, str]:
    """Map each node_id to its branch-segment root ID (or '__trunk__' above the first branch)."""
    children: dict[str, list[str]] = {nid: [] for nid in nodes}
    roots: list[str] = []
    for nid, node in nodes.items():
        parent_id = node.get("parent_id")
        if parent_id is None:
            roots.append(nid)
        elif parent_id in children:
            children[parent_id].append(nid)

    segments: dict[str, str] = {}

    def walk(nid: str, seg_id: str) -> None:
        segments[nid] = seg_id
        scored_kids = [kid for kid in children[nid] if values.get(kid) is not None]
        if len(scored_kids) >= 2:
            for kid in scored_kids:
                walk(kid, kid)
        else:
            for kid in scored_kids:
                walk(kid, seg_id)

    for root in roots:
        walk(root, "__trunk__")
    return segments


def _is_valid_turn(turn: dict) -> bool:
    if turn.get("finish") == "context_overflow":
        return False
    prompt_ids = turn.get("prompt_ids") or ()
    token_ids = turn.get("token_ids") or ()
    return bool(prompt_ids and token_ids)


def tree_advantages(
    tree_records: list[dict],
    tree_trajectories: list[dict],
    positive_only: bool = False,
    global_adv_weight: float = 0.0,
) -> list[TurnSample]:
    """Compute sibling-advantage TurnSamples for completed trees, without duplicating shared prefixes.

    Every node from a branch child to the next branch point gets the leave-one-out sibling
    advantage from `compute_tree_values`. Nodes on the shared trunk above the first branch
    point (where sibling advantage is None) receive the across-tree leave-one-out group
    advantage when >= 2 trees for the same task have scored root values; otherwise 0.0.

    When `global_adv_weight > 0.0`, blends the local sibling advantage with a tree-wide
    leaf leave-one-out GRPO advantage propagated back along each leaf's ancestor path,
    preserving prefix deduplication and zero weighted-advantage sum.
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
    for idx, (rec, values, advantages, _root_val) in enumerate(computed):
        tree_id = rec.get("tree_id") or rec["task"]
        traj = traj_by_tree.get(tree_id)
        if not traj:
            continue
        nodes = rec.get("nodes") or {}
        trunk_adv = trunk_advantages.get(idx, 0.0)
        seg_roots = _segment_roots(nodes, values)
        node_trajs = traj.get("nodes", {})

        if global_adv_weight == 0.0:
            by_seg: dict[str, list[TurnSample]] = {}
            for node_id, node_traj in node_trajs.items():
                adv = advantages.get(node_id)
                if adv is None:
                    adv = trunk_adv
                if positive_only and adv <= ADV_EPS:
                    continue
                item = _make_sample(rec["task"], f"{tree_id}:{node_id}", node_traj, adv)
                if item is not None:
                    seg_id = seg_roots.get(node_id, "__trunk__")
                    by_seg.setdefault(seg_id, []).append(item)
            for seg_samples in by_seg.values():
                seg_tokens = sum(len(s.token_ids) for s in seg_samples)
                if seg_tokens > 0:
                    w = 1.0 / seg_tokens
                    samples.extend(replace(s, weight=w) for s in seg_samples)
            continue

        valid_trajs = {nid: nt for nid, nt in node_trajs.items() if _is_valid_turn(nt)}

        # Sibling component
        w_sib: dict[str, float] = {}
        a_sib: dict[str, float] = {}
        by_seg_ids: dict[str, list[tuple[str, float]]] = {}
        for nid in valid_trajs:
            sib_adv = advantages.get(nid)
            if sib_adv is None:
                sib_adv = trunk_adv
            if abs(sib_adv) <= ADV_EPS:
                continue
            seg_id = seg_roots.get(nid, "__trunk__")
            by_seg_ids.setdefault(seg_id, []).append((nid, float(sib_adv)))
        for seg_entries in by_seg_ids.values():
            seg_tokens = sum(len(valid_trajs[nid]["token_ids"]) for nid, _ in seg_entries)
            if seg_tokens > 0:
                w = 1.0 / seg_tokens
                for nid, sib_adv in seg_entries:
                    w_sib[nid] = w
                    a_sib[nid] = sib_adv

        # Global leaf-LOO component
        w_glob: dict[str, float] = {}
        wa_glob: dict[str, float] = {}
        parents_set = {
            node.get("parent_id") for node in nodes.values() if node.get("parent_id") is not None
        }
        valid_leaves: list[tuple[str, list[str], int, float]] = []
        for nid, node in nodes.items():
            if nid in parents_set or node.get("reward") is None:
                continue
            path: list[str] = []
            cur: str | None = nid
            visited: set[str] = set()
            while cur is not None and cur not in visited:
                visited.add(cur)
                if cur in valid_trajs:
                    path.append(cur)
                cur_node = nodes.get(cur)
                cur = cur_node.get("parent_id") if cur_node is not None else None
            path_tokens = sum(len(valid_trajs[p]["token_ids"]) for p in path)
            if path_tokens > 0:
                valid_leaves.append((nid, path, path_tokens, float(node["reward"])))

        if len(valid_leaves) >= 2:
            total_r = sum(r for _, _, _, r in valid_leaves)
            m = len(valid_leaves)
            for _leaf_id, path, path_tokens, r_i in valid_leaves:
                leaf_adv = r_i - (total_r - r_i) / (m - 1)
                if abs(leaf_adv) <= ADV_EPS:
                    continue
                inv_tokens = 1.0 / path_tokens
                for nid in path:
                    w_glob[nid] = w_glob.get(nid, 0.0) + inv_tokens
                    wa_glob[nid] = wa_glob.get(nid, 0.0) + leaf_adv * inv_tokens

        g = float(global_adv_weight)
        s_coef = 1.0 - g
        for nid, node_traj in valid_trajs.items():
            wg = g * w_glob.get(nid, 0.0)
            ws = s_coef * w_sib.get(nid, 0.0)
            w_tot = wg + ws
            if w_tot <= ADV_EPS:
                continue
            wa_tot = g * wa_glob.get(nid, 0.0) + ws * a_sib.get(nid, 0.0)
            adv_tot = wa_tot / w_tot
            if positive_only and adv_tot <= ADV_EPS:
                continue
            item = _make_sample(rec["task"], f"{tree_id}:{nid}", node_traj, adv_tot, weight=w_tot)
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
            "weighted_adv_sum": 0.0,
        }
    abs_advs = [abs(s.advantage) for s in samples]
    return {
        "num_samples": len(samples),
        "num_tokens": sum(len(s.token_ids) for s in samples),
        "pos_samples": sum(1 for s in samples if s.advantage > 0),
        "neg_samples": sum(1 for s in samples if s.advantage < 0),
        "mean_abs_adv": round(sum(abs_advs) / len(abs_advs), 4),
        "max_abs_adv": round(max(abs_advs), 4),
        "weighted_adv_sum": round(sum(s.weight * len(s.token_ids) * s.advantage for s in samples), 6),
    }
