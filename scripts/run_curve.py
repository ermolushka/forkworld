"""Run a success curve on Modal for one tree/leaf and print the results.

    uv run python scripts/run_curve.py --run 20261130-230433-train --tree shipping-007
    uv run python scripts/run_curve.py --run 20261130-230433-train --tree shipping-007 --leaf n12 --rollouts 4
"""

import argparse
import json
import uuid

import modal

from forkworld import jobs
from forkworld.replay import rebuild_nodes


def _pick_failed_leaf(run_id: str, tree_id: str) -> str:
    volume = modal.Volume.from_name(jobs.VOLUME)
    safe_id = tree_id.replace("/", "__")
    rel_path = f"{run_id}/events/{safe_id}.jsonl"
    raw = b"".join(volume.read_file(rel_path)).decode("utf-8")
    events = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    nodes = rebuild_nodes(events)
    parents = {n.get("parent_id") for n in nodes.values() if n.get("parent_id") is not None}
    leaves = [n for nid, n in nodes.items() if nid not in parents]
    failed = [n for n in leaves if n.get("solved") is False]
    if failed:
        failed.sort(key=lambda n: (-int(n.get("depth", 0)), n["node_id"]))
        return failed[0]["node_id"]
    if leaves:
        leaves.sort(key=lambda n: (-int(n.get("depth", 0)), n["node_id"]))
        return leaves[0]["node_id"]
    raise SystemExit(f"no leaves found in {rel_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", required=True, help="Run ID on forkworld-runs Volume")
    parser.add_argument("--tree", required=True, help="Tree ID within the run")
    parser.add_argument("--leaf", help="Leaf node ID (defaults to deepest failed leaf)")
    parser.add_argument("--rollouts", type=int, default=4, help="Rollouts per probed step")
    parser.add_argument("--anchors", type=int, default=4, help="Initial spaced anchor steps")
    parser.add_argument("--bisect-rounds", type=int, default=2, help="Adaptive bisection rounds")
    parser.add_argument("--deploy", action="store_true", help="Deploy forkworld-policy before running")
    args = parser.parse_args()

    leaf_id = args.leaf or _pick_failed_leaf(args.run, args.tree)
    curve_id = f"{args.tree}__{leaf_id}__{uuid.uuid4().hex[:8]}"

    if args.deploy:
        with modal.enable_output():
            jobs.app.deploy()

    fn = modal.Function.from_name(jobs.app.name, jobs.CURVE_FUNCTION)
    options = {
        "rollouts_per_step": args.rollouts,
        "anchors": args.anchors,
        "bisect_rounds": args.bisect_rounds,
    }
    print(f"running success curve {curve_id} for {args.run}/{args.tree} leaf={leaf_id}...")
    result = fn.remote(args.run, args.tree, leaf_id, curve_id, options)

    print("\nSuccess curve:")
    print(f"{'step':>4}  {'node':>6}  {'source':>6}  {'solved':>8}  {'rate':>7}  {'95% CI':>15}")
    for pt in result.get("points", []):
        ci = f"[{pt['ci_low']:.2f}, {pt['ci_high']:.2f}]"
        print(
            f"{pt['depth']:>4}  {pt['node_id']:>6}  {pt['source']:>6}  "
            f"{pt['solved']:>3}/{pt['total']:<4}  {pt['rate']:>6.1%}  {ci:>15}"
        )

    collapse = result.get("collapse")
    if collapse:
        print(
            f"\nCollapse: step {collapse['from_depth']} ({collapse['from_node_id']}, {collapse['from_rate']:.1%}) "
            f"-> step {collapse['to_depth']} ({collapse['to_node_id']}, {collapse['to_rate']:.1%}) "
            f"(drop {collapse['drop']:.1%})"
        )
    else:
        print("\nCollapse: none detected")
    print(f"Metrics: {result.get('metrics')}")


if __name__ == "__main__":
    main()
