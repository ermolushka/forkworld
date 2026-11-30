import pytest

from forkworld import tree as tree_mod
from forkworld.tasks.smoke import TASKS
from forkworld.tree import TreeConfig, compute_tree_values, run_trees, summarize_trees, tree_metrics
from forkworld.world import Result

LOOK = '<tool_call>{"name": "run_tests", "arguments": {}}</tool_call>'
SUBMIT = '<tool_call>{"name": "submit", "arguments": {}}</tool_call>'


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(tree_mod.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr("forkworld.rollout.time.sleep", lambda _seconds: None)


class FakeWorld:
    def __init__(self, task, files=None, read_error=None):
        self.task = task
        self.files = dict(files if files is not None else task.files)
        self.read_error = read_error
        self.closed = False

    def run(self, command):
        return Result(1, "1 failed")

    def read_file(self, path):
        return Result(0, self.files.get(path, ""))

    def read_source(self, path):
        if self.read_error:
            raise self.read_error
        if path not in self.files:
            from modal.exception import SandboxFilesystemNotFoundError

            raise SandboxFilesystemNotFoundError(path)
        return self.files[path]

    def write_file(self, path, content):
        self.files[path] = content

    def close(self):
        self.closed = True


class FakeSnapshot:
    def __init__(self, snap_id, files):
        self.object_id = snap_id
        self.files = dict(files)


def _harness(tasks=TASKS[:1], start_fn=None, snapshot_fn=None, fork_fn=None, score_fn=None):
    worlds = []
    snapshots = []
    deleted = []
    events = []
    trajectories = []

    def default_start(task):
        w = FakeWorld(task)
        worlds.append(w)
        return w

    def default_snapshot(world, _ttl):
        s = FakeSnapshot(f"snap-{len(snapshots)}", world.files)
        snapshots.append(s)
        return s

    def default_fork(snap):
        w = FakeWorld(tasks[0], files=snap.files)
        worlds.append(w)
        return w

    return {
        "worlds": worlds,
        "snapshots": snapshots,
        "deleted": deleted,
        "events": events,
        "trajectories": trajectories,
        "start": start_fn or default_start,
        "snapshot": snapshot_fn or default_snapshot,
        "fork": fork_fn or default_fork,
        "score": score_fn or (lambda task, sources: sources == task.solution),
        "delete_snapshot": lambda s: deleted.append(s.object_id),
        "on_event": lambda tid, ev: events.append((tid, ev)),
        "on_tree_done": lambda _rec, traj: trajectories.append(traj),
    }


def test_branching_topology_sandbox_reuse_and_cleanup():
    h = _harness()
    step = 0

    def generate(conversations, seeds):
        nonlocal step
        step += 1
        # At step 1: 2 branches (branched at depth 0). Both edit/look, then submit at step 2.
        replies = []
        for idx, _ in enumerate(conversations):
            if step == 1:
                if idx == 0:
                    path = next(iter(TASKS[0].solution))
                    sol = TASKS[0].solution[path].replace('"', '\\"').replace("\n", "\\n")
                    replies.append(
                        {
                            "text": f'<tool_call>{{"name": "write_file", "arguments": {{"path": "{path}", "content": "{sol}"}}}}</tool_call>',
                            "finish": "stop",
                            "output_tokens": 5,
                            "prompt_ids": [1, 2],
                            "token_ids": [3, 4],
                            "logprobs": [-0.1, -0.2],
                        }
                    )
                else:
                    replies.append(
                        {
                            "text": LOOK,
                            "finish": "stop",
                            "output_tokens": 3,
                            "prompt_ids": [1, 2],
                            "token_ids": [5, 6],
                            "logprobs": [-0.3, -0.4],
                        }
                    )
            else:
                replies.append(
                    {
                        "text": SUBMIT,
                        "finish": "stop",
                        "output_tokens": 2,
                        "prompt_ids": [1, 2, 3],
                        "token_ids": [7, 8],
                        "logprobs": [-0.1, -0.1],
                    }
                )
        return replies

    cfg = TreeConfig(branch_at=(0,), branch_factor=2, max_steps=5, step_budget=10, pool=4)
    records = run_trees(
        TASKS[:1],
        generate,
        h["start"],
        h["snapshot"],
        h["fork"],
        h["score"],
        delete_snapshot=h["delete_snapshot"],
        on_event=h["on_event"],
        on_tree_done=h["on_tree_done"],
        config=cfg,
    )
    assert len(records) == 1
    # 1 initial world + 1 forked world (child 0 reused initial world)
    assert len(h["worlds"]) == 2
    assert all(w.closed for w in h["worlds"])
    assert len(h["snapshots"]) == 1
    assert h["deleted"] == ["snap-0"]

    m = records[0]["metrics"]
    assert m["leaves_scored"] == 2
    assert m["leaves_solved"] == 1
    assert m["any_solved"] is True
    assert m["branch_points"] == 1
    assert m["mixed_branch_points"] == 1
    assert m["snapshots_created"] == 1
    assert m["snapshots_deleted"] == 1


def test_step_budget_is_strictly_enforced():
    h = _harness()

    def generate(conversations, seeds):
        return [
            {"text": LOOK, "finish": "stop", "output_tokens": 2, "prompt_ids": [1], "token_ids": [2], "logprobs": [-0.1]}
            for _ in conversations
        ]

    cfg = TreeConfig(branch_at=(0, 1), branch_factor=2, max_steps=10, step_budget=5, pool=8)
    records = run_trees(
        TASKS[:1],
        generate,
        h["start"],
        h["snapshot"],
        h["fork"],
        h["score"],
        delete_snapshot=h["delete_snapshot"],
        config=cfg,
    )
    assert records[0]["metrics"]["steps_used"] == 5
    assert all(w.closed for w in h["worlds"])


def test_compute_tree_values_and_sibling_advantage():
    # Tree: n0 -> n1 -> (n2 -> n4[1.0], n3 -> n5[0.0])
    nodes = {
        "n0": {"parent_id": None, "depth": 0, "reward": None},
        "n1": {"parent_id": "n0", "depth": 1, "reward": None, "action": "a1"},
        "n2": {"parent_id": "n1", "depth": 2, "reward": None, "action": "a2"},
        "n3": {"parent_id": "n1", "depth": 2, "reward": None, "action": "a3"},
        "n4": {"parent_id": "n2", "depth": 3, "reward": 1.0, "solved": True, "action": "a4"},
        "n5": {"parent_id": "n3", "depth": 3, "reward": 0.0, "solved": False, "action": "a5"},
    }
    values, advantages = compute_tree_values(nodes)
    assert values == {"n0": 0.5, "n1": 0.5, "n2": 1.0, "n3": 0.0, "n4": 1.0, "n5": 0.0}
    # Shared trunk has None
    assert advantages["n0"] is None
    assert advantages["n1"] is None
    # Siblings at n1: A(n2) = 1.0 - 0.0 = 1.0; A(n3) = 0.0 - 1.0 = -1.0
    assert advantages["n2"] == 1.0
    assert advantages["n3"] == -1.0
    # Propagated along non-branching chains
    assert advantages["n4"] == 1.0
    assert advantages["n5"] == -1.0

    m = tree_metrics(nodes, values, snapshots_created=1, snapshots_deleted=1)
    assert m["branch_points"] == 1
    assert m["mixed_branch_points"] == 1
    assert m["equivalent_linear_steps"] == 6
    assert m["steps_used"] == 5
    assert m["steps_saved"] == 1
    assert m["prefix_reuse"] == round(1 / 6, 4)


def test_event_log_and_trajectory_separation():
    h = _harness()
    path = next(iter(TASKS[0].solution))
    sol = TASKS[0].solution[path].replace('"', '\\"').replace("\n", "\\n")
    turn = 0

    def generate(conversations, seeds):
        nonlocal turn
        turn += 1
        text = (
            f'<tool_call>{{"name": "write_file", "arguments": {{"path": "{path}", "content": "{sol}"}}}}</tool_call>'
            if turn == 1
            else SUBMIT
        )
        return [
            {
                "text": text,
                "finish": "stop",
                "output_tokens": 4,
                "prompt_ids": [10, 20],
                "token_ids": [30, 40],
                "logprobs": [-0.5, -0.6],
            }
            for _ in conversations
        ]

    cfg = TreeConfig(branch_at=(), branch_factor=1, max_steps=4, step_budget=10, pool=2)
    run_trees(
        TASKS[:1],
        generate,
        h["start"],
        h["snapshot"],
        h["fork"],
        h["score"],
        on_event=h["on_event"],
        on_tree_done=h["on_tree_done"],
        config=cfg,
    )
    node_events = [ev for _, ev in h["events"] if ev["type"] == "node" and ev["parent_id"] is not None]
    assert len(node_events) == 2
    assert "prompt_ids" not in node_events[0]
    assert "token_ids" not in node_events[0]
    assert "logprobs" not in node_events[0]
    assert node_events[0]["diff"] != ""
    assert "wrote " in node_events[0]["observation_summary"]

    traj = h["trajectories"][0]
    assert len(traj["nodes"]) == 2
    first_node = next(iter(traj["nodes"].values()))
    assert first_node["prompt_ids"] == [10, 20]
    assert first_node["token_ids"] == [30, 40]
    assert first_node["logprobs"] == [-0.5, -0.6]


def test_error_paths_and_cleanup():
    # 1. Start error
    h = _harness(start_fn=lambda _t: (_ for _ in ()).throw(RuntimeError("no capacity")))
    records = run_trees(
        TASKS[:1],
        lambda c, s: [],
        h["start"],
        h["snapshot"],
        h["fork"],
        h["score"],
        config=TreeConfig(pool=2),
    )
    assert records[0]["metrics"]["leaves_unscored"] == 1
    summary = summarize_trees(records)
    assert summary["trees"] == 1 and summary["trees_with_solve"] == 0

    # 2. Fork error + snapshot cleanup on model exception
    h2 = _harness(fork_fn=lambda _s: (_ for _ in ()).throw(RuntimeError("fork failed")))
    with pytest.raises(RuntimeError, match="model crashed"):
        run_trees(
            TASKS[:1],
            lambda c, s: (_ for _ in ()).throw(RuntimeError("model crashed")),
            h2["start"],
            h2["snapshot"],
            h2["fork"],
            h2["score"],
            delete_snapshot=h2["delete_snapshot"],
            config=TreeConfig(branch_at=(0,), branch_factor=2, pool=4),
        )
    assert all(w.closed for w in h2["worlds"])
    assert h2["deleted"] == ["snap-0"]


def test_pool_cap_enforcement():
    open_count = 0
    peak_open = 0

    class TrackedWorld(FakeWorld):
        def __init__(self, task, files=None):
            nonlocal open_count, peak_open
            super().__init__(task, files=files)
            open_count += 1
            peak_open = max(peak_open, open_count)

        def close(self):
            if not self.closed:
                nonlocal open_count
                open_count -= 1
            super().close()

    tasks = [TASKS[0] for _ in range(6)]
    # Give each task a unique id so active_trees keys don't collide.
    from dataclasses import replace

    tasks = [replace(TASKS[0], id=f"task-{i}") for i in range(6)]

    def generate(conversations, seeds):
        return [
            {"text": LOOK, "finish": "stop", "output_tokens": 2, "prompt_ids": [1], "token_ids": [2], "logprobs": [-0.1]}
            for _ in conversations
        ]

    cfg = TreeConfig(branch_at=(0, 2), branch_factor=2, max_steps=4, step_budget=20, pool=8)
    records = run_trees(
        tasks,
        generate,
        start=lambda task: TrackedWorld(task),
        snapshot=lambda w, _ttl: FakeSnapshot("snap", w.files),
        fork=lambda s: TrackedWorld(tasks[0], files=s.files),
        score=lambda _t, _s: False,
        config=cfg,
    )
    assert len(records) == 6
    assert peak_open <= 8
    assert open_count == 0


def test_parent_node_preserved_on_post_fork_context_overflow():
    h = _harness()

    def generate(conversations, seeds):
        assert len(conversations) == 2
        return [
            {"text": "", "finish": "context_overflow", "output_tokens": 0},
            {"text": SUBMIT, "finish": "stop", "output_tokens": 2, "prompt_ids": [1], "token_ids": [2], "logprobs": [-0.1]},
        ]

    cfg = TreeConfig(branch_at=(0,), branch_factor=2, max_steps=4, step_budget=10, pool=4)
    records = run_trees(
        TASKS[:1],
        generate,
        h["start"],
        h["snapshot"],
        h["fork"],
        h["score"],
        delete_snapshot=h["delete_snapshot"],
        config=cfg,
    )
    nodes = records[0]["nodes"]
    assert nodes["n0"]["parent_id"] is None
    assert nodes["n0"]["status"] == "running"
    assert nodes["n0"].get("done") is None
    overflow_leaves = [n for n in nodes.values() if n.get("done") == "context overflow"]
    assert len(overflow_leaves) == 1
    assert overflow_leaves[0]["parent_id"] == "n0"
    assert overflow_leaves[0]["node_id"] != "n0"


def test_no_wasted_forks_when_budget_is_tight():
    h = _harness()

    def generate(conversations, seeds):
        return [
            {"text": LOOK, "finish": "stop", "output_tokens": 2, "prompt_ids": [1], "token_ids": [2], "logprobs": [-0.1]}
            for _ in conversations
        ]

    cfg = TreeConfig(branch_at=(0, 1), branch_factor=2, max_steps=5, step_budget=3, pool=4)
    records = run_trees(
        TASKS[:1],
        generate,
        h["start"],
        h["snapshot"],
        h["fork"],
        h["score"],
        delete_snapshot=h["delete_snapshot"],
        config=cfg,
    )
    m = records[0]["metrics"]
    assert m["snapshots_created"] == 1
    assert m["steps_used"] == 3
    assert all(w.closed for w in h["worlds"])
