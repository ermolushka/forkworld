"""Unit tests for `forkworld.replay` and `forkworld.curve`."""

from __future__ import annotations

import pytest

from forkworld.curve import (
    CurveConfig,
    anchor_depths,
    detect_collapse,
    pick_bisect_step,
    run_success_curve,
)
from forkworld.replay import apply_step_to_world, extract_path, reconstruct_messages, wilson_interval
from forkworld.tasks.smoke import TASKS
from forkworld.world import Result

SUBMIT = '<tool_call>{"name": "submit", "arguments": {}}</tool_call>'
RUN_TESTS = '<tool_call>{"name": "run_tests", "arguments": {}}</tool_call>'


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr("forkworld.rollout.time.sleep", lambda _seconds: None)


class FakeWorld:
    def __init__(self, task, files=None):
        self.task = task
        self.files = dict(files if files is not None else task.files)
        self.closed = False

    def run(self, command):
        return Result(0, f"ran: {command}")

    def read_file(self, path):
        return Result(0, self.files.get(path, ""))

    def read_source(self, path):
        return self.files[path]

    def write_file(self, path, content):
        self.files[path] = content

    def close(self):
        self.closed = True


class FakeSnapshot:
    def __init__(self, snap_id, files):
        self.object_id = snap_id
        self.files = dict(files)


def _sample_events(task) -> list[dict]:
    src = task.source_files[0]
    bad_action = (
        f'<tool_call>{{"name": "write_file", "arguments": {{"path": "{src}", "content": "broken"}}}}</tool_call>'
    )
    return [
        {"type": "tree_start", "tree_id": task.id, "task": task.id},
        {"type": "node", "node_id": "n0", "parent_id": None, "depth": 0, "status": "running"},
        {"type": "node", "node_id": "n1", "parent_id": "n0", "depth": 1, "action": RUN_TESTS, "observation": "1 failed"},
        {"type": "node", "node_id": "n2", "parent_id": "n1", "depth": 2, "action": RUN_TESTS, "observation": "1 failed"},
        {"type": "node", "node_id": "n3", "parent_id": "n2", "depth": 3, "action": bad_action, "observation": f"wrote {src}"},
        {"type": "node", "node_id": "n4", "parent_id": "n3", "depth": 4, "action": SUBMIT, "observation": "submitted", "status": "failed", "solved": False},
        {"type": "node_update", "node_id": "n4", "solved": False, "status": "failed"},
    ]


def test_anchor_depths_spacing() -> None:
    assert anchor_depths(0, 4) == [0]
    assert anchor_depths(3, 4) == [0, 1, 2]
    assert anchor_depths(10, 4) == [0, 3, 6, 9]
    assert anchor_depths(7, 4) == [0, 2, 4, 6]


def test_pick_bisect_step_and_min_drop() -> None:
    pts = {
        0: {"rate": 1.0},
        3: {"rate": 0.75},
        6: {"rate": 0.0},
    }
    assert pick_bisect_step(pts, min_drop=0.05) == 4  # (3 + 6) // 2 where drop=0.75
    assert pick_bisect_step({0: {"rate": 0.5}, 4: {"rate": 0.48}}, min_drop=0.05) is None


def test_detect_collapse() -> None:
    path = [{"node_id": f"n{i}"} for i in range(5)]
    pts = {
        0: {"rate": 1.0},
        2: {"rate": 0.75},
        3: {"rate": 0.0},
        4: {"rate": 0.0},
    }
    col = detect_collapse(pts, path)
    assert col is not None
    assert col["from_depth"] == 2
    assert col["to_depth"] == 3
    assert col["from_node_id"] == "n2"
    assert col["to_node_id"] == "n3"
    assert col["drop"] == 0.75
    assert detect_collapse({0: {"rate": 0.0}, 2: {"rate": 0.5}}, path) is None


def test_extract_path_reconstruct_messages_and_wilson() -> None:
    task = TASKS[0]
    events = _sample_events(task)
    path = extract_path(events, "n4")
    assert [n["node_id"] for n in path] == ["n0", "n1", "n2", "n3", "n4"]

    msgs = reconstruct_messages(task, path)
    assert len(msgs) == 5
    assert len(msgs[0]) == 2
    assert len(msgs[1]) > len(msgs[0])

    lo, hi = wilson_interval(2, 4)
    assert 0.0 < lo < 0.5 < hi < 1.0
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_apply_step_to_world_mutates_only_mutating_tools() -> None:
    task = TASKS[0]
    src = task.source_files[0]
    w = FakeWorld(task)
    sources = {k: task.files[k] for k in task.source_files}
    # Read-only step does not change files
    s1 = apply_step_to_world(w, {"action": RUN_TESTS}, sources, task=task)
    assert s1[src] == task.files[src]
    # Write step updates world and sources
    s2 = apply_step_to_world(
        w,
        {"action": f'<tool_call>{{"name": "write_file", "arguments": {{"path": "{src}", "content": "updated"}}}}</tool_call>'},
        s1,
        task=task,
    )
    assert w.files[src] == "updated"
    assert s2[src] == "updated"


def test_run_success_curve_end_to_end_with_bisection_and_cleanup() -> None:
    task = TASKS[0]
    src = task.source_files[0]
    events = _sample_events(task)

    worlds: list[FakeWorld] = []
    snapshots: list[FakeSnapshot] = []
    deleted: list[str] = []
    emitted: list[dict] = []

    def start_fn(t):
        w = FakeWorld(t)
        worlds.append(w)
        return w

    def snapshot_fn(w, _ttl):
        s = FakeSnapshot(f"snap-{len(snapshots)}", w.files)
        snapshots.append(s)
        return s

    def fork_fn(s):
        w = FakeWorld(task, files=s.files)
        worlds.append(w)
        return w

    def generate_fn(convs, _seeds):
        replies = []
        for conv in convs:
            # If the bad write_file hasn't happened yet, fix the file; otherwise submit broken.
            history = " ".join(m["content"] for m in conv)
            if "broken" not in history and "fixed" not in history:
                sol = task.solution[src].replace('"', '\\"').replace("\n", "\\n")
                replies.append(
                    {
                        "text": f'<tool_call>{{"name": "write_file", "arguments": {{"path": "{src}", "content": "{sol}"}}}}</tool_call>',
                        "finish": "stop",
                        "output_tokens": 10,
                    }
                )
            else:
                replies.append({"text": SUBMIT, "finish": "stop", "output_tokens": 5})
        return replies

    result = run_success_curve(
        task,
        events,
        "n4",
        generate=generate_fn,
        start=start_fn,
        snapshot=snapshot_fn,
        fork=fork_fn,
        score=lambda t, s: s == t.solution,
        delete_snapshot=lambda s: deleted.append(s.object_id),
        on_event=lambda ev: emitted.append(ev),
        config=CurveConfig(rollouts_per_step=2, anchors=3, bisect_rounds=1, max_steps=10),
    )

    assert result["collapse"] is not None
    assert result["collapse"]["to_depth"] == 3
    assert result["collapse"]["to_rate"] == 0.0
    assert result["metrics"]["snapshots_created"] == len(snapshots)
    assert result["metrics"]["snapshots_deleted"] == len(snapshots)
    assert len(deleted) == len(snapshots)
    assert all(w.closed for w in worlds)
    assert emitted[0]["type"] == "curve_start"
    assert emitted[-1]["type"] == "curve_done"
