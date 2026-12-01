"""Unit tests for `forkworld.whatif`."""

from __future__ import annotations

import json

import pytest

from forkworld.tasks.smoke import TASKS
from forkworld.whatif import WhatIfConfig, run_whatif_fork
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
        f'<tool_call>{{"name": "write_file", "arguments": {{"path": "{src}", "content": "wrong"}}}}</tool_call>'
    )
    return [
        {"type": "tree_start", "tree_id": task.id, "task": task.id},
        {"type": "node", "node_id": "n0", "parent_id": None, "depth": 0, "status": "running"},
        {"type": "node", "node_id": "n1", "parent_id": "n0", "depth": 1, "action": RUN_TESTS, "observation": "1 failed"},
        {"type": "node", "node_id": "n2", "parent_id": "n1", "depth": 2, "action": bad_action, "observation": f"wrote {src}", "status": "failed", "solved": False},
    ]


def test_whatif_hint_mode_multi_sample() -> None:
    task = TASKS[0]
    src = task.source_files[0]
    events = _sample_events(task)

    worlds: list[FakeWorld] = []
    snapshots: list[FakeSnapshot] = []
    deleted: list[str] = []
    emitted: list[dict] = []

    def generate_fn(convs, _seeds):
        replies = []
        for conv in convs:
            assert any("Hint: fix the bug" in m["content"] for m in conv)
            last_role = conv[-1]["role"]
            if last_role == "user":
                action = json.dumps({"name": "write_file", "arguments": {"path": src, "content": task.solution[src]}})
                replies.append({"text": f"<tool_call>{action}</tool_call>", "finish": "stop", "output_tokens": 10})
            else:
                replies.append({"text": SUBMIT, "finish": "stop", "output_tokens": 5})
        return replies

    summary = run_whatif_fork(
        task,
        events,
        "n1",
        "wi_abc",
        generate=generate_fn,
        start=lambda t: worlds.append(FakeWorld(t)) or worlds[-1],
        snapshot=lambda w, _ttl: snapshots.append(FakeSnapshot(f"s{len(snapshots)}", w.files)) or snapshots[-1],
        fork=lambda s: worlds.append(FakeWorld(task, files=s.files)) or worlds[-1],
        score=lambda t, s: s == t.solution,
        delete_snapshot=lambda s: deleted.append(s.object_id),
        on_event=lambda ev: emitted.append(ev),
        config=WhatIfConfig(mode="hint", hint="fix the bug", samples=2, max_steps=10),
    )

    assert summary["fork_from_node_id"] == "n1"
    assert summary["leaves_scored"] == 2
    assert summary["leaves_solved"] == 2
    assert summary["any_solved"] is True
    assert summary["snapshots_created"] == 1
    assert summary["snapshots_deleted"] == 1
    assert len(deleted) == 1
    assert all(w.closed for w in worlds)
    assert emitted[0]["type"] == "whatif_start"
    assert emitted[-1]["type"] == "whatif_done"
    node_evs = [e for e in emitted if e["type"] == "node"]
    assert all(e["whatif_id"] == "wi_abc" for e in node_evs)
    assert any(e["parent_id"] == "n1" for e in node_evs)


def test_whatif_edit_action_mode_forks_from_parent() -> None:
    task = TASKS[0]
    src = task.source_files[0]
    events = _sample_events(task)

    worlds: list[FakeWorld] = []
    emitted: list[dict] = []
    action_json = json.dumps({"name": "write_file", "arguments": {"path": src, "content": task.solution[src]}})
    override_action = f"<tool_call>{action_json}</tool_call>"

    summary = run_whatif_fork(
        task,
        events,
        "n2",  # parent is n1, so should fork from n1 and replace n2's action
        "wi_edit",
        generate=lambda convs, _seeds: [{"text": SUBMIT, "finish": "stop", "output_tokens": 5} for _ in convs],
        start=lambda t: worlds.append(FakeWorld(t)) or worlds[-1],
        snapshot=lambda w, _ttl: FakeSnapshot("s0", w.files),
        fork=lambda s: worlds.append(FakeWorld(task, files=s.files)) or worlds[-1],
        score=lambda t, s: s == t.solution,
        on_event=lambda ev: emitted.append(ev),
        config=WhatIfConfig(mode="edit_action", action=override_action, samples=1, max_steps=10),
    )

    assert summary["fork_from_node_id"] == "n1"
    assert summary["leaves_scored"] == 1
    assert summary["leaves_solved"] == 1
    first_node = next(e for e in emitted if e["type"] == "node")
    assert first_node["node_id"] == "wi_edit_n0"
    assert first_node["parent_id"] == "n1"
    assert first_node["depth"] == 2
    assert all(w.closed for w in worlds)


def test_whatif_edit_action_submit_on_step_one() -> None:
    task = TASKS[0]
    events = _sample_events(task)
    worlds: list[FakeWorld] = []

    def fail_generate(_convs, _seeds):
        raise AssertionError("generate should not be called when step 1 is submit")

    summary = run_whatif_fork(
        task,
        events,
        "n1",
        "wi_sub",
        generate=fail_generate,
        start=lambda t: worlds.append(FakeWorld(t)) or worlds[-1],
        snapshot=lambda w, _ttl: FakeSnapshot("s0", w.files),
        fork=lambda s: worlds.append(FakeWorld(task, files=s.files)) or worlds[-1],
        score=lambda t, s: s == t.solution,
        config=WhatIfConfig(mode="edit_action", action=SUBMIT, samples=2, max_steps=10),
    )

    assert summary["leaves_scored"] == 1
    assert summary["leaves_solved"] == 0
    assert all(w.closed for w in worlds)
