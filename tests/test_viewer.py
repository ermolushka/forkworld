"""Unit and API tests for the Forkworld tree viewer."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from viewer.data import (
    compute_node_diffs,
    list_runs,
    list_trees,
    load_events,
    reconstruct_sources,
    validate_segment,
)
from viewer.server import create_app


def _write_jsonl(path: Path, rows: list[dict | str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [row if isinstance(row, str) else json.dumps(row) for row in rows]
    path.write_text("\n".join(lines) + "\n")


def _make_sample_runs(tmp_path: Path) -> Path:
    runs_dir = tmp_path / "runs"

    # Linear run (no events/ or trees.jsonl) should be ignored by list_runs
    linear = runs_dir / "20261128-100000-linear"
    (linear / "default").mkdir(parents=True)
    _write_jsonl(linear / "default" / "episodes.jsonl", [{"task": "t1", "solved": False}])

    # Older tree run (in progress, no summary.json)
    r1 = runs_dir / "20261129-120000-train"
    _write_jsonl(
        r1 / "events" / "pkg-001.jsonl",
        [
            {"type": "tree_start", "tree_id": "pkg-001", "task": "pkg-001", "package": "pkg", "bugs": ["operator"], "t": 1.0},
            {"type": "node", "tree_id": "pkg-001", "node_id": "n0", "parent_id": None, "depth": 0, "status": "running", "t": 2.0},
        ],
    )

    # Newer tree run with tasks.jsonl, summary.json, and completed tree
    r2 = runs_dir / "20261130-120000-train"
    (r2 / "config.json").parent.mkdir(parents=True, exist_ok=True)
    (r2 / "config.json").write_text(json.dumps({"model": "Qwen/Qwen3-1.7B", "tasks": 1, "branch_at": [0], "branch_factor": 2}))
    (r2 / "summary.json").write_text(
        json.dumps(
            {
                "state": "done",
                "results": {
                    "trees": 1,
                    "trees_with_solve": 1,
                    "tree_solve_rate": 1.0,
                    "mixed_branch_points": 1,
                    "branch_points": 1,
                    "prefix_reuse": 0.25,
                },
                "estimated_usd": {"sandbox": 0.1},
            }
        )
    )
    _write_jsonl(
        r2 / "tasks.jsonl",
        [
            {
                "id": "pkg-002",
                "files": {"app.py": "def add(a, b):\n    return a - b\n"},
                "solution": {},
                "n_tests": 1,
                "package": "pkg",
                "bugs": ["operator"],
            }
        ],
    )
    _write_jsonl(
        r2 / "events" / "pkg-002.jsonl",
        [
            {"type": "tree_start", "tree_id": "pkg-002", "task": "pkg-002", "package": "pkg", "bugs": ["operator"], "t": 10.0},
            {"type": "node", "tree_id": "pkg-002", "node_id": "n0", "parent_id": None, "depth": 0, "status": "running", "t": 11.0},
            {
                "type": "node",
                "tree_id": "pkg-002",
                "node_id": "n1",
                "parent_id": "n0",
                "depth": 1,
                "action": "fix",
                "tool_calls": [{"name": "edit_file", "arguments": {"path": "app.py", "old": "return a - b", "new": "return a + b"}}],
                "observation": "edited app.py",
                "observation_summary": "edited app.py",
                "diff": "--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a + b\n",
                "status": "success",
                "reward": 1.0,
                "solved": True,
                "tokens": 20,
                "t": 12.0,
            },
            {
                "type": "node",
                "tree_id": "pkg-002",
                "node_id": "n2",
                "parent_id": "n0",
                "depth": 1,
                "action": "wrong",
                "tool_calls": [{"name": "edit_file", "arguments": {"path": "app.py", "old": "return a - b", "new": "return a * b"}}],
                "observation": "edited app.py",
                "observation_summary": "edited app.py",
                "diff": "--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a * b\n",
                "status": "failed",
                "reward": 0.0,
                "solved": False,
                "tokens": 20,
                "t": 12.5,
            },
            {
                "type": "tree_done",
                "tree_id": "pkg-002",
                "values": {"n0": 0.5, "n1": 1.0, "n2": 0.0},
                "advantages": {"n0": None, "n1": 1.0, "n2": -1.0},
                "metrics": {
                    "leaves_scored": 2,
                    "leaves_solved": 1,
                    "any_solved": True,
                    "branch_points": 1,
                    "mixed_branch_points": 1,
                    "steps_used": 2,
                    "equivalent_linear_steps": 2,
                    "steps_saved": 0,
                    "prefix_reuse": 0.0,
                },
                "t": 13.0,
            },
        ],
    )
    return runs_dir


def test_validate_segment_rejects_traversal() -> None:
    assert validate_segment("20261130-120000-train") == "20261130-120000-train"
    for bad in ["", ".", "..", "../etc", "a/b", "a\\b", "a\x00b"]:
        try:
            validate_segment(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad!r}")


def test_list_runs_ignores_linear_and_sorts_newest_first(tmp_path: Path) -> None:
    runs_dir = _make_sample_runs(tmp_path)
    runs = list_runs(runs_dir)
    assert [r["run_id"] for r in runs] == ["20261130-120000-train", "20261129-120000-train"]
    assert runs[0]["state"] == "done"
    assert runs[0]["tree_solve_rate"] == 1.0
    assert runs[1]["state"] == "unknown"


def test_list_trees_handles_done_and_running(tmp_path: Path) -> None:
    runs_dir = _make_sample_runs(tmp_path)
    t2 = list_trees(runs_dir / "20261130-120000-train")
    assert len(t2) == 1
    assert t2[0]["status"] == "done"
    assert t2[0]["mixed_branch_points"] == 1
    assert t2[0]["any_solved"] is True

    t1 = list_trees(runs_dir / "20261129-120000-train")
    assert len(t1) == 1
    assert t1[0]["status"] == "running"


def test_load_events_skips_truncated_line(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _write_jsonl(
        run_dir / "events" / "t1.jsonl",
        [
            {"type": "tree_start", "tree_id": "t1"},
            '{"type": "node", "truncated": ',
        ],
    )
    events, done = load_events(run_dir, "t1")
    assert len(events) == 1
    assert done is False


def test_reconstruct_sources_and_compute_diffs(tmp_path: Path) -> None:
    runs_dir = _make_sample_runs(tmp_path)
    events, _ = load_events(runs_dir / "20261130-120000-train", "pkg-002")
    initial = {"app.py": "def add(a, b):\n    return a - b\n"}
    sources = reconstruct_sources(events, initial)
    assert "return a + b" in sources["n1"]["app.py"]
    assert "return a * b" in sources["n2"]["app.py"]

    diff = compute_node_diffs(events, "n1", other_id="n2", initial_files=initial)
    assert diff["direct_siblings"] == ["n2"]
    assert "-    return a - b" in diff["from_root_diff"]
    assert "+    return a + b" in diff["from_root_diff"]
    assert "-    return a * b" in diff["sibling_diff"]
    assert "+    return a + b" in diff["sibling_diff"]

    # Gracefully handles missing initial_files
    diff_no_init = compute_node_diffs(events, "n1", other_id="n2", initial_files=None)
    assert diff_no_init["step_diff"]
    assert diff_no_init["from_root_diff"] == ""
    assert diff_no_init["sibling_diff"] == ""


def test_fastapi_endpoints_and_sse(tmp_path: Path) -> None:
    runs_dir = _make_sample_runs(tmp_path)
    reloads = 0

    def reload_fn() -> None:
        nonlocal reloads
        reloads += 1

    app = create_app(runs_dir, reload_fn=reload_fn)
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/health").json()["status"] == "ok"

    runs_resp = client.get("/api/runs")
    assert runs_resp.status_code == 200
    assert len(runs_resp.json()["runs"]) == 2
    assert reloads >= 1

    trees_resp = client.get("/api/runs/20261130-120000-train/trees")
    assert trees_resp.status_code == 200
    assert trees_resp.json()["trees"][0]["tree_id"] == "pkg-002"

    ev_resp = client.get("/api/runs/20261130-120000-train/trees/pkg-002/events")
    assert ev_resp.status_code == 200
    assert ev_resp.json()["done"] is True
    assert len(ev_resp.json()["events"]) == 5

    diff_resp = client.get("/api/runs/20261130-120000-train/trees/pkg-002/diff?node=n1&other=n2")
    assert diff_resp.status_code == 200
    assert "+    return a + b" in diff_resp.json()["sibling_diff"]

    assert client.get("/api/runs/a%5Cb/trees").status_code == 400
    assert client.get("/api/runs/missing/trees").status_code == 404
    assert client.get("/api/runs/20261130-120000-train/trees/pkg-002/diff?node=nope").status_code == 404

    with client.stream("GET", "/api/runs/20261130-120000-train/trees/pkg-002/stream?from_index=3") as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
    assert "id: 3" in body
    assert "event: tree_done" in body
    assert "event: stream_end" in body
