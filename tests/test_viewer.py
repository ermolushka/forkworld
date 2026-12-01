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


def test_curve_whatif_endpoints_auth_quota_and_merged_diffs(tmp_path: Path) -> None:
    runs_dir = _make_sample_runs(tmp_path)
    run_id = "20261130-120000-train"
    tree_id = "pkg-002"
    run_dir = runs_dir / run_id

    # Seed a saved curve and a saved what-if fork
    _write_jsonl(
        run_dir / "curves" / f"{tree_id}__n2__c1.jsonl",
        [
            {"type": "curve_start", "curve_id": f"{tree_id}__n2__c1", "tree_id": tree_id, "leaf_id": "n2", "t": 1.0},
            {"type": "curve_point", "depth": 0, "node_id": "n0", "solved": 2, "total": 2, "rate": 1.0, "ci_low": 0.34, "ci_high": 1.0, "t": 2.0},
            {"type": "curve_done", "curve_id": f"{tree_id}__n2__c1", "points": [{"depth": 0, "node_id": "n0", "solved": 2, "total": 2, "rate": 1.0}], "collapse": None, "t": 3.0},
        ],
    )
    _write_jsonl(
        run_dir / "whatif" / tree_id / "wi_saved.jsonl",
        [
            {"type": "whatif_start", "fork_id": "wi_saved", "tree_id": tree_id, "mode": "hint", "target_node_id": "n2", "fork_from_node_id": "n2", "t": 1.0},
            {
                "type": "node",
                "node_id": "wi_saved_n0",
                "parent_id": "n2",
                "depth": 2,
                "whatif_id": "wi_saved",
                "tool_calls": [{"name": "edit_file", "arguments": {"path": "app.py", "old": "return a * b", "new": "return a + b"}}],
                "diff": "--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a * b\n+    return a + b\n",
                "status": "success",
                "reward": 1.0,
                "t": 2.0,
            },
            {"type": "whatif_done", "fork_id": "wi_saved", "leaves_scored": 1, "leaves_solved": 1, "any_solved": True, "t": 3.0},
        ],
    )

    # Without password configured -> 503 on POST
    app_disabled = create_app(runs_dir)
    c_dis = TestClient(app_disabled)
    assert c_dis.get("/api/capabilities").json()["live_enabled"] is False
    assert c_dis.post(f"/api/runs/{run_id}/trees/{tree_id}/curve", json={"leaf_id": "n2"}).status_code == 503

    # With password and daily_limit=2
    spawned: list[tuple] = []
    app = create_app(
        runs_dir,
        demo_password="secret",
        daily_limit=2,
        spawn_curve=lambda *args: spawned.append(("curve", *args)),
        spawn_whatif=lambda *args: spawned.append(("whatif", *args)),
    )
    client = TestClient(app)

    cap = client.get("/api/capabilities").json()
    assert cap == {"live_enabled": True, "daily_limit": 2, "remaining_today": 2}

    # Read endpoints & SSE
    curves = client.get(f"/api/runs/{run_id}/trees/{tree_id}/curves").json()["curves"]
    assert len(curves) == 1
    assert curves[0]["curve_id"] == f"{tree_id}__n2__c1"

    with client.stream("GET", f"/api/runs/{run_id}/trees/{tree_id}/curves/{tree_id}__n2__c1/stream") as resp:
        assert resp.status_code == 200
        c_body = "".join(resp.iter_text())
    assert "event: curve_done" in c_body

    whatifs = client.get(f"/api/runs/{run_id}/trees/{tree_id}/whatifs").json()["whatifs"]
    assert len(whatifs) == 1
    assert whatifs[0]["fork_id"] == "wi_saved"

    with client.stream("GET", f"/api/runs/{run_id}/trees/{tree_id}/whatif/wi_saved/stream") as resp:
        assert resp.status_code == 200
        w_body = "".join(resp.iter_text())
    assert "event: whatif_done" in w_body

    # Merged diff works for what-if node against base node
    wi_diff = client.get(f"/api/runs/{run_id}/trees/{tree_id}/diff?node=wi_saved_n0&other=n1").json()
    assert wi_diff["from_root_diff"] != ""
    assert wi_diff["sibling_diff"] == ""  # both n1 and wi_saved_n0 end with return a + b

    # Auth check: wrong password -> 401
    assert (
        client.post(
            f"/api/runs/{run_id}/trees/{tree_id}/curve",
            headers={"X-Forkworld-Password": "wrong"},
            json={"leaf_id": "n2"},
        ).status_code
        == 401
    )

    # Valid POSTs consume quota (2 allowed, 3rd -> 429)
    r1 = client.post(
        f"/api/runs/{run_id}/trees/{tree_id}/curve",
        headers={"X-Forkworld-Password": "secret"},
        json={"leaf_id": "n2"},
    )
    assert r1.status_code == 200
    assert r1.json()["remaining_today"] == 1

    r2 = client.post(
        f"/api/runs/{run_id}/trees/{tree_id}/whatif",
        headers={"X-Forkworld-Password": "secret"},
        json={"node_id": "n2", "mode": "hint", "hint": "use +"},
    )
    assert r2.status_code == 200
    assert r2.json()["remaining_today"] == 0

    r3 = client.post(
        f"/api/runs/{run_id}/trees/{tree_id}/curve",
        headers={"X-Forkworld-Password": "secret"},
        json={"leaf_id": "n2"},
    )
    assert r3.status_code == 429
    assert len(spawned) == 2
