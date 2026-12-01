"""FastAPI + SSE backend for the Forkworld tree viewer."""

from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import os
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from forkworld.replay import rebuild_nodes
from viewer.data import (
    QuotaTracker,
    _read_json,
    compute_node_diffs,
    list_curves,
    list_runs,
    list_trees,
    list_whatifs,
    load_all_whatif_events,
    load_curve_events,
    load_events,
    load_task_files,
    load_whatif_events,
    validate_segment,
)

DEFAULT_WEB_DIR = Path(__file__).parent / "web"
RELOAD_MIN_INTERVAL = 1.5
SSE_POLL_INTERVAL = 0.5
SSE_KEEPALIVE_INTERVAL = 15.0
SSE_TIMEOUT = 300.0


def _sse_frame(event_type: str, data: dict, event_id: int | None = None) -> str:
    lines: list[str] = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    lines.append(f"event: {event_type}")
    lines.append(f"data: {json.dumps(data)}")
    return "\n".join(lines) + "\n\n"


class CurveRequest(BaseModel):
    leaf_id: str
    rollouts_per_step: int = Field(default=4, ge=1, le=8)
    anchors: int = Field(default=4, ge=2, le=8)
    bisect_rounds: int = Field(default=2, ge=0, le=5)


class WhatIfRequest(BaseModel):
    node_id: str
    mode: str = Field(default="hint", pattern="^(hint|edit_action)$")
    hint: str = ""
    action: str = ""
    samples: int = Field(default=2, ge=1, le=4)


def create_app(
    runs_dir: Path,
    reload_fn: Callable[[], None] | None = None,
    commit_fn: Callable[[], None] | None = None,
    web_dir: Path | None = None,
    demo_password: str | None = None,
    daily_limit: int = 10,
    spawn_curve: Callable[[str, str, str, str, dict], None] | None = None,
    spawn_whatif: Callable[[str, str, str, str, dict], None] | None = None,
) -> FastAPI:
    """Create the FastAPI application serving tree logs, diffs, SSE, and static UI."""
    resolved_web = web_dir or DEFAULT_WEB_DIR
    app = FastAPI(title="Forkworld Viewer")

    reload_lock = threading.Lock()
    last_reload = 0.0
    quota = QuotaTracker(runs_dir, daily_limit, reload_fn=reload_fn, commit_fn=commit_fn)

    def maybe_reload() -> None:
        nonlocal last_reload
        if reload_fn is None:
            return
        with reload_lock:
            now = time.monotonic()
            if now - last_reload >= RELOAD_MIN_INTERVAL:
                reload_fn()
                last_reload = now

    def resolve_run_dir(run_id: str) -> Path:
        try:
            validate_segment(run_id)
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        run_dir = runs_dir / run_id
        if not run_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"run not found: {run_id}")
        return run_dir

    def validate_tree_id(tree_id: str) -> str:
        try:
            return validate_segment(tree_id)
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(resolved_web / "index.html")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "runs_dir": str(runs_dir)}

    @app.get("/api/runs")
    def api_runs() -> dict:
        maybe_reload()
        return {"runs": list_runs(runs_dir)}

    @app.get("/api/runs/{run_id}/trees")
    def api_trees(run_id: str) -> dict:
        maybe_reload()
        run_dir = resolve_run_dir(run_id)
        return {
            "run_id": run_id,
            "summary": _read_json(run_dir / "summary.json"),
            "config": _read_json(run_dir / "config.json"),
            "trees": list_trees(run_dir),
        }

    @app.get("/api/runs/{run_id}/trees/{tree_id}/events")
    def api_events(run_id: str, tree_id: str) -> dict:
        maybe_reload()
        run_dir = resolve_run_dir(run_id)
        validate_tree_id(tree_id)
        try:
            events, done = load_events(run_dir, tree_id)
        except FileNotFoundError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err
        return {"run_id": run_id, "tree_id": tree_id, "events": events, "done": done}

    @app.get("/api/runs/{run_id}/trees/{tree_id}/diff")
    def api_diff(
        run_id: str,
        tree_id: str,
        node: str = Query(...),
        other: str | None = Query(default=None),
    ) -> dict:
        maybe_reload()
        run_dir = resolve_run_dir(run_id)
        validate_tree_id(tree_id)
        try:
            events, _ = load_events(run_dir, tree_id)
        except FileNotFoundError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err
        start_ev = next((e for e in events if e.get("type") == "tree_start"), {})
        task_id = start_ev.get("task") or tree_id
        initial_files = load_task_files(run_dir, task_id)
        merged_events = events + load_all_whatif_events(run_dir, tree_id)
        try:
            return compute_node_diffs(merged_events, node, other_id=other, initial_files=initial_files)
        except KeyError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err

    @app.get("/api/runs/{run_id}/trees/{tree_id}/stream")
    async def api_stream(
        request: Request,
        run_id: str,
        tree_id: str,
        from_index: int = Query(default=0, ge=0),
    ) -> StreamingResponse:
        maybe_reload()
        run_dir = resolve_run_dir(run_id)
        validate_tree_id(tree_id)
        if not (run_dir / "events" / f"{tree_id}.jsonl").is_file():
            raise HTTPException(status_code=404, detail=f"no event log for tree {tree_id}")

        return _stream_helper(
            request,
            lambda: load_events(run_dir, tree_id),
            {"tree_done"},
            from_index,
        )

    def _require_live_auth(request: Request) -> None:
        if not demo_password:
            raise HTTPException(status_code=503, detail="Live GPU jobs are not configured on this server.")
        provided = request.headers.get("x-forkworld-password", "")
        if not hmac.compare_digest(provided, demo_password):
            raise HTTPException(status_code=401, detail="Invalid password.")

    def _validate_node_exists(run_dir: Path, tree_id: str, node_id: str) -> None:
        try:
            events, _ = load_events(run_dir, tree_id)
        except FileNotFoundError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err
        nodes = rebuild_nodes(events)
        if node_id not in nodes:
            raise HTTPException(status_code=404, detail=f"node not found: {node_id}")

    def _stream_helper(
        request: Request,
        load_fn: Callable[[], tuple[list[dict], bool]],
        done_types: set[str],
        from_index: int,
    ) -> StreamingResponse:
        cursor = from_index
        last_event_id = request.headers.get("last-event-id")
        if last_event_id is not None:
            try:
                cursor = max(cursor, int(last_event_id) + 1)
            except ValueError:
                pass

        async def event_generator():
            idx = cursor
            started = time.monotonic()
            last_ping = started
            while True:
                if await request.is_disconnected():
                    break
                maybe_reload()
                try:
                    events, done = load_fn()
                except FileNotFoundError:
                    events, done = [], False

                while idx < len(events):
                    ev = events[idx]
                    ev_type = ev.get("type", "message")
                    yield _sse_frame(ev_type, ev, event_id=idx)
                    idx += 1
                    last_ping = time.monotonic()
                    if ev_type in done_types:
                        yield _sse_frame("stream_end", {"reason": ev_type})
                        return

                if done and idx >= len(events):
                    yield _sse_frame("stream_end", {"reason": "done"})
                    return

                now = time.monotonic()
                if now - started >= SSE_TIMEOUT:
                    yield _sse_frame("stream_end", {"reason": "timeout"})
                    return

                if now - last_ping >= SSE_KEEPALIVE_INTERVAL:
                    yield ": keepalive\n\n"
                    last_ping = now

                await asyncio.sleep(SSE_POLL_INTERVAL)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/capabilities")
    def api_capabilities() -> dict:
        return {
            "live_enabled": bool(demo_password and (spawn_curve or spawn_whatif)),
            "daily_limit": daily_limit,
            "remaining_today": quota.remaining(),
        }

    @app.get("/api/runs/{run_id}/trees/{tree_id}/curves")
    def api_curves(run_id: str, tree_id: str) -> dict:
        maybe_reload()
        run_dir = resolve_run_dir(run_id)
        validate_tree_id(tree_id)
        return {"run_id": run_id, "tree_id": tree_id, "curves": list_curves(run_dir, tree_id)}

    @app.get("/api/runs/{run_id}/trees/{tree_id}/curves/{curve_id}/events")
    def api_curve_events(run_id: str, tree_id: str, curve_id: str) -> dict:
        maybe_reload()
        run_dir = resolve_run_dir(run_id)
        validate_tree_id(tree_id)
        try:
            validate_segment(curve_id)
            events, done = load_curve_events(run_dir, curve_id)
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        except FileNotFoundError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err
        return {"run_id": run_id, "tree_id": tree_id, "curve_id": curve_id, "events": events, "done": done}

    @app.get("/api/runs/{run_id}/trees/{tree_id}/curves/{curve_id}/stream")
    async def api_curve_stream(
        request: Request,
        run_id: str,
        tree_id: str,
        curve_id: str,
        from_index: int = Query(default=0, ge=0),
    ) -> StreamingResponse:
        maybe_reload()
        run_dir = resolve_run_dir(run_id)
        validate_tree_id(tree_id)
        try:
            validate_segment(curve_id)
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        if not (run_dir / "curves" / f"{curve_id}.jsonl").is_file():
            raise HTTPException(status_code=404, detail=f"no curve event log for {curve_id}")
        return _stream_helper(
            request,
            lambda: load_curve_events(run_dir, curve_id),
            {"curve_done", "curve_error"},
            from_index,
        )

    @app.post("/api/runs/{run_id}/trees/{tree_id}/curve")
    def api_start_curve(
        request: Request,
        run_id: str,
        tree_id: str,
        body: CurveRequest,
    ) -> dict:
        _require_live_auth(request)
        if spawn_curve is None:
            raise HTTPException(status_code=503, detail="Curve runner is not configured.")
        maybe_reload()
        run_dir = resolve_run_dir(run_id)
        validate_tree_id(tree_id)
        _validate_node_exists(run_dir, tree_id, body.leaf_id)

        allowed, remaining = quota.consume(
            "curve", {"run_id": run_id, "tree_id": tree_id, "leaf_id": body.leaf_id, "t": time.time()}
        )
        if not allowed:
            raise HTTPException(status_code=429, detail="Daily live demo quota reached.")

        curve_id = f"{tree_id}__{body.leaf_id}__{uuid.uuid4().hex[:8]}"
        curves_dir = run_dir / "curves"
        curves_dir.mkdir(parents=True, exist_ok=True)
        queued_ev = {
            "type": "curve_queued",
            "curve_id": curve_id,
            "tree_id": tree_id,
            "leaf_id": body.leaf_id,
            "t": time.time(),
        }
        (curves_dir / f"{curve_id}.jsonl").write_text(json.dumps(queued_ev) + "\n")
        if commit_fn is not None:
            commit_fn()

        options = {
            "rollouts_per_step": body.rollouts_per_step,
            "anchors": body.anchors,
            "bisect_rounds": body.bisect_rounds,
        }
        spawn_curve(run_id, tree_id, body.leaf_id, curve_id, options)
        return {
            "curve_id": curve_id,
            "stream_url": f"/api/runs/{run_id}/trees/{tree_id}/curves/{curve_id}/stream",
            "remaining_today": remaining,
        }

    @app.get("/api/runs/{run_id}/trees/{tree_id}/whatifs")
    def api_whatifs(run_id: str, tree_id: str) -> dict:
        maybe_reload()
        run_dir = resolve_run_dir(run_id)
        validate_tree_id(tree_id)
        return {"run_id": run_id, "tree_id": tree_id, "whatifs": list_whatifs(run_dir, tree_id)}

    @app.get("/api/runs/{run_id}/trees/{tree_id}/whatif/{fork_id}/events")
    def api_whatif_events(run_id: str, tree_id: str, fork_id: str) -> dict:
        maybe_reload()
        run_dir = resolve_run_dir(run_id)
        validate_tree_id(tree_id)
        try:
            validate_segment(fork_id)
            events, done = load_whatif_events(run_dir, tree_id, fork_id)
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        except FileNotFoundError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err
        return {"run_id": run_id, "tree_id": tree_id, "fork_id": fork_id, "events": events, "done": done}

    @app.get("/api/runs/{run_id}/trees/{tree_id}/whatif/{fork_id}/stream")
    async def api_whatif_stream(
        request: Request,
        run_id: str,
        tree_id: str,
        fork_id: str,
        from_index: int = Query(default=0, ge=0),
    ) -> StreamingResponse:
        maybe_reload()
        run_dir = resolve_run_dir(run_id)
        validate_tree_id(tree_id)
        try:
            validate_segment(fork_id)
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        if not (run_dir / "whatif" / tree_id / f"{fork_id}.jsonl").is_file():
            raise HTTPException(status_code=404, detail=f"no whatif event log for {tree_id}/{fork_id}")
        return _stream_helper(
            request,
            lambda: load_whatif_events(run_dir, tree_id, fork_id),
            {"whatif_done", "whatif_error"},
            from_index,
        )

    @app.post("/api/runs/{run_id}/trees/{tree_id}/whatif")
    def api_start_whatif(
        request: Request,
        run_id: str,
        tree_id: str,
        body: WhatIfRequest,
    ) -> dict:
        _require_live_auth(request)
        if spawn_whatif is None:
            raise HTTPException(status_code=503, detail="What-if runner is not configured.")
        maybe_reload()
        run_dir = resolve_run_dir(run_id)
        validate_tree_id(tree_id)
        _validate_node_exists(run_dir, tree_id, body.node_id)

        allowed, remaining = quota.consume(
            "whatif", {"run_id": run_id, "tree_id": tree_id, "node_id": body.node_id, "mode": body.mode, "t": time.time()}
        )
        if not allowed:
            raise HTTPException(status_code=429, detail="Daily live demo quota reached.")

        fork_id = f"wi_{uuid.uuid4().hex[:6]}"
        whatif_dir = run_dir / "whatif" / tree_id
        whatif_dir.mkdir(parents=True, exist_ok=True)
        queued_ev = {
            "type": "whatif_queued",
            "fork_id": fork_id,
            "tree_id": tree_id,
            "target_node_id": body.node_id,
            "mode": body.mode,
            "hint": body.hint,
            "action": body.action,
            "samples": body.samples,
            "t": time.time(),
        }
        (whatif_dir / f"{fork_id}.jsonl").write_text(json.dumps(queued_ev) + "\n")
        if commit_fn is not None:
            commit_fn()

        options = {
            "mode": body.mode,
            "hint": body.hint,
            "action": body.action,
            "samples": body.samples,
        }
        spawn_whatif(run_id, tree_id, body.node_id, fork_id, options)
        return {
            "fork_id": fork_id,
            "stream_url": f"/api/runs/{run_id}/trees/{tree_id}/whatif/{fork_id}/stream",
            "remaining_today": remaining,
        }

    if resolved_web.is_dir():
        app.mount("/static", StaticFiles(directory=str(resolved_web)), name="static")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Forkworld tree viewer locally.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/trees"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--demo-password", default=os.environ.get("FORKWORLD_DEMO_PASSWORD"))
    parser.add_argument(
        "--daily-limit",
        type=int,
        default=int(os.environ.get("FORKWORLD_DAILY_LIMIT", "10")),
    )
    args = parser.parse_args()
    app = create_app(
        args.runs_dir,
        demo_password=args.demo_password,
        daily_limit=args.daily_limit,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
