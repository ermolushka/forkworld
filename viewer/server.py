"""FastAPI + SSE backend for the Forkworld tree viewer."""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
from collections.abc import Callable
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from viewer.data import (
    _read_json,
    compute_node_diffs,
    list_runs,
    list_trees,
    load_events,
    load_task_files,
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


def create_app(
    runs_dir: Path,
    reload_fn: Callable[[], None] | None = None,
    web_dir: Path | None = None,
) -> FastAPI:
    """Create the FastAPI application serving tree logs, diffs, SSE, and static UI."""
    resolved_web = web_dir or DEFAULT_WEB_DIR
    app = FastAPI(title="Forkworld Viewer")

    reload_lock = threading.Lock()
    last_reload = 0.0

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
        try:
            return compute_node_diffs(events, node, other_id=other, initial_files=initial_files)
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
                    events, done = load_events(run_dir, tree_id)
                except FileNotFoundError:
                    events, done = [], False

                while idx < len(events):
                    ev = events[idx]
                    ev_type = ev.get("type", "message")
                    yield _sse_frame(ev_type, ev, event_id=idx)
                    idx += 1
                    last_ping = time.monotonic()
                    if ev_type == "tree_done":
                        yield _sse_frame("stream_end", {"reason": "tree_done"})
                        return

                if done and idx >= len(events):
                    yield _sse_frame("stream_end", {"reason": "tree_done"})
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

    if resolved_web.is_dir():
        app.mount("/static", StaticFiles(directory=str(resolved_web)), name="static")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Forkworld tree viewer locally.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/trees"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    app = create_app(args.runs_dir)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
