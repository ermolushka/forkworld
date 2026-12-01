"""Modal web endpoint for the Forkworld tree viewer (CPU-only, scales to zero)."""

import os
from pathlib import Path

import modal

from forkworld import jobs
from viewer.server import create_app

app = modal.App("forkworld-viewer")
runs = modal.Volume.from_name("forkworld-runs", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi>=0.115", "uvicorn>=0.32")
    .add_local_python_source("forkworld", "viewer")
    .add_local_dir("viewer/web", remote_path="/root/viewer_web")
)


def _spawn_curve(run_id: str, tree_id: str, leaf_id: str, curve_id: str, options: dict) -> None:
    fn = modal.Function.from_name(jobs.app.name, jobs.CURVE_FUNCTION)
    fn.spawn(run_id, tree_id, leaf_id, curve_id, options)


def _spawn_whatif(run_id: str, tree_id: str, node_id: str, fork_id: str, options: dict) -> None:
    fn = modal.Function.from_name(jobs.app.name, jobs.WHATIF_FUNCTION)
    fn.spawn(run_id, tree_id, node_id, fork_id, options)


@app.function(
    image=image,
    cpu=0.5,
    memory=512,
    volumes={"/runs": runs},
    scaledown_window=60,
    timeout=600,
    max_containers=2,
)
@modal.asgi_app()
def web():
    """Serve the Forkworld tree viewer from the `forkworld-runs` Volume."""
    return create_app(
        Path("/runs"),
        reload_fn=runs.reload,
        commit_fn=runs.commit,
        web_dir=Path("/root/viewer_web"),
        demo_password=os.environ.get("FORKWORLD_DEMO_PASSWORD"),
        daily_limit=int(os.environ.get("FORKWORLD_DAILY_LIMIT", "10")),
        spawn_curve=_spawn_curve,
        spawn_whatif=_spawn_whatif,
    )
