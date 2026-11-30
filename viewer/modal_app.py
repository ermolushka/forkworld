"""Modal web endpoint for the Forkworld tree viewer (CPU-only, scales to zero)."""

from pathlib import Path

import modal

from viewer.server import create_app

app = modal.App("forkworld-viewer")
runs = modal.Volume.from_name("forkworld-runs", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi>=0.115", "uvicorn>=0.32")
    .add_local_python_source("forkworld", "viewer")
    .add_local_dir("viewer/web", remote_path="/root/viewer_web")
)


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
    return create_app(Path("/runs"), reload_fn=runs.reload, web_dir=Path("/root/viewer_web"))
