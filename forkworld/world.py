"""A forkable world: one Modal Sandbox whose state is its filesystem.

Every tool call is a fresh command, and conversation history lives with the caller,
so a filesystem snapshot is enough to fork a world.
"""

import io
import posixpath
import shlex
import tarfile
import time
from dataclasses import dataclass

import modal
import modal.experimental

from forkworld.ledger import Ledger

APP_NAME = "forkworld"
WORKSPACE = "/workspace"
OUTPUT_LIMIT = 4000  # bytes of tool output returned to the agent

IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("pytest==9.2.0")
    # Without this, a quick same-size edit can leave a stale .pyc in use.
    .env({"PYTHONDONTWRITEBYTECODE": "1"})
)

# Arguments: timeout seconds, command, output limit. Keeps the head and tail of long output.
_RUNNER = r"""
timeout -k 2 "$1" bash -c "$2" > /tmp/.out 2>&1 < /dev/null
code=$?
size=$(stat -c %s /tmp/.out)
if [ "$size" -le "$3" ]; then
  cat /tmp/.out
else
  half=$(($3 / 2))
  head -c "$half" /tmp/.out
  printf '\n... [%s bytes cut] ...\n' "$((size - $3))"
  tail -c "$half" /tmp/.out
fi
exit "$code"
"""


@dataclass(frozen=True)
class SandboxSpec:
    cpu: float = 0.25
    memory: int = 512  # MiB
    timeout: int = 900  # maximum lifetime, seconds
    idle_timeout: int = 180


@dataclass(frozen=True)
class Result:
    exit_code: int
    output: str


def resolve(path: str) -> str:
    """Return the absolute form of `path`, which must stay inside the workspace."""
    full = posixpath.normpath(posixpath.join(WORKSPACE, path))
    if full != WORKSPACE and not full.startswith(WORKSPACE + "/"):
        raise ValueError(f"path is outside {WORKSPACE}: {path}")
    return full


def _pack_files(files: dict[str, str]) -> bytes:
    """Pack relative workspace files into a gzipped tar archive."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for path, content in files.items():
            rel = posixpath.relpath(resolve(path), WORKSPACE)
            if rel == ".":
                raise ValueError(f"cannot write file at workspace root: {path}")
            data = content.encode("utf-8")
            info = tarfile.TarInfo(name=rel)
            info.size = len(data)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def delete_snapshot(snapshot: modal.Image) -> None:
    """Delete a Modal snapshot image by its object ID."""
    modal.experimental.image_delete(snapshot.object_id)


class World:
    def __init__(self, sandbox: modal.Sandbox, spec: SandboxSpec, ledger: Ledger | None, started: float):
        self.sandbox = sandbox
        self.spec = spec
        self.ledger = ledger
        self._started = started
        self._closed = False

    @classmethod
    def _start(cls, app: modal.App, image: modal.Image, spec: SandboxSpec, ledger: Ledger | None) -> "World":
        started = time.time()
        sandbox = modal.Sandbox.create(
            app=app,
            image=image,
            cpu=spec.cpu,
            memory=spec.memory,
            timeout=spec.timeout,
            idle_timeout=spec.idle_timeout,
            block_network=True,
            tags={"project": APP_NAME},
        )
        return cls(sandbox, spec, ledger, started)

    @classmethod
    def create(
        cls,
        app: modal.App,
        files: dict[str, str],
        spec: SandboxSpec = SandboxSpec(),
        ledger: Ledger | None = None,
    ) -> "World":
        world = cls._start(app, IMAGE, spec, ledger)
        try:
            if files:
                blob = _pack_files(files)
                world.sandbox.filesystem.write_bytes(blob, "/tmp/.init.tar.gz")
                setup = world.sandbox.exec(
                    "bash",
                    "-c",
                    f"mkdir -p {WORKSPACE} && tar -xzf /tmp/.init.tar.gz -C {WORKSPACE} && rm -f /tmp/.init.tar.gz",
                    timeout=60,
                )
            else:
                setup = world.sandbox.exec("mkdir", "-p", WORKSPACE, timeout=60)
            if setup.wait() != 0:
                raise RuntimeError("could not create the workspace")
        except BaseException:
            world.close()
            raise
        return world

    @classmethod
    def fork(
        cls,
        app: modal.App,
        snapshot: modal.Image,
        spec: SandboxSpec = SandboxSpec(),
        ledger: Ledger | None = None,
    ) -> "World":
        return cls._start(app, snapshot, spec, ledger)

    def snapshot(self, ttl: int = 3600) -> modal.Image:
        return self.sandbox.snapshot_filesystem(ttl=ttl)

    def run(self, command: str, timeout: int = 30, limit: int = OUTPUT_LIMIT) -> Result:
        process = self.sandbox.exec(
            "bash", "-c", _RUNNER, "runner", str(timeout), command, str(limit),
            workdir=WORKSPACE, timeout=timeout + 15, text=False,
        )  # fmt: skip
        output = process.stdout.read().decode("utf-8", errors="replace")
        code = process.wait()
        if code == 124:
            output += f"\n[timed out after {timeout}s]"
        return Result(code, output)

    def read_file(self, path: str) -> Result:
        return self.run(f"cat -- {shlex.quote(resolve(path))}")

    def read_source(self, path: str) -> str:
        """Whole file, for scoring. Raises if it is missing or not UTF-8."""
        return self.sandbox.filesystem.read_text(resolve(path))

    def write_file(self, path: str, content: str) -> None:
        self.sandbox.filesystem.write_text(content, resolve(path))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.sandbox.terminate()
            self.sandbox.detach()
        finally:
            if self.ledger:
                self.ledger.record(
                    "sandbox", self.sandbox.object_id, time.time() - self._started,
                    self.spec.cpu, self.spec.memory,
                )  # fmt: skip

    def __enter__(self) -> "World":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
