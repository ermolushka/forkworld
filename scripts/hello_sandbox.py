"""Day 1 probe: run a sandbox, fork it, and check the behaviour we plan to rely on.

    uv run python scripts/hello_sandbox.py

Prints one line per check and exits non-zero if any check fails.
Timings are single samples, not a benchmark.
"""

import sys
import time

import modal
import modal.experimental

SANDBOX = dict(cpu=0.25, memory=512, timeout=180, idle_timeout=60, block_network=True)
SNAPSHOT_TTL = 3600  # seconds; images are also deleted at the end

checks: list[bool] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    checks.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}".rstrip(), flush=True)


def timed(label: str, fn):
    start = time.perf_counter()
    result = fn()
    print(f"time  {label}: {time.perf_counter() - start:.2f}s", flush=True)
    return result


def sh(sandbox: modal.Sandbox, command: str) -> tuple[int, str]:
    process = sandbox.exec("bash", "-c", command, timeout=30)
    output = process.stdout.read() + process.stderr.read()
    return process.wait(), output.strip()


def main() -> int:
    app = modal.App.lookup("forkworld", create_if_missing=True)
    image = modal.Image.debian_slim(python_version="3.12").pip_install("pytest==9.2.0")
    sandboxes: list[modal.Sandbox] = []
    snapshots: list[modal.Image] = []

    def create(label: str, from_image: modal.Image = image) -> modal.Sandbox:
        def start() -> modal.Sandbox:
            sandbox = modal.Sandbox.create(app=app, image=from_image, **SANDBOX)
            sandboxes.append(sandbox)
            sh(sandbox, "true")  # create() returns early; wait until it can run commands
            return sandbox

        return timed(f"create + first command ({label})", start)

    try:
        with modal.enable_output():
            source = create("source")

        code, out = sh(source, "python --version && pytest --version")
        check("runs a command", code == 0, out.replace("\n", ", "))

        code, _ = sh(
            source,
            "python -c \"import socket; socket.create_connection(('1.1.1.1', 443), 5)\"",
        )
        check("outbound network is blocked", code != 0)

        sh(source, "mkdir -p /workspace && echo base > /workspace/state.txt")

        full = timed("snapshot_filesystem", lambda: source.snapshot_filesystem(ttl=SNAPSHOT_TTL))
        snapshots.append(full)
        code, out = sh(source, "cat /workspace/state.txt")
        check("source keeps running after filesystem snapshot", code == 0 and out == "base")

        directory = timed(
            "snapshot_directory",
            lambda: source.snapshot_directory("/workspace", ttl=SNAPSHOT_TTL),
        )
        snapshots.append(directory)
        code, out = sh(source, "cat /workspace/state.txt")
        check("source keeps running after directory snapshot", code == 0 and out == "base")

        sh(source, "echo source-later > /workspace/state.txt")
        left = create("fork A, filesystem snapshot", full)
        right = create("fork B, filesystem snapshot", full)
        check(
            "forks start from the snapshot, not the later source state",
            sh(left, "cat /workspace/state.txt")[1] == "base"
            and sh(right, "cat /workspace/state.txt")[1] == "base",
        )

        sh(left, "echo left > /workspace/state.txt")
        check(
            "forks are isolated",
            sh(right, "cat /workspace/state.txt")[1] == "base"
            and sh(source, "cat /workspace/state.txt")[1] == "source-later",
        )
        code, _ = sh(
            left,
            "python -c \"import socket; socket.create_connection(('1.1.1.1', 443), 5)\"",
        )
        check("network is blocked in a fork", code != 0)

        warm = create("warm sandbox")
        timed("mount_image", lambda: warm.mount_image("/workspace", directory))
        code, out = sh(warm, "cat /workspace/state.txt")
        check("directory snapshot mounts into a running sandbox", code == 0 and out == "base", out)

        sh(warm, "echo warm > /workspace/state.txt")

        def reset() -> None:  # mounting over an existing mount raises InvalidError
            warm.unmount_image("/workspace")
            warm.mount_image("/workspace", directory)

        timed("unmount + mount (reset)", reset)
        code, out = sh(warm, "cat /workspace/state.txt")
        check("remounting resets a warm sandbox", code == 0 and out == "base", out)
    finally:
        for sandbox in sandboxes:
            try:
                sandbox.terminate()
                sandbox.detach()
            except Exception as error:  # keep cleaning up the rest
                print(f"cleanup: sandbox {sandbox.object_id}: {error!r}")
        for snapshot in snapshots:
            try:
                modal.experimental.image_delete(snapshot.object_id)
                print(f"cleanup: deleted snapshot {snapshot.object_id}")
            except Exception as error:
                print(f"cleanup: snapshot {snapshot.object_id}: {error!r}")

    print(f"{sum(checks)}/{len(checks)} checks passed")
    return 0 if checks and all(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
