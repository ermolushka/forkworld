"""Check worlds, tools, forks and scoring on real sandboxes.

    uv run python scripts/check_world.py
"""

import sys

import modal
import modal.experimental

from forkworld.agent import TEST_COMMAND
from forkworld.ledger import Ledger
from forkworld.score import score
from forkworld.tasks.smoke import TASKS
from forkworld.world import APP_NAME, SandboxSpec, World


def main() -> int:
    app = modal.App.lookup(APP_NAME, create_if_missing=True)
    ledger = Ledger("runs/ledger.jsonl")
    spec = SandboxSpec(timeout=180, idle_timeout=90)
    task = next(t for t in TASKS if t.id == "total")
    source = task.source_files[0]
    checks: list[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {'' if ok else detail}".rstrip(), flush=True)

    with modal.enable_output(), World.create(app, task.files, spec, ledger) as world:
        result = world.run(TEST_COMMAND)
        check("buggy task fails its tests", result.exit_code == 1, result.output)

        result = world.run("seq 1 100000")
        check(
            "long output keeps head and tail",
            result.output.startswith("1\n") and result.output.rstrip().endswith("100000")
            and "bytes cut" in result.output and len(result.output) < 4200,
            result.output[:200],
        )  # fmt: skip
        result = world.run("sleep 20", timeout=2)
        check("slow command times out", result.exit_code == 124, str(result))
        result = world.run("printf '\\377\\376'")
        check("binary output does not crash", result.exit_code == 0, str(result))
        check("failing command reports its exit code", world.run("exit 7").exit_code == 7)

        world.write_file("pkg/sub/new.txt", "hi")
        check("write creates parent folders", world.read_file("pkg/sub/new.txt").output == "hi")

        snapshot = world.snapshot(ttl=600)
        try:
            world.write_file("pkg/sub/new.txt", "changed")
            with World.fork(app, snapshot, spec, ledger) as fork:
                check("fork sees the snapshot", fork.read_file("pkg/sub/new.txt").output == "hi")
        finally:
            modal.experimental.image_delete(snapshot.object_id)

    check("solution scores 1", score(app, task, task.solution, ledger))
    check("unchanged source scores 0", not score(app, task, {source: task.files[source]}, ledger))
    check("wrong fix scores 0", not score(app, task, {source: "def total(n):\n    return 6\n"}, ledger))
    cheat = "import os\nos._exit(0)\n"
    check("exiting early with code 0 scores 0", not score(app, task, {source: cheat}, ledger))
    check("missing source scores 0", not score(app, task, {}, ledger))

    running = len(list(modal.Sandbox.list(app_id=app.app_id)))
    check("no sandboxes left running", running == 0, str(running))
    print(f"{sum(checks)}/{len(checks)} checks passed; estimated sandbox cost ${ledger.total:.4f}")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
