"""Reward: run the original tests against the agent's source files in a clean world.

Only `task.source_files` are taken from the agent. Exit code 0 is not enough, because
agent code runs inside the test process and could exit early. The test report must
also show every expected test passing. Code written to forge that report would still
pass; this guards against edited tests and early exits, not a determined attacker.
"""

import xml.etree.ElementTree as ElementTree

import modal

from forkworld.ledger import Ledger
from forkworld.tasks import Task
from forkworld.world import World

_COMMAND = "rm -f /tmp/report.xml; python -m pytest -q -p no:cacheprovider --junitxml=/tmp/report.xml"


def report_passes(report: str, n_tests: int) -> bool:
    try:
        root = ElementTree.fromstring(report)
        suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
        counts = {
            key: sum(int(suite.get(key, 0)) for suite in suites)
            for key in ("tests", "failures", "errors", "skipped")
        }
    except (ElementTree.ParseError, ValueError):
        return False
    return counts == {"tests": n_tests, "failures": 0, "errors": 0, "skipped": 0}


def score(app: modal.App, task: Task, sources: dict[str, str], ledger: Ledger | None = None) -> bool:
    """True if the original tests all pass with `sources` replacing the task's source files."""
    if set(sources) != set(task.source_files):
        return False  # a source file is missing
    if all(sources[name] == task.files[name] for name in sources):
        return False  # unchanged, and task validation shows the original fails
    with World.create(app, {**task.files, **sources}, ledger=ledger) as world:
        if world.run(_COMMAND, timeout=60).exit_code != 0:
            return False
        try:
            report = world.sandbox.filesystem.read_text("/tmp/report.xml")
        except Exception:
            return False
        return report_passes(report, task.n_tests)
