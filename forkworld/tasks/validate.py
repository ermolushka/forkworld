"""Run a project's tests on this machine, to decide whether a task is valid.

This runs the project's code directly, with no sandbox. Use it only on our own seed
packages and the bugs injected into them, never on files written by a model.
"""

import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path

from forkworld.score import report_passes

TIMEOUT = 10  # seconds; a bug that hangs the tests is rejected
HASH_SEEDS = (1, 2)  # a task must behave the same under both


@dataclass(frozen=True)
class Outcome:
    passed: bool
    n_tests: int
    failing: frozenset[str]
    timed_out: bool = False


def run_tests(files: dict[str, str], hash_seed: int = 0, timeout: float = TIMEOUT) -> Outcome:
    with tempfile.TemporaryDirectory() as name:
        directory = Path(name)
        for path, content in files.items():
            (directory / path).write_text(content)
        report = directory / "report.xml"
        command = [
            sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
            f"--rootdir={directory}", "-c", os.devnull, f"--junitxml={report}", str(directory),
        ]  # fmt: skip
        try:
            process = subprocess.run(
                command, cwd=directory, capture_output=True, timeout=timeout,
                env={**os.environ, "PYTHONHASHSEED": str(hash_seed)},
            )  # fmt: skip
        except subprocess.TimeoutExpired:
            return Outcome(False, 0, frozenset(), timed_out=True)
        if not report.exists():
            return Outcome(False, 0, frozenset())
        text = report.read_text()
    cases = list(ElementTree.fromstring(text).iter("testcase"))
    failing = frozenset(
        f"{case.get('classname')}::{case.get('name')}"
        for case in cases
        if case.find("failure") is not None or case.find("error") is not None
    )
    passed = process.returncode == 0 and report_passes(text, len(cases))
    return Outcome(passed, len(cases), failing)


def breaks_tests(files: dict[str, str]) -> bool:
    """True if the tests fail, finish in time, and fail the same way on every run."""
    first = run_tests(files, HASH_SEEDS[0])
    if first.passed or first.timed_out or not first.failing:
        return False
    return all(run_tests(files, seed) == first for seed in HASH_SEEDS[1:])
