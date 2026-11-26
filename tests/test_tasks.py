"""Validate tasks locally: tests fail with the bug and pass with the solution."""

import subprocess
import sys

import pytest

from forkworld.score import report_passes
from forkworld.tasks.smoke import TASKS


def run(task, files, directory):
    for name, content in files.items():
        (directory / name).write_text(content)
    report = directory / "report.xml"
    process = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
         f"--rootdir={directory}", "-c", "/dev/null", f"--junitxml={report}", str(directory)],
        cwd=directory, capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    return process.returncode, report.read_text()


def test_ids_are_unique():
    assert len({t.id for t in TASKS}) == len(TASKS) == 20


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_buggy_fails_and_solution_passes(task, tmp_path):
    (tmp_path / "buggy").mkdir()
    (tmp_path / "fixed").mkdir()

    code, report = run(task, task.files, tmp_path / "buggy")
    assert code != 0 and not report_passes(report, task.n_tests)

    code, report = run(task, {**task.files, **task.solution}, tmp_path / "fixed")
    assert code == 0 and report_passes(report, task.n_tests)
