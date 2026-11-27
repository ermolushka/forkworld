"""Check the seed packages, the bug injectors, the validator and task generation."""

import ast
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from forkworld.tasks import load, save
from forkworld.tasks.generate import HELDOUT, build, load_seed, seed_names, split
from forkworld.tasks.mutate import apply, candidates, overlaps
from forkworld.tasks.validate import breaks_tests, run_tests

EXAMPLE = {
    "settings.py": 'LIMIT = 5\nNAMES = {"low": 1}\n',
    "helpers.py": "def keep(items, size=2):\n    return items[:size]\n",
    "main.py": """from helpers import keep
from settings import LIMIT


def total(numbers):
    result = 0
    for i in range(len(numbers)):
        if numbers[i] < LIMIT and i >= 0:
            result += max(numbers[i], 1)
    return keep([result], 1)
""",
}


@pytest.mark.parametrize("name", seed_names())
def test_seed_passes_its_tests(name):
    seed = load_seed(name)
    files = {**seed.sources, **seed.tests}
    assert seed.sources and seed.tests and len(files) <= 10
    for file in files:
        assert file.removesuffix(".py") not in sys.stdlib_module_names
    assert run_tests(files).passed


def test_seed_count_and_heldout():
    names = seed_names()
    assert len(names) == 20
    assert HELDOUT < set(names)


def test_injectors_cover_every_kind():
    found = candidates(EXAMPLE)
    assert {bug.kind for bug in found} == {
        "off_by_one", "operator", "swapped_args", "deleted_line",
        "broken_import", "wrong_default", "sabotaged_config",
    }  # fmt: skip
    assert {bug.kind for bug in found if bug.file == "settings.py"} == {"sabotaged_config"}
    assert not any(bug.before == '"low"' for bug in found)  # dict keys are left alone
    assert found == candidates(EXAMPLE)


def test_every_candidate_changes_one_file_and_parses():
    for bug in candidates(EXAMPLE):
        changed = apply(EXAMPLE[bug.file], [bug])
        assert changed != EXAMPLE[bug.file]
        ast.parse(changed)


def test_apply_several_bugs():
    text = "def f():\n    a = 1\n    b = 2\n    return a\n"
    bugs = [bug for bug in candidates({"x.py": text}) if bug.kind == "deleted_line"]
    assert len(bugs) == 2 and not overlaps(*bugs)
    assert apply(text, bugs) == "def f():\n    return a\n"
    with pytest.raises(ValueError):
        apply("a = 1\n", [bugs[0]])  # written for a different file
    with pytest.raises(ValueError):
        apply(text, [bugs[0], bugs[0]])


TESTS = "from code_under_test import f\n\ndef test_f():\n    assert f() == 1\n"


@pytest.mark.parametrize(
    "source, expected",
    [
        ("def f():\n    return 2\n", True),
        ("def f(:\n", True),  # collection error
        ("def f():\n    return 1\n", False),  # nothing broken
    ],
)
def test_breaks_tests(source, expected):
    assert breaks_tests({"code_under_test.py": source, "test_f.py": TESTS}) is expected


def test_hanging_tests_time_out():
    files = {"code_under_test.py": "def f():\n    while True:\n        pass\n", "test_f.py": TESTS}
    assert run_tests(files, timeout=2).timed_out


@pytest.fixture(scope="module")
def report():
    with ThreadPoolExecutor(max_workers=4) as pool:
        return build("inventory", per_package=10, random_seed=0, pool=pool)


def test_built_tasks_are_valid(report):
    tasks = report.tasks
    assert [len(task.bugs) for task in tasks] == [1] * 6 + [2] * 3 + [3]
    assert len({tuple(sorted(task.files.items())) for task in tasks}) == len(tasks)
    for task in tasks:
        assert not run_tests(task.files).passed
        fixed = run_tests({**task.files, **task.solution})
        assert fixed.passed and fixed.n_tests == task.n_tests


def test_build_is_repeatable(report):
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert build("inventory", per_package=10, random_seed=0, pool=pool) == report


def test_split_and_files(report, tmp_path):
    parts = split(report.tasks)
    assert parts == {"train": report.tasks, "heldout": []}
    save(tmp_path / "tasks.jsonl", report.tasks)
    assert load(tmp_path / "tasks.jsonl") == report.tasks
