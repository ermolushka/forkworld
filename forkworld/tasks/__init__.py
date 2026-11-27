"""A task is a small buggy project plus the information needed to check and score it."""

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from forkworld.tasks.mutate import Bug


@dataclass(frozen=True)
class Task:
    id: str
    files: dict[str, str]  # what the agent sees, including the tests
    solution: dict[str, str]  # correct source files; never copied into a world
    n_tests: int
    package: str = ""  # seed package, used to split tasks
    bugs: tuple[Bug, ...] = ()  # what was injected; never copied into a world

    @property
    def source_files(self) -> tuple[str, ...]:
        return tuple(self.solution)


def save(path: Path | str, tasks: Iterable[Task]) -> None:
    """Write one task per line."""
    Path(path).write_text("".join(json.dumps(asdict(task)) + "\n" for task in tasks))


def load(path: Path | str) -> list[Task]:
    tasks = []
    for line in Path(path).read_text().splitlines():
        data = json.loads(line)
        data["bugs"] = tuple(Bug(**bug) for bug in data["bugs"])
        tasks.append(Task(**data))
    return tasks


def inject(id: str, sources: dict[str, str], tests: str, bug: tuple[str, str, str]) -> Task:
    """Build a task by replacing one snippet, `bug = (file, correct, broken)`."""
    name, correct, broken = bug
    if sources[name].count(correct) != 1:
        raise ValueError(f"{id}: snippet must occur exactly once in {name}")
    buggy = {**sources, name: sources[name].replace(correct, broken)}
    test_file = f"test_{id}.py"
    return Task(
        id=id,
        files={**buggy, test_file: tests},
        solution=dict(sources),
        n_tests=tests.count("\ndef test_") + tests.startswith("def test_"),
    )
