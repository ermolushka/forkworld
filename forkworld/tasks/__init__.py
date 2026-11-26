"""A task is a small buggy project plus the information needed to check and score it."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    id: str
    files: dict[str, str]  # what the agent sees, including the tests
    solution: dict[str, str]  # correct source files; never copied into a world
    n_tests: int

    @property
    def source_files(self) -> tuple[str, ...]:
        return tuple(self.solution)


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
