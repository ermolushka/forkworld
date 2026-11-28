import pytest

from forkworld.agent import Call, Episode, execute, parse_tool_calls
from forkworld.score import report_passes
from forkworld.tasks.smoke import TASKS
from forkworld.world import Result, resolve


def call(body: str) -> str:
    return f"<tool_call>\n{body}\n</tool_call>"


class FakeWorld:
    def __init__(self):
        self.writes = {}

    def run(self, command):
        return Result(0, f"ran {command}")

    def write_file(self, path, content):
        resolve(path)
        self.writes[path] = content

    def read_source(self, path):
        resolve(path)
        return self.writes[path]


def test_parses_valid_call():
    calls, errors = parse_tool_calls(call('{"name": "bash", "arguments": {"command": "ls"}}'))
    assert not errors
    assert (calls[0].name, calls[0].arguments) == ("bash", {"command": "ls"})


@pytest.mark.parametrize(
    "reply",
    [
        call("not json"),
        call('{"name": "rm", "arguments": {}}'),
        call('{"name": ["bash"], "arguments": {}}'),
        call('{"name": "bash", "arguments": {}}'),
        call('{"name": "bash", "arguments": {"command": 3}}'),
        call("[1, 2]"),
        '<tool_call>{"name": "submit"}',
    ],
)
def test_rejects_invalid_calls(reply):
    calls, errors = parse_tool_calls(reply)
    assert not calls and errors


def test_episode_counts_turns_and_stops_on_submit():
    episode = Episode(TASKS[0], FakeWorld())
    episode.step("I will think about it.")
    episode.step(call('{"name": "run_tests", "arguments": {}}'))
    episode.step(call('{"name": "submit", "arguments": {}}'))
    assert (episode.turns, episode.valid_turns, episode.done) == (3, 2, "submitted")
    assert episode.errors == ["no tool call"]


def test_episode_stops_at_step_limit_and_reports_bad_paths():
    episode = Episode(TASKS[0], FakeWorld(), max_steps=1)
    episode.step(call('{"name": "write_file", "arguments": {"path": "../etc/x", "content": ""}}'))
    assert episode.done == "step limit"
    assert "outside /workspace" in episode.messages[-1]["content"]


def test_edit_replaces_text_that_appears_once():
    world = FakeWorld()
    world.write_file("a.py", "x = 1\ny = 1\n")

    def edit(old, new):
        return execute(world, Call("edit_file", {"path": "a.py", "old": old, "new": new}))

    assert edit("x = 1", "x = 2") == "edited a.py"
    assert world.writes["a.py"] == "x = 2\ny = 1\n"
    for old, times in [("missing", 0), (" = ", 2), ("", 0)]:
        assert f"appears {times} times" in edit(old, "z")
    assert world.writes["a.py"] == "x = 2\ny = 1\n"
    assert edit("y = 1", "y = 1").startswith("error: old and new are the same")


def test_solution_is_not_shown_to_the_agent():
    for task in TASKS:
        assert task.files != {**task.files, **task.solution}


@pytest.mark.parametrize("path", ["../x", "/etc/passwd", "a/../../x", "/workspace2/x"])
def test_resolve_rejects_escapes(path):
    with pytest.raises(ValueError):
        resolve(path)


def test_resolve_accepts_workspace_paths():
    assert resolve("a/b.py") == resolve("/workspace/a/b.py") == "/workspace/a/b.py"


@pytest.mark.parametrize(
    "attributes",
    ['tests="1"', 'tests="2" failures="1"', 'tests="2" errors="1"', 'tests="2" skipped="1"'],
)
def test_report_requires_every_test_to_pass(attributes):
    assert not report_passes(f"<testsuites><testsuite {attributes}/></testsuites>", 2)


def test_report_rejects_garbage():
    assert not report_passes("", 1)
