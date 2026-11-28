import pytest
from modal.exception import SandboxFilesystemIsADirectoryError, SandboxFilesystemNotFoundError

from forkworld import rollout as rollouts
from forkworld.agent import Call, execute
from forkworld.rollout import retry, rollout, summarize, turn_seed
from forkworld.tasks.smoke import TASKS
from forkworld.world import Result

SUBMIT = '<tool_call>{"name": "submit", "arguments": {}}</tool_call>'
LOOK = '<tool_call>{"name": "run_tests", "arguments": {}}</tool_call>'


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(rollouts.time, "sleep", lambda _seconds: None)


class FakeWorld:
    def __init__(self, task, read_error=None):
        self.task = task
        self.read_error = read_error
        self.closed = False

    def run(self, command):
        return Result(1, "1 failed")

    def read_source(self, path):
        if self.read_error:
            raise self.read_error
        return self.task.solution[path]

    def close(self):
        self.closed = True


def model(text, finish="stop", seen=None):
    def generate(conversations, seeds):
        if seen is not None:
            seen.append((len(conversations), seeds))
        return [
            {"text": text, "finish": finish, "output_tokens": 3, "token_ids": [1, 2, 3]}
            for _ in conversations
        ]

    return generate


def run(generate, tasks=TASKS[:1], samples=1, **options):
    worlds = []
    trajectories = []
    read_error = options.pop("read_error", None)

    def start(task):
        worlds.append(FakeWorld(task, read_error))
        return worlds[-1]

    records = rollout(
        [(task, sample) for sample in range(samples) for task in tasks],
        generate,
        options.pop("start", start),
        options.pop("score", lambda task, sources: sources == task.solution),
        on_done=lambda _record, trajectory: trajectories.append(trajectory),
        **options,
    )
    assert all(world.closed for world in worlds)
    return records, trajectories


def test_every_job_runs_with_a_bounded_batch():
    seen = []
    records, trajectories = run(model(SUBMIT, seen=seen), TASKS[:5], samples=2, pool=3)
    assert sorted((r["task"], r["sample"]) for r in records) == sorted(
        (task.id, sample) for task in TASKS[:5] for sample in range(2)
    )
    assert all(r["solved"] and r["done"] == "submitted" for r in records)
    assert max(size for size, _ in seen) == 3
    assert len({seed for _, seeds in seen for seed in seeds}) == 10
    assert trajectories[0]["turns"] == [{"token_ids": [1, 2, 3], "finish": "stop"}]


def test_step_limit_and_cut_off_replies_are_counted():
    records, _ = run(model(LOOK, finish="length"), max_steps=6)
    assert (records[0]["done"], records[0]["turns"], records[0]["cut_off"]) == ("step limit", 6, 6)
    summary = summarize(records)
    assert (summary["looped"], summary["looped_without_write"]) == (1, 1)


@pytest.mark.parametrize(
    "tools_used, without_write",
    [(["run_tests"], 1), (["bash", "write_file"], 0), (["edit_file", "run_tests"], 0)],
)
def test_either_write_tool_counts_as_a_write_in_a_loop(tools_used, without_write):
    records, _ = run(model(LOOK), max_steps=6)
    summary = summarize([records[0] | {"tools_used": tools_used}])
    assert (summary["looped"], summary["looped_without_write"]) == (1, without_write)


def test_context_overflow_adds_no_turn():
    records, trajectories = run(model("", finish="context_overflow"))
    assert (records[0]["done"], records[0]["turns"]) == ("context overflow", 0)
    assert trajectories[0]["turns"] == []


def test_a_world_that_cannot_start_is_not_counted_as_a_failure():
    def start(_task):
        raise RuntimeError("no capacity")

    records, _ = run(model(SUBMIT), start=start)
    assert records[0]["solved"] is None and records[0]["done"] == "sandbox error"
    assert summarize(records)["unscored"] == 1


def test_a_deleted_file_is_scored_but_a_dead_sandbox_is_not():
    deleted, _ = run(model(SUBMIT), read_error=SandboxFilesystemNotFoundError("gone"))
    assert deleted[0]["solved"] is False
    dead, _ = run(model(SUBMIT), read_error=RuntimeError("sandbox is gone"))
    assert dead[0]["solved"] is None


def test_scoring_errors_leave_the_episode_unscored():
    def score(_task, _sources):
        raise RuntimeError("scorer failed")

    records, _ = run(model(SUBMIT), score=score)
    assert records[0]["solved"] is None
    assert any(e.startswith("scoring error") for e in records[0]["errors"])


def test_worlds_are_closed_when_the_model_fails():
    def generate(_conversations, _seeds):
        raise RuntimeError("model gone")

    worlds = []

    def start(task):
        worlds.append(FakeWorld(task))
        return worlds[-1]

    with pytest.raises(RuntimeError, match="model gone"):
        run(generate, TASKS[:3], start=start)
    assert len(worlds) == 3 and all(world.closed for world in worlds)


def test_retry_gives_up_after_the_last_attempt():
    calls = []

    def action():
        calls.append(1)
        raise OSError("again")

    with pytest.raises(OSError):
        retry(action)
    assert len(calls) == rollouts.ATTEMPTS


def test_seeds_differ_between_turns_and_samples():
    seeds = {turn_seed(0, "a", sample, turn) for sample in range(3) for turn in range(3)}
    assert len(seeds) == 9
    assert turn_seed(0, "a", 1, 2) == turn_seed(0, "a", 1, 2)


def test_summary_splits_solve_rate_by_bug_count():
    base = dict(
        package="p", done="submitted", turns=4, valid_turns=4, cut_off=0,
        output_tokens=1, tools_used=[], errors=[], messages=[],
    )  # fmt: skip
    records = [
        base | {"task": "a", "bugs": ["operator"], "solved": True},
        base | {"task": "a", "bugs": ["operator"], "solved": False},
        base | {"task": "b", "bugs": ["operator", "off_by_one"], "solved": False},
        base | {"task": "b", "bugs": ["operator", "off_by_one"], "solved": None},
    ]
    summary = summarize(records)
    assert (summary["solved"], summary["episodes"], summary["unscored"]) == (1, 3, 1)
    assert summary["tasks_mixed"] == ["a"]
    assert summary["by_bug_count"][1]["solve_rate"] == 0.5
    assert summary["by_bug_kind"]["off_by_one"]["episodes"] == 1


def test_writing_over_a_folder_is_reported_to_the_agent():
    class Folder:
        def write_file(self, path, content):
            raise SandboxFilesystemIsADirectoryError("is a directory")

    output = execute(Folder(), Call("write_file", {"path": ".", "content": ""}))
    assert output == "error: is a directory"
