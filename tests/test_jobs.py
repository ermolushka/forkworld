import gzip
import json
from dataclasses import asdict

from forkworld.jobs import (
    VARIANTS,
    costs,
    read_records,
    read_tree_records,
    run_tree_jobs,
    run_variants,
    write_summary,
)
from forkworld.tasks.smoke import TASKS
from forkworld.world import Result

SUBMIT = '<tool_call>{"name": "submit", "arguments": {}}</tool_call>'


class FakeWorld:
    def __init__(self, task):
        self.task = task

    def run(self, command):
        return Result(1, "failed")

    def read_source(self, path):
        return self.task.solution[path]

    def close(self):
        pass


def make_run(folder, variants=("default",)):
    config = {
        "tasks": 3, "samples": 2, "variants": list(variants), "pool": 4,
        "max_steps": 3, "seed": 0,
    }  # fmt: skip
    (folder / "config.json").write_text(json.dumps(config))
    (folder / "tasks.jsonl").write_text("".join(json.dumps(asdict(t)) + "\n" for t in TASKS[:3]))


def go(folder, grade=lambda task, sources: True):
    calls = []

    def generate(conversations, seeds, tools, temperature):
        calls.append((len(conversations), [t["function"]["name"] for t in tools], temperature))
        return [{"text": SUBMIT, "finish": "stop", "output_tokens": 1} for _ in conversations]

    commits = []
    run_variants(folder, generate, FakeWorld, grade, lambda: commits.append(1), lambda _: None)
    return calls, commits


def test_runs_each_variant_with_its_tools_and_temperature(tmp_path):
    make_run(tmp_path, ["no-edit", "t0.7"])
    calls, commits = go(tmp_path)
    seen = {(temperature, "edit_file" in tools) for _, tools, temperature in calls}
    assert seen == {(1.3, False), (VARIANTS["t0.7"]["temperature"], True)}
    assert commits
    for name in ("no-edit", "t0.7"):
        assert len(read_records(tmp_path / name / "episodes.jsonl")) == 6
        (part,) = (tmp_path / name).glob("trajectories-*.jsonl.gz")
        assert len(gzip.decompress(part.read_bytes()).splitlines()) == 6


def test_resume_runs_only_what_is_not_scored(tmp_path):
    make_run(tmp_path)
    go(tmp_path)
    path = tmp_path / "default" / "episodes.jsonl"
    lines = path.read_text().splitlines()
    unscored = json.loads(lines[1]) | {"solved": None}
    # four good records, one unscored, and one cut off half way
    path.write_text("\n".join([lines[0], json.dumps(unscored), *lines[2:5], lines[5][:40]]))

    calls, _ = go(tmp_path)
    assert sum(size for size, _, _ in calls) == 2
    records = read_records(path)
    assert len(records) == 6 and all(r["solved"] for r in records)

    calls, _ = go(tmp_path)
    assert not calls


def test_summary_reports_state_rates_and_cost(tmp_path):
    make_run(tmp_path)
    go(tmp_path, grade=lambda task, sources: task.id == TASKS[0].id)
    entry = json.dumps({"kind": "sandbox", "usd": 0.25})
    (tmp_path / "ledger.jsonl").write_text(f'{entry}\n{entry}\n{{"kind": "sand')
    summary = write_summary(tmp_path, "done")
    assert json.loads(json.dumps(summary)) == json.loads((tmp_path / "summary.json").read_text())
    assert summary["state"] == "done"
    assert summary["variants"]["default"]["solved"] == 2
    assert summary["estimated_usd"] == costs(tmp_path / "ledger.jsonl") == {"sandbox": 0.5}


def test_run_tree_jobs_writes_artifacts_and_resumes(tmp_path):
    config = {
        "tasks": 2,
        "branch_at": [0],
        "branch_factor": 2,
        "max_steps": 3,
        "step_budget": 10,
        "pool": 4,
        "seed": 0,
        "sampling": {"temperature": 1.3},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "tasks.jsonl").write_text("".join(json.dumps(asdict(t)) + "\n" for t in TASKS[:2]))

    calls = []

    def generate(conversations, seeds, tools, temperature):
        calls.append(len(conversations))
        return [
            {
                "text": SUBMIT,
                "finish": "stop",
                "output_tokens": 1,
                "prompt_ids": [1],
                "token_ids": [2],
                "logprobs": [-0.1],
            }
            for _ in conversations
        ]

    class TreeFakeWorld(FakeWorld):
        def __init__(self, task, files=None):
            super().__init__(task)
            self.files = dict(files or task.files)

    snapshots = []
    deleted = []
    run_tree_jobs(
        tmp_path,
        generate,
        start=lambda task: TreeFakeWorld(task),
        snapshot=lambda w, _ttl: snapshots.append(w.files) or f"snap-{len(snapshots)}",
        fork=lambda _s: TreeFakeWorld(TASKS[0]),
        grade=lambda _task, _sources: True,
        remove_snapshot=lambda s: deleted.append(s),
        log=lambda _: None,
    )
    assert len(read_tree_records(tmp_path / "trees.jsonl")) == 2
    assert len(list((tmp_path / "events").glob("*.jsonl"))) == 2
    assert (tmp_path / "snapshots.jsonl").exists()
    (traj_file,) = tmp_path.glob("trajectories-*.jsonl.gz")
    assert len(gzip.decompress(traj_file.read_bytes()).splitlines()) == 2
    assert (tmp_path / "summary.json").exists()
    assert len(deleted) == 2

    # Resume should skip both completed tasks
    calls.clear()
    run_tree_jobs(
        tmp_path,
        generate,
        start=lambda task: TreeFakeWorld(task),
        snapshot=lambda w, _ttl: f"snap-{len(snapshots)}",
        fork=lambda _s: TreeFakeWorld(TASKS[0]),
        grade=lambda _task, _sources: True,
        log=lambda _: None,
    )
    assert calls == []
