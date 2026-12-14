import json
from pathlib import Path

import pytest

from forkworld.tasks.smoke import TASKS
from forkworld.train.advantages import advantage_stats, linear_advantages, tree_advantages
from forkworld.train.config import TrainConfig, preset_config
from forkworld.train.grpo import compute_batch_scale, extract_completion, pack_generation_batches
from forkworld.train.loop import _run_eval, run_training_loop, sample_task_batch, summarize_eval
from forkworld.world import Result

SUBMIT = '<tool_call>{"name": "submit", "arguments": {}}</tool_call>'
LOOK = '<tool_call>{"name": "run_tests", "arguments": {}}</tool_call>'


class _FakeWorld:
    def __init__(self, task, files=None):
        self.task = task
        self.files = dict(files if files is not None else task.files)

    def run(self, _command):
        return Result(1, "1 failed")

    def read_file(self, path):
        return Result(0, self.files.get(path, ""))

    def read_source(self, path):
        return self.files[path]

    def write_file(self, path, content):
        self.files[path] = content

    def close(self):
        pass


class _FakeTrainer:
    def __init__(self):
        self.step_calls = 0
        self.loaded_from: list[Path] = []
        self.saved_to: list[Path] = []
        self._toggle = 0

    def generate(self, conversations, _tools, _seeds, **_kwargs):
        replies = []
        for idx, _conv in enumerate(conversations):
            self._toggle += 1
            text = SUBMIT if (idx + self._toggle) % 2 == 0 else LOOK
            replies.append(
                {
                    "text": text,
                    "finish": "stop",
                    "prompt_tokens": 5,
                    "output_tokens": 3,
                    "prompt_ids": [1, 2, 3, 4, 5],
                    "token_ids": [10, 11, 12],
                    "logprobs": [],
                }
            )
        return replies

    def update(self, samples, seed=0):
        self.step_calls += 1
        return {
            "skipped": len(samples) == 0,
            "num_samples": len(samples),
            "num_tokens": sum(len(s.token_ids) for s in samples),
            "pg_loss": 0.01,
            "kl": 0.002,
            "total_loss": 0.01 + 0.02 * 0.002,
            "clip_frac": 0.0,
            "approx_kl": 0.001,
            "grad_norm": 0.5,
        }

    def save_checkpoint(self, path: Path):
        self.saved_to.append(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "weights.txt").write_text("ok")

    def load_checkpoint(self, path: Path):
        self.loaded_from.append(path)


def test_config_roundtrip_and_presets():
    cfg = preset_config("gate_c_tree")
    restored = TrainConfig.from_dict(cfg.to_dict())
    assert restored == cfg
    assert restored.arm == "tree"
    assert isinstance(restored.branch_at, tuple)
    assert preset_config("gate_c_linear").arm == "linear"
    undamped = preset_config("main_tree_undamped")
    assert undamped.arm == "tree"
    assert undamped.lr == 3e-5
    assert undamped.target_update_tokens == 0
    assert TrainConfig.from_dict(undamped.to_dict()) == undamped
    hybrid = preset_config("main_tree_hybrid")
    assert hybrid.arm == "tree"
    assert hybrid.lr == 3e-5
    assert hybrid.target_update_tokens == 0
    assert hybrid.global_adv_weight == 0.5
    assert TrainConfig.from_dict(hybrid.to_dict()) == hybrid
    with pytest.raises(ValueError, match="global_adv_weight"):
        TrainConfig(global_adv_weight=-0.1)
    with pytest.raises(ValueError, match="global_adv_weight"):
        TrainConfig(global_adv_weight=1.1)


def test_linear_advantages_leave_one_out_and_filtering():
    records = [
        {"task": "t1", "sample": 0, "solved": True},
        {"task": "t1", "sample": 1, "solved": False},
        {"task": "t1", "sample": 2, "solved": False},
        {"task": "t1", "sample": 3, "solved": False},
        {"task": "t1", "sample": 4, "solved": None},
        {"task": "t2", "sample": 0, "solved": False},
        {"task": "t2", "sample": 1, "solved": False},
    ]
    trajectories = [
        {
            "task": "t1",
            "sample": 0,
            "turns": [
                {"prompt_ids": [1, 2], "token_ids": [3, 4], "finish": "stop"},
                {"prompt_ids": [], "token_ids": [], "finish": "context_overflow"},
            ],
        },
        {"task": "t1", "sample": 1, "turns": [{"prompt_ids": [1], "token_ids": [5], "finish": "stop"}]},
        {"task": "t1", "sample": 2, "turns": [{"prompt_ids": [1], "token_ids": [6], "finish": "stop"}]},
        {"task": "t1", "sample": 3, "turns": [{"prompt_ids": [1], "token_ids": [7], "finish": "stop"}]},
        {"task": "t1", "sample": 4, "turns": [{"prompt_ids": [1], "token_ids": [8], "finish": "stop"}]},
        {"task": "t2", "sample": 0, "turns": [{"prompt_ids": [1], "token_ids": [9], "finish": "stop"}]},
        {"task": "t2", "sample": 1, "turns": [{"prompt_ids": [1], "token_ids": [10], "finish": "stop"}]},
    ]
    samples = linear_advantages(records, trajectories)
    # t1 has 4 scored: [1, 0, 0, 0] -> advs +1.0, -1/3, -1/3, -1/3.
    # t2 is all 0 -> filtered out. sample 0 turn 1 is context_overflow -> filtered out.
    assert len(samples) == 4
    by_id = {s.item_id: s.advantage for s in samples}
    assert by_id["s0:t0"] == pytest.approx(1.0)
    assert by_id["s1:t0"] == pytest.approx(-1 / 3)
    assert by_id["s2:t0"] == pytest.approx(-1 / 3)
    assert by_id["s3:t0"] == pytest.approx(-1 / 3)

    stats = advantage_stats(samples)
    assert stats["pos_samples"] == 1
    assert stats["neg_samples"] == 3


def test_tree_advantages_deduplicates_shared_prefix():
    # Tree: root n0 -> branch at n0 into n1 (leaf, reward 1.0) and n2 -> (n3 reward 0.0, n4 reward 1.0)
    # V(n1) = 1.0, V(n2) = 0.5 -> A(n1) = +0.5, A(n2) = -0.5.
    # At n2: A(n3) = 0.0 - 1.0 = -1.0, A(n4) = 1.0 - 0.0 = +1.0.
    nodes = {
        "n0": {"node_id": "n0", "parent_id": None, "depth": 0},
        "n1": {"node_id": "n1", "parent_id": "n0", "depth": 1, "reward": 1.0, "solved": True},
        "n2": {"node_id": "n2", "parent_id": "n0", "depth": 1},
        "n3": {"node_id": "n3", "parent_id": "n2", "depth": 2, "reward": 0.0, "solved": False},
        "n4": {"node_id": "n4", "parent_id": "n2", "depth": 2, "reward": 1.0, "solved": True},
    }
    trajectories = {
        "n1": {"prompt_ids": [1, 2], "token_ids": [10], "finish": "stop"},
        "n2": {"prompt_ids": [1, 2], "token_ids": [20, 21], "finish": "stop"},
        "n3": {"prompt_ids": [1, 2, 20], "token_ids": [30], "finish": "stop"},
        "n4": {"prompt_ids": [1, 2, 20], "token_ids": [40], "finish": "stop"},
    }
    samples = tree_advantages(
        [{"tree_id": "t1", "task": "t1", "nodes": nodes}],
        [{"tree_id": "t1", "task": "t1", "nodes": trajectories}],
    )
    assert len(samples) == 4  # n2 appears ONCE, not twice for leaves n3 and n4
    by_id = {s.item_id: s.advantage for s in samples}
    assert by_id["t1:n1"] == pytest.approx(0.5)
    assert by_id["t1:n2"] == pytest.approx(-0.5)
    assert by_id["t1:n3"] == pytest.approx(-1.0)
    assert by_id["t1:n4"] == pytest.approx(1.0)


def test_tree_advantages_shared_trunk_across_trees():
    # Two trees for the same task with a shared trunk n0 -> n1 before branching at n1.
    def make_tree(tid: str, r2: float, r3: float):
        nodes = {
            "n0": {"node_id": "n0", "parent_id": None, "depth": 0},
            "n1": {"node_id": "n1", "parent_id": "n0", "depth": 1},
            "n2": {"node_id": "n2", "parent_id": "n1", "depth": 2, "reward": r2, "solved": r2 == 1.0},
            "n3": {"node_id": "n3", "parent_id": "n1", "depth": 2, "reward": r3, "solved": r3 == 1.0},
        }
        trajs = {
            "n1": {"prompt_ids": [1], "token_ids": [11], "finish": "stop"},
            "n2": {"prompt_ids": [1, 11], "token_ids": [12], "finish": "stop"},
            "n3": {"prompt_ids": [1, 11], "token_ids": [13], "finish": "stop"},
        }
        return {"tree_id": tid, "task": "same_task", "nodes": nodes}, {"tree_id": tid, "task": "same_task", "nodes": trajs}

    r_a, t_a = make_tree("tree_a", 1.0, 1.0)  # root V = 1.0
    r_b, t_b = make_tree("tree_b", 0.0, 0.0)  # root V = 0.0
    samples = tree_advantages([r_a, r_b], [t_a, t_b])
    by_id = {s.item_id: s.advantage for s in samples}
    # Inside each tree, siblings have equal value -> sibling adv 0.0 (excluded).
    # Shared trunk n1 gets across-tree advantage: +1.0 for tree_a, -1.0 for tree_b.
    assert set(by_id) == {"tree_a:n1", "tree_b:n1"}
    assert by_id["tree_a:n1"] == pytest.approx(1.0)
    assert by_id["tree_b:n1"] == pytest.approx(-1.0)


def _symmetric_4leaf_tree(rewards: tuple[float, float, float, float]):
    r1, r2, r3, r4 = rewards
    nodes = {
        "n0": {"node_id": "n0", "parent_id": None, "depth": 0},
        "A": {"node_id": "A", "parent_id": "n0", "depth": 1},
        "B": {"node_id": "B", "parent_id": "n0", "depth": 1},
        "L1": {"node_id": "L1", "parent_id": "A", "depth": 2, "reward": r1, "solved": r1 == 1.0},
        "L2": {"node_id": "L2", "parent_id": "A", "depth": 2, "reward": r2, "solved": r2 == 1.0},
        "L3": {"node_id": "L3", "parent_id": "B", "depth": 2, "reward": r3, "solved": r3 == 1.0},
        "L4": {"node_id": "L4", "parent_id": "B", "depth": 2, "reward": r4, "solved": r4 == 1.0},
    }
    trajs = {
        "A": {"prompt_ids": [1], "token_ids": [10], "finish": "stop"},
        "B": {"prompt_ids": [1], "token_ids": [20], "finish": "stop"},
        "L1": {"prompt_ids": [1, 10], "token_ids": [11], "finish": "stop"},
        "L2": {"prompt_ids": [1, 10], "token_ids": [12], "finish": "stop"},
        "L3": {"prompt_ids": [1, 20], "token_ids": [21], "finish": "stop"},
        "L4": {"prompt_ids": [1, 20], "token_ids": [22], "finish": "stop"},
    }
    return [{"tree_id": "t1", "task": "t1", "nodes": nodes}], [{"tree_id": "t1", "task": "t1", "nodes": trajs}]


def test_tree_advantages_hybrid_rescues_non_mixed_subtrees():
    recs, trajs = _symmetric_4leaf_tree((1.0, 1.0, 0.0, 0.0))
    sib_only = tree_advantages(recs, trajs, global_adv_weight=0.0)
    assert {s.item_id for s in sib_only} == {"t1:A", "t1:B"}

    hybrid = tree_advantages(recs, trajs, global_adv_weight=0.5)
    by_id = {s.item_id: s.advantage for s in hybrid}
    assert set(by_id) == {"t1:A", "t1:B", "t1:L1", "t1:L2", "t1:L3", "t1:L4"}
    assert by_id["t1:L1"] == pytest.approx(2 / 3)
    assert by_id["t1:L2"] == pytest.approx(2 / 3)
    assert by_id["t1:L3"] == pytest.approx(-2 / 3)
    assert by_id["t1:L4"] == pytest.approx(-2 / 3)
    assert advantage_stats(hybrid)["weighted_adv_sum"] == pytest.approx(0.0, abs=1e-6)


def test_tree_advantages_hybrid_sharper_at_mixed_fork():
    recs, trajs = _symmetric_4leaf_tree((1.0, 0.0, 0.0, 0.0))
    hybrid = tree_advantages(recs, trajs, global_adv_weight=0.5)
    by_id = {s.item_id: s.advantage for s in hybrid}
    assert by_id["t1:L1"] == pytest.approx(1.0)
    assert by_id["t1:L2"] < by_id["t1:L3"]
    assert by_id["t1:L3"] == pytest.approx(-1 / 3)
    assert by_id["t1:L4"] == pytest.approx(-1 / 3)
    assert advantage_stats(hybrid)["weighted_adv_sum"] == pytest.approx(0.0, abs=1e-6)


def test_tree_advantages_hybrid_unbalanced_and_pure_global():
    nodes = {
        "n0": {"node_id": "n0", "parent_id": None, "depth": 0},
        "n1": {"node_id": "n1", "parent_id": "n0", "depth": 1, "reward": 1.0, "solved": True},
        "n2": {"node_id": "n2", "parent_id": "n0", "depth": 1},
        "n3": {"node_id": "n3", "parent_id": "n2", "depth": 2, "reward": 0.0, "solved": False},
        "n4": {"node_id": "n4", "parent_id": "n2", "depth": 2, "reward": 0.0, "solved": False},
    }
    trajs = {
        "n1": {"prompt_ids": [1, 2], "token_ids": [10, 11, 12], "finish": "stop"},
        "n2": {"prompt_ids": [1, 2], "token_ids": [20, 21], "finish": "stop"},
        "n3": {"prompt_ids": [1, 2, 20], "token_ids": [30], "finish": "stop"},
        "n4": {"prompt_ids": [1, 2, 20], "token_ids": [40, 41, 42, 43], "finish": "stop"},
    }
    recs = [{"tree_id": "t1", "task": "t1", "nodes": nodes}]
    t_list = [{"tree_id": "t1", "task": "t1", "nodes": trajs}]

    for w in (0.5, 1.0):
        samples = tree_advantages(recs, t_list, global_adv_weight=w)
        ids = [s.item_id for s in samples]
        assert len(ids) == len(set(ids))
        assert "t1:n2" in ids
        assert all(abs(s.advantage) <= 1.0 + 1e-9 for s in samples)
        assert advantage_stats(samples)["weighted_adv_sum"] == pytest.approx(0.0, abs=1e-6)

    for all_r in ((0.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 1.0)):
        r_uni, t_uni = _symmetric_4leaf_tree(all_r)
        assert tree_advantages(r_uni, t_uni, global_adv_weight=0.5) == []
        assert tree_advantages(r_uni, t_uni, global_adv_weight=1.0) == []


def test_extract_completion():
    assert extract_completion([10, 11, 2, 99, 99], eos_token_id=2, pad_token_id=0) == ([10, 11, 2], "stop")
    assert extract_completion([10, 11, 2, 2], eos_token_id=2, pad_token_id=2) == ([10, 11, 2], "stop")
    assert extract_completion([10, 11, 0, 0], eos_token_id=2, pad_token_id=0) == ([10, 11], "length")


def test_pack_generation_batches():
    lengths = [500, 100, 6000, 150, 200, 30_000]
    batches = pack_generation_batches(
        [0, 1, 2, 3, 4, 5],
        lengths,
        max_new=512,
        max_batch=3,
        max_tokens=10_000,
    )
    # Sorted by length: [1(100), 3(150), 4(200), 0(500), 2(6000), 5(30000)]
    assert batches == [[1, 3, 4], [0], [2], [5]]
    assert pack_generation_batches([], lengths, max_new=512) == []


def test_sample_task_batch_covers_epoch_deterministically():
    tasks = list(TASKS[:5])
    b0 = sample_task_batch(tasks, step=0, batch_size=3, seed=42)
    b1 = sample_task_batch(tasks, step=1, batch_size=3, seed=42)
    assert len(b0) == 3 and len(b1) == 3
    seen = {t.id for t in b0 + b1}
    assert seen == {t.id for t in tasks}


@pytest.mark.parametrize("arm", ["linear", "tree"])
def test_training_loop_and_resume(tmp_path: Path, arm: str):
    tasks = list(TASKS[:4])
    cfg = TrainConfig(
        arm=arm,
        num_steps=2,
        tasks_per_step=2,
        samples_per_task=2,
        branch_at=(0, 1),
        branch_factor=2,
        step_budget=8,
        max_steps=3,
        pool=4,
        eval_every=2,
        eval_tasks=2,
        eval_samples=1,
    )
    trainer = _FakeTrainer()
    summary = run_training_loop(
        tmp_path,
        cfg,
        tasks,
        tasks,
        trainer,
        start=lambda t: _FakeWorld(t),
        snapshot=lambda w, _ttl: dict(w.files),
        fork=lambda snap: _FakeWorld(tasks[0], snap),
        grade=lambda _t, sources: len(sources) >= 0,
        remove_snapshot=lambda _s: None,
        log=lambda _msg: None,
    )
    assert summary["state"] == "done"
    assert summary["completed_steps"] == 2
    assert trainer.step_calls == 2
    assert len((tmp_path / "metrics.jsonl").read_text().splitlines()) == 2
    # Step 0 base eval + step 2 eval
    assert len((tmp_path / "eval.jsonl").read_text().splitlines()) == 2
    assert json.loads((tmp_path / "checkpoint" / "state.json").read_text())["step"] == 1

    # Resume for 1 more step (num_steps=3) -> should load checkpoint and run only step 2
    cfg3 = TrainConfig.from_dict({**cfg.to_dict(), "num_steps": 3})
    trainer2 = _FakeTrainer()
    summary2 = run_training_loop(
        tmp_path,
        cfg3,
        tasks,
        tasks,
        trainer2,
        start=lambda t: _FakeWorld(t),
        snapshot=lambda w, _ttl: dict(w.files),
        fork=lambda snap: _FakeWorld(tasks[0], snap),
        grade=lambda _t, sources: True,
        remove_snapshot=lambda _s: None,
        log=lambda _msg: None,
    )
    assert len(trainer2.loaded_from) == 1
    assert trainer2.step_calls == 1
    assert summary2["completed_steps"] == 3
    assert len((tmp_path / "metrics.jsonl").read_text().splitlines()) == 3


def test_linear_advantages_episode_length_normalization():
    # Sample 0 solves in 2 tokens; sample 1 fails in 10 tokens (two turns of 4 + 6).
    # Without normalization, negative tokens would outweigh positive tokens 5:1.
    records = [
        {"task": "t1", "sample": 0, "solved": True},
        {"task": "t1", "sample": 1, "solved": False},
    ]
    trajectories = [
        {"task": "t1", "sample": 0, "turns": [{"prompt_ids": [1], "token_ids": [10, 11], "finish": "stop"}]},
        {
            "task": "t1",
            "sample": 1,
            "turns": [
                {"prompt_ids": [1], "token_ids": [20, 21, 22, 23], "finish": "stop"},
                {"prompt_ids": [1, 20], "token_ids": [30, 31, 32, 33, 34, 35], "finish": "stop"},
            ],
        },
    ]
    samples = linear_advantages(records, trajectories)
    by_id = {s.item_id: s for s in samples}
    assert by_id["s0:t0"].weight == pytest.approx(1.0 / 2)
    assert by_id["s1:t0"].weight == pytest.approx(1.0 / 10)
    assert by_id["s1:t1"].weight == pytest.approx(1.0 / 10)
    assert advantage_stats(samples)["weighted_adv_sum"] == pytest.approx(0.0)


def test_tree_advantages_segment_length_normalization():
    # Branch at n0 into n1 (solved, 1 token) and n2 -> n3 (failed, 2 + 5 = 7 tokens).
    nodes = {
        "n0": {"node_id": "n0", "parent_id": None, "depth": 0},
        "n1": {"node_id": "n1", "parent_id": "n0", "depth": 1, "reward": 1.0, "solved": True},
        "n2": {"node_id": "n2", "parent_id": "n0", "depth": 1},
        "n3": {"node_id": "n3", "parent_id": "n2", "depth": 2, "reward": 0.0, "solved": False},
    }
    trajectories = {
        "n1": {"prompt_ids": [1], "token_ids": [10], "finish": "stop"},
        "n2": {"prompt_ids": [1], "token_ids": [20, 21], "finish": "stop"},
        "n3": {"prompt_ids": [1, 20], "token_ids": [30, 31, 32, 33, 34], "finish": "stop"},
    }
    samples = tree_advantages(
        [{"tree_id": "t1", "task": "t1", "nodes": nodes}],
        [{"tree_id": "t1", "task": "t1", "nodes": trajectories}],
    )
    by_id = {s.item_id: s for s in samples}
    assert by_id["t1:n1"].weight == pytest.approx(1.0)
    assert by_id["t1:n2"].weight == pytest.approx(1.0 / 7)
    assert by_id["t1:n3"].weight == pytest.approx(1.0 / 7)
    assert advantage_stats(samples)["weighted_adv_sum"] == pytest.approx(0.0)


def test_eval_uses_eval_temperature_and_overfit_presets_roundtrip():
    seen_temps: list[float] = []

    class _TempTrainer(_FakeTrainer):
        def generate(self, conversations, tools, seeds, **kwargs):
            seen_temps.append(kwargs["temperature"])
            return super().generate(conversations, tools, seeds, **kwargs)

    cfg = preset_config("overfit_linear")
    assert TrainConfig.from_dict(cfg.to_dict()) == cfg
    tree_cfg = preset_config("overfit_tree")
    assert TrainConfig.from_dict(tree_cfg.to_dict()) == tree_cfg
    rft_cfg = preset_config("overfit_rft")
    assert rft_cfg.positive_only is True
    assert rft_cfg.target_kl == pytest.approx(0.02)
    assert TrainConfig.from_dict(rft_cfg.to_dict()) == rft_cfg

    tasks = list(TASKS[:2])
    _run_eval(
        0,
        tasks,
        cfg,
        _TempTrainer(),
        start=lambda t: _FakeWorld(t),
        grade=lambda _t, _s: True,
        log=lambda _m: None,
    )
    assert seen_temps and all(t == pytest.approx(cfg.eval_temperature) for t in seen_temps)


def test_linear_and_tree_advantages_positive_only():
    # Even when all episodes for a task are solved, positive_only keeps solved ones with adv=1.0.
    records = [
        {"task": "t1", "sample": 0, "solved": True},
        {"task": "t1", "sample": 1, "solved": True},
        {"task": "t2", "sample": 0, "solved": True},
        {"task": "t2", "sample": 1, "solved": False},
    ]
    trajectories = [
        {"task": "t1", "sample": 0, "turns": [{"prompt_ids": [1], "token_ids": [2, 3], "finish": "stop"}]},
        {"task": "t1", "sample": 1, "turns": [{"prompt_ids": [1], "token_ids": [4], "finish": "stop"}]},
        {"task": "t2", "sample": 0, "turns": [{"prompt_ids": [1], "token_ids": [5], "finish": "stop"}]},
        {"task": "t2", "sample": 1, "turns": [{"prompt_ids": [1], "token_ids": [6], "finish": "stop"}]},
    ]
    lin_samples = linear_advantages(records, trajectories, positive_only=True)
    assert [s.item_id for s in lin_samples] == ["s0:t0", "s1:t0", "s0:t0"]
    assert all(s.advantage == pytest.approx(1.0) for s in lin_samples)
    assert lin_samples[0].weight == pytest.approx(0.5)

    nodes = {
        "n0": {"node_id": "n0", "parent_id": None, "depth": 0},
        "n1": {"node_id": "n1", "parent_id": "n0", "depth": 1, "reward": 1.0, "solved": True},
        "n2": {"node_id": "n2", "parent_id": "n0", "depth": 1, "reward": 0.0, "solved": False},
    }
    node_trajs = {
        "n1": {"prompt_ids": [1], "token_ids": [10], "finish": "stop"},
        "n2": {"prompt_ids": [1], "token_ids": [20], "finish": "stop"},
    }
    tree_samples = tree_advantages(
        [{"tree_id": "tr1", "task": "t1", "nodes": nodes}],
        [{"tree_id": "tr1", "task": "t1", "nodes": node_trajs}],
        positive_only=True,
    )
    assert [s.item_id for s in tree_samples] == ["tr1:n1"]
    assert tree_samples[0].advantage > 0.0


def test_batch_scale_damping():
    assert compute_batch_scale(1000, 4000) == pytest.approx(0.25)
    assert compute_batch_scale(4000, 4000) == pytest.approx(1.0)
    assert compute_batch_scale(8000, 4000) == pytest.approx(1.0)
    assert compute_batch_scale(100, 0) == pytest.approx(1.0)


def test_main_presets():
    lin = preset_config("main_linear")
    tree = preset_config("main_tree")
    for cfg in (lin, tree):
        assert cfg.eval_tasks == 119
        assert cfg.eval_temperature == 0.0
        assert cfg.num_steps == 32
        assert cfg.target_update_tokens == 4000
    assert tree.lr < lin.lr
    assert tree.tasks_per_step > lin.tasks_per_step


def test_summarize_eval():
    records = [
        {
            "task": "t1",
            "sample": 0,
            "solved": True,
            "turns": 4,
            "bugs": ["operator"],
            "package": "pkg_a",
            "messages": [],
            "done": "submitted",
            "tools_used": ["edit_file"],
            "valid_turns": 4,
            "cut_off": 0,
            "output_tokens": 100,
            "errors": [],
        },
        {
            "task": "t2",
            "sample": 0,
            "solved": False,
            "turns": 15,
            "bugs": ["off_by_one"],
            "package": "pkg_b",
            "messages": [],
            "done": "step limit",
            "tools_used": [],
            "valid_turns": 10,
            "cut_off": 0,
            "output_tokens": 200,
            "errors": [],
        },
    ]
    out = summarize_eval(
        records,
        checkpoint="20261203-122138-gate-c-tree/checkpoint",
        elapsed_s=12.34,
        estimated_usd={"function": 1.2, "sandbox": 0.3},
    )
    assert out["checkpoint"] == "20261203-122138-gate-c-tree/checkpoint"
    assert out["pass_at_k"] == pytest.approx(0.5)
    assert out["mean_turns_solved"] == pytest.approx(4.0)
    assert out["mean_turns_all"] == pytest.approx(9.5)
    assert out["elapsed_s"] == pytest.approx(12.3)
    assert "operator" in out["by_bug_kind"]
    assert "off_by_one" in out["by_bug_kind"]
