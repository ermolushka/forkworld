"""Linear rollouts: run many episodes against one batched model and score them.

The caller supplies the model, the worlds and the scorer as functions, so the loop
runs in tests without Modal.
"""

import hashlib
import time
from collections import Counter, deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Lock

from modal.exception import SandboxFilesystemError

from forkworld.agent import CALL, MAX_STEPS, SYSTEM, WRITE_TOOLS, Episode
from forkworld.tasks import Task
from forkworld.world import SandboxSpec

# An episode shares every model call with the batch, so it can outlive the default. Its
# sandbox also sits idle through slow calls, such as a model that is still loading,
# and through replies that run no command.
SPEC = SandboxSpec(timeout=3600, idle_timeout=600)
ATTEMPTS = 3  # for creating a world and for scoring, which can fail for a moment
TOKEN_KEYS = ("prompt_ids", "token_ids", "logprobs", "finish")
LOOP_REPEATS = 5  # the same call this often in an unfinished episode counts as a loop


def retry(action: Callable, attempts: int = ATTEMPTS, delay: float = 2.0):
    for attempt in range(attempts):
        try:
            return action()
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(delay * 2**attempt)


def turn_seed(seed: int, task_id: str, sample: int, turn: int) -> int:
    """A sampling seed that does not depend on which episodes share a batch."""
    key = f"{seed}:{task_id}:{sample}:{turn}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4])


@dataclass
class _Run:
    sample: int
    episode: Episode
    turns: list[dict] = field(default_factory=list)  # tokens of each reply
    sources: dict[str, str] | None = None  # None means they could not be collected
    cut_off: int = 0  # replies that hit the token limit


def _collect(episode: Episode) -> dict[str, str] | None:
    """The agent's source files. None if the world failed, so there is nothing to judge."""
    sources = {}
    for name in episode.task.source_files:
        try:
            sources[name] = episode.world.read_source(name)
        except (SandboxFilesystemError, UnicodeDecodeError) as error:
            # The agent deleted or broke the file, which counts against it.
            episode.errors.append(f"could not read {name}: {type(error).__name__}")
        except Exception as error:
            episode.errors.append(f"sandbox error: {type(error).__name__}: {error}")
            return None
    return sources


def _record(run: _Run, solved: bool | None) -> dict:
    episode, task = run.episode, run.episode.task
    return {
        "task": task.id,
        "package": task.package,
        "bugs": [bug.kind for bug in task.bugs],
        "sample": run.sample,
        "solved": solved,  # None means it could not be scored
        "done": episode.done,
        "turns": episode.turns,
        "valid_turns": episode.valid_turns,
        "cut_off": run.cut_off,
        "output_tokens": episode.output_tokens,
        "tools_used": episode.tools_used,
        "errors": episode.errors,
        "sources": run.sources,
        "messages": episode.messages,
    }


def rollout(
    jobs: list[tuple[Task, int]],  # (task, sample number)
    generate: Callable[[list[list[dict]], list[int]], list[dict]],  # conversations, seeds
    start: Callable[[Task], object],  # a new world holding the task's files
    score: Callable[[Task, dict[str, str]], bool],
    on_done: Callable[[dict, dict], None] | None = None,  # record, trajectory
    *,
    pool: int = 40,  # episodes alive at once
    max_steps: int = MAX_STEPS,
    system: str = SYSTEM,
    seed: int = 0,
    log: Callable[[str], None] = lambda _line: None,
) -> list[dict]:
    """Run every job and return one record per episode, in the order they were scored.

    A finished episode is replaced by the next job, which keeps the model's batch full.
    `on_done` is called as soon as an episode is scored, one call at a time.
    """
    pending = deque(jobs)
    active: list[_Run] = []
    worlds: list = []
    records: list[dict] = []
    scoring = []
    lock = Lock()

    def open_run(job: tuple[Task, int]) -> _Run:
        task, sample = job
        episode = Episode(task, None, max_steps=max_steps, system=system)
        try:
            episode.world = retry(lambda: start(task))
            worlds.append(episode.world)
        except Exception as error:
            episode.done = "sandbox error"
            episode.errors.append(f"sandbox error: {type(error).__name__}: {error}")
        return _Run(sample, episode)

    def close(episode: Episode) -> None:
        try:
            episode.world.close()
        except Exception as error:  # the sandbox timeout will stop it
            episode.errors.append(f"close error: {type(error).__name__}: {error}")

    def advance(run: _Run, reply: dict) -> None:
        episode = run.episode
        try:
            if reply["finish"] == "context_overflow":
                episode.done = "context overflow"
            else:
                run.turns.append({key: reply[key] for key in TOKEN_KEYS if key in reply})
                episode.output_tokens += reply["output_tokens"]
                run.cut_off += reply["finish"] == "length"
                episode.step(reply["text"])
        except Exception as error:  # a dead sandbox ends this episode only
            episode.done = "sandbox error"
            episode.errors.append(f"sandbox error: {type(error).__name__}: {error}")
        if episode.done:
            try:
                run.sources = _collect(episode)
            finally:
                close(episode)

    def grade(run: _Run) -> None:
        task, solved = run.episode.task, None
        if run.sources is not None:
            try:
                solved = retry(lambda: score(task, run.sources))
            except Exception as error:
                run.episode.errors.append(f"scoring error: {type(error).__name__}: {error}")
        record = _record(run, solved)
        with lock:
            records.append(record)
            if on_done:
                on_done(record, {"task": task.id, "sample": run.sample, "turns": run.turns})

    with ThreadPoolExecutor(pool) as workers, ThreadPoolExecutor(pool) as graders:
        try:
            while pending or active:
                jobs_now = [pending.popleft() for _ in range(min(pool - len(active), len(pending)))]
                for run in workers.map(open_run, jobs_now):
                    if run.episode.done:
                        scoring.append(graders.submit(grade, run))
                    else:
                        active.append(run)
                if not active:
                    continue
                seeds = [
                    turn_seed(seed, r.episode.task.id, r.sample, r.episode.turns) for r in active
                ]
                asked = time.time()
                replies = generate([r.episode.messages for r in active], seeds)
                answered = time.time()
                if len(replies) != len(active):
                    raise RuntimeError(f"{len(replies)} replies for {len(active)} conversations")
                list(workers.map(advance, active, replies))
                # Scoring runs in the background so it does not hold up the model.
                scoring += [graders.submit(grade, r) for r in active if r.episode.done]
                active = [r for r in active if not r.episode.done]
                log(
                    f"{len(records)}/{len(jobs)} scored, {len(active)} active, "
                    f"{len(pending)} waiting; model {answered - asked:.1f}s, "
                    f"tools {time.time() - answered:.1f}s"
                )
        finally:
            for world in worlds:
                try:
                    world.close()
                except Exception as error:
                    log(f"close error: {type(error).__name__}: {error}")
            for future in scoring:
                future.result()
    return records


def _rate(records: list[dict]) -> dict:
    solved = sum(r["solved"] for r in records)
    return {
        "episodes": len(records),
        "solved": solved,
        "solve_rate": round(solved / max(len(records), 1), 3),
    }


def _grouped(records: list[dict], keys: Callable[[dict], object]) -> dict:
    groups: dict = {}
    for record in records:
        for key in keys(record):
            groups.setdefault(key, []).append(record)
    return {key: _rate(groups[key]) for key in sorted(groups)}


def summarize(records: list[dict]) -> dict:
    """Solve rates and agent behaviour. Unscored episodes are left out of every rate."""
    scored = [r for r in records if r["solved"] is not None]
    total = Counter(r["task"] for r in scored)
    solved = Counter(r["task"] for r in scored if r["solved"])
    looped = looped_without_write = 0
    for r in records:
        replies = [m["content"] for m in r["messages"] if m["role"] == "assistant"]
        calls = [body for reply in replies for body in CALL.findall(reply)]
        if r["done"] == "step limit" and calls:
            if Counter(calls).most_common(1)[0][1] >= LOOP_REPEATS:
                looped += 1
                looped_without_write += WRITE_TOOLS.isdisjoint(r["tools_used"])
    return {
        **_rate(scored),
        "unscored": len(records) - len(scored),
        "tasks": len(total),
        "tasks_all_solved": sum(solved[t] == total[t] for t in total),
        "tasks_mixed": sorted(t for t in total if 0 < solved[t] < total[t]),
        "tasks_never_solved": sum(solved[t] == 0 for t in total),
        "by_bug_count": _grouped(scored, lambda r: [len(r["bugs"])]),
        # A task with several bugs counts under each of its kinds.
        "by_bug_kind": _grouped(scored, lambda r: set(r["bugs"])),
        "by_package": _grouped(scored, lambda r: [r["package"]]),
        # Episodes solved that had ended by this turn.
        "solved_by_turn": {
            limit: sum(r["solved"] and r["turns"] <= limit for r in scored)
            for limit in (5, 10, 15, 20)
        },
        "turns": sum(r["turns"] for r in records),
        "valid_tool_call_turns": sum(r["valid_turns"] for r in records),
        "replies_cut_off": sum(r["cut_off"] for r in records),
        "output_tokens": sum(r["output_tokens"] for r in records),
        "end_reasons": dict(Counter(r["done"] for r in records)),
        "tools_used": dict(Counter(t for r in records for t in r["tools_used"])),
        "top_errors": dict(Counter(e for r in records for e in r["errors"]).most_common(8)),
        "looped": looped,
        "looped_without_write": looped_without_write,
    }
