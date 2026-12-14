# Forkworld — Parallel-Universe Agent RL

> **Forkable coding-agent sandboxes on [Modal](https://modal.com).**
> Copy-on-write filesystem snapshots turn linear agent rollouts into a **tree of parallel universes** — pinpoint where a trajectory diverges, probe success probability per step, run live what-if interventions, and train with **Tree-GRPO**.

**Live Demo Viewer:** [https://alexeyermolaev91--forkworld-viewer-web.us-east.modal.run](https://alexeyermolaev91--forkworld-viewer-web.us-east.modal.run)

Built on [Modal](https://modal.com) with compute credits from **Modal for Builders**.

---

## Highlights

- **Sub-second copy-on-write sandbox forks:** `0.65 s` p50 (`1.09 s` p95) for a new Modal Sandbox from a filesystem snapshot; 8 concurrent forks all ready in `1.00 s` p50 (`0.64 s` p50 capture).
- **32.7% prefix step reuse:** On a 30-task tree rollout (`branch_at=[0, 3, 6]`, `branch_factor=2`), branching reused 825 of 2,525 equivalent linear steps (`16.7%` tree solve rate vs `5.3%` leaf solve rate).
- **Interactive Parallel-Universe Viewer:** Live SSE streaming, timeline scrubber, step/cumulative/sibling file diffs, divergence halos on mixed-outcome branch points, **Success Curve** collapse detection, **What-if** intervention branching, Cinema mode (`C`), and deep-link sharing.
- **Single-GPU Tree-GRPO & Linear-GRPO:** `Qwen/Qwen3-1.7B` + LoRA (`r=16`, `alpha=32`) on Modal `L40S` with Schulman KL regularization and hybrid global + sibling advantage (`global_adv_weight=0.5`).

---

## Results

### Training: Tree-GRPO vs. Linear-GRPO (119 Held-Out Tasks, Greedy)

> **Scope note:** These are single-seed (`seed=0`) demo results on 119 held-out tasks (`eval_temperature=0.0`, `eval_samples=1`) rather than multi-seed statistical proof.

![Training Curves](results/training_curves.svg)

| Run | Advantage / Config | Step 0 | Step 8 | Step 16 | Step 24 | Step 32 (Final) | Peak | Est. Cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Base (`Qwen3-1.7B`) | Zero-shot | 8.4% | — | — | — | — | 8.4% | — |
| `main-tree` | Sibling-only, damped (`lr=1.5e-5`) | 7.6% | 11.8% | 16.8% | 13.4% | 10.9% | 16.8% | $44.45 |
| `main-tree-undamped` | Sibling-only, undamped (`lr=3e-5`) | 8.4% | 16.8% | 16.0% | 19.3% | 19.3% | 19.3% | $75.00 |
| **`main-tree-hybrid`** | **Hybrid global + sibling (`α=0.5`, `lr=3e-5`)** | 8.4% | 15.1% | 14.7% | 19.3% | **22.7%** | **22.7%** | **$35.09** |
| `main-linear` | Standard GRPO (`lr=3e-5`, 12 tasks/step) | 9.2% | 22.7% | **27.7%** | 18.5% | **26.1%** | **27.7%** | $53.39 |

**Key takeaways:**
- **Tree-GRPO progression (`10.9% → 19.3% → 22.7%`):** Pure sibling-only advantage undertrained shared/unmixed prefixes; blending `0.5` across-tree global advantage (`main-tree-hybrid`) lifted final held-out accuracy to **22.7% (27/119)** while cutting estimated run cost to **$35.09** (34% cheaper than `main-linear`).
- **KL stability:** `main-tree-hybrid` kept KL drift tight throughout (`max_kl = 0.0513`, final `0.0471` vs. `0.508` on `main-linear`) and was still climbing at step 32.

---

### Fork Latency Benchmark (Modal Sandboxes)

![Fork Latency Benchmark](results/fork_benchmark.svg)

Measured with the controller running on Modal against a 10-file (~18 KB) workspace (`scripts/bench_fork.py`, details in `docs/modal_notes.md`):

| Method | 1 Fork (p50 / p95) | 8 Concurrent Forks, all ready (p50 / p95) | Notes |
|---|---:|---:|---|
| **Filesystem snapshot (new, chosen)** | **0.65 s / 1.09 s** | **1.00 s / 1.36 s** | Full-container isolation, no pool needed, capture `0.64 s` p50 |
| Directory snapshot (prewarmed) | 0.48 s / 0.98 s | 0.88 s / 2.23 s | Requires prewarmed sandbox pool; `/workspace` only |
| Tar + Volume (new) | 1.14 s / 1.90 s | 1.91 s / 3.15 s | Slower at scale (`2.8 MB` tar) |
| 10-step command replay (new) | 5.40 s / 9.02 s | — | Re-runs every step from scratch |

---

## Architecture

```
  tasks/ (390 buggy repos: 271 train / 119 held-out)
     │
     ▼
  Orchestrator / Tree Scheduler (forkworld/tree.py, forkworld/jobs.py)
     ├──▶ Modal Sandboxes (forkworld/world.py) — snapshot() & fork()
     ├──▶ Policy Server (forkworld/policy.py) — vLLM on Modal GPU
     ├──▶ Trainer (forkworld/train/) — Tree-GRPO & Linear-GRPO + LoRA
     └──▶ Event & Trajectory Logs (Modal Volume) ──▶ Viewer (viewer/)
```

### Repo Layout

```text
forkworld/
  world.py          # Modal Sandbox lifecycle, batched tar upload, filesystem snapshot & fork
  agent.py          # Tool-calling loop (bash, read_file, write_file, edit_file, run_tests, submit)
  tree.py           # Tree rollouts, budget accounting, V(n) & sibling advantages, event logs
  curve.py          # Anchor probing + adaptive bisection for per-step success probability
  whatif.py         # Hint & action-override counterfactual branching
  replay.py         # Trajectory path extraction, source reconstruction, Wilson CIs
  policy.py         # vLLM inference server on Modal
  jobs.py           # Modal rollout, curve, what-if, and eval Functions
  tasks/            # 20 seed packages, bug injectors, validator (390 tasks)
  train/            # Configs, hybrid/sibling/linear advantages, GRPO loss, training loop, Modal job
viewer/
  server.py         # FastAPI + SSE backend, diffs, password-gated live curve/what-if quota
  modal_app.py      # CPU-only scale-to-zero Modal web endpoint
  web/              # Zero-build frontend (index.html, style.css, app.js)
scripts/            # make_tasks.py, bench_fork.py, run_trees.py, run_curve.py, train.py, eval.py, make_plots.py
results/            # SVG plots generated by scripts/make_plots.py
tests/              # 140 unit & API tests
```

---

## Quickstart

```bash
# Install dependencies (Python 3.12 + uv)
uv sync

# Run all 140 unit & API tests
uv run pytest

# Start the viewer locally against ./runs
uv run uvicorn viewer.server:create_app --factory --reload --port 8000

# Regenerate plots from runs/train/*/summary.json
uv run python scripts/make_plots.py
```

### Running on Modal

```bash
# Launch tree rollouts
uv run python scripts/run_trees.py --tasks-file data/tasks/train.jsonl --limit 30

# Launch training (Tree-GRPO hybrid or Linear-GRPO)
uv run python scripts/train.py --preset main_tree_hybrid
uv run python scripts/train.py --preset main_linear

# Check status & download metrics
uv run python scripts/train.py --status <run_name>

# Deploy the scale-to-zero web viewer
uv run modal deploy viewer/modal_app.py
```

---

## Prior Work & Citations

Forkworld builds on ideas from recent agent-RL and trajectory-forking work:

- **Tree-GRPO** ([arXiv:2509.21240v3](https://arxiv.org/html/2509.21240v3)) — tree-structured group relative policy optimization for multi-step agents.
- **Branching Policy Optimization** ([arXiv:2607.14171](https://arxiv.org/html/2607.14171)) — branching rollouts for sharper credit assignment.
- **Counterfactual Rollout Replay** ([arXiv:2609.33875](https://arxiv.org/html/2609.33875)) — counterfactual branching from intermediate states.
- **Executable Prefix Values** ([arXiv:2610.17633](https://arxiv.org/html/2610.17633)) — per-step success probability, anchor probing + bisection, and point-of-no-return collapse detection.
- Interactive trajectory-forking UIs: [agentfork](https://github.com/bimal1023/agentfork), [tracefork](https://github.com/pratik916/tracefork), [kidus-der/agent-bisect](https://github.com/kidus-der/agent-bisect), [test-bit-sys/agentbisect](https://github.com/test-bit-sys/agentbisect).
