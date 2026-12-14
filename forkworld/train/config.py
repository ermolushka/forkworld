"""Training configuration and presets for linear GRPO and tree GRPO."""

from dataclasses import asdict, dataclass

from forkworld import policy


@dataclass(frozen=True)
class TrainConfig:
    arm: str = "tree"  # "linear" or "tree"
    model: str = "Qwen/Qwen3-1.7B"
    revision: str = ""
    seed: int = 0
    num_steps: int = 30
    tasks_per_step: int = 8
    max_steps: int = 15
    pool: int = 24
    max_tokens: int = 1024
    temperature: float = policy.SAMPLING["temperature"]
    top_p: float = policy.SAMPLING["top_p"]
    top_k: int = policy.SAMPLING["top_k"]
    # Linear arm
    samples_per_task: int = 4
    # Tree arm
    branch_at: tuple[int, ...] = (0, 3, 6)
    branch_factor: int = 2
    step_budget: int = 60
    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_targets: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    # GRPO / optimizer
    lr: float = 3e-5
    weight_decay: float = 0.0
    ppo_epochs: int = 2
    clip_eps: float = 0.2
    kl_coef: float = 0.02
    target_kl: float = 0.0
    target_update_tokens: int = 0
    global_adv_weight: float = 0.0
    positive_only: bool = False
    max_grad_norm: float = 1.0
    max_train_len: int = 8192
    # Eval & checkpointing
    eval_every: int = 10
    eval_tasks: int = 30
    eval_samples: int = 2
    eval_temperature: float = 0.2
    checkpoint_every: int = 1
    # Hardware
    gpu: str = "L40S"

    def __post_init__(self) -> None:
        if self.arm not in ("linear", "tree"):
            raise ValueError(f"unsupported arm: {self.arm!r}")
        if not (0.0 <= self.global_adv_weight <= 1.0):
            raise ValueError(f"global_adv_weight must be in [0, 1]: {self.global_adv_weight!r}")
        if not self.revision:
            rev = policy.MODELS.get(self.model)
            if rev is None:
                raise ValueError(f"unknown model {self.model!r} and no revision given")
            object.__setattr__(self, "revision", rev)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["branch_at"] = list(self.branch_at)
        data["lora_targets"] = list(self.lora_targets)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "TrainConfig":
        kwargs = dict(data)
        if "branch_at" in kwargs:
            kwargs["branch_at"] = tuple(kwargs["branch_at"])
        if "lora_targets" in kwargs:
            kwargs["lora_targets"] = tuple(kwargs["lora_targets"])
        return cls(**kwargs)


def preset_config(name: str) -> TrainConfig:
    """Return a named training preset."""
    if name == "smoke_tree":
        return TrainConfig(
            arm="tree",
            num_steps=1,
            tasks_per_step=4,
            branch_at=(0, 3),
            branch_factor=2,
            step_budget=20,
            pool=16,
            eval_every=1,
            eval_tasks=2,
            eval_samples=2,
        )
    if name == "smoke_linear":
        return TrainConfig(
            arm="linear",
            num_steps=1,
            tasks_per_step=4,
            samples_per_task=4,
            pool=16,
            eval_every=1,
            eval_tasks=2,
            eval_samples=2,
        )
    if name == "gate_c_tree":
        return TrainConfig(
            arm="tree",
            num_steps=16,
            tasks_per_step=12,
            branch_at=(0, 4),
            branch_factor=2,
            step_budget=56,
            max_tokens=512,
            temperature=0.8,
            eval_every=4,
            eval_tasks=119,
            eval_samples=1,
            eval_temperature=0.0,
            lr=1.5e-5,
            ppo_epochs=4,
            kl_coef=0.02,
            target_kl=0.02,
            target_update_tokens=4000,
        )
    if name == "gate_c_linear":
        return TrainConfig(
            arm="linear",
            num_steps=16,
            tasks_per_step=12,
            max_tokens=512,
            temperature=0.8,
            eval_every=4,
            eval_tasks=119,
            eval_samples=1,
            eval_temperature=0.0,
            lr=3e-5,
            ppo_epochs=4,
            kl_coef=0.02,
            target_kl=0.02,
            target_update_tokens=4000,
        )
    if name == "main_linear":
        return TrainConfig(
            arm="linear",
            num_steps=32,
            tasks_per_step=12,
            samples_per_task=4,
            max_tokens=512,
            temperature=0.8,
            eval_every=8,
            eval_tasks=119,
            eval_samples=1,
            eval_temperature=0.0,
            lr=3e-5,
            ppo_epochs=4,
            kl_coef=0.02,
            target_kl=0.02,
            target_update_tokens=4000,
        )
    if name == "main_tree":
        return TrainConfig(
            arm="tree",
            num_steps=32,
            tasks_per_step=15,
            branch_at=(0, 4),
            branch_factor=2,
            step_budget=56,
            max_tokens=512,
            temperature=0.8,
            eval_every=8,
            eval_tasks=119,
            eval_samples=1,
            eval_temperature=0.0,
            lr=1.5e-5,
            ppo_epochs=4,
            kl_coef=0.02,
            target_kl=0.02,
            target_update_tokens=4000,
        )
    if name == "main_tree_undamped":
        return TrainConfig(
            arm="tree",
            num_steps=32,
            tasks_per_step=15,
            branch_at=(0, 4),
            branch_factor=2,
            step_budget=56,
            max_tokens=512,
            temperature=0.8,
            eval_every=8,
            eval_tasks=119,
            eval_samples=1,
            eval_temperature=0.0,
            lr=3e-5,
            ppo_epochs=4,
            kl_coef=0.02,
            target_kl=0.02,
            target_update_tokens=0,
        )
    if name == "main_tree_hybrid":
        return TrainConfig(
            arm="tree",
            num_steps=32,
            tasks_per_step=15,
            branch_at=(0, 4),
            branch_factor=2,
            step_budget=56,
            max_tokens=512,
            temperature=0.8,
            eval_every=8,
            eval_tasks=119,
            eval_samples=1,
            eval_temperature=0.0,
            lr=3e-5,
            ppo_epochs=4,
            kl_coef=0.02,
            target_kl=0.02,
            target_update_tokens=0,
            global_adv_weight=0.5,
        )
    if name == "overfit_linear":
        return TrainConfig(
            arm="linear",
            num_steps=12,
            tasks_per_step=8,
            samples_per_task=4,
            max_tokens=512,
            temperature=0.8,
            eval_every=3,
            eval_tasks=8,
            eval_samples=2,
            eval_temperature=0.2,
            lr=5e-5,
            ppo_epochs=4,
            kl_coef=0.02,
            target_kl=0.02,
            positive_only=False,
        )
    if name == "overfit_tree":
        return TrainConfig(
            arm="tree",
            num_steps=12,
            tasks_per_step=8,
            branch_at=(0, 4),
            branch_factor=2,
            step_budget=56,
            max_tokens=512,
            temperature=0.8,
            eval_every=3,
            eval_tasks=8,
            eval_samples=2,
            eval_temperature=0.2,
            lr=5e-5,
            ppo_epochs=4,
            kl_coef=0.02,
            target_kl=0.02,
            positive_only=False,
        )
    if name == "overfit_rft":
        return TrainConfig(
            arm="linear",
            num_steps=12,
            tasks_per_step=8,
            samples_per_task=4,
            max_tokens=512,
            temperature=0.8,
            eval_every=3,
            eval_tasks=8,
            eval_samples=2,
            eval_temperature=0.2,
            lr=5e-5,
            ppo_epochs=4,
            kl_coef=0.01,
            target_kl=0.02,
            positive_only=True,
        )
    raise ValueError(f"unknown preset: {name!r}")
