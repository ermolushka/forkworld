"""Single-GPU HuggingFace + PEFT LoRA trainer for linear and tree GRPO.

All heavy ML imports (torch, transformers, peft, safetensors) are kept inside
functions/methods so this module can be imported in CPU-only local environments.
"""

import math
import random
from pathlib import Path

from forkworld import policy
from forkworld.train.advantages import TurnSample
from forkworld.train.config import TrainConfig


def extract_completion(
    gen_ids: list[int],
    eos_token_id: int,
    pad_token_id: int | None,
) -> tuple[list[int], str]:
    """Slice generated token IDs at the first EOS and strip trailing pads."""
    for idx, tok in enumerate(gen_ids):
        if tok == eos_token_id:
            return list(gen_ids[: idx + 1]), "stop"
    if pad_token_id is not None:
        cleaned = [tok for tok in gen_ids if tok != pad_token_id]
    else:
        cleaned = list(gen_ids)
    return cleaned, "length"


def compute_batch_scale(total_tokens: int, target_update_tokens: int) -> float:
    """Scale down gradient steps when an update has fewer tokens than target_update_tokens."""
    if target_update_tokens <= 0 or total_tokens >= target_update_tokens:
        return 1.0
    return max(0.0, total_tokens / target_update_tokens)


def pack_generation_batches(
    indices: list[int],
    lengths: list[int],
    max_new: int,
    max_batch: int = 12,
    max_tokens: int = 24_000,
) -> list[list[int]]:
    """Group prompt indices by length into padded-token-bounded generation batches."""
    if not indices:
        return []
    ordered = sorted(indices, key=lambda idx: lengths[idx])
    batches: list[list[int]] = []
    current: list[int] = []
    for idx in ordered:
        projected_len = lengths[idx] + max_new
        if current and (len(current) >= max_batch or (len(current) + 1) * projected_len > max_tokens):
            batches.append(current)
            current = []
        current.append(idx)
    if current:
        batches.append(current)
    return batches


class LocalPolicyTrainer:
    """Alternates batched generation and clipped-GRPO LoRA updates on one GPU."""

    def __init__(self, config: TrainConfig):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.config = config
        self.device = torch.device("cuda")

        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model,
            revision=config.revision,
        )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        base = AutoModelForCausalLM.from_pretrained(
            config.model,
            revision=config.revision,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="sdpa",
        )
        lora_cfg = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=list(config.lora_targets),
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(base, lora_cfg)
        self.model.enable_input_require_grads()

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            trainable,
            lr=config.lr,
            weight_decay=config.weight_decay,
        )

    def generate(
        self,
        conversations: list[list[dict]],
        tools: list[dict],
        seeds: list[int],
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
    ) -> list[dict]:
        """Generate one reply per conversation using left-padded batched decoding."""
        import torch

        if len(seeds) != len(conversations):
            raise ValueError("need one seed per conversation")

        max_new = max_tokens if max_tokens is not None else self.config.max_tokens
        temp = temperature if temperature is not None else self.config.temperature
        p_val = top_p if top_p is not None else self.config.top_p
        k_val = top_k if top_k is not None else self.config.top_k

        prompts = [
            self.tokenizer.apply_chat_template(
                messages,
                tools=tools,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for messages in conversations
        ]
        ids = [self.tokenizer.encode(p, add_special_tokens=False) for p in prompts]
        fits = [i for i, prompt in enumerate(ids) if len(prompt) + max_new <= policy.CONTEXT]
        replies = [
            {
                "text": "",
                "finish": "context_overflow",
                "prompt_tokens": len(prompt),
                "output_tokens": 0,
                "prompt_ids": [],
                "token_ids": [],
                "logprobs": [],
            }
            for prompt in ids
        ]

        if not fits:
            return replies

        self.model.eval()
        self.model.gradient_checkpointing_disable()
        self.model.config.use_cache = True

        pad_id = self.tokenizer.pad_token_id
        eos_id = self.tokenizer.eos_token_id
        batches = pack_generation_batches(fits, [len(x) for x in ids], max_new)

        with torch.no_grad():
            for chunk_idx in batches:
                chunk_ids = [ids[i] for i in chunk_idx]
                max_len = max(len(x) for x in chunk_ids)
                input_rows = [[pad_id] * (max_len - len(x)) + x for x in chunk_ids]
                mask_rows = [[0] * (max_len - len(x)) + [1] * len(x) for x in chunk_ids]

                input_ids = torch.tensor(input_rows, dtype=torch.long, device=self.device)
                attention_mask = torch.tensor(mask_rows, dtype=torch.long, device=self.device)

                torch.manual_seed(seeds[chunk_idx[0]])
                gen_kwargs: dict = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "max_new_tokens": max_new,
                    "pad_token_id": pad_id,
                    "eos_token_id": eos_id,
                    "logits_to_keep": 1,
                    "output_scores": False,
                    "return_dict_in_generate": True,
                }
                if temp <= 0.0:
                    gen_kwargs["do_sample"] = False
                else:
                    gen_kwargs.update(
                        do_sample=True,
                        temperature=temp,
                        top_p=p_val,
                        top_k=k_val,
                    )
                out = self.model.generate(**gen_kwargs)
                sequences = out.sequences[:, max_len:].tolist()
                del out, input_ids, attention_mask
                for i, gen_ids in zip(chunk_idx, sequences):
                    token_ids, finish = extract_completion(gen_ids, eos_id, pad_id)
                    text_ids = (
                        token_ids[:-1]
                        if finish == "stop" and token_ids and token_ids[-1] == eos_id
                        else token_ids
                    )
                    text = self.tokenizer.decode(text_ids, skip_special_tokens=True)
                    replies[i].update(
                        text=text,
                        finish=finish,
                        output_tokens=len(token_ids),
                        prompt_ids=ids[i],
                        token_ids=token_ids,
                        logprobs=[],
                    )
        torch.cuda.empty_cache()

        return replies

    def _sequence_logprobs(self, prompt_ids: tuple[int, ...], token_ids: tuple[int, ...]):
        import torch
        import torch.nn.functional as F

        full_ids = list(prompt_ids) + list(token_ids)
        input_ids = torch.tensor([full_ids], dtype=torch.long, device=self.device)
        logits = self.model(input_ids=input_ids, use_cache=False).logits[0]
        start = len(prompt_ids) - 1
        end = start + len(token_ids)
        pred_logits = logits[start:end].float()
        log_probs = F.log_softmax(pred_logits, dim=-1)
        targets = torch.tensor(list(token_ids), dtype=torch.long, device=self.device)
        return log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    def update(self, samples: list[TurnSample], seed: int = 0) -> dict:
        """Run PPO/GRPO clipped surrogate updates with Schulman KL penalty."""
        import torch

        valid = [
            s
            for s in samples
            if len(s.prompt_ids) >= 1
            and len(s.token_ids) >= 1
            and len(s.prompt_ids) + len(s.token_ids) <= self.config.max_train_len
        ]
        total_weight = sum(s.weight * len(s.token_ids) for s in valid)
        if not valid or total_weight <= 0.0:
            return {
                "skipped": True,
                "num_samples": 0,
                "num_tokens": 0,
                "pg_loss": 0.0,
                "kl": 0.0,
                "total_loss": 0.0,
                "clip_frac": 0.0,
                "approx_kl": 0.0,
                "grad_norm": 0.0,
                "batch_scale": 0.0,
            }

        torch.cuda.empty_cache()
        self.model.eval()
        self.model.gradient_checkpointing_disable()
        self.model.config.use_cache = False

        old_lps: list[torch.Tensor] = []
        ref_lps: list[torch.Tensor] = []
        with torch.no_grad():
            for sample in valid:
                old_lps.append(self._sequence_logprobs(sample.prompt_ids, sample.token_ids).detach())
            with self.model.disable_adapter():
                for sample in valid:
                    ref_lps.append(
                        self._sequence_logprobs(sample.prompt_ids, sample.token_ids).detach()
                    )

        self.model.train()
        self.model.config.use_cache = False
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.enable_input_require_grads()

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        total_tokens = sum(len(s.token_ids) for s in valid)
        batch_scale = compute_batch_scale(total_tokens, self.config.target_update_tokens)
        rng = random.Random(seed)
        indices = list(range(len(valid)))

        pg_sum = 0.0
        kl_sum = 0.0
        loss_sum = 0.0
        clip_sum = 0.0
        approx_kl_sum = 0.0
        grad_norm_last = 0.0
        epochs_run = 0

        for _epoch in range(self.config.ppo_epochs):
            rng.shuffle(indices)
            self.optimizer.zero_grad(set_to_none=True)
            epoch_pg = 0.0
            epoch_kl = 0.0
            epoch_loss = 0.0
            epoch_clip = 0.0
            epoch_approx_kl = 0.0
            non_finite = False

            for idx in indices:
                sample = valid[idx]
                old_lp = old_lps[idx]
                ref_lp = ref_lps[idx]
                new_lp = self._sequence_logprobs(sample.prompt_ids, sample.token_ids)

                log_ratio = torch.clamp(new_lp - old_lp, -20.0, 20.0)
                ratio = torch.exp(log_ratio)
                adv = torch.tensor(sample.advantage, dtype=torch.float32, device=self.device)
                unclipped = ratio * adv
                clipped = torch.clamp(
                    ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps
                ) * adv
                pg_token = -torch.minimum(unclipped, clipped)

                kl_diff = torch.clamp(ref_lp - new_lp, -5.0, 5.0)
                kl_token = torch.clamp(torch.exp(kl_diff) - kl_diff - 1.0, max=10.0)

                token_loss = pg_token + self.config.kl_coef * kl_token
                scaled_loss = batch_scale * (sample.weight * token_loss.sum()) / total_weight
                if not torch.isfinite(scaled_loss):
                    non_finite = True
                    break
                scaled_loss.backward()

                with torch.no_grad():
                    w_norm = sample.weight / total_weight
                    epoch_pg += float(pg_token.sum().item()) * w_norm
                    epoch_kl += float(kl_token.sum().item()) * w_norm
                    epoch_loss += float(scaled_loss.item())
                    clipped_mask = (ratio < 1.0 - self.config.clip_eps) | (
                        ratio > 1.0 + self.config.clip_eps
                    )
                    epoch_clip += float(clipped_mask.float().sum().item()) * w_norm
                    epoch_approx_kl += float((old_lp - new_lp).sum().item()) * w_norm

            if non_finite:
                self.optimizer.zero_grad(set_to_none=True)
                continue

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, self.config.max_grad_norm).item())
            if not math.isfinite(grad_norm):
                self.optimizer.zero_grad(set_to_none=True)
                continue

            self.optimizer.step()
            epochs_run += 1
            pg_sum += epoch_pg
            kl_sum += epoch_kl
            loss_sum += epoch_loss
            clip_sum += epoch_clip
            approx_kl_sum += epoch_approx_kl
            grad_norm_last = grad_norm
            if self.config.target_kl > 0.0 and epoch_approx_kl > self.config.target_kl:
                break

        torch.cuda.empty_cache()
        denom = max(epochs_run, 1)
        return {
            "skipped": epochs_run == 0,
            "num_samples": len(valid),
            "num_tokens": total_tokens,
            "pg_loss": round(pg_sum / denom, 6),
            "kl": round(kl_sum / denom, 6),
            "total_loss": round(loss_sum / denom, 6),
            "clip_frac": round(clip_sum / denom, 6),
            "approx_kl": round(approx_kl_sum / denom, 6),
            "grad_norm": round(grad_norm_last, 6),
            "batch_scale": round(batch_scale, 4),
        }

    def save_checkpoint(self, path: Path) -> None:
        import torch

        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path / "adapter")
        torch.save(self.optimizer.state_dict(), path / "optimizer.pt")

    def load_checkpoint(self, path: Path) -> None:
        import torch
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        adapter_file = path / "adapter" / "adapter_model.safetensors"
        if adapter_file.exists():
            state_dict = load_file(str(adapter_file), device="cuda")
            set_peft_model_state_dict(self.model, state_dict)
        opt_file = path / "optimizer.pt"
        if opt_file.exists():
            opt_state = torch.load(opt_file, map_location=self.device, weights_only=True)
            self.optimizer.load_state_dict(opt_state)
