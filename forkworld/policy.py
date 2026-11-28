"""The model behind one interface: batched chat generation with vLLM on a Modal GPU.

Keep imports light at module level. This file is imported both locally and in the
GPU container.
"""

import modal

GPU = "L4"
CPU = 4.0
MEMORY = 16 * 1024  # MiB
CONTEXT = 16384

# Sampling for rollouts. Hotter than the model card's non-thinking values (0.7, 0.8, 20):
# on the smoke tasks, 10 of 20 had mixed results across attempts instead of 1, which
# forking needs, and the solve rate held.
SAMPLING = {"temperature": 1.3, "top_p": 0.95, "top_k": 50}

MODELS = {  # name -> pinned Hugging Face revision
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
    "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
}

app = modal.App("forkworld-policy")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.34.0")
    .env({"HF_HOME": "/cache/huggingface"})
    .add_local_python_source("forkworld")
)
cache = modal.Volume.from_name("forkworld-hf-cache", create_if_missing=True)


@app.cls(
    image=image,
    gpu=GPU,
    cpu=CPU,
    memory=MEMORY,
    volumes={"/cache": cache},
    timeout=900,
    startup_timeout=900,
    scaledown_window=60,
    max_containers=1,
)
class Policy:
    model: str = modal.parameter()
    revision: str = modal.parameter()

    @modal.enter()
    def load(self) -> None:
        from vllm import LLM

        self.llm = LLM(model=self.model, revision=self.revision, max_model_len=CONTEXT)
        self.tokenizer = self.llm.get_tokenizer()
        cache.commit()

    @modal.method()
    def ready(self) -> str:
        return self.model

    @modal.method()
    def generate(
        self,
        conversations: list[list[dict]],
        tools: list[dict],
        seeds: list[int],
        max_tokens: int = 1024,
        temperature: float = SAMPLING["temperature"],
        top_p: float = SAMPLING["top_p"],
        top_k: int = SAMPLING["top_k"],
    ) -> list[dict]:
        """One reply per conversation, each sampled with its own seed.

        A reply is {text, finish, prompt_tokens, output_tokens, prompt_ids, token_ids,
        logprobs}. `prompt_ids` are the exact tokens the model saw, and `logprobs` has
        one value per token in `token_ids`, so training does not re-render the chat.
        A conversation too long to answer gets finish "context_overflow" and no tokens.
        """
        from vllm import SamplingParams

        if len(seeds) != len(conversations):
            raise ValueError("need one seed per conversation")
        prompts = [
            self.tokenizer.apply_chat_template(
                messages, tools=tools, tokenize=False,
                add_generation_prompt=True, enable_thinking=False,
            )  # fmt: skip
            for messages in conversations
        ]
        ids = [self.tokenizer.encode(p, add_special_tokens=False) for p in prompts]
        fits = [i for i, prompt in enumerate(ids) if len(prompt) + max_tokens <= CONTEXT]
        replies = [
            {
                "text": "", "finish": "context_overflow", "prompt_tokens": len(prompt),
                "output_tokens": 0, "prompt_ids": [], "token_ids": [], "logprobs": [],
            }  # fmt: skip
            for prompt in ids
        ]
        params = [
            SamplingParams(
                temperature=temperature, top_p=top_p, top_k=top_k,
                max_tokens=max_tokens, seed=seeds[i], logprobs=1,
            )  # fmt: skip
            for i in fits
        ]
        if fits:
            inputs = [{"prompt_token_ids": ids[i]} for i in fits]
            outputs = self.llm.generate(inputs, params, use_tqdm=False)
            for i, output in zip(fits, outputs):
                completion = output.outputs[0]
                tokens = list(completion.token_ids)
                replies[i].update(
                    text=completion.text,
                    finish=completion.finish_reason,
                    output_tokens=len(tokens),
                    prompt_ids=ids[i],
                    token_ids=tokens,
                    # Each step lists the top token and the sampled one.
                    logprobs=[step[t].logprob for t, step in zip(tokens, completion.logprobs)],
                )
        return replies
