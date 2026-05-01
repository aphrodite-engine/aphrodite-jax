from dataclasses import fields
from time import perf_counter

from tqdm.auto import tqdm
from transformers import AutoTokenizer

from aphrodite_jax.config import Config
from aphrodite_jax.engine.model_runner import ModelRunner
from aphrodite_jax.engine.scheduler import Scheduler
from aphrodite_jax.engine.sequence import Sequence
from aphrodite_jax.sampling_params import SamplingParams


class LLMEngine:
    def __init__(self, model: str, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        self.config = Config(model, **config_kwargs)
        Sequence.block_size = self.config.kvcache_block_size
        self.model_runner = ModelRunner(self.config)
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model, use_fast=True)
        self.config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(self.config)

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams) -> None:
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        self.scheduler.add(Sequence(prompt, sampling_params))

    def step(self) -> tuple[list[tuple[int, list[int]]], int]:
        seqs, is_prefill = self.scheduler.schedule()
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        output = self.model_runner.run(seqs, is_prefill)
        self.scheduler.postprocess(seqs, output.token_ids, is_prefill)
        finished = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return finished, num_tokens

    def is_finished(self) -> bool:
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[dict[str, object]]:
        if len(prompts) == 1 and not isinstance(sampling_params, list):
            prompt = prompts[0]
            prompt_token_ids = self.tokenizer.encode(prompt) if isinstance(prompt, str) else prompt
            output_ids = self.model_runner.generate_single_token_ids(
                prompt_token_ids,
                max_tokens=sampling_params.max_tokens,
                temperature=sampling_params.temperature,
                eos_token_id=self.config.eos,
                ignore_eos=sampling_params.ignore_eos,
            )
            return [{"text": self.tokenizer.decode(output_ids), "token_ids": output_ids}]

        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        if len(prompts) != len(sampling_params):
            raise ValueError("prompts and sampling_params must have the same length")
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)

        outputs: dict[int, list[int]] = {}
        prefill_throughput = 0.0
        decode_throughput = 0.0
        while not self.is_finished():
            start = perf_counter()
            finished, num_tokens = self.step()
            elapsed = max(perf_counter() - start, 1e-9)
            if num_tokens > 0:
                prefill_throughput = num_tokens / elapsed
            else:
                decode_throughput = -num_tokens / elapsed
            pbar.set_postfix(
                {
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    "Decode": f"{int(decode_throughput)}tok/s",
                }
            )
            for seq_id, token_ids in finished:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        return [
            {
                "text": self.tokenizer.decode(outputs[seq_id]),
                "token_ids": outputs[seq_id],
            }
            for seq_id in sorted(outputs)
        ]
