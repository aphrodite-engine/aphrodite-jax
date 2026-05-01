import os
from dataclasses import dataclass

import jax.numpy as jnp
from huggingface_hub import snapshot_download
from transformers import AutoConfig

from aphrodite_jax.compilation.config import CompilationConfig


def _expand_path(path: str) -> str:
    return os.path.abspath(os.path.expanduser(path))


def _resolve_model(model: str) -> tuple[str, str]:
    expanded = _expand_path(model)
    if os.path.isdir(expanded):
        return expanded, model
    snapshot = snapshot_download(
        repo_id=model,
        allow_patterns=[
            "*.json",
            "*.safetensors",
            "tokenizer.model",
            "tokenizer.json",
            "vocab.*",
            "merges.txt",
            "special_tokens_map.json",
        ],
    )
    return snapshot, model


def _dtype_from_config(dtype: object) -> jnp.dtype:
    text = str(dtype).replace("torch.", "").replace("jnp.", "")
    if text in {"bfloat16", "bf16"}:
        return jnp.bfloat16
    if text in {"float16", "fp16"}:
        return jnp.float16
    if text in {"float32", "fp32"}:
        return jnp.float32
    return jnp.bfloat16


@dataclass(slots=True)
class Config:
    model: str
    model_id: str | None = None
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    enforce_eager: bool = True
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    hf_config: object | None = None
    dtype: jnp.dtype = jnp.bfloat16
    eos: int = -1
    compilation_config: CompilationConfig | None = None

    def __post_init__(self) -> None:
        if self.compilation_config is None:
            self.compilation_config = CompilationConfig(
                mode="none" if self.enforce_eager else "aot",
            )
        self.model, self.model_id = _resolve_model(self.model)
        if self.kvcache_block_size <= 0:
            raise ValueError("kvcache_block_size must be positive")
        if self.max_num_batched_tokens <= 0:
            raise ValueError("max_num_batched_tokens must be positive")
        if self.max_num_seqs <= 0:
            raise ValueError("max_num_seqs must be positive")
        self.hf_config = AutoConfig.from_pretrained(self.model, trust_remote_code=False)
        self.dtype = _dtype_from_config(getattr(self.hf_config, "torch_dtype", None))
        max_position = getattr(self.hf_config, "max_position_embeddings", self.max_model_len)
        self.max_model_len = min(self.max_model_len, max_position)
