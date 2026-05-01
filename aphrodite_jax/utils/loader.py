import os
from glob import glob
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open


PACKED_MODULES_MAPPING = {
    "q_proj": ("qkv_proj", "q"),
    "k_proj": ("qkv_proj", "k"),
    "v_proj": ("qkv_proj", "v"),
    "gate_proj": ("gate_up_proj", 0),
    "up_proj": ("gate_up_proj", 1),
}


def _to_jax_array(array: np.ndarray, dtype: jnp.dtype | None = None) -> jax.Array:
    out = jnp.asarray(array)
    if dtype is not None and jnp.issubdtype(out.dtype, jnp.floating):
        out = out.astype(dtype)
    return jax.device_put(out)


def _pack_key(name: str) -> tuple[str, str | int] | None:
    for source, target in PACKED_MODULES_MAPPING.items():
        if f".{source}." in name:
            packed_name, shard_id = target
            return name.replace(f".{source}.", f".{packed_name}."), shard_id
    return None


def load_weights(path: str, dtype: jnp.dtype) -> dict[str, jax.Array]:
    direct: dict[str, jax.Array] = {}
    packed: dict[str, dict[str | int, np.ndarray]] = {}

    files = sorted(glob(os.path.join(path, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"no safetensors files found in {path}")

    for file in files:
        with safe_open(file, framework="np", device="cpu") as f:
            for weight_name in f.keys():
                array = f.get_tensor(weight_name)
                packed_info = _pack_key(weight_name)
                if packed_info is None:
                    direct[weight_name] = _to_jax_array(array, dtype)
                    continue
                param_name, shard_id = packed_info
                packed.setdefault(param_name, {})[shard_id] = array

    for param_name, shards in packed.items():
        if {"q", "k", "v"}.issubset(shards):
            array = np.concatenate(
                [
                    shards["q"],
                    shards["k"],
                    shards["v"],
                ],
                axis=0,
            )
        elif {0, 1}.issubset(shards):
            array = np.concatenate([shards[0], shards[1]], axis=0)
        else:
            raise KeyError(f"incomplete packed parameter {param_name}: {sorted(shards)}")
        direct[param_name] = _to_jax_array(array, dtype)

    return direct


def get_param(params: dict[str, Any], name: str) -> jax.Array:
    try:
        return params[name]
    except KeyError as exc:
        raise KeyError(f"missing model parameter: {name}") from exc
