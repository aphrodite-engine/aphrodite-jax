import hashlib
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax

from aphrodite_jax.compilation.config import (
    CompilationConfig,
    CompilationMode,
    ExecutableRetentionPolicy,
)
from aphrodite_jax.compilation.telemetry import DeviceMemorySnapshot, device_memory_snapshot


def _array_signature(value: Any) -> Any:
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return (tuple(value.shape), str(value.dtype))
    if isinstance(value, (tuple, list)):
        return tuple(_array_signature(item) for item in value)
    return type(value).__name__


def _stable_digest(payload: object) -> str:
    data = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(data).hexdigest()[:16]


@dataclass(slots=True)
class CompiledExecutable:
    name: str
    key: str
    executable: Any
    cost_analysis: Any
    memory_analysis: Any
    created_at: float
    last_used_at: float
    memory_snapshot: DeviceMemorySnapshot
    calls: int = 0

    def mark_used(self) -> None:
        self.calls += 1
        self.last_used_at = time.monotonic()


class CompiledCallable:
    def __init__(
        self,
        manager: "JaxCompilerManager",
        name: str,
        fn: Callable[..., Any],
        *,
        static_argnames: tuple[str, ...] = (),
        donate_argnums: tuple[int, ...] = (),
    ) -> None:
        self.manager = manager
        self.name = name
        self.static_argnames = tuple(static_argnames)
        self.jitted = jax.jit(
            fn,
            static_argnames=self.static_argnames,
            donate_argnums=donate_argnums,
        )
        self.executables: dict[str, CompiledExecutable] = {}

    def _split_kwargs(self, kwargs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        static_kwargs = {name: kwargs.pop(name) for name in self.static_argnames}
        return static_kwargs, kwargs

    def _cache_key(self, args: tuple[Any, ...], static_kwargs: dict[str, Any]) -> str:
        payload = {
            "name": self.name,
            "args": _array_signature(args),
            "static": static_kwargs,
        }
        return _stable_digest(payload)

    def _compile(self, key: str, args: tuple[Any, ...], static_kwargs: dict[str, Any]) -> CompiledExecutable:
        lowered = self.jitted.lower(*args, **static_kwargs)
        executable = lowered.compile()
        compiled = CompiledExecutable(
            name=self.name,
            key=key,
            executable=executable,
            cost_analysis=executable.cost_analysis(),
            memory_analysis=executable.memory_analysis(),
            created_at=time.monotonic(),
            last_used_at=time.monotonic(),
            memory_snapshot=device_memory_snapshot(),
        )
        self.manager.record_compilation(compiled, lowered.as_text() if self.manager.config.dump_hlo else None)
        return compiled

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.manager.config.mode == CompilationMode.NONE:
            return self.manager.eager_fallback(self.jitted, *args, **kwargs)

        kwargs = dict(kwargs)
        static_kwargs, dynamic_kwargs = self._split_kwargs(kwargs)
        if dynamic_kwargs:
            raise TypeError(f"dynamic kwargs are not supported by compiled callable {self.name}: {dynamic_kwargs}")
        if self.manager.config.mode == CompilationMode.JIT:
            return self.jitted(*args, **static_kwargs)

        key = self._cache_key(args, static_kwargs)
        compiled = self.executables.get(key)
        if compiled is None:
            compiled = self._compile(key, args, static_kwargs)
            self.executables[key] = compiled
        compiled.mark_used()
        result = compiled.executable(*args)
        self.manager.after_call(self.name)
        return result

    def evict(self, key: str | None = None) -> int:
        if key is None:
            count = len(self.executables)
            self.executables.clear()
            self.manager.remove_records(name=self.name)
            return count
        if key in self.executables:
            del self.executables[key]
            self.manager.remove_records(name=self.name, key=key)
            return 1
        return 0


class JaxCompilerManager:
    def __init__(self, config: CompilationConfig) -> None:
        self.config = config
        self.compiled: list[CompiledExecutable] = []
        self.callables: dict[str, CompiledCallable] = {}
        self.manifest_path = os.path.join(config.cache_dir, "aphrodite_jax_compile_manifest.json")
        if config.enable_persistent_cache:
            os.makedirs(config.cache_dir, exist_ok=True)
        if config.dump_hlo and config.hlo_dump_dir is not None:
            os.makedirs(config.hlo_dump_dir, exist_ok=True)

    def compile_callable(
        self,
        name: str,
        fn: Callable[..., Any],
        *,
        static_argnames: tuple[str, ...] = (),
        donate_argnums: tuple[int, ...] = (),
    ) -> CompiledCallable:
        compiled_callable = CompiledCallable(
            self,
            name,
            fn,
            static_argnames=static_argnames,
            donate_argnums=donate_argnums,
        )
        self.callables[name] = compiled_callable
        return compiled_callable

    def eager_fallback(self, jitted: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return jitted(*args, **kwargs)

    def record_compilation(self, executable: CompiledExecutable, hlo_text: str | None) -> None:
        self.compiled.append(executable)
        if hlo_text is not None and self.config.hlo_dump_dir is not None:
            path = os.path.join(self.config.hlo_dump_dir, f"{executable.name}-{executable.key}.stablehlo")
            with open(path, "w", encoding="utf-8") as f:
                f.write(hlo_text)
        self._write_manifest()
        self.enforce_retention_limit()

    def after_call(self, name: str) -> None:
        if (
            self.config.executable_retention_policy
            == ExecutableRetentionPolicy.EVICT_ALL
        ):
            self.evict(name=name)
        else:
            self.enforce_retention_limit()

    def evict(self, *, name: str | None = None, key: str | None = None) -> int:
        removed = 0
        for callable_name, compiled_callable in list(self.callables.items()):
            if name is not None and callable_name != name:
                continue
            removed += compiled_callable.evict(key)
        if removed:
            jax.clear_caches()
        return removed

    def evict_by_scope(self, scope: str) -> int:
        removed = 0
        for name in list(self.callables):
            if scope in name:
                removed += self.evict(name=name)
        return removed

    def remove_records(self, *, name: str, key: str | None = None) -> None:
        self.compiled = [
            item
            for item in self.compiled
            if not (item.name == name and (key is None or item.key == key))
        ]
        self._write_manifest()

    def enforce_retention_limit(self) -> None:
        limit = self.config.max_resident_executables
        if limit is None or limit == 0:
            return
        excess = len(self.compiled) - limit
        if excess <= 0:
            return
        victims = sorted(self.compiled, key=lambda item: item.last_used_at)[:excess]
        for victim in victims:
            callable_obj = self.callables.get(victim.name)
            if callable_obj is not None:
                callable_obj.evict(victim.key)

    def summary(self) -> dict[str, Any]:
        by_name: dict[str, int] = {}
        for item in self.compiled:
            by_name[item.name] = by_name.get(item.name, 0) + 1
        return {
            "resident_executables": len(self.compiled),
            "by_name": by_name,
            "retention_policy": self.config.executable_retention_policy.value,
            "replay_mode": self.config.replay_mode.value,
        }

    def _write_manifest(self) -> None:
        if not self.config.enable_persistent_cache:
            return
        payload = [
            {
                "name": item.name,
                "key": item.key,
                "cost_analysis": item.cost_analysis,
                "memory_analysis": str(item.memory_analysis),
                "device_memory": {
                    "used_bytes": item.memory_snapshot.used_bytes,
                    "peak_bytes": item.memory_snapshot.peak_bytes,
                    "limit_bytes": item.memory_snapshot.limit_bytes,
                },
                "calls": item.calls,
            }
            for item in self.compiled
        ]
        with open(self.manifest_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True, default=str)
