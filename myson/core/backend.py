"""Backend factory — build the mind-stone client the brain talks to.

The brain, server, CLI and UI never construct a model client directly; they call
`make_llm()`, which returns whichever backend config.BACKEND selects. Every backend exposes
the same interface — chat / ask / chat_stream / embed / available, plus num_ctx — so nothing
downstream changes when you swap the mind stone (or your own weights) in.

  * "gguf"   (default) -> GGUFLLM: GGUF weights via llama-cpp-python with CUDA offload. The
                          weights are a file on your disk (a .gguf path, or a HF GGUF repo
                          downloaded once into models/). A model that fits in VRAM runs fully
                          on the GPU; a bigger one is split between the GPU and system RAM.
  * "local"  -> LocalLLM: weights in-process via transformers (fp16/bnb-4bit). Heavier on
                          8 GB; use it for fine-tune / merge / compression work.
  * "ollama" -> LLMClient: a local Ollama daemon.
"""
from __future__ import annotations

import inspect

from .. import config

BACKENDS = ("gguf", "local", "ollama")


def _accepts(fn):
    """The keyword names `fn` takes, True if it takes any (**kwargs), None if unknown."""
    try:
        params = inspect.signature(fn).parameters       # follows functools.wraps
    except (TypeError, ValueError):
        return None
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    return set(params)


def extras(llm, **wanted) -> dict:
    """The optional keyword arguments this client's chat() really takes, out of `wanted`.

    Backends differ in what they offer beyond the shared interface (a per-call token limit,
    the model's reasoning mode, a deadline). Callers ask for what they would like and pass on
    only what the client accepts, so a backend or a test double without the feature keeps
    working. Values of None are dropped.

    A pass-through wrapper put on the instance (a meter or a logger taking **kwargs) is
    looked through: what counts is what the client's own method accepts. Judging by the
    wrapper alone once dropped every per-call token cap without a word."""
    wanted = {k: v for k, v in wanted.items() if v is not None}
    if not wanted:
        return {}
    return _extras_for(llm, wanted, 0)


_INNER = ("inner", "llm", "client", "wrapped", "_inner", "_llm", "_client", "base")


def _extras_for(llm, wanted: dict, depth: int) -> dict:
    for name in ("chat", "ask"):
        fn = getattr(llm, name, None)
        if fn is None:
            continue
        acc = _accepts(fn)
        if acc is True:
            own = getattr(type(llm), name, None)
            if own is not None and own is not getattr(fn, "__func__", fn):
                inner = _accepts(own)
                if inner is not None:
                    acc = inner
        if acc is None:
            return {}
        if acc is True and depth < 3:
            # A class-based proxy (def chat(self, *a, **kw): return self.inner.chat(...)):
            # judge by the client it wraps when it names one.
            for attr in _INNER:
                inner = getattr(llm, attr, None)
                if (inner is not None and inner is not llm
                        and not type(inner).__module__.startswith("unittest.mock")
                        and callable(getattr(inner, name, None))):
                    return _extras_for(inner, wanted, depth + 1)
        if acc is True:
            return dict(wanted)
        return {k: v for k, v in wanted.items() if k in acc}
    return {}


def make_llm(backend: str | None = None, model: str | None = None):
    backend = (backend or config.BACKEND).strip().lower()
    model = model or config.MODEL

    if backend == "ollama":
        from .llm import LLMClient
        return LLMClient(model=model)

    if backend == "local":
        from .local_llm import LocalLLM
        return LocalLLM(
            model=model,
            device=config.LOCAL_DEVICE,
            load_4bit=config.LOCAL_LOAD_4BIT,
            max_new_tokens=config.MAX_NEW_TOKENS,
            num_ctx=config.NUM_CTX,
        )

    if backend == "gguf":
        from .gguf_llm import GGUFLLM
        return GGUFLLM(model=model, n_ctx=config.NUM_CTX, max_new_tokens=config.MAX_NEW_TOKENS)

    # A typo used to fall through to the default backend and fail later with a confusing
    # "could not resolve model" error; say what is wrong instead.
    raise ValueError(f"unknown backend {backend!r} (MYSON_BACKEND): expected one of {BACKENDS}")
