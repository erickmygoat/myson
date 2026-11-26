"""GGUFLLM — the mind stone run as a GGUF via llama-cpp-python, CUDA-offloaded.

This is the default backend: llama.cpp can split a model between the GPU and system RAM,
which is the only way a model bigger than 8 GB of VRAM runs on an RTX 4070 laptop at all.

Same interface as the Ollama client and LocalLLM (chat / ask / chat_stream / embed /
available, plus num_ctx) so the brain, server, CLI and UI don't care which backend serves.
`model` may be:
  * a HuggingFace GGUF repo id (e.g. "unsloth/gemma-4-26B-A4B-it-qat-GGUF"): the file for
    config.GGUF_QUANT is taken from the local HF cache when it is already there — so a model
    pulled once keeps working with no network (HF_HUB_OFFLINE=1) — and downloaded otherwise;
  * a local path to a .gguf file, or a local directory containing one.

Where the weights go (see _placement): a model that fits in free VRAM goes fully on the GPU.
One that does not is split by whole layers, some on the GPU and the rest in RAM. The finer
split llama.cpp calls --n-cpu-moe (only a MoE model's expert tensors in RAM) is used when the
installed llama-cpp-python exposes it; 0.3.36 does not, so there the layer split is what runs.

llama_cpp is imported lazily and the weights load on first chat/stream, so importing the
package, starting the server, and running the (mocked) tests never pull gigabytes.
"""
from __future__ import annotations

import inspect
import json
import os
import re
import subprocess
import threading
from typing import Callable, Optional

from .dialect import (CALL_CLOSE, CALL_OPEN, make_neutralizer, parse_reply, special_tokens,
                      visible_stream)
from .llm import MindStoneMissing

# Files that sit next to the weights in GGUF repos but are not the model itself.
_AUX_PREFIXES = ("mmproj", "mtp-")            # vision projector, multi-token-prediction head
_SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


class GGUFModelMissing(MindStoneMissing):
    """llama-cpp-python unavailable, the GGUF could not be resolved or loaded, or generation
    failed.

    Subclasses MindStoneMissing so every `except MindStoneMissing` handler in the brain,
    server and CLI treats a GGUF failure the same as an Ollama outage.
    """


def _add_torch_cuda_dlls() -> None:
    """Windows: llama.dll needs cudart/cublas on the DLL search path. torch ships them, so
    point the loader at torch's lib dir before llama_cpp imports. No-op off Windows / no torch."""
    if os.name != "nt":
        return
    try:
        import torch
        lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        if os.path.isdir(lib):
            os.add_dll_directory(lib)
    except Exception:
        pass


def _basename(name: str) -> str:
    return name.replace("\\", "/").rsplit("/", 1)[-1].lower()


def _pick_quant(names, quant: str) -> list[str]:
    """The weights file(s) for `quant` among GGUF names (repo-relative paths or bare names).

    Skips companion files (mmproj-*, mtp-*), prefers the repo root over sub-folders, takes the
    first match alphabetically, and returns every shard when that match is a split model.
    An empty list means there is no such quant."""
    q = quant.lower()
    hits = [n for n in names
            if _basename(n).endswith(".gguf")
            and not _basename(n).startswith(_AUX_PREFIXES)
            and q in _basename(n)]
    top = [n for n in hits if "/" not in n.replace("\\", "/")]
    hits = sorted(top or hits)
    if not hits:
        return []
    m = _SHARD.search(hits[0])
    if not m:
        return [hits[0]]
    stem = hits[0][:m.start()]
    return [n for n in hits if n.startswith(stem) and _SHARD.search(n)]


def _shards_complete(picked: list[str]) -> bool:
    m = _SHARD.search(picked[0])
    return not m or len(picked) == int(m.group(2))


def _model_bytes(path: str) -> int:
    """Size on disk of the model at `path`, counting every shard of a split GGUF."""
    m = _SHARD.search(path)
    if not m:
        return os.path.getsize(path)
    folder, stem = os.path.dirname(path) or ".", os.path.basename(path[:m.start()])
    return sum(os.path.getsize(os.path.join(folder, f)) for f in os.listdir(folder)
               if f.startswith(stem) and _SHARD.search(f))


def _free_vram_bytes() -> Optional[int]:
    """Free VRAM on GPU 0, or None when it can't be measured. Asks nvidia-smi rather than
    torch so that measuring doesn't itself claim VRAM for a CUDA context."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return int(out.stdout.strip().splitlines()[0]) * 1024 * 1024
    except Exception:
        return None


def _model_shape(Llama, path: str, n_ctx: int) -> Optional[tuple[int, int]]:
    """(layer count, KV-cache bytes per layer at n_ctx) read from the GGUF header, or None.

    Opens the file vocab-only, which reads the metadata without loading any weights."""
    probe = None
    try:
        probe = Llama(model_path=path, vocab_only=True, verbose=False)
        md = probe.metadata
        arch = md["general.architecture"]

        def num(key: str, default: int) -> int:
            try:
                return int(md[f"{arch}.{key}"])
            except Exception:
                return default

        n_layers = int(md[f"{arch}.block_count"])
        n_embd = int(md[f"{arch}.embedding_length"])
        heads = num("attention.head_count", 1) or 1
        kv_heads = num("attention.head_count_kv", heads) or heads
        key_len = num("attention.key_length", n_embd // heads)
        val_len = num("attention.value_length", key_len)
        kv = n_ctx * kv_heads * (key_len + val_len) * 2      # full-attention layer, K and V as f16
        window = num("attention.sliding_window", 0)
        if 0 < window < n_ctx:
            # Sliding-window models (Gemma) keep only `window` tokens, with smaller heads, on
            # their local layers. The header does not say which layers are global, so assume
            # one in five; counting all as global left 2 GB of VRAM unused on the 26B.
            local = window * kv_heads * (num("attention.key_length_swa", key_len)
                                         + num("attention.value_length_swa", val_len)) * 2
            kv = (kv + 4 * local) // 5
        return n_layers, kv
    except Exception:
        return None
    finally:
        try:
            probe.close()
        except Exception:
            pass


def plan_gpu_layers(model_bytes: int, n_layers: int, kv_bytes_per_layer: int,
                    free_vram_bytes: int, reserve_bytes: int) -> int:
    """How many transformer layers to put on the GPU. -1 means all of them.

    A layer costs its share of the weights plus its slice of the KV cache; `reserve_bytes`
    stays free for llama.cpp's compute buffers. When every layer fits the whole model goes on
    the GPU, otherwise as many layers as the remaining VRAM holds and the rest run from RAM.
    Counting the embeddings into the per-layer share errs on the side of fitting."""
    per_layer = model_bytes / max(n_layers, 1) + kv_bytes_per_layer
    fit = int((free_vram_bytes - reserve_bytes) // per_layer)
    return -1 if fit >= n_layers else max(0, fit)


def _native_call(call: dict, clean: Callable[[str], str]) -> dict:
    """A tool call in the shape the model's own template renders: arguments as a mapping."""
    fn = call.get("function") or call
    args = fn.get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {"_raw": args}

    def deep(v):
        if isinstance(v, str):
            return clean(v)
        if isinstance(v, dict):
            return {k: deep(x) for k, x in v.items()}
        if isinstance(v, list):
            return [deep(x) for x in v]
        return v

    return {"id": call.get("id"), "type": "function",
            "function": {"name": fn.get("name") or "", "arguments": deep(args)}}


def _shape_messages(messages, system: Optional[str], fold_system: bool = False,
                    native_tools: bool = False,
                    clean: Optional[Callable[[str], str]] = None) -> list[dict]:
    """Shape a conversation so the model's chat template accepts it.

    `clean` defuses special-token spellings in every piece of content (see dialect.py), so
    text a tool fetched cannot pose as a turn boundary.

    Tool turns go one of two ways. With native_tools the template speaks the model's own
    tool dialect, so an assistant turn keeps its tool_calls and each result stays a role="tool"
    message. Without it the tool loop is speaking its text protocol, and strict templates
    reject role="tool", so a result becomes a labelled user turn.

    Back-to-back turns from one speaker are merged, because Gemma-family templates require
    user and assistant to alternate. The system prompt stays a real system message unless the
    template has no system role (fold_system), in which case it is put at the front of the
    first user turn."""
    clean = clean or (lambda text: text)
    out: list[dict] = []
    sys_parts = [clean(system)] if system else []
    for m in messages:
        role, content = m.get("role") or "user", clean(m.get("content") or "")
        if role == "system":                 # the brain passes it separately; tolerate strays
            sys_parts.append(content)
            continue
        if native_tools and role == "assistant" and m.get("tool_calls"):
            # Text the model wrote around its call is dropped: the template would close the
            # turn after it, and the model has to stay in its turn to read the results.
            out.append({"role": "assistant", "content": "",
                        "tool_calls": [_native_call(c, clean) for c in m["tool_calls"]]})
            continue
        if role == "tool":
            name = m.get("name") or "tool"
            if native_tools and out and (out[-1]["role"] == "tool" or out[-1].get("tool_calls")):
                out.append({"role": "tool", "name": name, "content": content,
                            "tool_call_id": m.get("tool_call_id")})
                continue
            role, content = "user", f"[tool result: {name}]\n{content}"
        last = out[-1] if out else None
        if last and last["role"] == role and role != "tool" and not last.get("tool_calls"):
            last["content"] = f"{last['content']}\n\n{content}"
        else:
            out.append({"role": role, "content": content})
    sys_text = "\n\n".join(p for p in sys_parts if p)
    if not sys_text:
        return out
    if not fold_system:
        return [{"role": "system", "content": sys_text}] + out
    if out and out[0]["role"] == "user":
        out[0] = {"role": "user", "content": f"{sys_text}\n\n{out[0]['content']}"}
        return out
    return [{"role": "user", "content": sys_text}] + out


def _describe_failure(e: BaseException, n_ctx: int) -> str:
    text = str(e)
    if "exceed context window" in text:
        return (f"the prompt is longer than the context window (n_ctx={n_ctx}). Shorten the "
                "conversation or raise MYSON_NUM_CTX.")
    return f"generation failed: {type(e).__name__}: {text}"


class GGUFLLM:
    def __init__(self, model: str, n_ctx: Optional[int] = None,
                 n_gpu_layers: Optional[int] = None, n_cpu_moe: Optional[int] = None,
                 quant: Optional[str] = None, max_new_tokens: int = 512):
        from ..config import (NUM_CTX, GGUF_QUANT, GGUF_MODEL_DIR, GGUF_N_GPU_LAYERS,
                               GGUF_N_CPU_MOE, GGUF_VRAM_RESERVE_MB, GGUF_FLASH_ATTN,
                               GGUF_TOP_P, GGUF_TOP_K, GGUF_THINK_TOKENS)
        self.model_id = model
        self.model_dir = GGUF_MODEL_DIR      # where repo-id weights are kept (see _from_hub)
        self.num_ctx = NUM_CTX if n_ctx is None else n_ctx          # read by the brain's reducer
        self.n_gpu_layers = GGUF_N_GPU_LAYERS if n_gpu_layers is None else n_gpu_layers
        self.n_cpu_moe = GGUF_N_CPU_MOE if n_cpu_moe is None else n_cpu_moe
        self.vram_reserve = GGUF_VRAM_RESERVE_MB * 1024 * 1024
        self.flash_attn = GGUF_FLASH_ATTN
        self.quant = quant or GGUF_QUANT
        self.top_p = GGUF_TOP_P          # Gemma-recommended sampling (temperature is per-call)
        self.top_k = GGUF_TOP_K
        self.max_new_tokens = max_new_tokens
        self.placement = "not loaded yet"    # human-readable: where the weights ended up
        self._llm = None
        self._fold_system = False            # set once a template refuses the system role
        # What the loaded model's template can do; filled in by _learn_dialect() on load.
        self._native_tools = False           # it declares tools and tool results itself
        self._think_handler = None           # the runtime's chat handler, when it can think
        self.last_stream_cut_off = False     # whether the last streamed reply hit the limit
        self.think_tokens = GGUF_THINK_TOKENS
        self._clean = make_neutralizer()     # defuses special-token spellings in content
        self._lock = threading.Lock()        # guards the one-time load
        # A llama.cpp context cannot run two generations at once, and the server calls us from
        # a thread pool. A plain Lock (not RLock): a stream may be finalised on another thread.
        self._gen_lock = threading.Lock()

    # -- resolve the .gguf file (HF repo id | local file | local dir) ----------------

    def _from_dir(self, folder: str, any_quant: bool) -> Optional[str]:
        """Path of the weights file under `folder` for our quant, or None. With any_quant, a
        folder that has no file for the quant still yields its first model file."""
        names = []
        for root, dirs, files in os.walk(folder):
            dirs[:] = [d for d in dirs if not d.startswith(".")]     # skip download bookkeeping
            rel = os.path.relpath(root, folder).replace("\\", "/")
            names += [f if rel == "." else f"{rel}/{f}" for f in files]
        picked = _pick_quant(names, self.quant)
        if not picked and any_quant:
            picked = _pick_quant(names, "")
        if not picked or not _shards_complete(picked):
            return None
        return os.path.join(folder, *picked[0].split("/"))

    def _from_hub(self, repo: str) -> str:
        try:
            from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download
        except Exception as e:
            raise GGUFModelMissing(f"huggingface_hub not available ({e}). pip install huggingface_hub")
        # 1) Already on disk? Look in the project's models folder, then the Hugging Face
        #    cache, touching no network — a model pulled once keeps working offline.
        local = os.path.join(self.model_dir, repo.replace("/", "--"))
        try:
            cached = snapshot_download(repo, local_files_only=True)
        except Exception:
            cached = None
        for folder in (local, cached):
            if folder and os.path.isdir(folder):
                hit = self._from_dir(folder, any_quant=False)
                if hit:
                    return hit
        # 2) First run: ask the Hub what exists, then download the file(s) for our quant
        #    into the models folder.
        try:
            names = list_repo_files(repo)
        except Exception as e:
            raise GGUFModelMissing(
                f"'{repo}' ({self.quant}) is not on disk (looked in {local} and the Hugging "
                f"Face cache) and the Hub could not be reached ({type(e).__name__}: {e}). "
                "Connect once to download it, or point MYSON_MODEL at a .gguf file.")
        picked = _pick_quant(names, self.quant)
        if not picked:
            have = sorted(n for n in names if n.lower().endswith(".gguf"))
            raise GGUFModelMissing(f"no {self.quant} .gguf in repo '{repo}'. available: {have[:8]}")
        try:
            paths = [hf_hub_download(repo, n, local_dir=local) for n in picked]
        except Exception as e:
            raise GGUFModelMissing(f"could not download {picked[0]} from '{repo}': {e}")
        return paths[0]

    def _resolve_path(self) -> str:
        m = self.model_id
        if os.path.isfile(m):
            return m
        if os.path.isdir(m):
            hit = self._from_dir(m, any_quant=True)
            if not hit:
                raise GGUFModelMissing(f"no complete model .gguf in directory '{m}'")
            return hit
        return self._from_hub(m)                 # otherwise treat it as a HF GGUF repo id

    # -- where the weights go --------------------------------------------------------

    def _placement(self, Llama, path: str) -> dict:
        """Loader kwargs that decide what sits on the GPU and what stays in RAM."""
        kw = {"n_gpu_layers": self.n_gpu_layers}
        if self.n_cpu_moe and "n_cpu_moe" in inspect.signature(Llama.__init__).parameters:
            kw["n_cpu_moe"] = self.n_cpu_moe         # expert-only offload, where the build has it
            self.placement = f"all layers on GPU, MoE experts of {self.n_cpu_moe} layers in RAM"
            return kw
        if self.n_gpu_layers != -1:                  # an explicit layer count is the user's call
            self.placement = f"{self.n_gpu_layers} layers on GPU (set explicitly)"
            return kw
        free, shape = _free_vram_bytes(), _model_shape(Llama, path, self.num_ctx)
        if free is None or shape is None:
            self.placement = "all layers on GPU (free VRAM or the model header could not be read)"
            return kw
        n_layers, kv_per_layer = shape
        n = plan_gpu_layers(_model_bytes(path), n_layers, kv_per_layer, free,
                            self.vram_reserve)
        kw["n_gpu_layers"] = n
        self.placement = (f"all {n_layers} layers on GPU" if n == -1
                          else f"{n} of {n_layers} layers on GPU, the rest in RAM")
        return kw

    # -- lazy load -------------------------------------------------------------------

    def _ensure_loaded(self):
        if self._llm is not None:
            return
        with self._lock:
            if self._llm is not None:
                return
            _add_torch_cuda_dlls()
            try:
                from llama_cpp import Llama
            except Exception as e:  # pragma: no cover - env without llama-cpp-python
                raise GGUFModelMissing(
                    f"llama-cpp-python not available ({e}). Install a CUDA build: see SETUP.md.")
            path = self._resolve_path()
            kwargs = dict(model_path=path, n_ctx=self.num_ctx, n_batch=512, verbose=False)
            kwargs.update(self._placement(Llama, path))
            if self.flash_attn and "flash_attn" in inspect.signature(Llama.__init__).parameters:
                kwargs["flash_attn"] = True
            try:
                self._llm = Llama(**kwargs)
            except Exception as e:
                raise GGUFModelMissing(f"could not load GGUF '{path}' ({self.placement}): {e}")
            self._learn_dialect()

    def _learn_dialect(self) -> None:
        """Read from the loaded model what its chat template can do, and which token spellings
        have to be defused in message content. Anything unreadable keeps the safe default."""
        llm = self._llm
        template = (getattr(llm, "metadata", None) or {}).get("tokenizer.chat_template") or ""
        self._native_tools = CALL_OPEN in template
        if "enable_thinking" in template:
            # create_chat_completion() cannot pass a template variable, so thinking calls the
            # runtime's chat handler directly, chosen exactly the way that method chooses it.
            try:
                from llama_cpp import llama_chat_format
                self._think_handler = (llm.chat_handler or llm._chat_handlers.get(llm.chat_format)
                                       or llama_chat_format.get_chat_completion_handler(llm.chat_format))
            except Exception:
                self._think_handler = None
        try:
            import llama_cpp
            vocab = llama_cpp.llama_model_get_vocab(llm.model)
            marked = llama_cpp.LLAMA_TOKEN_ATTR_CONTROL | llama_cpp.LLAMA_TOKEN_ATTR_USER_DEFINED
            control, user = [], []
            for i in range(llama_cpp.llama_vocab_n_tokens(vocab)):
                attr = llama_cpp.llama_vocab_get_attr(vocab, i)
                if attr & marked:
                    text = llama_cpp.llama_vocab_get_text(vocab, i).decode("utf-8", "replace")
                    (control if attr & llama_cpp.LLAMA_TOKEN_ATTR_CONTROL else user).append(text)
            found = special_tokens(control, user)
            if found:
                self._clean = make_neutralizer(found)
        except Exception:
            pass

    @property
    def native_tools(self) -> bool:
        """True when the model's own template declares tools and carries tool results, so the
        tool loop can use the model's dialect instead of a text protocol. Loads the model."""
        self._ensure_loaded()
        return self._native_tools

    @property
    def can_think(self) -> bool:
        """True when the model has a reasoning mode this backend can switch on. Loads the model."""
        self._ensure_loaded()
        return self._think_handler is not None

    # -- chat ------------------------------------------------------------------------

    def _complete(self, messages, system, temperature: float, stream: bool,
                  tools: list | None = None, max_tokens: Optional[int] = None,
                  think: bool = False):
        """One chat completion. Caller holds _gen_lock."""
        limit = max_tokens or self.max_new_tokens
        if think:
            limit += self.think_tokens       # the reasoning is spent from the same allowance

        def call(fold: bool):
            kw = dict(messages=_shape_messages(messages, system, fold, native_tools=bool(tools),
                                               clean=self._clean),
                      max_tokens=limit, temperature=temperature,
                      top_p=self.top_p, top_k=self.top_k, stream=stream)
            if tools:
                # Stop on the call's own terminator: one call per reply, and the model never
                # gets to invent the tool's answer.
                kw.update(tools=tools, stop=[CALL_CLOSE])
            if think:
                return self._think_handler(llama=self._llm, enable_thinking=True, **kw)
            return self._llm.create_chat_completion(**kw)
        try:
            return call(self._fold_system)
        except Exception as e:
            # Some chat templates (older Gemma) have no system role and raise on one. Fold the
            # system prompt into the first user turn and remember that this model needs that.
            if not (system and not self._fold_system and "system" in str(e).lower()):
                raise
            self._fold_system = True
            return call(True)

    def chat(self, messages: list[dict], system: Optional[str] = None,
             tools: list | None = None, temperature: float = 0.7,
             model: str | None = None, max_tokens: Optional[int] = None,
             think: bool = False) -> dict:
        """One reply, as an assistant message.

        `tools` are declared to the model in its own dialect when its template has one; a
        tool request then comes back as `tool_calls`, never as raw markup. `think` switches on
        the model's reasoning mode: the reasoning is returned as `thinking` and kept out of
        `content`. `cut_off` is set when the reply hit the token limit. `model` is accepted for
        interface parity and ignored: this backend serves the one model it loaded."""
        self._ensure_loaded()
        native = tools if (tools and self._native_tools) else None
        think = bool(think and self._think_handler)
        with self._gen_lock:
            try:
                out = self._complete(messages, system, temperature, stream=False, tools=native,
                                     max_tokens=max_tokens, think=think)
            except Exception as e:
                raise GGUFModelMissing(_describe_failure(e, self.num_ctx))
        choice = out["choices"][0]
        finish = choice.get("finish_reason")
        after_tool = bool(messages) and messages[-1].get("role") == "tool"
        reply = parse_reply(choice["message"].get("content") or "",
                            closed_by_stop=bool(native) and finish == "stop",
                            starts_in_thought=think and bool(native) and after_tool)
        msg = {"role": "assistant", "content": reply.text}
        if reply.calls:
            msg["tool_calls"] = reply.calls
        if reply.thinking:
            msg["thinking"] = reply.thinking
        if reply.cut_off or finish == "length":
            msg["cut_off"] = True
        if reply.open_call:
            msg["unfinished_call"] = True
        return msg

    def ask(self, prompt: str, system: Optional[str] = None, **kw) -> str:
        return self.chat([{"role": "user", "content": prompt}], system=system, **kw)["content"]

    def chat_stream(self, messages: list[dict], system: Optional[str] = None,
                    temperature: float = 0.7, model: str | None = None,
                    max_tokens: Optional[int] = None, think: bool = False):
        """Yield the reply's visible text in pieces; any reasoning is left out."""
        self._ensure_loaded()
        think = bool(think and self._think_handler)

        self.last_stream_cut_off = False

        def pieces():
            for chunk in self._complete(messages, system, temperature, stream=True,
                                        max_tokens=max_tokens, think=think):
                choice = chunk["choices"][0]
                if choice.get("finish_reason") == "length":
                    self.last_stream_cut_off = True
                piece = choice["delta"].get("content") or ""
                if piece:
                    yield piece

        with self._gen_lock:                 # held until the stream is exhausted or closed
            try:
                yield from visible_stream(pieces())
            except Exception as e:           # GeneratorExit is not an Exception: it passes through
                raise GGUFModelMissing(_describe_failure(e, self.num_ctx))

    def embed(self, text: str, model: str | None = None) -> list[float]:
        # No embeddings on this backend, and the brain's embed-probe must NOT trigger a
        # multi-GB load. Raising sends callers (memory, the verifier) to their stdlib
        # text-cosine fallback.
        raise GGUFModelMissing("gguf backend has no embedding model; using text-cosine fallback")

    def available(self) -> bool:
        """True when the llama.cpp runtime can be imported. It says nothing about whether the
        weights are downloaded: those resolve on first use."""
        _add_torch_cuda_dlls()               # without this the import itself fails on Windows
        try:
            import llama_cpp  # noqa: F401
            return True
        except Exception:
            return False
