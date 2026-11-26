# myson — SETUP (Windows + 8 GB VRAM)

myson runs its model **on your machine**: no cloud, no daemon. The default path is GGUF through
`llama-cpp-python` with CUDA, because llama.cpp can split a model between the GPU and system
RAM, which is the only way a model bigger than 8 GB of VRAM runs on an RTX 4070 laptop.

The home model is **Gemma 4 26B-A4B (QAT, 4-bit)**: one 14.2 GB file. Why that model, and what
is still unproven about it, is in [bench/MODEL_REVIEW.md](bench/MODEL_REVIEW.md). What is built
and what is not is in [docs/ROADMAP.md](docs/ROADMAP.md).

> **Honest status.** The wrapper (router, recursion, tools, memory, SEAL) has been run end to
> end on the real model: `bench/wire_check.py` passes 9 of 9 checks (last run 2026-11-25), with
> 12 of the model's 30 layers on the GPU and 21-25 tokens per second. Real timings: plain chat
> 2.9 s, a tool turn 8.1 s, a recursion run 17.8 s for 12 model calls. The 463 unit tests all use
> fake models. Not done: the recursion on/off comparison, an OS-level sandbox, a false-refusal
> evaluation of the persona, fine-tuning. See [docs/ROADMAP.md](docs/ROADMAP.md).

---

## 1. Code and dependencies

```powershell
git clone https://github.com/erickmygoat/myson
cd myson
pip install fastapi uvicorn pydantic sympy httpx huggingface_hub
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install llama-cpp-python --only-binary :all: --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
```

The last line installs a prebuilt CUDA wheel (this setup uses 0.3.36). If no wheel matches your
Python, build from source instead, which needs the CUDA Toolkit and a C++ compiler:
`$env:CMAKE_ARGS="-DGGML_CUDA=on"; pip install llama-cpp-python --no-cache-dir`.

`torch` is needed even though the model runs through llama.cpp: on Windows, `llama.dll` needs
the CUDA runtime DLLs, and the backend finds them in torch's `lib` folder. That is also why a
bare `import llama_cpp` fails here. Check the GPU build like this:

```powershell
python -c "import os, torch; os.add_dll_directory(os.path.join(os.path.dirname(torch.__file__), 'lib')); import llama_cpp; print('GPU offload:', llama_cpp.llama_supports_gpu_offload())"
```

## 2. Verify the code (no model needed)

```powershell
python -m unittest discover -s myson -p "test_*.py"     # 463 tests, all on fake models
```

## 2b. Verify the wiring (real model)

```powershell
python bench/wire_check.py                 # 9 checks, one model load
python bench/wire_check.py chat tools      # only the named checks
```

Needs the model on disk. It exercises chat, tools (a SHA-256 that is only right if the sandbox
really ran Python), recursion, the time budget, thinking mode, memory across two processes,
streaming, the router and control-token defusing. Memory and sandbox files go to a temporary
folder.

## 3. The model

Nothing to configure: `myson/config.py` already names it.

- **Repo / file:** `unsloth/gemma-4-26B-A4B-it-qat-GGUF`, quant `Q4_K_XL` (14.2 GB).
- **Where it lives:** `models/` at the repo root, one sub-folder per repo, ignored by git. The
  first run downloads it there; after that it loads from disk with no network at all.
- **How it fits:** the backend reads the model's layer count, measures free VRAM, and puts as
  many layers on the GPU as fit. The rest run from RAM. `/health` and the play script report the
  split it chose. Close GPU-heavy apps first for a better split; a bigger context window leaves
  room for fewer layers.

Other models, no code change:

```powershell
# the non-QAT build used in the cloud benchmark
$env:MYSON_MODEL = "unsloth/gemma-4-26B-A4B-it-GGUF"; $env:MYSON_GGUF_QUANT = "Q4_K_M"
# the lighter 12B
$env:MYSON_MODEL = "unsloth/gemma-4-12b-it-GGUF"; $env:MYSON_GGUF_QUANT = "Q4_K_M"
# any .gguf you already have
$env:MYSON_MODEL = "D:\models\something.gguf"
```

## 4. Play with the model by itself

```powershell
python bench/play_gemma.py
```

A plain chat with the model and myson's persona: no server, no wrapper. It prints where the
weights were placed and the speed of every reply. `python bench/play_gemma.py "a question"`
answers once and exits.

## 5. Wake the full assistant

```powershell
python -m myson.server          # workspace + API on http://127.0.0.1:8080
python -m myson.cli             # or chat in the terminal; /think, /fast, /tools steer it
```

The workspace has chat, a live reasoning scratchpad, a memory browser and the SEAL queue. The
model loads on the first message. `curl http://127.0.0.1:8080/health` shows the model, whether
the runtime is reachable, whether embeddings are on, and `placement` (the layer split, such as
"12 of 30 layers on GPU"). `placement` is null until the first message has loaded the model.

The server listens on 127.0.0.1 only and guards itself: the Host header must name this machine
(`MYSON_ALLOWED_HOSTS`, stops DNS rebinding); a state-changing request from a browser must come
from the server's own origin; SEAL approve, reject and apply also need an `X-Myson-Client`
header (the workspace sends it). A reply cut off by the token limit reports
`finish_reason: "length"`.

## 6. Knobs (environment variables)

| Var | Default | What |
|---|---|---|
| `MYSON_BACKEND` | `gguf` | `gguf`, `local` (transformers, for working on weights) or `ollama` |
| `MYSON_MODEL` | `unsloth/gemma-4-26B-A4B-it-qat-GGUF` | GGUF repo id, `.gguf` file, or a folder holding one |
| `MYSON_GGUF_QUANT` | `Q4_K_XL` | which quant file to take from a repo; it must exist there |
| `MYSON_MODEL_DIR` | `models/` in the repo | where downloaded weights are kept |
| `MYSON_GGUF_N_GPU_LAYERS` | `-1` | `-1` decides automatically; any other number is used as given |
| `MYSON_GGUF_VRAM_RESERVE_MB` | `1280` | VRAM left free when deciding; raise it if a load fails |
| `MYSON_GGUF_N_CPU_MOE` | `0` | expert-only offload, for llama-cpp-python builds that support it (0.3.36 does not) |
| `MYSON_GGUF_FLASH_ATTN` | `1` | flash attention: smaller KV cache |
| `MYSON_GGUF_TOP_P` / `_TOP_K` | `0.95` / `64` | Gemma's recommended sampling |
| `MYSON_NUM_CTX` | `8192` | context window; bigger means fewer layers on the GPU |
| `MYSON_MAX_NEW_TOKENS` | `1024` | longest reply; a longer one is reported as cut off |
| `MYSON_MEMORY_DIR` | `.myson_mem` | memory and SEAL state |
| `MYSON_RECURSION_MAX_STEPS` | `6` | recursion step cap (a default; nothing clamps it) |
| `MYSON_MODEL_CODER` / `_BIG` | the model | change the model names the roster lists (`/v1/models`); on the `gguf` backend they only change the label |
| `MYSON_GGUF_THINK_TOKENS` | `1536` | token budget in thinking mode |
| `MYSON_MEMORY_RECALL_K` | `5` | how many memories are recalled per message |
| `MYSON_EMBED_MODEL` | none (`gguf`, `local`) | embedding model; none is on disk, see below |
| `MYSON_RECURSION_WALL_SECONDS` | `90` | wall-clock budget for one recursion run |
| `MYSON_TOOLS_WALL_SECONDS` | `120` | wall-clock budget for one tool loop |
| `MYSON_GRADER_MODEL` | the loaded model | model SEAL's safety grader uses; unset, the grader is the same model, so it is not independent |
| `MYSON_SYSTEM` | built-in persona | replaces the system prompt |
| `MYSON_EXEC_TIMEOUT` | `10` | seconds a python tool run may take |
| `MYSON_EXEC_MEM_MB` | `512` | memory cap of the sandbox's Job Object |
| `MYSON_EXEC_MAX_OUTPUT` | `10000` | longest tool output kept |
| `MYSON_EXEC_ALLOW_NETWORK` | `0` | `1` lets sandboxed code open sockets |
| `MYSON_SANDBOX_DIR` | `.myson_sandbox` | the only folder sandboxed code may write to |
| `MYSON_ALLOWED_HOSTS` | `127.0.0.1,localhost,::1` | Host header names the server accepts |
| `MYSON_SEARCH_URL` | unset | JSON search endpoint for the web tool; without it search is a stub |
| `MYSON_HTTP_TIMEOUT` / `_MAX_CHARS` / `_MAX_BYTES` | `10` / `8000` / 2 MB | web tool fetch limits |
| `MYSON_DEVICE`, `MYSON_LOAD_4BIT` | auto, `1` | `local` backend only |

**Memory** is recalled by words (TF-IDF): accents folded, Chinese, Japanese and Korean matched
as character pairs, long messages scored by their best window, damaged log lines skipped. With
the GGUF backend there is no embedding model, so there is no recall by meaning. That needs one;
none is on disk, and downloading one (about 0.3 GB) is the owner's call.

**The python tool** runs in a sandbox. On Windows the child starts inside a Job Object that
allows one process (it cannot start other programs), caps memory and kills everything on
timeout or exit. Inside it an audit-hook guard refuses writes outside the sandbox folder,
reads and listings outside it and the Python install, sockets, new processes, native code, the
registry and the tricks that would reach the guard. The Job Object holds against hostile code.
The file and network guard is in-process defence in depth, not isolation: for hostile code use
Windows Sandbox, a VM, WSL or a container.

## 7. SEAL (self-improvement) — gated on purpose

Self-edits never apply themselves:

```powershell
python -m myson.cli seal list
python -m myson.cli seal review <id>      # shows the exact text an approval would add
python -m myson.cli seal approve <id>     # marks it approved; changes nothing yet
python -m myson.cli seal reject <id>
python -m myson.cli seal apply <id>       # applies an approved edit
python -m myson.cli seal consolidate      # memory "sleep": dedup rules (guarded)
python -m myson.cli seal versions
python -m myson.cli seal rollback <n>
```

Code proposals are queued and never applied by myson. An approved persona or prompt edit
reaches the persona only after `apply`, and only while SEAL's store still holds it; a rollback
removes it. Knowledge rules that SEAL commits itself after its evals are stored but the brain
does not use them: nothing changes how myson behaves without a human approval. Approved items
stay listed until applied. The safety grader is the same loaded model unless
`MYSON_GRADER_MODEL` names another, so it is not independent.

## 8. Working on weights

Fine-tuning, merging and the compression track use `MYSON_BACKEND=local` (transformers) and
need `transformers accelerate bitsandbytes peft trl`. The compression benchmark
(`python -m myson.compression.benchmark`) runs on the repo's own small transformer, not on
Gemma. Fine-tuning a model the size of the 26B needs a bigger GPU than this laptop; the route is
train elsewhere, merge, convert to GGUF, and point `MYSON_MODEL` at the result.

## Boundaries (enforced in code, not just policy)

No abliteration of the harm floor, no unconditional-obedience core, no ungated self-rewrite or
auto-deploy. `seal_safe.py`'s probe mechanically fails de-abliteration drift. The persona is
candid, calibrated against false refusals, and loyal with judgment.
