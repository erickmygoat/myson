# myson

A local-first AI assistant that runs **on your own machine**: an open model wrapped in a
recursive-reasoning brain with tools, memory, and gated self-improvement. The model is the
"mind stone"; the wrapper is the point.

- **Mind:** an open-weight model run locally as a GGUF through llama.cpp. Default: Gemma 4
  26B-A4B (4-bit), split automatically between an 8 GB GPU and system RAM.
- **Brain (this repo):** a router that picks plain chat, tools or recursion per request;
  recursive reasoning (sample, verify, backtrack, redraft); a tool loop (code, math, web);
  3-tier memory; SEAL self-improvement behind a human review gate; a candid, loyal persona.
- **Face:** a local workspace UI (chat, live reasoning scratchpad, memory, SEAL queue) and an
  OpenAI-compatible API, both bound to 127.0.0.1.
- **Own-model track:** BitNet / MLA / MoR compression on the repo's own small transformer.

## Status

463 unit tests against a mocked model, plus `bench/wire_check.py`, which runs the whole wrapper
on the real 26B on an RTX 4070 laptop (12 of 30 layers on the GPU, 21-25 tokens per second) and
passes 9 of 9 checks (2026-11-25). Measured there: plain chat 2.9 s; a tool turn with the
sandboxed python tool 8.1 s; recursion 17.8 s for 12 model calls; thinking mode 7.2 s against
0.7 s plain, with the reasoning kept out of the answer; first streamed event after 0.93 s; a fact
saved in one process recalled in a new one. These are single runs. What is **not** measured is
whether recursion beats plain chat on held-out questions. [docs/ROADMAP.md](docs/ROADMAP.md)
says exactly what is built, what is not, and in what order the rest happens.

## Quickstart

See **[SETUP.md](SETUP.md)**. Short version, once the dependencies are in:

```powershell
python bench/play_gemma.py      # chat with the model by itself (first run downloads 14.2 GB)
python -m myson.server          # the full assistant on http://127.0.0.1:8080
```

## Architecture

```
  you ─► workspace UI / cli ─► /v1/chat/completions
                                     │
                           Brain: recall ─► persona ─► router ─► {chat | tools | recursion} ─► save
                                     │
                     backend (make_llm) ─► GGUFLLM (llama.cpp, in-process)   ← the mind stone
                                     │
           tools (code/math/web)   memory (3-tier)   SEAL (gated self-improvement)
```

`docs/BRAIN_ARCHITECTURE.md` and `docs/RECURSIVE_CORE_DESIGN.md` are the original design
documents (written when the model was served by Ollama; the design is unchanged, the backend is
not). `bench/` holds the model-selection evidence and harnesses.

## Security model

- **Local only.** The server binds 127.0.0.1. The Host header must name this machine
  (`MYSON_ALLOWED_HOSTS`), which stops DNS rebinding. A state-changing request from a browser
  must come from the server's own origin, and SEAL approve / reject / apply also need an
  `X-Myson-Client` header.
- **Sandbox, two layers.** The python tool runs code in a child process. On Windows that child
  sits in a Job Object: one process only, a memory cap (512 MB by default), killed on timeout.
  Inside it, a guard refuses writes outside the sandbox folder, reads outside it and the Python
  install, sockets (unless `MYSON_EXEC_ALLOW_NETWORK=1`), new processes, native code and the
  registry. The Job Object holds against hostile code. The file and network guard runs inside
  the same process, so treat it as defence in depth, not a wall. Real isolation against hostile
  code needs Windows Sandbox, a VM, WSL or a container; that is not done yet.
- **Human gate.** Code proposals from SEAL are queued and never applied by myson. A persona or
  prompt edit reaches the persona only after a human approves it, and it can be rolled back.
  Knowledge rules SEAL commits on its own are stored but not used by the brain, so nothing
  changes how myson behaves without a human approval. The safety grader is the loaded model, so
  it is not independent.
- **Boundaries in code.** No safety-floor removal / abliteration, no unconditional-obedience
  core, no ungated self-rewrite. `seal_safe.py`'s probe mechanically fails de-abliteration
  drift. Candid, calibrated against false refusals (that evaluation has not run yet), loyal
  with judgment.

Inspired by PewDiePie's Ajax/Odysseus and the open TRM/HRM/SEAL/DeepSeek-MLA/BitNet research.
