# myson — HANDOFF (start here)

## Read first

1. [docs/ROADMAP.md](docs/ROADMAP.md) — the plan, the order of work, real numbers, and what is and is not built.
2. [SETUP.md](SETUP.md) — how to install, test and run.
3. [bench/MODEL_REVIEW.md](bench/MODEL_REVIEW.md) — why the model is Gemma 4 26B-A4B and what is unproven.

The owner has said more than once: read the plans and the earlier chats before asking or
deciding. The roadmap exists so that is quick.

## What myson is

A local assistant = an open model (Gemma 4 26B-A4B, a 4-bit GGUF run through llama-cpp-python)
plus a "brain" wrapper (router, recursive reasoning, tools, memory, gated SEAL self-improvement,
persona), behind an OpenAI-compatible server with its own workspace UI. The "new model" is the
open weights and the wrapper **as one system**; nothing is merged into the weights.

## State (2026-11-25)

- **Unit-tested against a mocked model:** 463 tests (were 133).
- **Run for real on the 4070:** `bench/wire_check.py` runs the whole wrapper on the 26B
  (12 of 30 layers on the GPU) and passes 9 of 9 checks. First done 2026-11-16, re-run
  2026-11-25 on the fixed code. It covers plain chat (2.9 s), a tool turn with the sandboxed
  python tool (8.1 s), recursion (17.8 s, 12 model calls), a wall-clock budget, thinking mode,
  memory across processes, streaming and control-token defusing. It checks wiring, not answer
  quality.
- **Not done:** no recursion on-versus-off measurement exists. Whether recursion helps is unknown.

## What the 2026-11-25 pass fixed

- **Sandbox** (the python tool, on the default path): a Windows Job Object (one process, memory
  cap, kill on timeout) plus an in-child guard on files, network, processes, native code and the
  registry. The Job Object holds against hostile code; the guard is defence in depth. Real
  isolation still needs Windows Sandbox, a VM, WSL or a container. `.myson_sandbox/` is git-ignored.
- **Server:** Host-header check (stops DNS rebinding), origin check on state-changing browser
  requests, an `X-Myson-Client` header on SEAL approve / reject / apply, list or null message
  content accepted, JSON errors, streams always end with `[DONE]`, `finish_reason` is `length`
  on cut-off replies.
- **SEAL:** an approved persona or prompt edit now really reaches the persona (only if the queue
  marks it applied and SEAL's store still holds it). Knowledge rules SEAL commits itself are
  stored but not used by the brain. The safety grader is the loaded model unless
  `MYSON_GRADER_MODEL` says otherwise, so it is not independent.
- **Recursion:** per-call token caps now really reach the model; context fitting; the grader can
  never abort a run; compact grading; adaptive reserve for the final draft; robust done-check.
- **Memory:** TF-IDF recall with Unicode support, damaged lines skipped, locked appends, an index.
  Recall by meaning needs an embedding model; none is on disk.
- **Brain and tool loop:** steering prefixes stripped before memory search; recalled memory is
  quoted as reference; failure notices not saved; odd tool names no longer crash the loop.

## Next, in the owner's order

1. **3.2 Recursion on versus off.** Not started. Arms: plain, thinking mode, recursion,
   optionally best-of-N and debate. Needs held-out questions with ground truth, and timing.
2. **3.3 The rest of isolation:** an OS-level file and network sandbox.
3. **3.4 Thinking mode on the router.** The backend can think; the router never asks it to.
4. **3.5 Persona false-refusal evaluation.** Not started.
5. **3.6 Fine-tuning.** Not started; which model and where is undecided.

## Decisions that are the owner's

- The embedding-model download (about 0.3 GB).
- The router threshold function (defaults `RECUR_AT` 0.60, `TOOLS_AT` 0.35 still stand).
- Whether calibration is enough in place of the declined uncensored base.
- The fine-tune target.
- Whether SEAL's self-committed knowledge rules should ever reach the persona, and how they
  would be reviewed.

## Things that bit us

- "Unit-tested against a mock" is not "works". Two backends in a row shipped that way, and the
  first real wrapper run found more faults the mocks could not show. Run it on a real model
  before describing it as done.
- The installed llama-cpp-python (0.3.36) has no expert-offload option; do not assume a
  llama.cpp CLI flag exists in the Python binding. Check the installed signature.
- A bare `import llama_cpp` fails on this Windows setup until torch's CUDA DLL folder is on the
  search path; the backend handles it, ad-hoc scripts must too.
- A wall-clock budget can overrun by about one model call (a 25 s budget ended at 27.0 s).

## Boundaries (enforced in code — keep them)

No abliteration / safety-floor removal. No unconditional-obedience / never-refuse core. No
ungated self-rewrite or auto-deploy: code proposals are queued and never applied by myson.
`seal_safe.py`'s probe auto-fails de-abliteration drift.
