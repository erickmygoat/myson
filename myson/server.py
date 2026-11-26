"""OpenAI-compatible server for myson.

Any client — our own workspace UI, the OpenAI SDK, or another app — talks to
`/v1/chat/completions`. Internally the request flows through the brain
(memory -> persona -> router -> chat|tools|recursion -> memory) via `Brain`.

Bound to 127.0.0.1 on purpose (localhost only) — NOT 0.0.0.0. The old repo's
main.py exposed the agent to the whole LAN; we don't. No auth token, no upload
endpoint, no tunnel — a personal server on your own machine.

Localhost is still reachable from web pages in your browser, so two guards apply:
  * the Host header must be a local name (``MYSON_ALLOWED_HOSTS``), which stops DNS
    rebinding (a page whose domain re-points to 127.0.0.1 to read and drive this server);
  * a state-changing request that carries a non-local ``Origin`` is refused, and the SEAL
    approve / reject / apply actions also need an ``X-Myson-Client`` header, which a page
    on another site cannot send without a CORS preflight this server never answers.
"""
import json
import logging
import os
import threading
import time
import uuid
from typing import Any, List, Optional, Union
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel
from starlette.concurrency import iterate_in_threadpool

from .core.llm import MindStoneMissing
from .brain import Brain
from .reasoning.recursive import reason_trace
from .learning.seal_safe import review_text
from .config import (MODEL, MODELS, MEMORY_DIR, RECURSION_MAX_STEPS,
                     RECURSION_WALL_SECONDS)

_log = logging.getLogger(__name__)
app = FastAPI(title="myson", version="0.2")
_LOCAL_HOSTS = {h.strip().strip("[]").lower().rstrip(".") for h in os.environ.get(
    "MYSON_ALLOWED_HOSTS", "127.0.0.1,localhost,::1").split(",") if h.strip()}
_UNSAFE = {"POST", "PUT", "PATCH", "DELETE"}


def _host_name(value: str) -> str:
    """The host part of a Host header: "[::1]:8080" -> "::1", "localhost.:8080" -> "localhost"."""
    v = (value or "").strip().lower()
    if v.startswith("["):
        end = v.find("]")
        name = v[1:end] if end > 0 else v
    else:
        name = v.rsplit(":", 1)[0] if v.count(":") == 1 else v
    return name.rstrip(".")


@app.middleware("http")
async def _local_only(request: Request, call_next):
    """Only this machine's own pages and programs may use the server.

    * The Host header must name this machine (DNS rebinding sends another name).
    * A state-changing request from a browser page must come from this server's own origin
      (same scheme-less host and port as the Host header); "null" origins are refused.
    * SEAL approve / reject / apply also need an X-Myson-Client header, which a page on
      another origin cannot add without a CORS preflight this server never answers."""
    host = request.headers.get("host", "")
    if _host_name(host) not in _LOCAL_HOSTS:
        return JSONResponse({"error": "invalid host header"}, status_code=400)
    if request.method in _UNSAFE:
        origin = request.headers.get("origin")
        if origin is not None:
            if origin == "null" or urlsplit(origin).netloc.lower() != host.strip().lower():
                return JSONResponse({"error": "cross-site request refused"}, status_code=403)
        if (request.url.path.startswith("/myson/seal/")
                and not request.headers.get("x-myson-client")):
            return JSONResponse({"error": "missing X-Myson-Client header"}, status_code=403)
    return await call_next(request)


_brain: Optional[Brain] = None
_seal = None
# One lock guards both lazy builds. Brain() construction can load the full model (the
# transformers backend does, via the embed probe; the gguf backend waits for the first chat),
# so without this the UI's concurrent first requests (/health, /myson/memory, /myson/seal all
# fire on page load) would each build a Brain and could load the model two or three times at
# once -> OOM on 8 GB. Double-checked locking keeps the steady state lock-free.
_init_lock = threading.Lock()


def get_brain() -> Brain:
    """Lazily build the brain once (thread-safe; model loads on first build)."""
    global _brain
    if _brain is None:
        with _init_lock:
            if _brain is None:
                _brain = Brain()
    return _brain


def get_seal():
    """SEALEngine over the same memory dir the CLI uses (built lazily, thread-safe)."""
    global _seal
    if _seal is None:
        brain = get_brain()                 # build/reuse the single brain first
        with _init_lock:
            if _seal is None:
                from .learning.seal_safe import SEALEngine
                _seal = SEALEngine(
                    memory_path=os.path.join(MEMORY_DIR, "learned_rules.json"),
                    review_dir=os.path.join(MEMORY_DIR, "review_queue"),
                    snapshot_dir=os.path.join(MEMORY_DIR, "snapshots"),
                    llm=brain.llm,      # also the grader, unless MYSON_GRADER_MODEL is set
                )
    return _seal


class ChatMessage(BaseModel):
    role: str
    # OpenAI clients also send a list of parts ([{"type": "text", "text": ...}]) or null
    # (an assistant turn that only called tools).
    content: Union[str, List[Any], None] = None


def _text_of(content) -> str:
    """Plain text of an OpenAI message content: a string, a list of parts, or null."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for p in content:
        if isinstance(p, str):
            parts.append(p)
        elif isinstance(p, dict) and isinstance(p.get("text"), str):
            parts.append(p["text"])
    return "\n".join(parts)


def _closing(sync_gen):
    """Stream a sync generator and close it when the response ends, also when the client
    disconnects, so the backend releases the model at once instead of at garbage
    collection (a held generation lock blocked every later request)."""
    async def agen():
        try:
            async for x in iterate_in_threadpool(sync_gen):
                yield x
        finally:
            sync_gen.close()
    return agen()


def _error_envelope(message: str, status: int = 500) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": "server_error"}},
                        status_code=status)


class ChatRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage]
    temperature: float = 0.7
    stream: bool = False
    force: Optional[str] = None   # myson extension: "chat" | "tools" | "recursion"


def _completion_envelope(content: str, model: str, extra: dict | None = None,
                         finish: str = "stop") -> dict:
    env = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0,
                     "message": {"role": "assistant", "content": content},
                     "finish_reason": finish}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
    if extra:
        env["myson"] = extra          # non-standard; standard clients ignore it
    return env


def _what_ran(res) -> dict:
    """The non-standard `myson` block of a reply: which path answered and what it did."""
    extra = {"mode": res.mode, "model": res.model, "route_reason": res.route_reason,
             "recalled": len(res.recalled), "cut_off": bool(res.cut_off)}
    t = res.trace
    if res.mode == "tools" and t is not None:
        extra.update(tools_run=[c["tool"] for c in t.calls], tool_steps=t.steps,
                     halt_reason=t.halt_reason)
    elif res.mode == "recursion" and t is not None:
        extra.update(passes=t.passes, halt_reason=t.halt_reason, backtracks=t.n_backtracks,
                     model_calls=t.llm_calls, seconds=round(t.seconds, 1))
    return extra


def _sse_chunk(delta: str, model: str, cid: str, finish: str | None = None) -> str:
    obj = {
        "id": cid, "object": "chat.completion.chunk", "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0,
                     "delta": ({"content": delta} if delta else {}),
                     "finish_reason": finish}],
    }
    return f"data: {json.dumps(obj)}\n\n"


@app.get("/v1/models")
def list_models():
    seen, data = set(), []
    for role, name in {"default": MODEL, **MODELS}.items():
        if name not in seen:
            seen.add(name)
            data.append({"id": name, "object": "model", "owned_by": "myson"})
    return {"object": "list", "data": data}


@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest):
    brain = get_brain()
    messages = [{"role": m.role, "content": _text_of(m.content)} for m in req.messages]

    if req.stream:
        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"

        def gen():
            stream = brain.respond_stream(messages, temperature=req.temperature,
                                          force=req.force)
            try:
                for piece in stream:
                    yield _sse_chunk(piece, req.model or MODEL, cid)
            except MindStoneMissing as e:
                yield _sse_chunk(f"[no mind stone] {e}", req.model or MODEL, cid)
            except Exception as e:           # say what broke; never end without [DONE]
                _log.exception("streamed reply failed")
                yield _sse_chunk(f"[error] {type(e).__name__}: {e}", req.model or MODEL, cid)
            finally:
                stream.close()
            finish = "length" if getattr(brain, "last_stream_cut_off", False) else "stop"
            yield _sse_chunk("", req.model or MODEL, cid, finish=finish)
            yield "data: [DONE]\n\n"

        return StreamingResponse(_closing(gen()), media_type="text/event-stream")

    try:
        res = brain.respond(messages, temperature=req.temperature, force=req.force)
        return _completion_envelope(res.answer, req.model or res.model or MODEL, _what_ran(res),
                                    finish="length" if res.cut_off else "stop")
    except MindStoneMissing as e:
        return _completion_envelope(f"[no mind stone] {e}", req.model or MODEL)
    except Exception as e:
        _log.exception("reply failed")
        return _error_envelope(f"{type(e).__name__}: {e}")


@app.get("/health")
def health():
    brain = get_brain()
    roster = list(dict.fromkeys([MODEL, *MODELS.values()]))   # order-preserving dedup
    return {"ok": True, "model": MODEL, "roster": roster,
            "mind_stone_reachable": brain.llm.available(),
            "embeddings": brain.embed_fn is not None,
            # gguf backend: where the weights ended up ("12 of 30 layers on GPU, ...")
            "placement": getattr(brain.llm, "placement", None)}


# ======================================================================================
# myson workspace API — the panels the UI needs (scratchpad / memory / SEAL queue).
# These are myson extensions, not part of the OpenAI surface.
# ======================================================================================

class ThinkRequest(BaseModel):
    messages: List[ChatMessage]
    max_steps: Optional[int] = None


def _trace_to_dict(t) -> dict:
    return {
        "answer": t.answer,
        "passes": t.passes,
        "halt_reason": t.halt_reason,
        "n_backtracks": t.n_backtracks,
        "llm_calls": t.llm_calls,
        "seconds": round(t.seconds, 1),
        "cut_off": bool(getattr(t, "cut_off", False)),
        "scratchpad": list(t.scratchpad),
        "steps": [{"pass_idx": s.pass_idx, "kind": s.kind, "best_score": s.best_score,
                   "scores": list(s.scores), "chosen": s.chosen} for s in t.steps],
        "votes": t.votes,
    }


@app.post("/myson/think")
def think(req: ThinkRequest):
    """Run the recursive loop and return the FULL trace (candidates, verifier scores,
    backtracks, halt reason) so the UI scratchpad can show myson thinking."""
    brain = get_brain()
    messages = [{"role": m.role, "content": _text_of(m.content)} for m in req.messages]
    # Same caps as the chat path: an explicit max_steps may raise the pass count, never the time.
    opts = {"max_steps": req.max_steps or RECURSION_MAX_STEPS,
            "wall_seconds": RECURSION_WALL_SECONDS}
    try:
        t = reason_trace(messages, llm=brain.llm, embed=brain.embed_fn,
                         system=None, **opts)
        return _trace_to_dict(t)
    except MindStoneMissing as e:
        return JSONResponse({"error": str(e)}, status_code=503)
    except Exception as e:
        _log.exception("think failed")
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)


@app.get("/myson/memory")
def memory(q: Optional[str] = None, k: int = 10):
    brain = get_brain()
    k = max(0, min(int(k), 200))
    try:
        if q:
            return {"query": q, "recalled": brain.mem.recall(q, k=k) if k else []}
        return {"recent": brain.mem.recent(k)}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/myson/seal")
def seal_list():
    try:
        eng = get_seal()
        # Each item carries "text": exactly what applying it would add, so nobody approves
        # a description instead of the change.
        view = lambda it: {**it, "text": review_text(it)}            # noqa: E731
        return {"pending": [view(i) for i in eng.list_pending_reviews()],
                "approved": [view(i) for i in eng.reviews.list(status="approved")],
                "versions": eng.list_versions()}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/myson/seal/{review_id}/{action}")
def seal_action(review_id: str, action: str):
    eng = get_seal()
    try:
        if action == "approve":
            return eng.approve_review(review_id, approver="workspace")
        if action == "reject":
            return eng.reject_review(review_id, note="rejected in workspace")
        if action == "apply":
            return eng.apply_approved(review_id)
    except KeyError:
        return JSONResponse({"error": "no such review"}, status_code=404)
    return JSONResponse({"error": f"unknown action {action}"}, status_code=400)


_UI_PATH = os.path.join(os.path.dirname(__file__), "ui", "index.html")


@app.get("/", response_class=HTMLResponse)
def workspace():
    try:
        with open(_UI_PATH, encoding="utf-8") as f:
            return HTMLResponse(f.read())
    except FileNotFoundError:
        return HTMLResponse("<h1>myson</h1><p>UI not found. API is at /v1/chat/completions.</p>")


def main(host: str = "127.0.0.1", port: int = 8080):
    import uvicorn
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
