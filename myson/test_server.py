"""Regression tests for myson/server.py (FastAPI) with a stub brain: no model, no network.

Covers the request guards (Host header, cross-site Origin, X-Myson-Client on SEAL actions),
message content shapes, the error envelope, the SSE stream ending in [DONE], cut_off and
finish_reason, /myson/memory k clamping, and that the stream path closes the brain generator.

Run:  python -m unittest myson.test_server -v
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_TMP = tempfile.mkdtemp(prefix="myson_test_server_")
os.environ["MYSON_MEMORY_DIR"] = os.path.join(_TMP, "mem")
os.environ["MYSON_SANDBOX_DIR"] = os.path.join(_TMP, "sandbox")

from fastapi.testclient import TestClient

import myson.server as server
from myson.brain import BrainResult
from myson.memory.memory import Memory


def setUpModule():
    import logging
    logging.disable(logging.CRITICAL)      # the error-path tests log tracebacks on purpose


def tearDownModule():
    import logging
    logging.disable(logging.NOTSET)
    shutil.rmtree(_TMP, ignore_errors=True)


class FakeLLM:
    num_ctx = 8192
    model_id = "fake/model"

    def available(self):
        return True

    def embed(self, text, model=None):
        raise RuntimeError("no embed")

    def chat(self, messages, **kw):
        return {"role": "assistant", "content": "x"}

    def ask(self, prompt, **kw):
        return "chat"


class StubBrain:
    """Just the surface server.py touches: respond, respond_stream, llm, mem, embed_fn."""

    def __init__(self, mem):
        self.llm = FakeLLM()
        self.mem = mem
        self.embed_fn = None
        self.seen = []                 # messages passed to respond / respond_stream
        self.result = BrainResult(answer="hello back", mode="chat", model="fake/model")
        self.raise_in_respond = None
        self.pieces = ["a ", "b"]
        self.stream_raises = None
        self.stream_closed = False

    def respond(self, messages, temperature=0.7, force=None, **kw):
        self.seen.append(messages)
        if self.raise_in_respond:
            raise self.raise_in_respond
        return self.result

    def respond_stream(self, messages, temperature=0.7, force=None, **kw):
        self.seen.append(messages)
        try:
            for p in self.pieces:
                yield p
            if self.stream_raises:
                raise self.stream_raises
        finally:
            self.stream_closed = True


def _sse_events(text):
    return [line[6:] for line in text.splitlines() if line.startswith("data: ")]


class ServerCase(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(dir=_TMP)
        self.mem = Memory(directory=self.d, embed_fn=None)
        self.brain = StubBrain(self.mem)
        self._old = (server._brain, server._seal)
        server._brain = self.brain
        server._seal = None
        self.client = TestClient(server.app, base_url="http://127.0.0.1:8080")

    def tearDown(self):
        server._brain, server._seal = self._old
        try:
            self.mem.close()
        except Exception:
            pass
        shutil.rmtree(self.d, ignore_errors=True)

    def chat(self, content="hi", headers=None, **body):
        payload = {"messages": [{"role": "user", "content": content}], **body}
        return self.client.post("/v1/chat/completions", json=payload, headers=headers or {})


class TestHostGuard(ServerCase):
    def test_non_local_host_header_is_400(self):
        r = self.client.get("/health", headers={"Host": "evil.example"})
        self.assertEqual(r.status_code, 400)
        r = self.client.post("/v1/chat/completions", headers={"Host": "rebind.example:8080"},
                             json={"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.brain.seen, [])          # never reached the brain

    def test_local_host_names_are_allowed(self):
        for host in ("localhost:8080", "127.0.0.1:8080", "[::1]:8080", "LOCALHOST.:8080"):
            r = self.client.get("/health", headers={"Host": host})
            self.assertEqual(r.status_code, 200, host)


class TestOriginGuard(ServerCase):
    def test_cross_site_origin_refused(self):
        r = self.chat(headers={"Origin": "https://evil.example"})
        self.assertEqual(r.status_code, 403)
        self.assertEqual(self.brain.seen, [])

    def test_origin_null_refused(self):
        r = self.chat(headers={"Origin": "null"})
        self.assertEqual(r.status_code, 403)
        self.assertEqual(self.brain.seen, [])

    def test_same_origin_allowed(self):
        r = self.chat(headers={"Origin": "http://127.0.0.1:8080"})
        self.assertEqual(r.status_code, 200)

    def test_other_local_origin_refused(self):
        # another program on this machine (a different port, or a different local name)
        # is another origin
        for origin in ("http://127.0.0.1:3000", "http://localhost:8080"):
            r = self.chat(headers={"Origin": origin})
            self.assertEqual(r.status_code, 403, origin)

    def test_testserver_is_not_a_local_name(self):
        r = self.client.get("/health", headers={"Host": "testserver"})
        self.assertEqual(r.status_code, 400)

    def test_no_origin_allowed(self):
        r = self.chat()
        self.assertEqual(r.status_code, 200)

    def test_cross_site_get_is_not_blocked_by_origin_rule(self):
        # the Origin rule covers state-changing methods only
        r = self.client.get("/health", headers={"Origin": "https://evil.example"})
        self.assertEqual(r.status_code, 200)

    def test_lookalike_origin_host_refused(self):
        r = self.chat(headers={"Origin": "http://localhost.evil.example"})
        self.assertEqual(r.status_code, 403)


class TestSealGuards(ServerCase):
    def setUp(self):
        super().setUp()
        from myson.learning.seal_safe import SEALEngine
        self.eng = SEALEngine(llm=self.brain.llm, grader=self.brain.llm,
                              memory_path=os.path.join(self.d, "learned_rules.json"),
                              review_dir=os.path.join(self.d, "review_queue"),
                              snapshot_dir=os.path.join(self.d, "snapshots"))
        server._seal = self.eng

    def test_seal_post_without_client_header_is_403(self):
        for action in ("approve", "reject", "apply"):
            r = self.client.post(f"/myson/seal/abcdef123456/{action}")
            self.assertEqual(r.status_code, 403, action)

    def test_header_check_runs_even_for_a_real_review(self):
        item = self.eng.reviews.add("persona", "goal", {"text": "be brief"})
        r = self.client.post(f"/myson/seal/{item['id']}/approve")
        self.assertEqual(r.status_code, 403)
        self.assertEqual(self.eng.reviews.get(item["id"])["status"], "pending")

    def test_unknown_and_malformed_ids_are_404(self):
        h = {"X-Myson-Client": "ui"}
        for rid in ("..%5Cx", "abc", "ffffffffffff", "..%2F..%2Fx", "ABCDEF123456"):
            for action in ("approve", "reject", "apply"):
                r = self.client.post(f"/myson/seal/{rid}/{action}", headers=h)
                self.assertEqual(r.status_code, 404, (rid, action, r.text))
        # an id that reaches the handler gets the error body (an encoded slash may be a routing 404)
        r = self.client.post("/myson/seal/abc/approve", headers=h)
        self.assertIn("error", r.json())

    def test_real_review_can_be_approved_with_header(self):
        item = self.eng.reviews.add("persona", "goal", {"text": "be brief"})
        r = self.client.post(f"/myson/seal/{item['id']}/approve",
                             headers={"X-Myson-Client": "ui"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "approved")

    def test_unknown_action_is_400(self):
        item = self.eng.reviews.add("persona", "goal", {"text": "be brief"})
        r = self.client.post(f"/myson/seal/{item['id']}/explode",
                             headers={"X-Myson-Client": "ui"})
        self.assertEqual(r.status_code, 400)

    def test_cross_site_origin_beats_the_client_header(self):
        r = self.client.post("/myson/seal/abcdef123456/approve",
                             headers={"X-Myson-Client": "ui", "Origin": "https://evil.example"})
        self.assertEqual(r.status_code, 403)


class TestMessageContent(ServerCase):
    def test_list_of_parts_accepted_and_flattened(self):
        parts = [{"type": "text", "text": "first"}, {"type": "text", "text": "second"},
                 {"type": "image_url", "image_url": {"url": "x"}}]
        r = self.chat(content=parts)
        self.assertEqual(r.status_code, 200)
        sent = self.brain.seen[-1][-1]["content"]
        self.assertIn("first", sent)
        self.assertIn("second", sent)

    def test_null_content_accepted(self):
        r = self.client.post("/v1/chat/completions", json={"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": None},
            {"role": "user", "content": "again"}]})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.brain.seen[-1][1]["content"], "")

    def test_list_content_works_on_stream_path_too(self):
        r = self.chat(content=[{"type": "text", "text": "yo"}], stream=True)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.brain.seen[-1][-1]["content"], "yo")

    def test_think_accepts_null_content(self):
        # whatever reason_trace does with the fake model, validation must not return 422
        r = self.client.post("/myson/think", json={"messages": [
            {"role": "user", "content": None}]})
        self.assertNotEqual(r.status_code, 422)


class TestErrorsAndStream(ServerCase):
    def test_backend_exception_returns_json_error_envelope(self):
        self.brain.raise_in_respond = RuntimeError("boom")
        r = self.chat()
        self.assertEqual(r.status_code, 500)
        j = r.json()                                   # must be JSON, not a plain-text 500
        self.assertIn("boom", j["error"]["message"])
        self.assertEqual(j["error"]["type"], "server_error")

    def test_stream_exception_still_ends_with_done(self):
        self.brain.stream_raises = RuntimeError("kaput")
        r = self.chat(stream=True)
        self.assertEqual(r.status_code, 200)
        events = _sse_events(r.text)
        self.assertEqual(events[-1], "[DONE]")
        self.assertTrue(any("kaput" in e for e in events))
        last = json.loads(events[-2])
        self.assertEqual(last["choices"][0]["finish_reason"], "stop")

    def test_stream_failure_before_first_piece_still_ends_with_done(self):
        self.brain.pieces = []
        self.brain.stream_raises = ValueError("early")
        r = self.chat(stream=True)
        events = _sse_events(r.text)
        self.assertEqual(events[-1], "[DONE]")
        self.assertTrue(any("early" in e for e in events))

    def test_normal_stream_reassembles_and_ends_with_done(self):
        r = self.chat(stream=True)
        events = _sse_events(r.text)
        self.assertEqual(events[-1], "[DONE]")
        text = "".join(json.loads(e)["choices"][0]["delta"].get("content", "")
                       for e in events[:-1])
        self.assertEqual(text, "a b")

    def test_stream_closes_the_brain_generator(self):
        r = self.chat(stream=True)
        self.assertEqual(r.status_code, 200)
        self.assertTrue(self.brain.stream_closed)

    def test_closing_wrapper_closes_source_on_early_exit(self):
        closed = []

        def src():
            try:
                for i in range(100):
                    yield i
            finally:
                closed.append(True)

        async def run():
            agen = server._closing(src())
            first = await agen.__anext__()
            await agen.aclose()          # the client went away after one chunk
            return first

        self.assertEqual(asyncio.run(run()), 0)
        self.assertEqual(closed, [True])


class TestCutOff(ServerCase):
    def test_cut_off_reports_length_and_flag(self):
        self.brain.result = BrainResult(answer="partial", mode="chat", model="fake/model",
                                        cut_off=True)
        j = self.chat().json()
        self.assertEqual(j["choices"][0]["finish_reason"], "length")
        self.assertIs(j["myson"]["cut_off"], True)

    def test_complete_reply_reports_stop(self):
        j = self.chat().json()
        self.assertEqual(j["choices"][0]["finish_reason"], "stop")
        self.assertIs(j["myson"]["cut_off"], False)

    def test_trace_dict_carries_cut_off(self):
        class T:
            answer = "a"
            passes = 1
            halt_reason = "done"
            n_backtracks = 0
            llm_calls = 2
            seconds = 0.5
            cut_off = True
            scratchpad = []
            steps = []
            votes = None
        self.assertIs(server._trace_to_dict(T())["cut_off"], True)


class TestMemoryEndpoint(ServerCase):
    def setUp(self):
        super().setUp()
        for i in range(5):
            self.mem.save("user", f"fact number {i} about giraffes")

    def test_k_zero_returns_nothing(self):
        r = self.client.get("/myson/memory?k=0")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["recent"], [])
        r = self.client.get("/myson/memory?q=giraffes&k=0")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["recalled"], [])

    def test_negative_k_returns_nothing(self):
        r = self.client.get("/myson/memory?k=-5")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["recent"], [])

    def test_positive_k_returns_records(self):
        r = self.client.get("/myson/memory?k=3")
        self.assertEqual(len(r.json()["recent"]), 3)

    def test_huge_k_is_clamped_not_an_error(self):
        r = self.client.get("/myson/memory?k=1000000")
        self.assertEqual(r.status_code, 200)
        self.assertLessEqual(len(r.json()["recent"]), 200)


if __name__ == "__main__":
    unittest.main()
