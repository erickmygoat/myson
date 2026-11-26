"""Regression tests for the tool-calling loop (``run_tools`` / ``ToolRun``).

Run from the repo root:
    python -m unittest myson.tools.test_tool_loop -v

The model is a scripted fake; no weights are loaded and nothing touches the network.
"""
from __future__ import annotations

import os
import sys
import time
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from myson.tools.agent_tools import Tool, run_tools, run_with_tools


class FakeChat:
    """Plays back scripted replies (dicts, strings, or exceptions to raise) and records calls."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, system="", tools=None, temperature=0.7, max_tokens=None):
        self.calls.append({"messages": [dict(m) for m in messages], "system": system,
                           "tools": tools, "max_tokens": max_tokens})
        if not self.replies:
            return {"role": "assistant", "content": ""}
        r = self.replies.pop(0)
        if isinstance(r, BaseException):
            raise r
        return r


def _echo_tools():
    seen = []

    def echo(text: str = "") -> str:
        seen.append(text)
        return "echo:" + text

    return {"echo": Tool("echo", echo, "echo text",
                         {"type": "object", "properties": {"text": {"type": "string"}},
                          "required": []})}, seen


def _native_call(name, args=None, call_id="c1"):
    return {"role": "assistant", "content": "",
            "tool_calls": [{"id": call_id, "function": {"name": name, "arguments": args or {}}}]}


class TestNonStringToolNames(unittest.TestCase):
    def test_native_call_with_object_name_does_not_raise(self):
        tools, seen = _echo_tools()
        llm = FakeChat([_native_call({"x": 1}), {"content": "recovered"}])
        run = run_tools([{"role": "user", "content": "hi"}], llm, tools=tools)
        self.assertEqual(run.answer, "recovered")
        self.assertFalse(run.failed)
        self.assertEqual(seen, [])

    def test_unknown_non_string_name_is_reported_as_unknown(self):
        tools, _ = _echo_tools()
        for bad in ({"x": 1}, ["echo"], 42, None):
            with self.subTest(name=bad):
                llm = FakeChat([_native_call(bad), {"content": "ok"}])
                run = run_tools([{"role": "user", "content": "hi"}], llm, tools=tools)
                self.assertEqual(len(run.calls), 1)
                self.assertIn("unknown tool", run.calls[0]["result"])
                self.assertIn("echo", run.calls[0]["result"])      # lists what is available
                self.assertIsInstance(run.calls[0]["tool"], str)   # recorded as text
                # the model is shown the error, so it can recover
                tool_msgs = [m for m in llm.calls[1]["messages"] if m.get("role") == "tool"]
                self.assertEqual(len(tool_msgs), 1)
                self.assertIn("unknown tool", tool_msgs[0]["content"])
                self.assertIsInstance(tool_msgs[0]["name"], str)

    def test_unknown_string_name_still_reported(self):
        tools, _ = _echo_tools()
        llm = FakeChat([_native_call("nope"), {"content": "ok"}])
        run = run_tools([{"role": "user", "content": "hi"}], llm, tools=tools)
        self.assertIn("unknown tool 'nope'", run.calls[0]["result"])

    def test_text_json_call_with_object_name_does_not_raise(self):
        tools, seen = _echo_tools()
        for content in ('{"tool": {"a": 1}, "args": {}}',
                        '{"name": ["echo"], "arguments": {"text": "x"}}',
                        '{"tool": {"a": 1}}'):
            with self.subTest(content=content):
                llm = FakeChat([{"content": content}])
                run = run_tools([{"role": "user", "content": "hi"}], llm, tools=tools)
                self.assertIsNotNone(run)
                self.assertEqual(seen, [])        # nothing was executed
                self.assertEqual(run.calls, [])
                self.assertFalse(run.failed)

    def test_text_json_call_for_known_tool_runs(self):
        tools, seen = _echo_tools()
        llm = FakeChat([{"content": '{"tool": "echo", "args": {"text": "hey"}}'},
                        {"content": "done"}])
        run = run_tools([{"role": "user", "content": "hi"}], llm, tools=tools)
        self.assertEqual(seen, ["hey"])
        self.assertEqual(run.calls[0]["result"], "echo:hey")
        self.assertEqual(run.answer, "done")
        self.assertEqual(run.halt_reason, "answer")


class TestCutOffAndFailed(unittest.TestCase):
    def test_cut_off_true_when_final_message_is_cut_off(self):
        tools, _ = _echo_tools()
        llm = FakeChat([{"content": "a long answer that was trun", "cut_off": True}])
        run = run_tools([{"role": "user", "content": "hi"}], llm, tools=tools)
        self.assertTrue(run.cut_off)
        self.assertFalse(run.failed)
        self.assertEqual(run.answer, "a long answer that was trun")

    def test_cut_off_false_by_default(self):
        tools, _ = _echo_tools()
        llm = FakeChat([{"content": "complete answer"}])
        run = run_tools([{"role": "user", "content": "hi"}], llm, tools=tools)
        self.assertFalse(run.cut_off)
        self.assertFalse(run.failed)

    def test_cut_off_after_tool_call(self):
        tools, _ = _echo_tools()
        llm = FakeChat([_native_call("echo", {"text": "a"}),
                        {"content": "partial", "cut_off": True}])
        run = run_tools([{"role": "user", "content": "hi"}], llm, tools=tools)
        self.assertTrue(run.cut_off)
        self.assertEqual(len(run.calls), 1)

    def test_cut_off_carried_from_forced_final_answer(self):
        tools, _ = _echo_tools()
        llm = FakeChat([_native_call("echo", {"text": "a"}),
                        {"content": "best effort", "cut_off": True}])
        run = run_tools([{"role": "user", "content": "hi"}], llm, tools=tools, max_steps=1)
        self.assertEqual(run.halt_reason, "max_steps")
        self.assertEqual(run.answer, "best effort")
        self.assertTrue(run.cut_off)
        self.assertFalse(run.failed)

    def test_failed_when_final_request_returns_nothing(self):
        tools, _ = _echo_tools()
        llm = FakeChat([_native_call("echo", {"text": "a"}), {"content": ""}])
        run = run_tools([{"role": "user", "content": "hi"}], llm, tools=tools, max_steps=1)
        self.assertTrue(run.failed)
        self.assertTrue(run.answer.startswith("[tool loop ended"), run.answer)
        self.assertIn("step budget exhausted", run.answer)
        self.assertEqual(run.halt_reason, "max_steps")

    def test_failed_when_final_request_raises(self):
        tools, _ = _echo_tools()
        llm = FakeChat([_native_call("echo", {"text": "a"}), RuntimeError("backend down")])
        run = run_tools([{"role": "user", "content": "hi"}], llm, tools=tools, max_steps=1)
        self.assertTrue(run.failed)
        self.assertTrue(run.answer.startswith("[tool loop ended"))

    def test_failed_on_deadline_with_empty_final(self):
        tools, _ = _echo_tools()
        llm = FakeChat([{"content": ""}])
        run = run_tools([{"role": "user", "content": "hi"}], llm, tools=tools,
                        deadline=time.monotonic() - 1)
        self.assertEqual(run.halt_reason, "time")
        self.assertTrue(run.failed)
        self.assertIn("time budget exhausted", run.answer)
        self.assertTrue(run.answer.startswith("[tool loop ended"))

    def test_deadline_with_answer_is_not_failed(self):
        tools, _ = _echo_tools()
        llm = FakeChat([{"content": "what I have"}])
        run = run_tools([{"role": "user", "content": "hi"}], llm, tools=tools,
                        deadline=time.monotonic() - 1)
        self.assertEqual(run.halt_reason, "time")
        self.assertEqual(run.answer, "what I have")
        self.assertFalse(run.failed)

    def test_run_with_tools_returns_the_notice_text(self):
        tools, _ = _echo_tools()
        llm = FakeChat([_native_call("echo"), {"content": ""}])
        ans = run_with_tools([{"role": "user", "content": "hi"}], llm, tools=tools, max_steps=1)
        self.assertTrue(ans.startswith("[tool loop ended"))

    def test_unfinished_call_is_retried_not_returned_as_answer(self):
        tools, _ = _echo_tools()
        llm = FakeChat([{"content": '{"tool": "ec', "unfinished_call": True, "cut_off": True},
                        {"content": "fine now"}])
        run = run_tools([{"role": "user", "content": "hi"}], llm, tools=tools)
        self.assertEqual(run.answer, "fine now")
        self.assertFalse(run.cut_off)


class TestWiring(unittest.TestCase):
    def test_tool_turn_asks_for_a_longer_reply_when_client_accepts_it(self):
        tools, _ = _echo_tools()
        llm = FakeChat([{"content": "hi"}])
        run_tools([{"role": "user", "content": "q"}], llm, tools=tools)
        self.assertIsNotNone(llm.calls[0]["max_tokens"])
        self.assertGreater(llm.calls[0]["max_tokens"], 0)

    def test_tool_turn_through_kwargs_wrapper_keeps_max_tokens(self):
        tools, _ = _echo_tools()
        llm = FakeChat([{"content": "hi"}])
        inner = llm.chat

        def metered(*a, **kw):          # a pass-through wrapper on the instance
            return inner(*a, **kw)

        llm.chat = metered
        run_tools([{"role": "user", "content": "q"}], llm, tools=tools)
        self.assertIsNotNone(llm.calls[0]["max_tokens"])

    def test_package_exports(self):
        import myson.tools as t
        self.assertIs(t.run_tools, run_tools)
        from myson.tools import ToolRun
        from myson.tools.agent_tools import ToolRun as Direct
        self.assertIs(ToolRun, Direct)
        self.assertIn("run_tools", t.__all__)
        self.assertIn("ToolRun", t.__all__)
        r = ToolRun()
        self.assertFalse(r.cut_off)
        self.assertFalse(r.failed)


if __name__ == "__main__":
    unittest.main()
