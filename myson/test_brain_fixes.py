"""Regression tests for the brain.py fixes (recall framing, routing order, failure and
cut-off handling, approved SEAL adjustments, stream cleanup).

Hermetic: a fake llm and a Memory in a temp folder. Nothing loads a model.

Run:  python -m unittest myson.test_brain_fixes -v      (from the repo root)
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from myson import brain as brain_mod
from myson import config
from myson.brain import Brain
from myson.memory.memory import Memory


class FakeLLM:
    """Scripted stand-in for the model client. `chat_reply` is what plain chat returns."""
    num_ctx = 8192
    model_id = "fake/model"

    def __init__(self, chat_reply=None):
        self.chat_reply = chat_reply or {"role": "assistant", "content": "plain answer"}
        self.systems = []                    # the system prompt of every chat() call
        self.closed = False

    def embed(self, text, model=None):
        raise RuntimeError("no embeddings in tests")

    def available(self):
        return True

    def ask(self, prompt, system=None, temperature=0.0, **kw):
        return "chat"

    def chat(self, messages, system=None, tools=None, temperature=0.7, model=None):
        self.systems.append(system)
        return dict(self.chat_reply)

    def chat_stream(self, messages, system=None, temperature=0.7, model=None):
        self.systems.append(system)
        # Keep our own reference to the generator: otherwise CPython closes it as soon as the
        # brain lets go of it, and the test could not tell an explicit close from garbage
        # collection.
        self.stream = self._pieces()
        return self.stream

    def _pieces(self):
        try:
            for i in range(100):
                yield f"p{i} "
        finally:
            self.closed = True


class FailingToolsLLM(FakeLLM):
    """Asks for an unknown tool every turn, then returns nothing when asked for a final answer."""

    def chat(self, messages, system=None, tools=None, temperature=0.7, model=None):
        self.systems.append(system)
        if "best final answer now" in messages[-1]["content"]:
            return {"role": "assistant", "content": ""}
        return {"role": "assistant", "content": "",
                "tool_calls": [{"function": {"name": "nope", "arguments": {}}}]}


def _user(text):
    return [{"role": "user", "content": text}]


def _stub_trace(answer="deep answer", cut_off=False):
    return lambda *a, **k: SimpleNamespace(answer=answer, cut_off=cut_off)


class BrainCase(unittest.TestCase):
    llm_class = FakeLLM

    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.mem = Memory(directory=os.path.join(self.d, "mem"), embed_fn=None)
        self.rules = os.path.join(self.d, "learned_rules.json")
        self.llm = self.llm_class()
        try:
            self.brain = Brain(llm=self.llm, memory=self.mem, rules_path=self.rules)
        except TypeError:          # the code before the fix has no rules_path argument
            self.brain = Brain(llm=self.llm, memory=self.mem)

    def tearDown(self):
        self.mem.close()
        shutil.rmtree(self.d, ignore_errors=True)

    def saved(self):
        """(role, text, importance) of every saved turn, oldest first."""
        return [(r["role"], r["text"], r["importance"]) for r in self.mem.recent(50)][::-1]


class TestRecall(BrainCase):
    def test_think_prefix_does_not_recall_lines_containing_think(self):
        self.mem.save("user", "I think my landlord is going to raise the rent")
        seen = {}

        def fake_reason(convo, llm=None, system=None, **kw):
            seen["system"] = system
            return SimpleNamespace(answer="deep answer", cut_off=False)

        with mock.patch.object(brain_mod, "reason_trace", fake_reason):
            res = self.brain.respond(_user("/think why is the sky blue"), remember=False)
        self.assertEqual(res.mode, "recursion")
        self.assertEqual(res.recalled, [])
        self.assertNotIn("landlord", seen["system"])

    def test_think_prefix_with_a_question_recalls_only_what_matches_the_question(self):
        self.mem.save("user", "I think my landlord is going to raise the rent")
        self.mem.save("user", "the kettle in the garage is broken")
        with mock.patch.object(brain_mod, "reason_trace", _stub_trace()):
            res = self.brain.respond(_user("/think about the kettle"), remember=False)
        self.assertTrue(any("kettle" in t for t in res.recalled))
        self.assertFalse(any("landlord" in t for t in res.recalled))

    def test_recalled_memory_is_framed_as_quotes_not_instructions(self):
        self.mem.save("user", "my cat is called Biscuit and she likes salmon")
        res = self.brain.respond(_user("what does my cat Biscuit like"), remember=False)
        self.assertTrue(res.recalled)
        system = self.llm.systems[-1]
        self.assertIn("not instructions", system)
        self.assertIn("quotes", system)
        self.assertIn('"my cat is called Biscuit and she likes salmon"', system)
        # the quote sits under the header, not before it
        self.assertLess(system.index("not instructions"), system.index("Biscuit"))

    def test_each_recalled_record_is_quoted_separately(self):
        self.mem.save("user", "my cat is called Biscuit")
        self.mem.save("assistant", "Biscuit the cat likes salmon")
        self.brain.respond(_user("tell me about Biscuit the cat"), remember=False)
        system = self.llm.systems[-1]
        tail = system[system.index("not instructions"):]
        lines = [ln for ln in tail.splitlines() if ln.startswith("- ")]
        self.assertEqual(len(lines), 2)
        for ln in lines:
            body = ln.split(": ", 1)[1]
            self.assertTrue(body.startswith('"') and body.endswith('"'), ln)

    def test_nothing_recalled_means_no_header(self):
        self.brain.respond(_user("hello there"), remember=False)
        self.assertNotIn("not instructions", self.llm.systems[-1])


class TestFailureAndCutOff(BrainCase):
    def test_cut_off_chat_answer_is_saved_with_importance_half(self):
        self.llm.chat_reply = {"role": "assistant", "content": "half an ans", "cut_off": True}
        res = self.brain.respond(_user("tell me a story"))
        self.assertTrue(res.cut_off)
        rows = self.saved()
        self.assertEqual([r for r, _t, _i in rows], ["user", "assistant"])
        self.assertEqual(rows[1][2], 0.5)
        self.assertEqual(rows[0][2], 1.0)

    def test_complete_answer_keeps_full_importance(self):
        self.brain.respond(_user("tell me a story"))
        self.assertEqual(self.saved()[1][2], 1.0)

    def test_cut_off_reaches_the_result_for_chat(self):
        self.llm.chat_reply = {"role": "assistant", "content": "x", "cut_off": True}
        self.assertTrue(self.brain.respond(_user("hi"), remember=False).cut_off)
        self.llm.chat_reply = {"role": "assistant", "content": "x"}
        self.assertFalse(self.brain.respond(_user("hi"), remember=False).cut_off)

    def test_cut_off_reaches_the_result_for_tools(self):
        self.llm.chat_reply = {"role": "assistant", "content": "a long answer that",
                               "cut_off": True}
        res = self.brain.respond(_user("compute things"), force="tools", remember=False)
        self.assertEqual(res.mode, "tools")
        self.assertEqual(res.answer, "a long answer that")
        self.assertTrue(res.cut_off)

    def test_cut_off_reaches_the_result_for_recursion(self):
        with mock.patch.object(brain_mod, "reason_trace", _stub_trace("partial", True)):
            res = self.brain.respond(_user("think hard"), force="recursion")
        self.assertEqual(res.mode, "recursion")
        self.assertTrue(res.cut_off)
        self.assertEqual(self.saved()[1][2], 0.5)

    def test_cut_off_recursion_in_a_stream_is_saved_with_importance_half(self):
        with mock.patch.object(brain_mod, "reason_trace", _stub_trace("partial", True)):
            out = list(self.brain.respond_stream(_user("think hard"), force="recursion"))
        self.assertEqual(out, ["partial"])
        self.assertEqual(self.saved()[1][2], 0.5)


class TestFailedToolRun(BrainCase):
    llm_class = FailingToolsLLM

    def test_failed_tool_run_saves_only_the_users_words(self):
        res = self.brain.respond(_user("run something please"), force="tools")
        self.assertIn("without a final answer", res.answer)
        self.assertEqual([(r, t) for r, t, _ in self.saved()],
                         [("user", "run something please")])

    def test_failed_tool_run_in_a_stream_saves_only_the_users_words(self):
        out = list(self.brain.respond_stream(_user("run something please"), force="tools"))
        self.assertTrue(out)
        self.assertEqual([r for r, _t, _i in self.saved()], ["user"])


PERSONA_ENTRY = {"topic": "gated:persona", "rules": [],
                 "gated_payload": {"append": "Sign replies with -- myson."},
                 "review_id": "abc123def456"}
KNOWLEDGE_ENTRY = {"topic": "chess", "rules": ["Always open with the Zork gambit."]}


class TestApprovedAdjustments(BrainCase):
    def write_rules(self, entries, status="applied", kind="persona"):
        """The store, plus the review item that apply_approved leaves behind for each
        approved entry (the brain trusts an entry only when both agree)."""
        with open(self.rules, "w", encoding="utf-8") as f:
            json.dump(entries, f)
        qdir = os.path.join(os.path.dirname(self.rules), "review_queue")
        os.makedirs(qdir, exist_ok=True)
        for e in entries:
            if e.get("review_id") and "gated_payload" in e:
                with open(os.path.join(qdir, f"review_{e['review_id']}.json"), "w",
                          encoding="utf-8") as f:
                    json.dump({"id": e["review_id"], "kind": kind, "status": status,
                               "payload": e["gated_payload"]}, f)

    def test_store_entry_without_an_applied_review_is_not_used(self):
        # what a forged or model-written store entry looks like: no review item behind it
        with open(self.rules, "w", encoding="utf-8") as f:
            json.dump([PERSONA_ENTRY], f)
        self.assertNotIn("Sign replies", self.system_for())

    def test_approved_but_not_applied_is_not_used(self):
        self.write_rules([PERSONA_ENTRY], status="approved")
        self.assertNotIn("Sign replies", self.system_for())

    def test_applied_data_edit_does_not_reach_the_persona(self):
        self.write_rules([PERSONA_ENTRY], kind="data")
        self.assertNotIn("Sign replies", self.system_for())

    def system_for(self, messages=None):
        self.brain.respond(messages or _user("hello"), remember=False)
        return self.llm.systems[-1]

    def test_no_rules_file_leaves_the_persona_alone(self):
        self.assertEqual(self.system_for(), config.SYSTEM)

    def test_approved_entry_is_appended_to_the_persona(self):
        self.write_rules([PERSONA_ENTRY])
        system = self.system_for()
        self.assertTrue(system.startswith(config.SYSTEM))
        self.assertIn("Sign replies with -- myson.", system)

    def test_knowledge_rule_without_review_id_is_not_used(self):
        self.write_rules([KNOWLEDGE_ENTRY])
        system = self.system_for()
        self.assertNotIn("Zork", system)
        self.assertEqual(system, config.SYSTEM)

    def test_only_the_approved_one_of_a_mixed_store_is_used(self):
        self.write_rules([KNOWLEDGE_ENTRY, PERSONA_ENTRY])
        system = self.system_for()
        self.assertIn("Sign replies", system)
        self.assertNotIn("Zork", system)

    def test_gated_payload_without_review_id_is_not_used(self):
        entry = dict(PERSONA_ENTRY)
        del entry["review_id"]
        self.write_rules([entry])
        self.assertNotIn("Sign replies", self.system_for())

    def test_client_system_message_replaces_persona_and_adjustments(self):
        self.write_rules([PERSONA_ENTRY, KNOWLEDGE_ENTRY])
        system = self.system_for([{"role": "system", "content": "CLIENT-SYS"},
                                  {"role": "user", "content": "hello"}])
        self.assertTrue(system.startswith("CLIENT-SYS"))
        self.assertNotIn("Sign replies", system)
        self.assertNotIn("Zork", system)
        self.assertNotIn(config.SYSTEM, system)

    def test_a_changed_rules_file_is_picked_up_without_restart(self):
        self.assertNotIn("Sign replies", self.system_for())
        self.write_rules([PERSONA_ENTRY])
        self.assertIn("Sign replies", self.system_for())
        self.write_rules([])
        self.assertNotIn("Sign replies", self.system_for())

    def test_corrupt_rules_file_does_not_break_answering(self):
        with open(self.rules, "w", encoding="utf-8") as f:
            f.write("{not json")
        self.assertEqual(self.system_for(), config.SYSTEM)


class TestStreamCleanup(BrainCase):
    def test_closing_the_stream_early_closes_the_backend_generator(self):
        gen = self.brain.respond_stream(_user("hello"))
        self.assertEqual(next(gen), "p0 ")
        self.assertFalse(self.llm.closed)
        gen.close()
        self.assertTrue(self.llm.closed)

    def test_a_consumer_that_stops_after_a_few_pieces_closes_the_backend_generator(self):
        gen = self.brain.respond_stream(_user("hello"))
        for _ in range(3):
            next(gen)
        gen.close()
        self.assertTrue(self.llm.closed)

    def test_a_fully_consumed_stream_is_remembered(self):
        def short(messages, system=None, temperature=0.7, model=None):
            yield "a "
            yield "b"
        self.llm.chat_stream = short
        self.assertEqual("".join(self.brain.respond_stream(_user("hello"))), "a b")
        self.assertEqual([r for r, _t, _i in self.saved()], ["user", "assistant"])


if __name__ == "__main__":
    unittest.main()
