"""Regression tests for the fixes made to myson/reasoning/recursive.py (and the
``extras`` helper in core/backend.py that it relies on).

Offline and fast: the model is a fake, and time is a fake clock that the fake model
advances by fixed amounts, so the budget tests need no sleeping and cannot be flaky.
Nothing here loads weights or touches the network.

Run:  python -m unittest myson.reasoning.test_recursion_fixes -v
"""

import os
import tempfile
import shutil
import time as _real_time
import unittest

_SCRATCH = tempfile.mkdtemp(prefix="myson_recfix_")
os.environ.setdefault("MYSON_MEMORY_DIR", os.path.join(_SCRATCH, "mem"))
os.environ.setdefault("MYSON_SANDBOX_DIR", os.path.join(_SCRATCH, "sandbox"))

from myson.reasoning import recursive as rec          # noqa: E402
from myson.core import backend as backend_mod        # noqa: E402


def tearDownModule():
    shutil.rmtree(_SCRATCH, ignore_errors=True)


# ======================================================================================
# Test doubles
# ======================================================================================

class FakeClock:
    """Stands in for the ``time`` module inside recursive.py. ``monotonic`` returns a
    number the fake model moves forward; every other attribute is the real one."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def __getattr__(self, name):
        return getattr(_real_time, name)


def kind_of(prompt: str) -> str:
    for kind, tag in (("judge", rec.TAG_JUDGE), ("done", rec.TAG_DONE),
                      ("final", rec.TAG_FINAL), ("next", rec.TAG_NEXT)):
        if tag in prompt:
            return kind
    return "other"


class FakeLLM:
    """A scriptable model. ``ask`` and ``chat`` both go through ``_respond``.

    costs      seconds of fake time each kind of call takes (needs ``clock``)
    drafts     the replies to the answer-draft calls, in order (the last one repeats)
    cut_drafts which draft indexes come back with ``cut_off`` set (chat() only)
    fail       kinds whose call raises
    """

    def __init__(self, clock=None, costs=None, drafts=None, cut_drafts=(),
                 fail=(), num_ctx=None, judge_reply="0.5 0.5 0.5 0.5",
                 done_reply="NO"):
        self.clock = clock
        self.costs = costs or {}
        self.drafts = list(drafts or ["The answer is 42."])
        self.cut_drafts = set(cut_drafts)
        self.fail = set(fail)
        self.judge_reply = judge_reply
        self.done_reply = done_reply
        if num_ctx is not None:
            self.num_ctx = num_ctx
        self.calls = []              # (kind, prompt, system, max_tokens)
        self._n_step = 0
        self._n_draft = 0

    def _respond(self, prompt, system, temperature, max_tokens):
        kind = kind_of(prompt)
        self.calls.append((kind, prompt, system, max_tokens))
        if self.clock is not None:
            self.clock.now += self.costs.get(kind, 0.0)
        if kind in self.fail:
            raise RuntimeError(f"fake {kind} failure")
        cut = False
        if kind == "judge":
            text = self.judge_reply
        elif kind == "done":
            text = self.done_reply
        elif kind == "final":
            i = self._n_draft
            self._n_draft += 1
            text = self.drafts[min(i, len(self.drafts) - 1)]
            cut = i in self.cut_drafts
        elif kind == "next":
            self._n_step += 1
            text = f"step number {self._n_step} adds a distinct fact about topic{self._n_step}"
        else:
            text = ""
        return text, cut

    def ask(self, prompt, system="", temperature=0.0, max_tokens=None):
        return self._respond(prompt, system, temperature, max_tokens)[0]

    def chat(self, messages, system="", temperature=0.7, max_tokens=None):
        text, cut = self._respond(messages[-1]["content"], system, temperature, max_tokens)
        msg = {"role": "assistant", "content": text}
        if cut:
            msg["cut_off"] = True
        return msg

    def kinds(self):
        return [c[0] for c in self.calls]


def wrap_with_kwargs(llm):
    """Put a pass-through ``**kwargs`` wrapper on the instance, the way a meter or a
    logger does. Its own signature names nothing but ``*a, **kw``."""
    orig_ask, orig_chat = llm.ask, llm.chat

    def ask(*a, **kw):
        return orig_ask(*a, **kw)

    def chat(*a, **kw):
        return orig_chat(*a, **kw)

    llm.ask, llm.chat = ask, chat
    return llm


MSG = [{"role": "user", "content": "What is the meaning of life?"}]


def run_trace(llm, messages=MSG, **opts):
    base = dict(max_steps=2, inner_steps=1, n_candidates=2, tau=0.0,
                use_judge=False, use_done_check=False)
    base.update(opts)
    return rec.reason_trace(messages, llm=llm, **base)


# ======================================================================================
# Text helpers
# ======================================================================================

class TestUntag(unittest.TestCase):
    def test_plain_tag_removed(self):
        self.assertEqual(rec._untag("[[MYSON:FINAL_ANSWER]]\nSeven."), "Seven.")

    def test_bold_tag_removed(self):
        self.assertEqual(rec._untag("**[[MYSON:FINAL_ANSWER]]** Seven."), "Seven.")
        self.assertEqual(rec._untag("**[[MYSON:NEXT_STEP]]:** add them"), "add them")

    def test_lower_case_tag_removed(self):
        self.assertEqual(rec._untag("[[myson:final_answer]] Seven."), "Seven.")

    def test_spaces_inside_brackets(self):
        self.assertEqual(rec._untag("[[ MYSON : FINAL_ANSWER ]] Seven."), "Seven.")

    def test_bare_tag_without_brackets(self):
        self.assertEqual(rec._untag("MYSON:FINAL_ANSWER\nSeven."), "Seven.")
        self.assertEqual(rec._untag("MYSON:NEXT_STEP: add them"), "add them")

    def test_mid_line_tag_keeps_one_space(self):
        out = rec._untag("Result [[MYSON:FINAL_ANSWER]] seven")
        self.assertEqual(out, "Result seven")

    def test_ordinary_markup_untouched(self):
        text = "See [[Python (language)]] and **bold text** for MYSON the project."
        self.assertEqual(rec._untag(text), text)

    def test_empty_and_none(self):
        self.assertEqual(rec._untag(""), "")
        self.assertEqual(rec._untag(None), "")


class TestIsYes(unittest.TestCase):
    def test_yes_forms(self):
        for reply in ("YES", "yes", "Answer: YES", "**Yes.**", "Yes, it is complete.",
                      "[[MYSON:DONE_CHECK]] YES", "[[MYSON:DONE_CHECK]]\nYes",
                      "thought\nYES", "  \n YES"):
            with self.subTest(reply=reply):
                self.assertTrue(rec._is_yes(reply))

    def test_no_forms(self):
        for reply in ("NO", "no", "NO, but it is close", "Answer: NO", "**No.**",
                      "[[MYSON:DONE_CHECK]] NO", "thought\nNO",
                      "", None, "maybe", "yesterday"):
            with self.subTest(reply=reply):
                self.assertFalse(rec._is_yes(reply))


class TestParseScores(unittest.TestCase):
    def test_compact(self):
        self.assertEqual(rec._parse_scores("0.8 0.3 0.6 0.1", 4),
                         {0: 0.8, 1: 0.3, 2: 0.6, 3: 0.1})

    def test_compact_with_integers_and_noise(self):
        self.assertEqual(rec._parse_scores("Scores: 1 0 0.5", 3), {0: 1.0, 1: 0.0, 2: 0.5})

    def test_numbered_pairs(self):
        self.assertEqual(rec._parse_scores("0: 0.8, 1: 0.3, 2: 0.6", 3),
                         {0: 0.8, 1: 0.3, 2: 0.6})

    def test_old_json_list_of_dicts(self):
        raw = '[{"i": 0, "score": 0.8}, {"i": 1, "score": 0.3}]'
        self.assertEqual(rec._parse_scores(raw, 2), {0: 0.8, 1: 0.3})

    def test_old_json_fenced_and_clamped(self):
        raw = '```json\n[{"i": 0, "score": 1.5}, {"i": 1, "score": -2}]\n```'
        self.assertEqual(rec._parse_scores(raw, 2), {0: 1.0, 1: 0.0})

    def test_bare_json_list(self):
        self.assertEqual(rec._parse_scores("[0.9, 0.2, 0.4]", 3), {0: 0.9, 1: 0.2, 2: 0.4})

    def test_wrong_count_is_none(self):
        self.assertIsNone(rec._parse_scores("0.8 0.3", 4))
        self.assertIsNone(rec._parse_scores("0.8 0.3 0.5 0.1 0.2", 4))

    def test_empty_and_junk_is_none(self):
        self.assertIsNone(rec._parse_scores("", 3))
        self.assertIsNone(rec._parse_scores(None, 3))
        self.assertIsNone(rec._parse_scores("no idea, sorry", 3))


# ======================================================================================
# The run
# ======================================================================================

class TestJudgeFailure(unittest.TestCase):
    def test_judge_that_raises_falls_back_and_run_completes(self):
        llm = FakeLLM(fail={"judge"}, drafts=["Forty-two.", "It is 42."])
        trace = run_trace(llm, use_judge=True)
        self.assertEqual(trace.answer, "It is 42.")
        self.assertIn("judge", llm.kinds())              # it was tried
        self.assertGreaterEqual(len([s for s in trace.steps if s.kind != "backtrack"]), 1)

    def test_garbled_judge_reply_falls_back(self):
        llm = FakeLLM(judge_reply="I cannot score these.")
        trace = run_trace(llm, use_judge=True)
        self.assertTrue(trace.answer)

    def test_done_check_that_raises_means_not_done(self):
        llm = FakeLLM(fail={"done"}, drafts=["a", "b different"])
        trace = run_trace(llm, use_done_check=True)
        self.assertEqual(trace.passes, 2)               # carried on instead of crashing


class TestTimeBudget(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self._saved = rec.time
        rec.time = self.clock

    def tearDown(self):
        rec.time = self._saved

    def test_judge_not_called_once_out_of_time(self):
        # wall 10 s keeps back 3 s for the draft; 4 candidates at 2 s use 8 s, so by
        # the time they are graded the usable budget (7 s) is gone.
        llm = FakeLLM(self.clock, costs={"next": 2.0, "judge": 1.0, "final": 1.0})
        rec.reason_trace(MSG, llm=llm, wall_seconds=10, max_steps=4, inner_steps=1,
                         n_candidates=4, tau=0.0, use_judge=True, use_done_check=False)
        self.assertEqual(llm.kinds().count("judge"), 0)
        self.assertGreater(llm.kinds().count("final"), 0)       # still answered

    def test_judge_is_called_when_there_is_time(self):
        # the control for the test above: the same run without a budget does grade
        llm = FakeLLM(self.clock, costs={"next": 2.0, "judge": 1.0, "final": 1.0})
        rec.reason_trace(MSG, llm=llm, wall_seconds=None, max_steps=2, inner_steps=1,
                         n_candidates=4, tau=0.0, use_judge=True, use_done_check=False)
        self.assertGreater(llm.kinds().count("judge"), 0)

    def test_run_ends_within_the_budget(self):
        # steps 1 s, drafts 4 s, budget 10 s. Without a reserve for the draft the second
        # pass starts at 8 s, samples, and drafts again: it finishes at 14 s.
        llm = FakeLLM(self.clock, costs={"next": 1.0, "final": 4.0})
        t0 = self.clock.now
        trace = rec.reason_trace(MSG, llm=llm, wall_seconds=10, max_steps=16,
                                 inner_steps=2, n_candidates=2, tau=0.0,
                                 use_judge=False, use_done_check=False)
        elapsed = self.clock.now - t0
        self.assertLessEqual(elapsed, 10.0)
        self.assertEqual(trace.halt_reason, "time")
        self.assertTrue(trace.answer)

    def test_reserve_adapts_to_a_slow_draft(self):
        # a draft that takes 6 s of a 10 s budget must stop the loop earlier still
        llm = FakeLLM(self.clock, costs={"next": 0.5, "final": 6.0})
        t0 = self.clock.now
        rec.reason_trace(MSG, llm=llm, wall_seconds=10, max_steps=16, inner_steps=1,
                         n_candidates=2, tau=0.0, use_judge=False, use_done_check=False)
        self.assertLessEqual(self.clock.now - t0, 10.0)

    def test_no_budget_runs_all_passes(self):
        llm = FakeLLM(self.clock, costs={"next": 5.0, "final": 5.0},
                      drafts=["alpha one", "bravo two", "charlie three"])
        trace = run_trace(llm, max_steps=3)
        self.assertEqual(trace.passes, 3)


class TestCutOff(unittest.TestCase):
    def test_cut_off_true_when_final_draft_is_cut(self):
        llm = FakeLLM(drafts=["first draft", "second, longer dr"], cut_drafts={1})
        trace = run_trace(llm)
        self.assertTrue(trace.cut_off)
        self.assertEqual(trace.answer, "second, longer dr")

    def test_cut_off_false_when_only_an_earlier_draft_was_cut(self):
        llm = FakeLLM(drafts=["first dr", "second, complete answer"], cut_drafts={0})
        trace = run_trace(llm)
        self.assertFalse(trace.cut_off)

    def test_cut_off_default_false(self):
        trace = run_trace(FakeLLM())
        self.assertFalse(trace.cut_off)

    def test_cut_off_survives_self_consistency(self):
        llm = FakeLLM(drafts=["same answer"], cut_drafts={0, 1, 2, 3, 4, 5})
        trace = run_trace(llm, max_steps=1, self_consistency=3)
        self.assertTrue(trace.cut_off)


class TestFitToWindow(unittest.TestCase):
    def test_long_question_is_fitted_to_num_ctx(self):
        n_ctx = 2048
        question = "START-OF-QUESTION " + ("lorem ipsum " * 2500) + " END-OF-QUESTION"
        self.assertGreater(len(question), 30000)
        llm = FakeLLM(num_ctx=n_ctx, drafts=["fine"])
        run_trace(llm, [{"role": "user", "content": question}],
                  max_steps=2, inner_steps=2, n_candidates=4, system="You are a test.")
        self.assertTrue(llm.calls)
        # What is left of the window after the reply allowance, at ~3.5 characters/token.
        allowed = int((n_ctx - 256) * 3.5)
        worst = max(len(p) + len(s or "") for _k, p, s, _m in llm.calls)
        self.assertLessEqual(worst, allowed)
        # the question keeps both its start and its end, with a marker between
        first = next(p for k, p, _s, _m in llm.calls if k == "next")
        self.assertIn("START-OF-QUESTION", first)
        self.assertIn("END-OF-QUESTION", first)
        self.assertIn("elided", first)

    def test_old_conversation_is_dropped_before_the_new_question(self):
        history = [{"role": "user" if i % 2 == 0 else "assistant",
                    "content": f"turn {i} " + "blah " * 20} for i in range(40)]
        msgs = history + [{"role": "user", "content": "FINAL QUESTION HERE"}]
        llm = FakeLLM(num_ctx=2048)
        run_trace(llm, msgs, system="You are a test.")
        worst = max(len(p) + len(s or "") for _k, p, s, _m in llm.calls)
        self.assertLessEqual(worst, int((2048 - 256) * 3.5))
        self.assertTrue(all("FINAL QUESTION HERE" in p for _k, p, _s, _m in llm.calls))
        first = next(p for k, p, _s, _m in llm.calls if k == "next")
        self.assertIn("turn 39", first)                 # newest kept
        self.assertNotIn("turn 0 ", first)              # oldest dropped

    def test_short_question_is_not_touched(self):
        llm = FakeLLM(num_ctx=2048)
        run_trace(llm, [{"role": "user", "content": "short question"}])
        first = next(p for k, p, _s, _m in llm.calls if k == "next")
        self.assertIn("short question", first)
        self.assertNotIn("elided", first.split("REASONING SO FAR")[0])

    def test_no_num_ctx_means_no_cutting(self):
        question = "x" * 30000
        llm = FakeLLM()                                 # no num_ctx attribute at all
        run_trace(llm, [{"role": "user", "content": question}])
        first = next(p for k, p, _s, _m in llm.calls if k == "next")
        self.assertIn(question, first)


class TestSystemOverride(unittest.TestCase):
    def test_reused_reasoner_forgets_a_previous_override(self):
        llm = FakeLLM()
        r = rec.make_reasoner(llm=llm, max_steps=1, inner_steps=1, n_candidates=1, tau=0.0,
                              use_judge=False, use_done_check=False, system="BASE PERSONA")
        r.run([{"role": "system", "content": "OVERRIDE PERSONA"},
               {"role": "user", "content": "first question"}])
        used_first = {c[2] for c in llm.calls}
        self.assertEqual(used_first, {"OVERRIDE PERSONA"})

        llm.calls.clear()
        r.run([{"role": "user", "content": "second question"}])
        used_second = {c[2] for c in llm.calls}
        self.assertEqual(used_second, {"BASE PERSONA"})
        self.assertEqual(r.base_system, "BASE PERSONA")


class TestKwargsWrapper(unittest.TestCase):
    def test_extras_looks_through_a_kwargs_wrapper(self):
        llm = wrap_with_kwargs(FakeLLM())
        self.assertEqual(backend_mod.extras(llm, max_tokens=8), {"max_tokens": 8})

    def test_extras_still_drops_what_the_client_lacks(self):
        class Plain:
            def ask(self, prompt, system="", temperature=0.0):
                return ""
        self.assertEqual(backend_mod.extras(Plain(), max_tokens=8, cut=True), {})

    def test_extras_drops_none_values(self):
        self.assertEqual(backend_mod.extras(FakeLLM(), max_tokens=None), {})

    def test_wrapped_client_still_gets_max_tokens_for_step_grade_done(self):
        self.assertIs(rec._extras, backend_mod.extras)
        llm = wrap_with_kwargs(FakeLLM(done_reply="NO"))
        rec.reason_trace(MSG, llm=llm, max_steps=2, inner_steps=1, n_candidates=2,
                         tau=0.0, use_judge=True, use_done_check=True)
        seen = {}
        for kind, _p, _s, max_tokens in llm.calls:
            seen.setdefault(kind, []).append(max_tokens)
        for kind in ("next", "judge", "done"):
            with self.subTest(kind=kind):
                self.assertIn(kind, seen)
                self.assertTrue(all(isinstance(m, int) and m > 0 for m in seen[kind]),
                                f"{kind} calls lost max_tokens: {seen[kind]}")


if __name__ == "__main__":
    unittest.main()



class TestIsYesNegation(unittest.TestCase):
    def test_a_negated_yes_reads_as_no(self):
        for reply in ("I cannot say yes.", "Not yet; YES once fixed", "I can't say yes"):
            self.assertFalse(rec._is_yes(reply), reply)

    def test_plain_verdicts(self):
        for reply, want in (("YES", True), ("Yes.", True), ("Answer: YES", True),
                            ("**YES**", True), ("NO", False), ("No, it is incomplete", False),
                            ("yesterday", False), ("", False)):
            self.assertEqual(rec._is_yes(reply), want, reply)
