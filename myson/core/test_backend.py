"""Tests for core/backend.py extras(): which optional keyword arguments a client really takes.

Fakes only: no backend is built and no model is loaded.

Run:  python -m unittest myson.core.test_backend -v
"""
from __future__ import annotations

import functools
import inspect
import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from myson.core import backend
from myson.core.backend import extras

WANT = dict(max_tokens=64, think=True)


class Plain:
    """A client whose chat() names the optional arguments."""
    def chat(self, messages, system=None, max_tokens=None, think=False):
        return {"role": "assistant", "content": "ok"}


class Fixed:
    """A client with a fixed signature and none of the optional arguments."""
    def chat(self, messages, system=None):
        return {"role": "assistant", "content": "ok"}


class OnlyMaxTokens:
    def chat(self, messages, max_tokens=None):
        return {}


class Kw:
    """chat() itself takes **kwargs."""
    def chat(self, messages, **kw):
        return {}


class ExtrasBasicTests(unittest.TestCase):
    def test_plain_method_with_max_tokens_and_think(self):
        self.assertEqual(extras(Plain(), **WANT), {"max_tokens": 64, "think": True})

    def test_only_what_the_signature_names_is_passed(self):
        self.assertEqual(extras(OnlyMaxTokens(), **WANT), {"max_tokens": 64})

    def test_unknown_wanted_argument_is_dropped(self):
        self.assertEqual(extras(Plain(), max_tokens=5, deadline=9), {"max_tokens": 5})

    def test_fixed_signature_without_them_gets_nothing(self):
        self.assertEqual(extras(Fixed(), **WANT), {})

    def test_none_values_are_dropped(self):
        self.assertEqual(extras(Plain(), max_tokens=None, think=True), {"think": True})
        self.assertEqual(extras(Plain(), max_tokens=None, think=None), {})
        self.assertEqual(extras(Kw(), max_tokens=None, think=False), {"think": False})

    def test_falsey_values_that_are_not_none_are_kept(self):
        self.assertEqual(extras(Plain(), max_tokens=0, think=False),
                         {"max_tokens": 0, "think": False})

    def test_nothing_wanted(self):
        self.assertEqual(extras(Plain()), {})
        self.assertEqual(extras(Kw()), {})

    def test_chat_taking_kwargs_gets_everything(self):
        self.assertEqual(extras(Kw(), **WANT), WANT)

    def test_result_is_a_fresh_dict(self):
        a = extras(Kw(), **WANT)
        a["x"] = 1
        self.assertEqual(extras(Kw(), **WANT), WANT)

    def test_no_chat_and_no_ask(self):
        self.assertEqual(extras(object(), **WANT), {})
        self.assertEqual(extras(None, **WANT), {})

    def test_positional_only_and_keyword_only_names(self):
        class K:
            def chat(self, messages, *, max_tokens=None, think=False):
                return {}
        self.assertEqual(extras(K(), **WANT), {"max_tokens": 64, "think": True})


class ExtrasAskTests(unittest.TestCase):
    def test_client_with_only_ask_taking_kwargs(self):
        class A:
            def ask(self, prompt, **kw):
                return ""
        self.assertEqual(extras(A(), **WANT), WANT)

    def test_client_with_only_ask_named_arguments(self):
        class A:
            def ask(self, prompt, system=None, max_tokens=None):
                return ""
        self.assertEqual(extras(A(), **WANT), {"max_tokens": 64})

    def test_client_with_only_ask_and_a_fixed_signature(self):
        class A:
            def ask(self, prompt):
                return ""
        self.assertEqual(extras(A(), **WANT), {})

    def test_chat_is_preferred_over_ask(self):
        class Both:
            def chat(self, messages, max_tokens=None):
                return {}

            def ask(self, prompt, **kw):
                return ""
        self.assertEqual(extras(Both(), **WANT), {"max_tokens": 64})

    def test_fixed_chat_is_not_rescued_by_a_permissive_ask(self):
        class Both:
            def chat(self, messages):
                return {}

            def ask(self, prompt, **kw):
                return ""
        self.assertEqual(extras(Both(), **WANT), {})

    def test_ask_wrapper_on_the_instance_sees_through_to_the_class_method(self):
        class A:
            def ask(self, prompt, max_tokens=None):
                return ""
        a = A()
        inner = a.ask
        a.ask = lambda *args, **kw: inner(*args, **kw)
        self.assertEqual(extras(a, **WANT), {"max_tokens": 64})


class WrapperTests(unittest.TestCase):
    def test_kwargs_wrapper_on_the_instance_sees_through_to_the_class_method(self):
        # A meter put on the instance used to hide max_tokens: judging by the wrapper's
        # (*args, **kw) signature alone, extras() returned {} and the cap was silently lost.
        llm = Plain()
        real = llm.chat
        calls = []

        def meter(*args, **kw):
            calls.append(kw)
            return real(*args, **kw)

        llm.chat = meter
        self.assertEqual(extras(llm, **WANT), {"max_tokens": 64, "think": True})
        llm.chat([{"role": "user", "content": "hi"}], **extras(llm, **WANT))
        self.assertEqual(calls, [{"max_tokens": 64, "think": True}])

    def test_wrapper_with_messages_and_kwargs_signature(self):
        llm = Plain()
        real = llm.chat

        def meter(messages, **kw):
            return real(messages, **kw)

        llm.chat = meter
        self.assertEqual(extras(llm, **WANT), {"max_tokens": 64, "think": True})

    def test_wrapper_in_front_of_a_method_that_lacks_the_argument(self):
        llm = Fixed()
        real = llm.chat
        llm.chat = lambda *a, **kw: real(*a, **kw)
        self.assertEqual(extras(llm, **WANT), {})

    def test_wrapper_in_front_of_a_partly_capable_method(self):
        llm = OnlyMaxTokens()
        real = llm.chat
        llm.chat = lambda *a, **kw: real(*a, **kw)
        self.assertEqual(extras(llm, **WANT), {"max_tokens": 64})

    def test_wrapper_in_front_of_a_method_that_takes_kwargs(self):
        llm = Kw()
        real = llm.chat
        llm.chat = lambda *a, **kw: real(*a, **kw)
        self.assertEqual(extras(llm, **WANT), WANT)

    def test_wrapper_with_a_fixed_signature_of_its_own_is_taken_at_its_word(self):
        llm = Plain()
        real = llm.chat

        def narrow(messages, max_tokens=None):
            return real(messages, max_tokens=max_tokens)

        llm.chat = narrow
        self.assertEqual(extras(llm, **WANT), {"max_tokens": 64})

    def test_functools_wraps_wrapper(self):
        llm = Plain()
        real = llm.chat

        @functools.wraps(real)
        def meter(*args, **kw):
            return real(*args, **kw)

        llm.chat = meter
        self.assertEqual(extras(llm, **WANT), {"max_tokens": 64, "think": True})

    def test_functools_wraps_wrapper_over_a_fixed_method(self):
        llm = Fixed()
        real = llm.chat

        @functools.wraps(real)
        def meter(*args, **kw):
            return real(*args, **kw)

        llm.chat = meter
        self.assertEqual(extras(llm, **WANT), {})

    def test_decorated_class_method_with_wraps(self):
        def metered(f):
            @functools.wraps(f)
            def inner(self, *a, **kw):
                return f(self, *a, **kw)
            return inner

        class C:
            @metered
            def chat(self, messages, max_tokens=None):
                return {}
        self.assertEqual(extras(C(), **WANT), {"max_tokens": 64})

    def test_undecorated_kwargs_decorator_on_the_class_is_taken_as_kwargs(self):
        def metered(f):
            def inner(self, *a, **kw):
                return f(self, *a, **kw)
            return inner

        class C:
            @metered
            def chat(self, messages, max_tokens=None):
                return {}
        # the class's own method really is (self, *a, **kw): nothing to look through to
        self.assertEqual(extras(C(), **WANT), WANT)

    def test_subclass_inherits_the_real_method_under_an_instance_wrapper(self):
        class Child(Plain):
            pass
        llm = Child()
        real = llm.chat
        llm.chat = lambda *a, **kw: real(*a, **kw)
        self.assertEqual(extras(llm, **WANT), {"max_tokens": 64, "think": True})

    def test_wrapper_stacked_twice(self):
        llm = Plain()
        real = llm.chat
        first = lambda *a, **kw: real(*a, **kw)          # noqa: E731
        llm.chat = lambda *a, **kw: first(*a, **kw)      # noqa: E731
        self.assertEqual(extras(llm, **WANT), {"max_tokens": 64, "think": True})

    def test_instance_wrapper_over_a_staticmethod_style_callable_attribute(self):
        # a client with no chat() on its class at all, only an instance attribute: judged on
        # its own signature
        class Bare:
            pass
        b = Bare()
        b.chat = lambda messages, max_tokens=None: {}
        self.assertEqual(extras(b, **WANT), {"max_tokens": 64})
        b.chat = lambda *a, **kw: {}
        self.assertEqual(extras(b, **WANT), WANT)


class MockTests(unittest.TestCase):
    def test_mock_accepts_everything(self):
        self.assertEqual(extras(mock.Mock(), **WANT), WANT)

    def test_magicmock_accepts_everything(self):
        self.assertEqual(extras(mock.MagicMock(), **WANT), WANT)

    def test_mock_with_chat_return_value_configured(self):
        m = mock.Mock()
        m.chat.return_value = {"content": "x"}
        self.assertEqual(extras(m, **WANT), WANT)

    def test_mock_with_autospec_follows_the_class(self):
        m = mock.create_autospec(Fixed, instance=True)
        self.assertEqual(extras(m, **WANT), {})
        m = mock.create_autospec(Plain, instance=True)
        self.assertEqual(extras(m, **WANT), {"max_tokens": 64, "think": True})

    def test_mock_none_values_still_dropped(self):
        self.assertEqual(extras(mock.Mock(), max_tokens=None, think=True), {"think": True})


class UnknownSignatureTests(unittest.TestCase):
    def test_uninspectable_chat_gets_nothing(self):
        llm = Plain()
        with mock.patch.object(backend.inspect, "signature", side_effect=ValueError("no sig")):
            self.assertEqual(extras(llm, **WANT), {})

    def test_uninspectable_with_type_error(self):
        llm = Plain()
        with mock.patch.object(backend.inspect, "signature", side_effect=TypeError("no sig")):
            self.assertEqual(extras(llm, **WANT), {})

    def test_nothing_wanted_never_inspects(self):
        with mock.patch.object(backend.inspect, "signature",
                               side_effect=AssertionError("must not look")):
            self.assertEqual(extras(Plain()), {})
            self.assertEqual(extras(Plain(), max_tokens=None), {})

    def test_non_callable_chat_attribute(self):
        class Odd:
            chat = 5
        self.assertEqual(extras(Odd(), **WANT), {})


class RealSignatureTests(unittest.TestCase):
    """The backends the brain really builds take what the brain asks for (read from source, no
    model is loaded)."""

    def _chat_params(self, cls):
        return set(inspect.signature(cls.chat).parameters)

    def test_gguf_backend_takes_max_tokens_and_think(self):
        from myson.core.gguf_llm import GGUFLLM
        self.assertTrue({"max_tokens", "think"} <= self._chat_params(GGUFLLM))
        llm = GGUFLLM.__new__(GGUFLLM)          # no __init__: nothing is loaded
        got = extras(llm, **WANT)
        self.assertEqual(got, WANT)

    def test_gguf_backend_under_a_meter_wrapper(self):
        from myson.core.gguf_llm import GGUFLLM
        llm = GGUFLLM.__new__(GGUFLLM)
        llm.chat = lambda *a, **kw: None
        self.assertEqual(extras(llm, **WANT), WANT)


if __name__ == "__main__":
    unittest.main()
