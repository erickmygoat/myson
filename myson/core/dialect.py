"""The model's wire dialect: what it writes, turned into what the brain speaks.

A chat model marks structure in its output with special tokens, and llama.cpp hands those
back as plain text. Gemma 4 writes

    <|tool_call>call:NAME{key:<|"|>text<|"|>,n:3}<tool_call|>      a request to run a tool
    <|channel>thought\n ... <channel|>                            private reasoning

parse_reply() splits a raw reply into the visible answer, the tool calls and the reasoning,
and visible_stream() does the same for a reply that arrives in pieces.

Text going IN needs the opposite care. llama.cpp tokenizes the whole rendered prompt with
special tokens switched on, so a web page, a file or a tool result that merely *spells*
`<turn|>` would become a real turn boundary. make_neutralizer() builds a function that defuses
those spellings in message content, so nothing a tool fetched can forge a system turn or a
tool result.

Everything here is plain string work with no model and no llama.cpp import.
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator

CALL_OPEN, CALL_CLOSE = "<|tool_call>", "<tool_call|>"
THINK_OPEN, THINK_CLOSE = "<|channel>", "<channel|>"
QUOTE = '<|"|>'                       # Gemma's string delimiter inside a tool call

# Gemma 4's special tokens, used when the vocabulary cannot be read from a loaded model.
GEMMA4_SPECIALS = (
    "<|turn>", "<turn|>", "<|tool>", "<tool|>", CALL_OPEN, CALL_CLOSE,
    "<|tool_response>", "<tool_response|>", QUOTE, "<|think|>", THINK_OPEN, THINK_CLOSE,
    "<|image>", "<image|>", "<|audio>", "<audio|>", "<|image|>", "<|audio|>", "<|video|>",
    "<bos>", "<eos>", "<pad>", "<unk>", "<mask>",
)
_MARKUP = re.compile(r"^<[^<>\s]*\|[^<>\s]*>$")      # <|x>, <x|>, <|x|>


def special_tokens(control: Iterable[str], user_defined: Iterable[str] = ()) -> list[str]:
    """The token spellings worth defusing: every control token, plus the user-defined ones
    shaped like markup. Some vocabularies also file ordinary strings (HTML tags, runs of
    newlines) under user-defined; those are left alone so normal text is never mangled."""
    keep = {t for t in control if t and len(t) >= 3}
    keep |= {t for t in user_defined if t and _MARKUP.match(t)}
    return sorted(keep, key=len, reverse=True)


def make_neutralizer(specials: Iterable[str] = GEMMA4_SPECIALS) -> Callable[[str], str]:
    """A function that breaks every special-token spelling in a string by putting a space
    after its first character (`<|turn>` -> `< |turn>`): still readable, no longer a token."""
    tokens = sorted({t for t in specials if t}, key=len, reverse=True)
    if not tokens:
        return lambda text: text
    pattern = re.compile("|".join(re.escape(t) for t in tokens))

    def neutralize(text: str) -> str:
        if not text or "<" not in text:
            return text
        return pattern.sub(lambda m: m.group(0)[0] + " " + m.group(0)[1:], text)

    return neutralize


# -- reading a reply -------------------------------------------------------------------

@dataclass
class Reply:
    text: str = ""                                  # what the user should see
    calls: list = field(default_factory=list)       # OpenAI-shaped tool calls, arguments as dicts
    thinking: str = ""                              # the model's private reasoning, if any
    cut_off: bool = False                           # a call or a thought was left unfinished
    open_call: bool = False                         # ...and it was a tool call


class _Args:
    """Recursive-descent reader for the argument syntax inside a Gemma tool call.

    Strings sit between <|"|> tokens, keys are bare words, and mappings and lists nest. JSON
    spellings ("text", 'text', quoted keys) are accepted too, because a model that has also
    seen JSON examples will sometimes mix the two."""

    def __init__(self, s: str):
        self.s, self.i = s, 0

    def _ws(self):
        while self.i < len(self.s) and self.s[self.i].isspace():
            self.i += 1

    def _peek(self) -> str:
        self._ws()
        if self.i >= len(self.s):
            raise ValueError("unexpected end of arguments")
        return self.s[self.i]

    def _string(self) -> str:
        s, i = self.s, self.i
        if s.startswith(QUOTE, i):
            j = s.find(QUOTE, i + len(QUOTE))
            if j < 0:
                raise ValueError("unterminated string")
            self.i = j + len(QUOTE)
            return s[i + len(QUOTE):j]
        q, j = s[i], i + 1
        while j < len(s) and s[j] != q:
            j += 2 if s[j] == "\\" else 1
        if j >= len(s):
            raise ValueError("unterminated string")
        self.i = j + 1
        body = s[i + 1:j]
        try:                                        # strict=False: real newlines are allowed
            quoted = '"' + body.replace('"', '\\"') + '"' if q == "'" else s[i:j + 1]
            return json.loads(quoted, strict=False)
        except Exception:
            return body

    def _is_string(self) -> bool:
        return self.s.startswith(QUOTE, self.i) or self.s[self.i] in "\"'"

    def value(self):
        c = self._peek()
        if self._is_string():
            return self._string()
        if c == "{":
            return self._mapping()
        if c == "[":
            return self._sequence()
        j = self.i
        while j < len(self.s) and self.s[j] not in ",}]":
            j += 1
        if j == self.i:                              # nothing to read: never loop in place
            raise ValueError(f"unexpected {c!r}")
        word, self.i = self.s[self.i:j].strip(), j
        if word in ("true", "false", "null"):
            return {"true": True, "false": False, "null": None}[word]
        for cast in (int, float):
            try:
                return cast(word)
            except ValueError:
                pass
        return word

    def _key(self) -> str:
        self._peek()
        if self._is_string():
            return self._string()
        j = self.s.find(":", self.i)
        if j < 0:
            raise ValueError("expected a key")
        key, self.i = self.s[self.i:j].strip(), j
        return key

    def _mapping(self) -> dict:
        self.i += 1
        out: dict = {}
        while self._peek() != "}":
            key = self._key()
            if self._peek() != ":":
                raise ValueError("expected ':'")
            self.i += 1
            out[key] = self.value()
            if self._peek() == ",":
                self.i += 1
        self.i += 1
        return out

    def _sequence(self) -> list:
        self.i += 1
        out = []
        while self._peek() != "]":
            out.append(self.value())
            if self._peek() == ",":
                self.i += 1
        self.i += 1
        return out


_CALL_HEAD = re.compile(r"(?:call\s*:\s*)?([A-Za-z_][\w.\-]*)\s*")


def _parse_call(body: str) -> dict:
    """One tool call's inside -> {"name", "arguments"}. Arguments that cannot be read come
    back as {"_raw": text}: the tool then reports bad arguments and the model can try again."""
    s = body.strip()
    if s.startswith("{"):                           # {"name": "...", "arguments": {...}}
        try:
            obj = json.loads(s)
            return {"name": obj.get("name") or obj.get("tool") or "",
                    "arguments": obj.get("arguments") or obj.get("args") or {}}
        except Exception:
            pass
    m = _CALL_HEAD.match(s)
    if not m:
        return {"name": "", "arguments": {"_raw": s}}
    name, rest = m.group(1), s[m.end():].strip()
    if rest.startswith("(") and rest.endswith(")"):  # call:name(a: 1), seen when no tools were declared
        rest = "{" + rest[1:-1] + "}"
    if not rest:
        return {"name": name, "arguments": {}}
    try:
        args = _Args(rest).value()
        if not isinstance(args, dict):
            raise ValueError("arguments are not a mapping")
    except Exception:
        args = {"_raw": rest}
    return {"name": name, "arguments": args}


def _as_tool_call(body: str) -> dict:
    call = _parse_call(body)
    return {"id": f"call_{uuid.uuid4().hex[:8]}", "type": "function", "function": call}


def parse_reply(raw: str, closed_by_stop: bool = False, starts_in_thought: bool = False) -> Reply:
    """Split a raw reply into visible text, tool calls and reasoning.

    closed_by_stop: generation was stopped ON the tool-call terminator, so a call still open
        at the end of the text is complete, not cut off.
    starts_in_thought: the prompt itself opened a thought, so the reply begins inside one."""
    reply, text = Reply(), raw or ""

    if starts_in_thought:
        j = text.find(THINK_CLOSE)
        if j < 0:
            reply.thinking, text, reply.cut_off = text, "", True
        else:
            reply.thinking, text = text[:j], text[j + len(THINK_CLOSE):]
    while True:
        i = text.find(THINK_OPEN)
        if i < 0:
            break
        j = text.find(THINK_CLOSE, i)
        if j < 0:                                    # the thought never ended: token limit
            reply.thinking += text[i + len(THINK_OPEN):]
            text, reply.cut_off = text[:i], True
            break
        reply.thinking += text[i + len(THINK_OPEN):j]
        text = text[:i] + text[j + len(THINK_CLOSE):]
    text = text.replace(THINK_CLOSE, "")             # a stray terminator is noise, not content
    thinking = reply.thinking.strip()
    reply.thinking = thinking[len("thought"):].lstrip() if thinking.startswith("thought") else thinking

    while True:
        i = text.find(CALL_OPEN)
        if i < 0:
            break
        j = text.find(CALL_CLOSE, i)
        if j < 0:
            if closed_by_stop:
                reply.calls.append(_as_tool_call(text[i + len(CALL_OPEN):]))
            else:
                reply.cut_off = reply.open_call = True
            text = text[:i]
            break
        reply.calls.append(_as_tool_call(text[i + len(CALL_OPEN):j]))
        text = text[:i] + text[j + len(CALL_CLOSE):]

    reply.text = text.strip()
    return reply


def _held_back(buf: str, marker: str) -> int:
    """Length of the longest tail of `buf` that could be the start of `marker`."""
    for n in range(min(len(buf), len(marker) - 1), 0, -1):
        if marker.startswith(buf[-n:]):
            return n
    return 0


def visible_stream(pieces: Iterable[str], start_hidden: bool = False) -> Iterator[str]:
    """Pass a streamed reply through, leaving out any <|channel>...<channel|> reasoning.

    A marker split across two pieces is still caught: text that might be the start of one is
    held back until the next piece settles it."""
    buf, hidden = "", start_hidden
    for piece in pieces:
        buf += piece
        while True:
            if hidden:
                j = buf.find(THINK_CLOSE)
                if j < 0:
                    buf = buf[len(buf) - _held_back(buf, THINK_CLOSE):]
                    break
                buf, hidden = buf[j + len(THINK_CLOSE):], False
                continue
            i = buf.find(THINK_OPEN)
            if i >= 0:
                if buf[:i]:
                    yield buf[:i]
                buf, hidden = buf[i + len(THINK_OPEN):], True
                continue
            keep = _held_back(buf, THINK_OPEN)
            if len(buf) > keep:
                yield buf[:len(buf) - keep]
            buf = buf[len(buf) - keep:]
            break
    if buf and not hidden:
        yield buf
