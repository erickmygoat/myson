"""Regression tests for myson/memory/memory.py.

Hermetic: no model, no network. Every test works in its own temp folder.

Run:  python -m unittest myson.memory.test_memory -v      (from the repo root)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))          # repo root (holds the myson/ package)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from myson.memory.memory import Memory

DOG = "My dog's name is Biscuit and he loves chasing tennis balls in the park"
FILLER = [
    "The quarterly invoice for the printer cartridges was paid on Tuesday",
    "Remember to renew the passport before the trip to Lisbon in March",
    "Grandmother bakes sourdough bread every Sunday morning with rosemary",
    "The garage door opener needs a new battery and a firmware update",
]


class MemoryTestCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="myson_memtest_")
        self._mems = []

    def tearDown(self):
        for m in self._mems:
            m.close()
        shutil.rmtree(self.dir, ignore_errors=True)

    def mem(self, directory=None, embed_fn=None):
        m = Memory(directory or self.dir, embed_fn=embed_fn)
        self._mems.append(m)
        return m

    @property
    def epath(self):
        return os.path.join(self.dir, "episodic.jsonl")

    def write_raw(self, data: bytes):
        with open(self.epath, "wb") as f:
            f.write(data)

    @staticmethod
    def line(text, role="user", importance=1.0, t=1000.0):
        return (json.dumps({"t": t, "role": role, "text": text, "importance": importance,
                            "emb": None}) + "\n").encode("utf-8")


class WordFloorTests(MemoryTestCase):
    def test_floor_is_pinned(self):
        self.assertEqual(Memory.MIN_SIM_WORDS, 0.15)
        self.assertEqual(Memory.MIN_SIM_VECTORS, 0.0)

    def test_unrelated_query_recalls_nothing(self):
        m = self.mem()
        for t in [DOG] + FILLER:
            m.save("user", t)
        self.assertEqual(m.recall("quantum chromodynamics lattice gauge"), [])
        self.assertEqual(m.recall_records("quantum chromodynamics lattice gauge"), [])

    def test_stopword_only_query_recalls_nothing(self):
        m = self.mem()
        for t in [DOG] + FILLER:
            m.save("user", t)
        self.assertEqual(m.recall("what is the and of my"), [])

    def test_related_query_recalls_the_record_first(self):
        m = self.mem()
        for t in FILLER + [DOG]:
            m.save("user", t)
        got = m.recall("what is my dog called, Biscuit?")
        self.assertTrue(got)
        self.assertEqual(got[0], DOG)
        rec = m.recall_records("Biscuit the dog")[0]
        self.assertGreaterEqual(rec["sim"], Memory.MIN_SIM_WORDS)

    def test_min_sim_override_lets_weak_matches_through(self):
        m = self.mem()
        m.save("user", DOG)
        q = "tennis printer invoice cartridges passport"      # one word in common
        self.assertEqual(m.recall(q), [])
        self.assertEqual(m.recall(q, min_sim=0.0), [DOG])


class FreshProcessTests(MemoryTestCase):
    SCRIPT = (
        "import json, sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from myson.memory.memory import Memory\n"
        "m = Memory(sys.argv[2])\n"
        "out = {q: [[r['text'], r['sim']] for r in m.recall_records(q, k=5)]\n"
        "       for q in json.loads(sys.argv[3])}\n"
        "m.close()\n"
        "print(json.dumps(out))\n"
    )
    QUERIES = ["what is my dog called", "bread rosemary", "garage battery update",
               "invoice paid Tuesday", "Lisbon trip passport"]

    def _run(self, seed):
        env = dict(os.environ, PYTHONHASHSEED=str(seed))
        r = subprocess.run([sys.executable, "-c", self.SCRIPT, _ROOT, self.dir,
                            json.dumps(self.QUERIES)],
                           capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout.strip().splitlines()[-1])

    def test_same_ranking_in_fresh_processes_with_different_hash_seeds(self):
        m = self.mem()
        corpus = [DOG] + FILLER + [
            "Biscuit also likes the garage and sleeps near the battery charger",
            "Bread and rosemary and tennis: a list of things the dog ignores",
            "The dog barks at the printer; the printer jammed again on Tuesday",
        ]
        for t in corpus:
            m.save("user", t)
        here = {q: [[r["text"], r["sim"]] for r in m.recall_records(q, k=5)]
                for q in self.QUERIES}
        self.assertTrue(any(here.values()))
        for seed in (0, 1, 4242):
            self.assertEqual(self._run(seed), here, f"PYTHONHASHSEED={seed}")


class UnicodeRecallTests(MemoryTestCase):
    def test_accented_record_found_without_accents(self):
        m = self.mem()
        target = "Mon fromage préféré est le Comté"
        for t in [target] + FILLER:
            m.save("user", t)
        self.assertEqual(m.recall("prefere")[:1], [target])
        self.assertEqual(m.recall("comte")[:1], [target])

    def test_unaccented_record_found_with_accents(self):
        m = self.mem()
        target = "Mon fromage prefere est le Comte"
        for t in [target] + FILLER:
            m.save("user", t)
        self.assertEqual(m.recall("préféré")[:1], [target])
        self.assertEqual(m.recall("COMTÉ")[:1], [target])

    def test_accented_both_sides_and_case_insensitive(self):
        m = self.mem()
        target = "Der Schlüssel liegt unter dem Blumentopf"
        for t in [target] + FILLER:
            m.save("user", t)
        self.assertEqual(m.recall("SCHLÜSSEL Blumentopf")[:1], [target])

    def test_cyrillic(self):
        m = self.mem()
        target = "Мою собаку зовут Барсик"
        for t in [target] + FILLER:
            m.save("user", t)
        got = m.recall("Как зовут Барсик")
        self.assertEqual(got[:1], [target])
        # an unrelated Cyrillic query still recalls nothing
        self.assertEqual(m.recall("погода завтра дождь"), [])

    def test_chinese(self):
        m = self.mem()
        target = "我的狗叫小白，它喜欢玩球"
        other = "明天的天气很好，适合去公园散步"
        for t in [target, other] + FILLER:
            m.save("user", t)
        got = m.recall("我的狗叫什么")   # "what is my dog called"
        self.assertEqual(got[:1], [target])
        self.assertEqual(m.recall("量子计算机"), [])

    def test_non_ascii_text_round_trips(self):
        m = self.mem()
        text = "café Барсик 狗叫"
        m.save("user", text)
        self.assertEqual(m.recent(1)[0]["text"], text)


class LongRecordTests(MemoryTestCase):
    def test_fact_in_the_middle_of_a_300_word_record(self):
        m = self.mem()
        words = [f"tok{i}" for i in range(300)]
        fact = "the safe combination is zebrafish seventeen"
        long_text = " ".join(words[:150] + [fact] + words[150:])
        self.assertGreater(len(long_text.split()), 300)
        m.save("user", long_text)
        for t in FILLER:
            m.save("user", t)
        got = m.recall("zebrafish seventeen safe combination")
        self.assertEqual(got[:1], [long_text])


class DamagedLogTests(MemoryTestCase):
    def test_corrupt_line_is_skipped(self):
        self.write_raw(self.line("first record about Biscuit the dog")
                       + b"{this is not json at all\n"
                       + b"\x00\xff\xfe garbage \n"
                       + b"[1, 2, 3]\n"
                       + b"null\n"
                       + b'{"role": "user", "no_text": 1}\n'
                       + self.line("second record about the garage battery"))
        m = self.mem()
        self.assertEqual([r["text"] for r in m.recent(10)],
                         ["second record about the garage battery",
                          "first record about Biscuit the dog"])
        self.assertEqual(m.recall("Biscuit dog"), ["first record about Biscuit the dog"])
        self.assertEqual(m.recall("garage battery"), ["second record about the garage battery"])
        self.assertEqual(m.consolidate()["promoted"], 2)

    def test_half_written_line_then_save_keeps_the_new_record(self):
        self.write_raw(self.line("an intact record about passports")
                       + b'{"t": 1.0, "role": "user", "text": "cut off in the mid')
        m = self.mem()
        m.save("user", "the new record about zebrafish aquariums")
        texts = [r["text"] for r in m.recent(10)]
        self.assertIn("the new record about zebrafish aquariums", texts)
        self.assertIn("an intact record about passports", texts)
        self.assertEqual(m.recall("zebrafish aquariums"),
                         ["the new record about zebrafish aquariums"])
        # and a fresh Memory on the same folder sees the same thing
        m2 = self.mem()
        self.assertEqual(m2.recall("zebrafish aquariums"),
                         ["the new record about zebrafish aquariums"])

    def test_half_written_trailing_line_is_ignored_until_complete(self):
        self.write_raw(self.line("an intact record about passports")
                       + b'{"t": 1.0, "role": "user", "text": "pending')
        m = self.mem()
        self.assertEqual([r["text"] for r in m.recent(10)], ["an intact record about passports"])

    def test_utf8_bom_at_start_of_file(self):
        self.write_raw(b"\xef\xbb\xbf" + self.line("a record about Biscuit the dog")
                       + self.line("a record about the garage battery"))
        m = self.mem()
        self.assertEqual(len(m.recent(10)), 2)
        self.assertEqual(m.recall("Biscuit dog"), ["a record about Biscuit the dog"])
        self.assertEqual(m.consolidate()["promoted"], 2)

    def test_consolidate_with_damage_is_idempotent(self):
        self.write_raw(self.line("keep this fact about lighthouses")
                       + b"not json\n"
                       + self.line("low importance chatter", importance=0.5)
                       + self.line("keep this fact about volcanoes"))
        m = self.mem()
        self.assertEqual(m.consolidate()["promoted"], 2)
        self.assertEqual(m.consolidate()["promoted"], 0)
        self.assertTrue(m.recall_records("volcanoes"))

    def test_empty_and_blank_log(self):
        self.write_raw(b"\n\n   \n")
        m = self.mem()
        self.assertEqual(m.recent(5), [])
        self.assertEqual(m.recall("anything at all"), [])
        self.assertEqual(m.consolidate()["promoted"], 0)


class ConcurrentSaveTests(MemoryTestCase):
    def test_eight_threads_leave_no_corrupt_lines(self):
        per_thread, threads_n = 25, 8
        # long records so an unlocked append would be split across several writes
        pad = " ".join(f"pad{i}" for i in range(2500))
        errors = []

        def work(tid):
            try:
                m = Memory(self.dir)          # its own instance: the lock is per file
                try:
                    for j in range(per_thread):
                        m.save("user", f"thread{tid} message{j} {pad}")
                finally:
                    m.close()
            except Exception as e:          # pragma: no cover - reported below
                errors.append(repr(e))

        ts = [threading.Thread(target=work, args=(i,)) for i in range(threads_n)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(60)
        self.assertEqual(errors, [])
        with open(self.epath, "rb") as f:
            lines = f.read().split(b"\n")
        self.assertEqual(lines[-1], b"")
        lines = lines[:-1]
        self.assertEqual(len(lines), per_thread * threads_n)
        seen = set()
        for ln in lines:
            rec = json.loads(ln.decode("utf-8"))        # raises on a corrupt line
            seen.add(tuple(rec["text"].split(" ", 2)[:2]))
        self.assertEqual(len(seen), per_thread * threads_n)

    def test_threads_sharing_one_instance(self):
        m = self.mem()
        errors = []

        def work(tid):
            try:
                for j in range(20):
                    m.save("user", f"shared thread{tid} message{j} " + "x" * 9000)
            except Exception as e:          # pragma: no cover
                errors.append(repr(e))

        ts = [threading.Thread(target=work, args=(i,)) for i in range(8)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(60)
        self.assertEqual(errors, [])
        with open(self.epath, "rb") as f:
            lines = f.read().splitlines()
        self.assertEqual(len(lines), 160)
        for ln in lines:
            json.loads(ln.decode("utf-8"))


class RecentTests(MemoryTestCase):
    def test_recent_zero_and_negative_are_empty(self):
        m = self.mem()
        for t in [DOG] + FILLER:
            m.save("user", t)
        self.assertEqual(m.recent(0), [])
        self.assertEqual(m.recent(-1), [])
        self.assertEqual(m.recent(-100), [])

    def test_recent_is_newest_first_and_limited(self):
        m = self.mem()
        for t in [DOG] + FILLER:
            m.save("user", t)
        got = m.recent(2)
        self.assertEqual([r["text"] for r in got], [FILLER[-1], FILLER[-2]])
        self.assertNotIn("emb", got[0])
        self.assertEqual(len(m.recent(50)), 5)


class ParseCacheTests(MemoryTestCase):
    def test_picks_up_records_appended_by_another_instance(self):
        a = self.mem()
        a.save("user", DOG)
        self.assertEqual(a.recall("Biscuit"), [DOG])          # primes a's cache
        b = self.mem()
        b.save("user", "the new password hint is zebrafish seventeen")
        self.assertEqual(a.recall("zebrafish seventeen"),
                         ["the new password hint is zebrafish seventeen"])
        self.assertEqual(len(a.recent(10)), 2)
        self.assertEqual(a.recall("Biscuit"), [DOG])

    def test_picks_up_a_raw_append_to_the_file(self):
        a = self.mem()
        a.save("user", DOG)
        self.assertEqual(a.recall("Biscuit"), [DOG])
        with open(self.epath, "ab") as f:
            f.write(self.line("raw appended note about lighthouses"))
        self.assertEqual(a.recall("lighthouses"), ["raw appended note about lighthouses"])

    def test_truncating_the_log_resets_the_cache(self):
        m = self.mem()
        for t in [DOG] + FILLER:
            m.save("user", t)
        self.assertEqual(m.recall("Biscuit"), [DOG])
        self.assertEqual(len(m.recent(10)), 5)
        open(self.epath, "wb").close()                          # truncate to nothing
        self.assertEqual(m.recent(10), [])
        self.assertEqual(m.recall("Biscuit"), [])
        m.save("user", "fresh start about lighthouses")
        self.assertEqual([r["text"] for r in m.recent(10)], ["fresh start about lighthouses"])
        self.assertEqual(m.recall("lighthouses"), ["fresh start about lighthouses"])
        self.assertEqual(m.recall("Biscuit"), [])

    def test_replacing_the_log_with_a_shorter_one_resets_the_cache(self):
        m = self.mem()
        for t in [DOG] + FILLER:
            m.save("user", t)
        self.assertEqual(m.recall("Biscuit"), [DOG])
        self.write_raw(self.line("short replacement about volcanoes"))
        self.assertEqual([r["text"] for r in m.recent(10)], ["short replacement about volcanoes"])
        self.assertEqual(m.recall("volcanoes"), ["short replacement about volcanoes"])
        self.assertEqual(m.recall("Biscuit"), [])
        self.assertEqual(m.recall("invoice printer"), [])

    def test_deleting_the_log_then_saving_recalls_the_new_record(self):
        m = self.mem()
        m.save("user", DOG)
        self.assertEqual(m.recall("Biscuit"), [DOG])
        os.remove(self.epath)
        self.assertEqual(m.recall("Biscuit"), [])
        m.save("user", "the safe combination is zebrafish seventeen")
        self.assertEqual(m.recall("zebrafish combination"),
                         ["the safe combination is zebrafish seventeen"])


class VectorTests(MemoryTestCase):
    def test_vector_length_mismatch_falls_back_to_words(self):
        old = self.mem(embed_fn=lambda t: [1.0, 0.0, 0.0] if "Biscuit" in t else [0.0, 1.0, 0.0])
        old.save("user", DOG)                                   # stored vector: 3 numbers
        old.save("user", FILLER[0])
        old.close()
        # a different embedder now: 2-number vectors. Cosine against 3-number vectors is
        # meaningless; truncating would rank the printer invoice (second axis) first.
        m = self.mem(embed_fn=lambda t: [0.0, 1.0])
        got = m.recall_records("Biscuit tennis balls", k=5)
        self.assertEqual(got[0]["text"], DOG)
        self.assertGreaterEqual(got[0]["sim"], Memory.MIN_SIM_WORDS)
        for r in got[1:]:
            self.assertLess(r["sim"], got[0]["sim"])

    def test_records_without_vectors_go_by_words_when_the_query_has_one(self):
        plain = self.mem()
        plain.save("user", DOG)
        plain.save("user", FILLER[1])
        plain.close()
        m = self.mem(embed_fn=lambda t: [1.0, 2.0, 3.0])
        got = m.recall_records("Biscuit the dog")
        self.assertEqual(got[0]["text"], DOG)
        self.assertGreater(got[0]["sim"], 0.15)

    def test_matching_vectors_are_used(self):
        vec = {"alpha": [1.0, 0.0], "beta": [0.0, 1.0]}
        m = self.mem(embed_fn=lambda t: vec["alpha" if "alpha" in t else "beta"])
        m.save("user", "alpha record")
        m.save("user", "beta record")
        got = m.recall_records("alpha query")
        self.assertEqual(got[0]["text"], "alpha record")
        self.assertAlmostEqual(got[0]["sim"], 1.0, places=3)

    def test_failing_embedder_does_not_lose_the_record(self):
        def boom(_t):
            raise RuntimeError("no embedder today")
        m = self.mem(embed_fn=boom)
        m.save("user", DOG)
        self.assertEqual(m.recall("Biscuit dog"), [DOG])


if __name__ == "__main__":
    unittest.main(verbosity=2)
