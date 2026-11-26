"""myson 3-tier memory — working / episodic (JSONL) / semantic (SQLite).

Recall ranks by  a*similarity + b*recency + c*importance  over the records that are similar
enough to the query to be worth showing at all. Similarity comes from one of two places:

  * an injected ``embed_fn`` (an embedding model, when the backend has one): cosine between
    the query vector and the vector stored with each record;
  * otherwise, the words themselves: TF-IDF cosine computed at recall time. Nothing is
    stored for it, so there is nothing to go stale between sessions or between embedders.

Consolidation promotes episodic -> semantic with a forgetting guard.
Upgrade path: swap the stored vectors for Chroma/FAISS/Qdrant past ~1e4-1e5 items.
"""
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
import unicodedata
from collections import Counter
from typing import Callable, Dict, List, Optional

_log = logging.getLogger(__name__)

_WORD = re.compile(r"[^\W_]+")
# Scripts written without spaces between words: indexed as overlapping character pairs.
_CJK_CLASS = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff"
_CJK = re.compile(f"[{_CJK_CLASS}]")
# A token like "我用Python写了2024" holds several runs: the CJK runs become pairs, the Latin
# and digit runs stay words ("python", "2024").
_RUNS = re.compile(f"[{_CJK_CLASS}]+|[^\\W_{_CJK_CLASS}]+")
# A record longer than this many content words is scored by its best-matching window, so
# a fact said in the middle of a long message is not drowned by the rest of it.
_WINDOW, _STRIDE = 48, 24
# One lock per file across every Memory in this process: two server threads appending to
# the same log at once used to interleave and corrupt lines.
_FILE_LOCKS: Dict[str, threading.Lock] = {}
_FILE_LOCKS_GUARD = threading.Lock()


def _file_lock(path: str) -> threading.Lock:
    key = os.path.normcase(os.path.abspath(path))
    with _FILE_LOCKS_GUARD:
        return _FILE_LOCKS.setdefault(key, threading.Lock())


class _ProcLock:
    """An advisory lock on ``<log>.lock`` shared with other processes using the same memory
    folder (the server and the CLI at once). If it cannot be had within about a second the
    write goes ahead anyway: the reader skips a damaged line rather than failing."""

    def __init__(self, path: str):
        self.path = path + ".lock"
        self.fd = None
        self.held = False

    def __enter__(self):
        try:
            self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError:
            return self
        if os.name == "nt":
            import msvcrt
            for _ in range(50):
                try:
                    os.lseek(self.fd, 0, 0)
                    msvcrt.locking(self.fd, msvcrt.LK_NBLCK, 1)
                    self.held = True
                    break
                except OSError:
                    time.sleep(0.02)
        else:  # pragma: no cover - POSIX only
            import fcntl
            fcntl.flock(self.fd, fcntl.LOCK_EX)
            self.held = True
        return self

    def __exit__(self, *exc):
        if self.fd is None:
            return
        try:
            if self.held and os.name == "nt":
                import msvcrt
                os.lseek(self.fd, 0, 0)
                msvcrt.locking(self.fd, msvcrt.LK_UNLCK, 1)
            elif self.held:  # pragma: no cover - POSIX only
                import fcntl
                fcntl.flock(self.fd, fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            os.close(self.fd)
            self.fd = None
# Words that say nothing about what a sentence is about. Without this list two unrelated
# sentences in a small store look alike because both contain "the" and "my".
_STOP = frozenset(
    "a an the of is are was were be been am to in on at by for from with and or but if then so "
    "as it its this that these those i you he she we they me my your our their them his her "
    "what which who whom how why when where do does did done can could would should will shall "
    "may might must have has had not no yes just about into over than too very there here "
    "please tell say said im ive id ill dont doesnt didnt cant wont isnt arent let".split())


def _cos(a, b) -> float:
    if not a or not b:
        return 0.0
    s = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)); nb = math.sqrt(sum(y * y for y in b))
    return s / (na * nb) if na and nb else 0.0


def _fold(text: str) -> str:
    """Lowercase and drop accents ("Réservé" -> "reserve"), so spelling with or without
    them still matches."""
    text = unicodedata.normalize("NFKD", (text or "").casefold())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def _terms(text: str) -> List[str]:
    """Content words of `text`, in order: lowercased and accent-folded, apostrophes closed up
    ("dog's" -> "dog"), a plain English plural 's' removed, function words and single letters
    left out. Chinese, Japanese and Korean runs become overlapping character pairs."""
    out = []
    for token in _WORD.findall(_fold(text).replace("'", "").replace("\u2019", "")):
        for w in (_RUNS.findall(token) if _CJK.search(token) else (token,)):
            if _CJK.match(w):
                out.extend(a + b for a, b in zip(w, w[1:]))
                if len(w) == 1:
                    out.append(w)
                continue
            base = (w[:-1] if w.isascii() and len(w) > 3 and w.endswith("s")
                    and not w.endswith("ss") else w)
            if len(base) > 1 and w not in _STOP and base not in _STOP:
                out.append(base)
    return out


def _windows(terms: List[str]) -> List[Counter]:
    """The term counts of `terms`, or of overlapping windows of it when it is long."""
    if len(terms) <= _WINDOW + _STRIDE:
        return [Counter(terms)]
    return [Counter(terms[i:i + _WINDOW]) for i in range(0, len(terms) - _STRIDE, _STRIDE)]


def _best_window(terms: List[str], qw: dict, qn: float, idf) -> float:
    """TF-IDF cosine of the query weights `qw` against `terms` (its best window)."""
    best = 0.0
    for d in _windows(terms):
        dot = sum(v * d[w] * idf(w) for w, v in qw.items() if w in d)
        if not dot:
            continue
        dn = math.sqrt(sum((c * idf(w)) ** 2 for w, c in d.items()))
        if dn:
            best = max(best, dot / (qn * dn))
    return best


def lexical_scores(query: str, texts: List[str]) -> List[float]:
    """TF-IDF cosine between `query` and each of `texts`, in [0, 1].

    A word that appears in few records counts for more than one that appears in most, so a
    rare name outweighs everyday vocabulary. Deterministic: the same store and query always
    give the same scores, in any process."""
    q = Counter(_terms(query))
    if not q or not texts:
        return [0.0] * len(texts)
    term_lists = [_terms(t) for t in texts]
    seen_in = Counter(w for terms in term_lists for w in set(terms))
    n = len(term_lists)

    def idf(w):
        return math.log((n + 1) / (seen_in.get(w, 0) + 1)) + 1.0

    qw = {w: c * idf(w) for w, c in q.items()}
    qn = math.sqrt(sum(v * v for v in qw.values()))
    return [_best_window(terms, qw, qn, idf) if any(w in qw for w in terms) else 0.0
            for terms in term_lists]


class Memory:
    # A record has to be at least this similar to the query to be recalled. The word-based
    # floor is pinned by myson/memory/test_memory.py; the vector floor is 0 because no
    # embedding model has been calibrated on this machine yet.
    MIN_SIM_WORDS = 0.15
    MIN_SIM_VECTORS = 0.0

    def __init__(self, directory: str = ".myson_mem", embed_fn: Optional[Callable] = None):
        os.makedirs(directory, exist_ok=True)
        self.dir = directory
        self.epath = os.path.join(directory, "episodic.jsonl")
        self.dbpath = os.path.join(directory, "semantic.db")
        self.embed = embed_fn                # None -> recall scores by words, no vectors kept
        self.working: List[dict] = []
        self._file_lock = _file_lock(self.epath)
        self._cache: List[dict] = []         # episodic records parsed so far
        self._cache_pos = 0                  # bytes of the log already parsed
        self._bad_lines = 0
        self._terms_list: List[List[str]] = []   # content words of each cached record
        self._df: Counter = Counter()            # in how many records each word appears
        self._index: Dict[str, set] = {}         # word -> indices of records holding it
        self._ident = None                       # which file the cache was built from
        # check_same_thread=False: the FastAPI server handles requests on a thread pool,
        # so the one connection is touched from different threads. We serialize every db
        # access through _lock to keep that safe for this single-user server.
        self._lock = threading.Lock()
        self.db = sqlite3.connect(self.dbpath, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS sem(id INTEGER PRIMARY KEY, text TEXT, "
                        "emb TEXT, importance REAL, ts REAL)")
        self.db.commit()

    def close(self):
        """Release the SQLite handle. Safe to call more than once."""
        db = getattr(self, "db", None)
        if db is not None:
            try:
                db.close()
            except Exception:
                pass
            self.db = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()

    def _vector(self, text: str):
        """The embedding for `text`, or None when there is no embedder or it failed."""
        if self.embed is None:
            return None
        try:
            v = self.embed(text)
            return list(v) if v else None
        except Exception as e:
            _log.warning("embedding failed (%s); this record is matched by its words instead", e)
            return None

    # --- API compatible with the husk core/memory.py ---
    def save(self, role: str, text: str, importance: float = 1.0):
        rec = {"t": time.time(), "role": role, "text": text,
               "importance": importance, "emb": self._vector(text)}
        line = (json.dumps(rec) + "\n").encode("utf-8")
        with self._file_lock, _ProcLock(self.epath):   # one writer at a time, here or elsewhere
            with open(self.epath, "ab") as f:
                # A crash mid-write can leave a line without its newline; start a fresh line
                # so this record is not glued onto the broken one.
                if f.tell() > 0:
                    with open(self.epath, "rb") as r:
                        r.seek(-1, os.SEEK_END)
                        if r.read(1) != b"\n":
                            line = b"\n" + line
                f.write(line)
        self.working.append({"role": role, "text": text})
        self.working = self.working[-20:]

    def _episodic(self) -> List[dict]:
        """Every episodic record, oldest first.

        Parsed incrementally: only what was appended since the last call is read. A line
        that is not valid JSON (a crash mid-write, an old concurrent append, a byte-order
        mark) is skipped with a warning instead of making every later recall fail."""
        try:
            st = os.stat(self.epath)
        except OSError:
            with self._file_lock:
                self._reset_cache()
            return []
        size = st.st_size
        with self._file_lock:
            # Start over when the log was truncated, deleted and recreated, or replaced by
            # another file (a restore, another process rewriting it): the cache would
            # otherwise index records that are gone.
            try:
                with open(self.epath, "rb") as f:
                    head = f.read(64)
            except OSError:
                head = b""
            ident = (st.st_dev, st.st_ino, head)
            if size < self._cache_pos or (self._ident is not None and ident[:2] != self._ident[:2]):
                self._reset_cache()
            elif self._ident is not None and self._cache_pos and \
                    head[:min(64, self._cache_pos)] != self._ident[2][:min(64, self._cache_pos)]:
                self._reset_cache()
            self._ident = ident
            if size > self._cache_pos:
                with open(self.epath, "rb") as f:
                    f.seek(self._cache_pos)
                    chunk = f.read(size - self._cache_pos)
                end = chunk.rfind(b"\n")
                if end >= 0:                 # leave a half-written last line for next time
                    for raw in chunk[:end + 1].splitlines():
                        raw = raw.strip().lstrip(b"\xef\xbb\xbf")
                        if not raw:
                            continue
                        try:
                            rec = json.loads(raw.decode("utf-8", "replace"))
                        except ValueError:
                            rec = None
                        if isinstance(rec, dict) and isinstance(rec.get("text"), str):
                            terms = _terms(rec["text"])
                            i = len(self._cache)
                            self._cache.append(rec)
                            self._terms_list.append(terms)
                            for w in set(terms):
                                self._df[w] += 1
                                self._index.setdefault(w, set()).add(i)
                        else:
                            self._bad_lines += 1
                            _log.warning("memory: skipped an unreadable line in %s (%d so far)",
                                         self.epath, self._bad_lines)
                    self._cache_pos += end + 1
            return list(self._cache)

    def _reset_cache(self):
        self._cache, self._cache_pos = [], 0
        self._terms_list, self._df, self._index = [], Counter(), {}
        self._ident = None

    def recent(self, n: int = 20) -> List[dict]:
        """Newest-first episodic entries (for the memory browser). No embeddings in the
        returned dicts — just role/text/importance/time."""
        if n <= 0:
            return []
        eps = self._episodic()[-n:]
        return [{"role": r.get("role"), "text": r.get("text", ""),
                 "importance": r.get("importance", 1.0), "t": r.get("t")}
                for r in reversed(eps)]

    def recall_records(self, query: str, k: int = 5, a: float = 1.0, b: float = 0.3,
                       c: float = 0.2, min_sim: Optional[float] = None) -> List[dict]:
        """The k stored records most worth showing for `query`, best first.

        Each is ``{"role", "text", "sim", "score"}``. Records less similar to the query than
        `min_sim` are left out entirely, so an unrelated question recalls nothing rather than
        whatever happened to be said last. Role is "user" or "assistant" for conversation
        turns and "note" for consolidated knowledge."""
        now = time.time()
        rows = [(r.get("role") or "user", r.get("text", ""), r.get("emb"),
                 r.get("importance", 1.0), r.get("t", now)) for r in self._episodic()]
        with self._lock:
            sem_rows = self.db.execute("SELECT text,emb,importance,ts FROM sem").fetchall()
        rows += [("note", text, json.loads(emb) if emb else None, imp, ts)
                 for text, emb, imp, ts in sem_rows]
        if not rows:
            return []

        q = self._vector(query)
        words = self._word_scores(query, len(rows) - len(sem_rows),
                                  [text for text, _e, _i, _t in sem_rows])
        if min_sim is None:
            min_sim = self.MIN_SIM_VECTORS if q else self.MIN_SIM_WORDS
        scored = []
        for (role, text, emb, imp, ts), by_words in zip(rows, words):
            # A stored vector only means something next to a query vector of the same size:
            # records saved without an embedder, or with a different one, go by their words.
            sim = _cos(q, emb) if q and emb and len(emb) == len(q) else by_words
            if sim < min_sim:
                continue
            recency = math.exp(-(now - ts) / 86400.0)
            scored.append((a * sim + b * recency + c * imp, sim, role, text))
        scored.sort(key=lambda s: s[0], reverse=True)
        seen, out = set(), []
        for score, sim, role, text in scored:
            if text in seen:
                continue
            seen.add(text)
            out.append({"role": role, "text": text, "sim": round(sim, 4), "score": round(score, 4)})
            if len(out) >= k:
                break
        return out

    def _word_scores(self, query: str, n_log: int, notes: List[str]) -> List[float]:
        """Word-based similarity of `query` to the first `n_log` log records and to `notes`,
        in that order. Only log records sharing a word with the query are scored (through
        the index), so recall stays fast as the log grows."""
        out = [0.0] * (n_log + len(notes))
        q = Counter(_terms(query))
        if not q:
            return out
        with self._file_lock:
            terms_list = self._terms_list[:n_log]
            df = Counter(self._df)
            hits = set()
            for w in q:
                hits |= {i for i in self._index.get(w, ()) if i < n_log}
        note_terms = [_terms(t) for t in notes]
        for terms in note_terms:
            df.update(set(terms))
        total = n_log + len(notes)

        def idf(w):
            return math.log((total + 1) / (df.get(w, 0) + 1)) + 1.0

        qw = {w: cnt * idf(w) for w, cnt in q.items()}
        qn = math.sqrt(sum(v * v for v in qw.values()))
        for i in hits:
            out[i] = _best_window(terms_list[i], qw, qn, idf)
        for j, terms in enumerate(note_terms):
            if any(w in qw for w in terms):
                out[n_log + j] = _best_window(terms, qw, qn, idf)
        return out

    def recall(self, query: str, k: int = 5, a: float = 1.0, b: float = 0.3, c: float = 0.2,
               min_sim: Optional[float] = None) -> List[str]:
        """The texts of :meth:`recall_records`, best first."""
        return [r["text"] for r in self.recall_records(query, k=k, a=a, b=b, c=c, min_sim=min_sim)]

    def consolidate(self, min_keep_ratio: float = 0.5) -> dict:
        """Promote important episodics -> semantic. Forgetting guard: additive only,
        and refuse any operation that would drop the store below min_keep_ratio."""
        eps = self._episodic()
        with self._lock:
            before = self.db.execute("SELECT COUNT(*) FROM sem").fetchone()[0]
            existing = {row[0] for row in self.db.execute("SELECT text FROM sem")}
            promoted = 0
            for r in eps:
                # additive AND idempotent: skip anything already promoted so re-running
                # consolidate ("sleep") doesn't pile up duplicates.
                if r.get("importance", 1.0) >= 1.0 and r["text"] not in existing:
                    self.db.execute("INSERT INTO sem(text,emb,importance,ts) VALUES(?,?,?,?)",
                                    (r["text"], json.dumps(r.get("emb")), r.get("importance", 1.0),
                                     r.get("t", time.time())))
                    existing.add(r["text"])
                    promoted += 1
            after = self.db.execute("SELECT COUNT(*) FROM sem").fetchone()[0]
            if after < before * min_keep_ratio:   # guard (can't trip on additive path; defensive)
                self.db.rollback()
                return {"promoted": 0, "aborted": "forgetting_guard"}
            self.db.commit()
        return {"promoted": promoted, "semantic_before": before, "semantic_after": after}
