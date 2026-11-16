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
from collections import Counter
from typing import Callable, List, Optional

_log = logging.getLogger(__name__)

_WORD = re.compile(r"[a-z0-9]+")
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


def _terms(text: str) -> List[str]:
    """Content words of `text`: lowercased, apostrophes closed up ("dog's" -> "dog"), a plain
    plural 's' removed, and function words and single letters left out."""
    out = []
    for w in _WORD.findall((text or "").lower().replace("'", "").replace("’", "")):
        base = w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
        if len(base) > 1 and w not in _STOP and base not in _STOP:
            out.append(base)
    return out


def lexical_scores(query: str, texts: List[str]) -> List[float]:
    """TF-IDF cosine between `query` and each of `texts`, in [0, 1].

    A word that appears in few records counts for more than one that appears in most, so a
    rare name outweighs everyday vocabulary. Deterministic: the same store and query always
    give the same scores, in any process."""
    q = Counter(_terms(query))
    if not q or not texts:
        return [0.0] * len(texts)
    docs = [Counter(_terms(t)) for t in texts]
    seen_in = Counter(w for d in docs for w in d)
    n = len(docs)

    def idf(w):
        return math.log((n + 1) / (seen_in.get(w, 0) + 1)) + 1.0

    qw = {w: c * idf(w) for w, c in q.items()}
    qn = math.sqrt(sum(v * v for v in qw.values()))
    scores = []
    for d in docs:
        dot = sum(v * d[w] * idf(w) for w, v in qw.items() if w in d)
        dn = math.sqrt(sum((c * idf(w)) ** 2 for w, c in d.items()))
        scores.append(dot / (qn * dn) if dot and dn else 0.0)
    return scores


class Memory:
    # A record has to be at least this similar to the query to be recalled. The word-based
    # floor is set by test (see test_memory.py); the vector floor is 0 because no embedding
    # model has been calibrated on this machine yet.
    MIN_SIM_WORDS = 0.15
    MIN_SIM_VECTORS = 0.0

    def __init__(self, directory: str = ".myson_mem", embed_fn: Optional[Callable] = None):
        os.makedirs(directory, exist_ok=True)
        self.dir = directory
        self.epath = os.path.join(directory, "episodic.jsonl")
        self.dbpath = os.path.join(directory, "semantic.db")
        self.embed = embed_fn                # None -> recall scores by words, no vectors kept
        self.working: List[dict] = []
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
        with open(self.epath, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        self.working.append({"role": role, "text": text})
        self.working = self.working[-20:]

    def _episodic(self) -> List[dict]:
        if not os.path.exists(self.epath):
            return []
        with open(self.epath, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]

    def recent(self, n: int = 20) -> List[dict]:
        """Newest-first episodic entries (for the memory browser). No embeddings in the
        returned dicts — just role/text/importance/time."""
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
        words = lexical_scores(query, [r[1] for r in rows])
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
