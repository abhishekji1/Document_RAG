"""Core RAG pieces: chunking, simple local embeddings, and a per-session vector store.

Embeddings are deliberately simple: hashed, sublinear-TF word unigrams + bigrams,
weighted by IDF over the session's corpus and L2-normalised. No model download,
pure NumPy, good enough for keyword-heavy questions over a small TXT corpus.
"""
from __future__ import annotations

import hashlib
import re
import threading
import time
import uuid
from dataclasses import dataclass, field

import numpy as np

DIM = 4096
CHUNK_WORDS = 120
CHUNK_OVERLAP = 30

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have
    he her his how i if in into is it its me my no not of on or our she so than that
    the their them then there these they this those to was we were what when where
    which who whom why will with would you your about also any just more most other
    some such only own same very s t""".split()
)


def _stem(word: str) -> str:
    """Tiny suffix stripper so 'running'/'runs' and 'policies'/'policy' line up."""
    if word.endswith("'s"):
        word = word[:-2]
    for suffix, repl in (("ies", "y"), ("ied", "y"),("ing", ""), ("ed", ""), ("es", ""), ("ly", ""), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + repl
    return word


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


def _bucket(feature: str) -> tuple[int, float]:
    h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
    return h % DIM, (1.0 if (h >> 63) & 1 else -1.0)


def term_vector(text: str) -> np.ndarray:
    """Hashed sublinear term-frequency vector (before IDF / normalisation)."""
    toks = tokenize(text)
    feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
    counts: dict[str, int] = {}
    for f in feats:
        counts[f] = counts.get(f, 0) + 1
    vec = np.zeros(DIM, dtype=np.float32)
    # Weight per *feature*, then add into its signed bucket, so colliding features
    # partially cancel instead of one overwriting the other's sign.
    for f, c in counts.items():
        idx, sign = _bucket(f)
        vec[idx] += sign * (1.0 + np.log(c))
    return vec


def chunk_text(text: str, size: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP) -> list[tuple[str, int]]:
    """Split into ~size-word chunks on paragraph/sentence boundaries with word overlap.

    Returns (chunk_text, start_char) pairs; start_char lets the UI point at the passage.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Sentence-ish units with their offsets.
    # Trailing whitespace (incl. paragraph breaks) stays attached so joins keep spacing.
    units = [(m.group(0), m.start()) for m in re.finditer(r"[^\n.!?]+(?:[.!?]+|\n|$)\s*", text) if m.group(0).strip()]
    chunks: list[tuple[str, int]] = []
    cur: list[tuple[str, int]] = []
    cur_words = 0
    for unit, start in units:
        n = len(unit.split())
        if n > size:  # a single giant "sentence": hard-split by words
            words = unit.split()
            step = size - overlap
            for i in range(0, len(words), step):
                chunks.append((" ".join(words[i : i + size]), start))
            continue
        if cur and cur_words + n > size:
            chunks.append(("".join(u for u, _ in cur).strip(), cur[0][1]))
            # carry trailing units as overlap
            keep: list[tuple[str, int]] = []
            kept = 0
            for u in reversed(cur):
                kept += len(u[0].split())
                if kept > overlap:
                    break
                keep.insert(0, u)
            cur, cur_words = keep, sum(len(u[0].split()) for u in keep)
        cur.append((unit, start))
        cur_words += n
    if cur:
        chunks.append(("".join(u for u, _ in cur).strip(), cur[0][1]))
    return [(c, s) for c, s in chunks if c]


@dataclass
class Chunk:
    doc_id: str
    doc_name: str
    index: int
    text: str
    start: int


@dataclass
class Session:
    docs: dict[str, dict] = field(default_factory=dict)  # doc_id -> {name, chars, chunks}
    chunks: list[Chunk] = field(default_factory=list)
    tf: np.ndarray = field(default_factory=lambda: np.zeros((0, DIM), dtype=np.float32))
    last_used: float = field(default_factory=time.time)

    def add_document(self, name: str, text: str) -> dict:
        doc_id = uuid.uuid4().hex[:12]
        pieces = chunk_text(text)
        new_chunks = [Chunk(doc_id, name, i, t, s) for i, (t, s) in enumerate(pieces)]
        vecs = np.stack([term_vector(c.text) for c in new_chunks]) if new_chunks else np.zeros((0, DIM), np.float32)
        self.chunks.extend(new_chunks)
        self.tf = np.vstack([self.tf, vecs])
        info = {"id": doc_id, "name": name, "chars": len(text), "chunks": len(new_chunks)}
        self.docs[doc_id] = info
        return info

    def remove_document(self, doc_id: str) -> bool:
        if doc_id not in self.docs:
            return False
        keep = [i for i, c in enumerate(self.chunks) if c.doc_id != doc_id]
        self.chunks = [self.chunks[i] for i in keep]
        self.tf = self.tf[keep] if keep else np.zeros((0, DIM), np.float32)
        del self.docs[doc_id]
        return True

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        n = len(self.chunks)
        df = np.count_nonzero(self.tf, axis=0)
        idf = (np.log((1 + n) / (1 + df)) + 1.0).astype(np.float32)  # stay float32: halves memory
        docs = self.tf * idf
        docs /= np.linalg.norm(docs, axis=1, keepdims=True) + 1e-9
        q = term_vector(query) * idf
        qn = np.linalg.norm(q)
        if qn == 0:
            return []
        scores = docs @ (q / qn)
        order = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]


class SessionStore:
    """In-memory sessions keyed by an opaque browser session id; each is isolated."""

    def __init__(self, ttl_seconds: int = 6 * 3600, max_sessions: int = 200):
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()
        self.ttl = ttl_seconds
        self.max_sessions = max_sessions

    def get(self, sid: str) -> Session:
        with self._lock:
            now = time.time()
            for key in [k for k, s in self._sessions.items() if now - s.last_used > self.ttl]:
                del self._sessions[key]
            sess = self._sessions.get(sid)
            if sess is None:
                if len(self._sessions) >= self.max_sessions:
                    oldest = min(self._sessions, key=lambda k: self._sessions[k].last_used)
                    del self._sessions[oldest]
                sess = self._sessions[sid] = Session()
            sess.last_used = now
            return sess
