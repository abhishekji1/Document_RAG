"""FastAPI app: upload TXT files, ask questions, get cited answers."""
from __future__ import annotations

import os
import re
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

ROOT = Path(__file__).resolve().parent.parent
LLM_KEYS = ("GROQ_API_KEY", "ANTHROPIC_API_KEY")


def _load_secrets() -> None:
    """Project .env first; then the shared key file named by SECRET_PATH_API_KEYS_AGENT.

    From the shared file only the LLM keys this app needs are loaded (least privilege),
    and nothing already set in the environment is overridden.
    """
    load_dotenv(ROOT / ".env")
    shared = os.getenv("SECRET_PATH_API_KEYS_AGENT", "").strip().strip('"').strip("'")
    if shared and Path(shared).is_file():
        values = dotenv_values(shared)
        for k in LLM_KEYS:
            if values.get(k) and not os.getenv(k):
                os.environ[k] = values[k]


_load_secrets()  # must run before llm reads env

from fastapi import FastAPI, Header, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from . import llm  # noqa: E402
from .guard import DailyBudget, RateLimiter, check_access_code, client_ip  # noqa: E402
from .rag import SessionStore  # noqa: E402

MAX_FILE_BYTES = int(os.getenv("RAG_MAX_FILE_BYTES", 1024 * 1024))
MAX_DOCS = int(os.getenv("RAG_MAX_DOCS", 10))
MAX_CHUNKS = int(os.getenv("RAG_MAX_CHUNKS_PER_SESSION", 3000))  # ~48 MB of vectors per session
TOP_K = int(os.getenv("RAG_TOP_K", 5))
MIN_SCORE = float(os.getenv("RAG_MIN_SCORE", 0.03))  # unrelated text scores ~0; one shared term in a full chunk ~0.05-0.1
_SID_RE = re.compile(r"^[A-Za-z0-9_-]{16,64}$")

app = FastAPI(title="TXT RAG")
store = SessionStore(max_sessions=int(os.getenv("RAG_MAX_SESSIONS", 50)))
ask_limiter = RateLimiter(int(os.getenv("RAG_ASKS_PER_HOUR", 30)))
upload_limiter = RateLimiter(int(os.getenv("RAG_UPLOADS_PER_HOUR", 30)))
llm_budget = DailyBudget(int(os.getenv("RAG_LLM_CALLS_PER_DAY", 1000)))
SAMPLE = ROOT / "samples" / "acme_handbook.txt"


def _session(sid: str | None):
    if not sid or not _SID_RE.match(sid):
        raise HTTPException(400, "Missing or invalid X-Session-Id header")
    return store.get(sid)


def _decode(raw: bytes) -> str:
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):  # UTF-16 with BOM (e.g. Windows Notepad "Unicode")
        try:
            return raw.decode("utf-16")
        except UnicodeDecodeError:
            pass
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    if b"\x00" in raw[:4096]:
        raise HTTPException(415, "File looks binary, not plain text")
    return raw.decode("latin-1")  # last resort for legacy single-byte text


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "provider": llm.provider(),
        "model": llm.model(),
        "llm": os.getenv("RAG_LLM", "on"),
        "key_configured": bool(os.getenv("GROQ_API_KEY" if llm.provider() == "groq" else "ANTHROPIC_API_KEY")),
        "access_code_required": bool(os.getenv("APP_ACCESS_CODE")),
    }


@app.post("/api/documents")
async def upload(
    request: Request,
    files: list[UploadFile],
    x_session_id: str | None = Header(None),
    x_access_code: str | None = Header(None),
):
    check_access_code(x_access_code)
    sess = _session(x_session_id)
    upload_limiter.check(client_ip(request), "uploads")
    added, errors = [], []
    for f in files:
        name = Path(f.filename or "untitled.txt").name[:200]
        if not name.lower().endswith(".txt"):
            errors.append({"file": name, "error": "Only .txt files are accepted"})
            continue
        if len(sess.docs) >= MAX_DOCS:
            errors.append({"file": name, "error": f"Document limit ({MAX_DOCS}) reached"})
            continue
        raw = await f.read(MAX_FILE_BYTES + 1)
        if len(raw) > MAX_FILE_BYTES:
            errors.append({"file": name, "error": f"File exceeds {MAX_FILE_BYTES // 1024} KB"})
            continue
        try:
            text = _decode(raw)
        except HTTPException as e:
            errors.append({"file": name, "error": e.detail})
            continue
        if not text.strip():
            errors.append({"file": name, "error": "File is empty"})
            continue
        if sum(d["chunks"] for d in sess.docs.values()) >= MAX_CHUNKS:
            errors.append({"file": name, "error": "Session storage limit reached; remove a document first"})
            continue
        added.append(sess.add_document(name, text))
    if not added and errors:
        raise HTTPException(400, {"errors": errors})
    return {"added": added, "errors": errors}


@app.get("/api/documents")
def list_documents(x_session_id: str | None = Header(None)):
    return {"documents": list(_session(x_session_id).docs.values())}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str, x_session_id: str | None = Header(None)):
    if not _session(x_session_id).remove_document(doc_id):
        raise HTTPException(404, "Document not found")
    return {"deleted": doc_id}


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


@app.post("/api/sample")
def load_sample(x_session_id: str | None = Header(None)):
    """One-click demo: add the bundled synthetic handbook to this session."""
    sess = _session(x_session_id)
    existing = [d for d in sess.docs.values() if d["name"] == SAMPLE.name]
    if existing:
        return {"added": [], "existing": existing}
    return {"added": [sess.add_document(SAMPLE.name, SAMPLE.read_text(encoding="utf-8"))]}


@app.post("/api/ask")
def ask(
    q: Question,
    request: Request,
    x_session_id: str | None = Header(None),
    x_access_code: str | None = Header(None),
):
    check_access_code(x_access_code)
    sess = _session(x_session_id)
    if not sess.docs:
        raise HTTPException(400, "Upload at least one .txt file first")
    hits = [(c, s) for c, s in sess.search(q.question, k=TOP_K) if s >= MIN_SCORE]
    if not hits:
        return {
            "answer": "I couldn't find anything relevant to that question in your uploaded documents.",
            "mode": "no_match",
            "sources": [],
        }
    ask_limiter.check(client_ip(request), "questions")
    if llm_budget.take():
        result = llm.generate_answer(q.question, hits)
    else:
        result = llm.extractive_answer(q.question, hits, "the demo's daily LLM budget is used up; it resets at 00:00 UTC")
    result["sources"] = [
        {"n": i, "file": c.doc_name, "doc_id": c.doc_id, "chunk": c.index, "score": round(s, 3), "text": c.text}
        for i, (c, s) in enumerate(hits, 1)
    ]
    return result


STATIC = ROOT / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
