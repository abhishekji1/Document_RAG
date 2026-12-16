"""Gradio front-end for the TXT RAG app (used on Hugging Face Spaces / ZeroGPU).

Reuses the exact retrieval, LLM, validation and abuse-protection code of the
FastAPI app (app/main.py), so both deployments behave the same.
"""
from __future__ import annotations

import html
from pathlib import Path

try:  # present on HF ZeroGPU Spaces; optional locally
    import spaces  # noqa: F401
except ImportError:
    spaces = None

import gradio as gr
from fastapi import HTTPException

from app import llm
from app import main as core  # loads secrets, shares limits/budget/validation
from app.rag import Session

REPO_URL = "https://github.com/abhishekji1/txt-rag"
EXAMPLES = [
    "How many leave days can I carry over?",
    "What is the meal allowance when travelling?",
    "Do I need a doctor's note for sick leave?",
]


def _client_ip(request: gr.Request | None) -> str:
    if request is None:
        return "local"
    fwd = request.headers.get("x-forwarded-for") if request.headers else None
    if fwd:
        return fwd.split(",")[0].strip()
    return getattr(request.client, "host", None) or "unknown"


def _doc_list(sess: Session | None) -> str:
    if not sess or not sess.docs:
        return "_No documents yet._"
    return "\n".join(
        f"- **{html.escape(d['name'])}** · {d['chunks']} chunk{'s' if d['chunks'] != 1 else ''} · {d['chars'] / 1000:.1f}k chars"
        for d in sess.docs.values()
    )


def upload(files, sess, request: gr.Request):
    sess = sess or Session()
    if not files:
        return sess, _doc_list(sess), None
    try:
        core.upload_limiter.check(_client_ip(request), "uploads")
    except HTTPException as e:
        raise gr.Error(e.detail)
    notes = []
    for path in files:
        p = Path(path)
        name = p.name[:200]
        if not name.lower().endswith(".txt"):
            notes.append(f"{name}: only .txt files are accepted")
            continue
        if len(sess.docs) >= core.MAX_DOCS:
            notes.append(f"{name}: document limit ({core.MAX_DOCS}) reached")
            continue
        if p.stat().st_size > core.MAX_FILE_BYTES:
            notes.append(f"{name}: file exceeds {core.MAX_FILE_BYTES // 1024} KB")
            continue
        try:
            text = core._decode(p.read_bytes())
        except HTTPException as e:
            notes.append(f"{name}: {e.detail}")
            continue
        if not text.strip():
            notes.append(f"{name}: file is empty")
            continue
        if sum(d["chunks"] for d in sess.docs.values()) >= core.MAX_CHUNKS:
            notes.append(f"{name}: session storage limit reached")
            continue
        sess.add_document(name, text)
    for n in notes:
        gr.Warning(n)
    return sess, _doc_list(sess), None


def load_sample(sess):
    sess = sess or Session()
    if not any(d["name"] == core.SAMPLE.name for d in sess.docs.values()):
        sess.add_document(core.SAMPLE.name, core.SAMPLE.read_text(encoding="utf-8"))
    return sess, _doc_list(sess), EXAMPLES[0]


def clear_docs():
    return Session(), _doc_list(None), [], "_Sources for the latest answer appear here._"


def _sources_md(sources) -> str:
    if not sources:
        return "_No sources: nothing in your documents matched._"
    out = []
    for i, (c, score) in enumerate(sources, 1):
        text = html.escape(c.text).replace("\n", " ")
        out.append(f"**[{i}] {html.escape(c.doc_name)}** · chunk {c.index + 1} · relevance {score:.3f}\n\n> {text}")
    return "\n\n".join(out)


def ask(question, history, sess, request: gr.Request):
    question = (question or "").strip()
    history = history or []
    if not question:
        return history, gr.update(), ""
    if not sess or not sess.docs:
        raise gr.Error("Upload a .txt file (or load the sample) first.")
    question = question[:2000]
    hits = [(c, s) for c, s in sess.search(question, k=core.TOP_K) if s >= core.MIN_SCORE]
    if not hits:
        answer, footer = "I couldn't find anything relevant to that question in your uploaded documents.", ""
    else:
        try:
            core.ask_limiter.check(_client_ip(request), "questions")
        except HTTPException as e:
            raise gr.Error(e.detail)
        if core.llm_budget.take():
            result = llm.generate_answer(question, hits)
        else:
            result = llm.extractive_answer(question, hits, "the demo's daily LLM budget is used up; it resets at 00:00 UTC")
        answer = result["answer"]
        footer = f"\n\n<sub>{'Answered by ' + result['model'] if result['mode'] == 'llm' else 'Extractive mode (no LLM)'}</sub>"
    history = history + [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer + footer},
    ]
    return history, _sources_md(hits), ""


with gr.Blocks(title="TXT RAG") as demo:
    gr.Markdown(
        "# 📄 Ask your text files\n"
        "Upload `.txt` documents and ask questions. Answers are grounded in your files and cite the passages "
        "they came from (`[1]`, `[2]`…). Retrieval uses simple local hashed TF-IDF embeddings; answers come from "
        f"an LLM on Groq. Files are processed in memory and not stored. · [Source code]({REPO_URL})"
    )
    sess = gr.State(None)
    with gr.Row():
        with gr.Column(scale=1, min_width=260):
            files = gr.File(label="Upload .txt files (max 1 MB each)", file_count="multiple", file_types=[".txt"])
            sample_btn = gr.Button("No file handy? Load a sample handbook", variant="secondary")
            gr.Markdown("### Documents")
            docs_md = gr.Markdown(_doc_list(None))
            clear_btn = gr.Button("Clear all documents", size="sm")
        with gr.Column(scale=2):
            chat = gr.Chatbot(label="Answers", height=420)
            with gr.Row():
                question = gr.Textbox(placeholder="e.g. How many leave days can I carry over?", show_label=False, scale=5, max_lines=4)
                ask_btn = gr.Button("Ask", variant="primary", scale=1)
            gr.Examples(EXAMPLES, inputs=question, label="Example questions (for the sample handbook)")
            with gr.Accordion("Sources for the latest answer", open=False):
                sources_md = gr.Markdown("_Sources for the latest answer appear here._")

    files.upload(upload, [files, sess], [sess, docs_md, files])
    sample_btn.click(load_sample, [sess], [sess, docs_md, question])
    clear_btn.click(clear_docs, None, [sess, docs_md, chat, sources_md])
    ask_btn.click(ask, [question, chat, sess], [chat, sources_md, question])
    question.submit(ask, [question, chat, sess], [chat, sources_md, question])


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=8).launch()
