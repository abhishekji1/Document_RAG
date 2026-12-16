import pytest

pytest.importorskip("gradio")
import gradio_app as g  # noqa: E402
from app import llm  # noqa: E402


def test_sample_and_grounded_answer(monkeypatch):
    monkeypatch.setattr(llm, "generate_answer", lambda q, hits: {"answer": "Five days [1].", "mode": "llm", "model": "fake"})
    sess, docs, prefill = g.load_sample(None)
    assert "acme_handbook.txt" in docs and prefill
    hist, sources, box = g.ask("How many leave days can I carry over?", [], sess, None)
    assert hist[-1] == {"role": "assistant", "content": "Five days [1].\n\n<sub>Answered by fake</sub>"}
    assert "[1] acme_handbook.txt" in sources and box == ""


def test_no_match_skips_llm(monkeypatch):
    called = []
    monkeypatch.setattr(llm, "generate_answer", lambda *a: called.append(a))
    sess, _, _ = g.load_sample(None)
    hist, _, _ = g.ask("quantum chromodynamics lattice", [], sess, None)
    assert "couldn't find" in hist[-1]["content"] and not called


def test_upload_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_LLM", "off")  # never call a real API from tests
    bad = tmp_path / "x.pdf"; bad.write_text("x")
    html_doc = tmp_path / "evil.txt"; html_doc.write_text("<script>alert(1)</script> goldfish tank")
    sess, docs, cleared = g.upload([str(bad), str(html_doc)], None, None)
    assert "evil.txt" in docs and "x.pdf" not in docs and cleared is None
    _, sources, _ = g.ask("goldfish tank", [], sess, None)
    assert "<script>" not in sources  # document text is escaped before rendering


def test_ask_requires_documents():
    import gradio as gr
    with pytest.raises(gr.Error):
        g.ask("anything", [], None, None)
