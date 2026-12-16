# Ledger: TXT RAG webpage (tier M)

| ID | Task | Owner (role pass) | Depends | Status | Artifact | Evidence |
|---|---|---|---|---|---|---|
| T1 | Chunking + hashed TF-IDF embeddings + per-session store | Backend | none | complete | app/rag.py | tests: chunking, retrieval ranking, removal |
| T2 | LLM answer generation (Groq default, Claude optional), extractive fallback | LLM integration | T1 | complete | app/llm.py | mocked tests + live Groq call, 3 questions |
| T3 | REST API, upload validation, isolation | Backend | T1, T2 | complete | app/main.py | tests: validation, encodings, isolation, delete |
| T4 | Web UI (upload, doc list, Q&A, citation chips) | Frontend | T3 | complete | static/ | HTTP smoke test against running server |
| T5 | Review pass | Reviewer | T1-T4 | complete | this file | 30/30 tests pass; live HTTP smoke test (upload, ask, no-match) |
| T6 | Live LLM call | LLM integration | GROQ_API_KEY | complete | n/a | gpt-oss-120b answered with citations and declined an uncovered question |

## Decisions
- Single static page instead of React: Node isn't installed, and one page needs no build step.
- Lexical hashed embeddings instead of MiniLM: the request asked for "simple" embeddings. This has no torch or model download on Python 3.14, and it's adequate for small TXT corpora.
- Groq `openai/gpt-oss-120b` by default. The owner already had a Groq key, and Groq's docs list this model as the flagship. `llama-3.3-70b-versatile` was shut down on 2026-08-16. Reasoning effort is `low` and reasoning is excluded from the answer text. Claude is kept as an opt-in provider.
- Keys come from the project `.env`, then the owner-named file in `SECRET_PATH_API_KEYS_AGENT`, taking only the LLM keys (least privilege).
- No match above the threshold means no LLM call, which saves cost and avoids ungrounded answers.

## Review findings (fixed)
- Hash-bucket sign overwrite on collisions caused negative similarity for exact matches. Fixed by summing signed weights per feature. Regression covered by the retrieval tests.
- Chunk joins dropped paragraph breaks ("agreement.Remote"). Fixed, with a regression test.
- Extractive fallback showed the start of the chunk, not the matching text. It now picks the sentences that best overlap the question.
- The 0.05 relevance threshold could drop real matches in long chunks. Lowered to 0.03 and checked that unrelated queries stay below it.
