# Ledger: TXT RAG webpage (tier M)

| ID | Task | Owner (role pass) | Depends | Status | Artifact | Evidence |
|---|---|---|---|---|---|---|
| T1 | Chunking + hashed TF-IDF embeddings + per-session store | Backend | none | complete | app/rag.py | tests: chunking, retrieval ranking, removal |
| T2 | LLM answer generation (Groq default, Claude optional), extractive fallback | LLM integration | T1 | complete | app/llm.py | mocked tests + live Groq call, 3 questions |
| T3 | REST API, upload validation, isolation | Backend | T1, T2 | complete | app/main.py | tests: validation, encodings, isolation, delete |
| T4 | Web UI (upload, doc list, Q&A, citation chips) | Frontend | T3 | complete | static/ | HTTP smoke test against running server |
| T5 | Review pass | Reviewer | T1-T4 | complete | this file | 30/30 tests pass; live HTTP smoke test (upload, ask, no-match) |
| T7 | Gradio UI for HF Space (ZeroGPU) | Frontend | T3 | complete | gradio_app.py | 4 tests + live Space Q&A via gradio_client |
| T8 | HF Space deploy | DevOps | T7 | complete | huggingface.co/spaces/abhishek-1-gglacc/txt-rag | RUNNING on zero-a10g, live Q&A, public URL 200. Moved from abhi-shek-k-k at the owner's request so CI can deploy with the owner's full-access token |
| T9 | GitHub repo + CI (tests, HF deploy) | DevOps | T1-T7 | complete | github.com/abhishekji1/txt-rag | first run green |
| T10 | AWS EC2 deploy + OIDC CI | DevOps | AWS CLI + credentials | complete, then torn down 2026-12-16 at the owner's request (`aws_ec2.sh up` + `ci-setup` recreate it) | t3.micro ap-southeast-2, scripts/aws_ec2.sh | HTTPS cert valid, live Groq answer, port 22 closed; CI redeploy via OIDC |
| T6 | Live LLM call | LLM integration | GROQ_API_KEY | complete | n/a | gpt-oss-120b answered with citations and declined an uncovered question |

## Decisions
- Single static page instead of React: Node isn't installed, and one page needs no build step.
- Lexical hashed embeddings instead of MiniLM: the request asked for "simple" embeddings. This has no torch or model download on Python 3.14, and it's adequate for small TXT corpora.
- Groq `openai/gpt-oss-120b` by default. The owner already had a Groq key, and Groq's docs list this model as the flagship. `llama-3.3-70b-versatile` was shut down on 2026-08-16. Reasoning effort is `low` and reasoning is excluded from the answer text. Claude is kept as an opt-in provider.
- Keys come from the project `.env`, then the owner-named file in `SECRET_PATH_API_KEYS_AGENT`, taking only the LLM keys (least privilege).
- No match above the threshold means no LLM call, which saves cost and avoids ungrounded answers.

- HF hosting: Docker and Gradio on cpu-basic returned 402 (PRO only). A Gradio Space on ZeroGPU is free for this account (verified by creating it). The app needs no GPU, and the Space runs without a `@spaces.GPU` function.
- EC2: no SSH or keypair. Admin access is via SSM, the secret is in Parameter Store, HTTPS comes from Caddy + sslip.io, and there's no Elastic IP (the URL changes on stop/start; that's intended because the owner stops the instance).
- S3 not used: the app keeps no persistent data by design.

## Review findings (fixed)
- Hash-bucket sign overwrite on collisions caused negative similarity for exact matches. Fixed by summing signed weights per feature. Regression covered by the retrieval tests.
- Chunk joins dropped paragraph breaks ("agreement.Remote"). Fixed, with a regression test.
- Extractive fallback showed the start of the chunk, not the matching text. It now picks the sentences that best overlap the question.
- Windows cp1252 default encoding corrupted a scripted edit (app.js) and truncated README. Repaired; all further writes use explicit UTF-8, and `.gitattributes` forces LF.
- Windows aws.exe couldn't read Git Bash /tmp paths, and a failed run could leave the secret temp file behind (deleted). Fixed with cygpath and an EXIT-trap cleanup.
- GitHub OIDC trust failed: this repo uses the immutable subject format (repo:owner@id/name@id). ci-setup now reads the real prefix from the GitHub API.
- gpt-oss cites as 【n】. Normalised to [n] so the UI citation chips work (regression test).
- The 0.05 relevance threshold could drop real matches in long chunks. Lowered to 0.03 and checked that unrelated queries stay below it.
