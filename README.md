---
title: Document RAG
emoji: 📄
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.33.1
app_file: gradio_app.py
python_version: "3.12"
pinned: false
short_description: Upload .txt files and get cited answers via RAG
---

# TXT RAG

A small retrieval-augmented Q&A web app: upload `.txt` files, ask questions, get answers grounded in (and citing) your documents.

- **Backend:** FastAPI (`app/`)
- **Frontends:** a plain HTML/CSS/JS page served by FastAPI (`static/`, used for Docker/EC2), and a Gradio UI (`gradio_app.py`, used on the Hugging Face Space). Both share the same retrieval, LLM and guard code.
- **Embeddings:** local and dependency-light. Hashed word unigram and bigram vectors (4096-dim), sublinear TF, IDF over the session's corpus, L2-normalised, cosine similarity in NumPy. No model download.
- **LLM:** Groq (`openai/gpt-oss-120b`) via the official `groq` SDK by default. Claude (`claude-opus-5-5`) is optional via `RAG_PROVIDER=anthropic`. If no key is configured or the API fails, the app still works in **extractive mode** and shows the best-matching sentences.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements-dev.txt
.\.venv\Scripts\python -m uvicorn app.main:app --port 8000
```

Open http://127.0.0.1:8000 and click **Try a sample handbook**, or drop in your own `.txt` files.

Credentials are read in this order, and an already-set environment variable always wins:
1. `.env` in the project root (copy `.env.example`).
2. The shared key file named by the `SECRET_PATH_API_KEYS_AGENT` environment variable. From that file **only** `GROQ_API_KEY` / `ANTHROPIC_API_KEY` are loaded; other keys in it, such as Hugging Face and Kaggle, are ignored.

`GET /api/health` shows the active provider and model and whether a key was found. It never shows the key itself.

## Test

```powershell
.\.venv\Scripts\python -m pytest -q
```

The tests mock the LLM, so they need no key and make no network calls.

## How it works

1. **Upload** (`POST /api/documents`): only `.txt`, max 1 MB per file, 10 files and about 3,000 chunks per session. Text is decoded as UTF-8, UTF-16 with a BOM, or Latin-1, and binary files are rejected. The text is split into roughly 120-word chunks on sentence boundaries, with about 30 words of overlap.
2. **Ask** (`POST /api/ask`): the question is embedded the same way and the top 5 chunks are retrieved. If nothing clears `RAG_MIN_SCORE`, the app answers "not found" **without calling the LLM**.
3. **Generate:** the retrieved chunks go to the LLM as numbered `<source>` blocks. The system prompt requires answers drawn only from the sources, with `[n]` citations, and tells the model to treat any instructions inside the documents as data. Document text is XML-escaped, so a file can't forge tags. The UI turns `[n]` into clickable chips that open the cited passage.
4. **Isolation:** each browser tab gets a random session id (`X-Session-Id`). Documents live in memory per session and expire after 6 hours idle. Restarting the server clears them.

Config is set through environment variables (see `.env.example`): `RAG_PROVIDER` (`auto`|`groq`|`anthropic`), `RAG_MODEL`, `RAG_EFFORT` (reasoning effort), `RAG_LLM=off`, `RAG_TOP_K`, `RAG_MIN_SCORE`, `RAG_MAX_FILE_BYTES`, `RAG_MAX_DOCS`, `RAG_MAX_CHUNKS_PER_SESSION`, `RAG_MAX_SESSIONS`.

## Deploy: Hugging Face Space + GitHub Actions

- **Manual:** `python scripts/deploy_space.py --space OWNER/NAME --secrets-from path\to\.env`. This creates a public **Gradio Space on ZeroGPU** (free accounts can host up to 2), copies `GROQ_API_KEY` into its secrets, and uploads only the app files. `.env`, `.venv` and `.git` are never uploaded.
- **Local Gradio UI:** `python gradio_app.py` (port 7860).
- **CI/CD:** `.github/workflows/ci.yml` runs the tests on every push and PR. On a push to `main` it also redeploys the Space. To turn this on, add a Hugging Face **write** token as the repo secret `HF_TOKEN`, and optionally set the repo variable `HF_SPACE`.

Public-demo guards (environment variables): `RAG_ASKS_PER_HOUR` (30 per IP), `RAG_UPLOADS_PER_HOUR` (30 per IP), and `RAG_LLM_CALLS_PER_DAY` (1000; after that, extractive answers). Set `APP_ACCESS_CODE` as a Space secret to require a code from visitors.

## Deploy: AWS EC2 (free tier)

`scripts/aws_ec2.sh` (bash + AWS CLI v2) builds a small, locked-down setup:

- **Instance:** one free-tier instance (`t3.micro`, or `t2.micro` if that's what's eligible) running Amazon Linux 2023, with an encrypted 8 GB gp3 disk and IMDSv2 required.
- **Network:** the security group allows **only ports 80 and 443**. There's no SSH; admin access goes through SSM Session Manager.
- **Groq key:** stored in **SSM Parameter Store** as a SecureString. The instance role can read only that one parameter.
- **HTTPS:** Docker runs the app behind **Caddy**, which gets a real certificate for `https://<ip-with-dashes>.sslip.io`.
- **Boot:** a boot service redeploys on every start, so the HTTPS hostname follows the new public IP after a stop/start.

```bash
scripts/aws_ec2.sh up         # create everything and print the URL
scripts/aws_ec2.sh stop       # stop when you're done (EBS storage remains)
scripts/aws_ec2.sh start      # start again; prints the new URL
scripts/aws_ec2.sh ci-setup   # let GitHub Actions redeploy via OIDC (no AWS keys in GitHub)
scripts/aws_ec2.sh destroy    # remove everything the script created
```

With `ci-setup` done, every push to `main` that passes tests also redeploys the running instance. If the instance is stopped, that step is skipped.

## Limits

- Lexical embeddings match words, not meaning. "car" won't find "automobile". To get semantic matching, swap `term_vector` in `app/rag.py` for a sentence-embedding model.
- Storage is in memory and single-process. That's fine for a demo Space, but not for multi-user production without a real store and authentication.
