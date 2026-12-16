"""Deploy this app to a Hugging Face Gradio Space (ZeroGPU hardware).

Usage:
  python scripts/deploy_space.py --space OWNER/NAME [--secrets-from PATH_TO_ENV]

Auth: HF_TOKEN env var (CI) or the cached `hf auth login` token (local). Needs write access.
--secrets-from copies only GROQ_API_KEY (and APP_ACCESS_CODE if present) from that file
into the Space's secrets; values are never printed.
Only an explicit allow-list of files is uploaded, so .env, .venv, .git never leave the machine.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
UPLOAD = ["app/*.py", "static/*", "samples/*.txt", "gradio_app.py", "requirements.txt", "README.md"]
SECRET_KEYS = ("GROQ_API_KEY", "APP_ACCESS_CODE")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", default=os.getenv("HF_SPACE", "abhishek-1-gglacc/txt-rag"))
    ap.add_argument("--secrets-from", help="dotenv file to copy GROQ_API_KEY from")
    ap.add_argument("--private", action="store_true", help="create the Space as private (default public)")
    args = ap.parse_args()

    api = HfApi(token=os.getenv("HF_TOKEN") or None)
    # Gradio SDK on ZeroGPU: the free hosting option (Docker/Gradio on cpu-basic need PRO).
    api.create_repo(args.space, repo_type="space", space_sdk="gradio", space_hardware="zero-a10g",
                    private=args.private, exist_ok=True)
    print(f"Space ready: {args.space}")

    if args.secrets_from:
        from dotenv import dotenv_values

        values = dotenv_values(args.secrets_from.strip().strip('"'))
        for key in SECRET_KEYS:
            if values.get(key):
                api.add_space_secret(args.space, key, values[key])
                print(f"Secret set: {key}")
        if not values.get("GROQ_API_KEY"):
            print("WARNING: GROQ_API_KEY not found in that file; the Space will answer extractively.")

    commit = api.upload_folder(
        repo_id=args.space,
        repo_type="space",
        folder_path=ROOT,
        allow_patterns=UPLOAD,
        commit_message=os.getenv("DEPLOY_MESSAGE", "Deploy TXT RAG"),
    )
    print(f"Uploaded: {commit.commit_url if hasattr(commit, 'commit_url') else commit}")
    print(f"Space page: https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
