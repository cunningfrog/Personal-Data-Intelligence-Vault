"""Deploy this repo to a Hugging Face Docker Space (free CPU, runs as one container).

Used by .github/workflows/deploy-hf.yml, and can be run by hand:

    HF_TOKEN=hf_xxx python -m scripts.deploy_hf_space            # deploy
    python -m scripts.deploy_hf_space --dry-run --out /tmp/space  # just build the Space folder

Creates the Space if it does not exist (named <your-hf-username>/personal-data-vault unless
HF_SPACE is set), uploads the app with a Space README header, and passes optional LLM settings
through as Space secrets/variables.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INCLUDE = ["app", "Dockerfile", "requirements.txt", ".dockerignore", "LICENSE", "README.md"]
SPACE_HEADER = """---
title: Personal Data Intelligence Vault
emoji: 🔒
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 8000
pinned: false
short_description: Securely search and chat with your own documents (RAG)
---

"""


def build_space_folder(out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    for name in INCLUDE:
        src = ROOT / name
        dst = out / name
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
    readme = out / "README.md"
    readme.write_text(SPACE_HEADER + readme.read_text(encoding="utf-8"), encoding="utf-8")
    return out


def deploy(folder: Path) -> str:
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set. Add it as a GitHub Actions secret (see README).")
    api = HfApi(token=token)
    space = os.environ.get("HF_SPACE") or f"{api.whoami()['name']}/personal-data-vault"
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)

    # Optional: a free Groq (or any OpenAI-compatible) key for full LLM answers.
    if os.environ.get("LLM_API_KEY"):
        api.add_space_secret(space, "LLM_API_KEY", os.environ["LLM_API_KEY"])
        api.add_space_variable(
            space, "LLM_API_BASE", os.environ.get("LLM_API_BASE") or "https://api.groq.com/openai/v1"
        )
        api.add_space_variable(space, "LLM_MODEL", os.environ.get("LLM_MODEL") or "llama-3.1-8b-instant")
    # Optional: permanent storage instead of the Space's temporary disk.
    for name in ("DATABASE_URL", "QDRANT_URL", "QDRANT_API_KEY", "SECRET_KEY"):
        if os.environ.get(name):
            api.add_space_secret(space, name, os.environ[name])

    api.upload_folder(
        folder_path=str(folder),
        repo_id=space,
        repo_type="space",
        commit_message=f"Deploy {os.environ.get('GITHUB_SHA', 'local')[:7]} from GitHub",
        delete_patterns=["*", "!.gitattributes"],  # mirror the folder exactly
    )
    return space


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true", help="build the Space folder only")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    folder = build_space_folder(a.out or Path(tempfile.mkdtemp(prefix="space-")))
    if a.dry_run:
        print(f"Space folder ready at {folder}")
        return
    space = deploy(folder)
    print(f"Deployed. Build logs: https://huggingface.co/spaces/{space}")
    print(f"App URL (after the build finishes): https://{space.replace('/', '-').replace('_', '-').lower()}.hf.space")


if __name__ == "__main__":
    main()
