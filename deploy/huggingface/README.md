---
title: Personal Data Intelligence Vault
emoji: 🔒
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Deploying to Hugging Face Spaces (free, Docker)

This file is the Space's README. Its YAML header above tells Spaces to build the repo's
`Dockerfile` and route traffic to port 7860.

1. Create a new Space at huggingface.co/new-space, choose **Docker** > **Blank**.
2. Push this repository to the Space (replace `<user>`):
   ```bash
   git remote add space https://huggingface.co/spaces/<user>/personal-data-vault
   cp deploy/huggingface/README.md README.md   # Spaces reads the header from the root README
   git commit -am "Space config" && git push space main
   ```
   (Keep the normal README on GitHub; only the Space copy needs this header.)
3. In the Space's **Settings > Variables and secrets** add:
   | Name | Value |
   |---|---|
   | `PORT` | `7860` |
   | `SECRET_KEY` | a long random string (secret) |
   | `DATABASE_URL` | a free Postgres URL, e.g. from neon.tech (secret) |
   | `QDRANT_URL`, `QDRANT_API_KEY` | a free Qdrant Cloud cluster (secret) |
   | `LLM_API_KEY` (optional) | a Groq key, plus `LLM_API_BASE=https://api.groq.com/openai/v1` and `LLM_MODEL=llama-3.1-8b-instant` |

   For a quick throwaway demo you can instead set `DATABASE_URL=sqlite:///./data/vault.db`
   and leave Qdrant unset (embedded mode); data is lost when the Space restarts.
