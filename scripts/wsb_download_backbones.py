#!/usr/bin/env python
"""Download the WS-B backbone checkpoints into the server HF cache.

Fetches ASLP-lab/OSUM (Whisper-encoder + Qwen2-LLM open speech
understanding model, arXiv:2501.13306) and moonshotai/Kimi-Audio-7B
(arXiv:2504.18425), in that order so the OSUM-based runner unblocks
first. Idempotent: huggingface_hub resumes cached files. Run under
~/JEPA-Bias/.venv-gpu with stdout redirected to
logs/hf_download_wsb.log; completion marker: the ALL_DONE line.
"""
from huggingface_hub import snapshot_download

REPOS = ("ASLP-lab/OSUM", "moonshotai/Kimi-Audio-7B")

for repo in REPOS:
    print(f"[dl] {repo} start", flush=True)
    path = snapshot_download(repo)
    print(f"[dl] {repo} done -> {path}", flush=True)
print("[dl] ALL_DONE", flush=True)