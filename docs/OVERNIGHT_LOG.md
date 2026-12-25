# Overnight log — JEPA-Bias (autonomous cron backstop)

Append-only record of overnight autonomous runs (cron `2c8b51322d11`).
**Nano4 is UNREACHABLE overnight** (login = password + OTP on the user's
phone), so every entry here is LOCAL + git only. Nothing in this log may
claim a nano4 state the run could not verify — unverified items are marked
as such explicitly.

---

## 2026-12-24 22:01–22:1x CST — overnight cron backstop (run 1)

### What I did (all local; each verified by real tool output)

1. **Final-report templates (user's explicit requirement).**
   `scripts/ws6_build_final_report.py` now renders a new **§F — FINAL
   headline tables** section in `docs/REPORT_V2_FINAL.html`:
   - **F.1 Main results** — JEPA-Bias (ours) vs SOTA baselines on OUR
     datasets, EN (LibriSpeech rare5k) + ZH (AISHELL-1) **in ONE table**
     (rows: no_gate / always_boost / CAR-style heuristic gate / faithful
     AFG-Bias EN track / faithful AFG-Bias ZH track / JEPA-Bias; columns:
     recall / F1 / precision / false-accept / WER|CER per language; dark-bg
     booktabs style consistent with the existing report; ours-row highlight).
   - **F.2 AFG-Bias head-to-head** — explicit answer table to "are we BETTER
     on precision, recall, false-accept?" ({EN,ZH} × {precision, recall,
     false-accept}; Δ + verdict columns) + the pre-registered decision
     criteria (plan §7) + honesty red lines.
   - **Fill mechanism**: optional artifact
     `outputs/experiments/final_v23/final_headline__v23.json` (schema in the
     builder's comment block) fills real numbers mechanically; absent →
     ⟨pending⟩ placeholders. **No numbers were invented tonight.** Both
     paths were tested: placeholder build → `docs/REPORT_V2_FINAL.html`
     (1752 KB, §F present, 0 test values); fill-path build → scratch HTML
     with TESTVAL cells + WIN/LOSS/TIE badges (discarded, never committed).
   - Headline verdict box gained line ④ (pivot pending nano4); §10 pending
     list gained the v2.3 pivot bullet.
2. **nano4 turnkey prep committed** — `experiments/slurm/` (new):
   `README.md` (order of operations + env-var table + 6 known gaps),
   `00_setup_login_node.sh` (HF model downloads incl. Qwen2-7B-Instruct
   inside FireRedASR-LLM-L, FireRedASR + SeACo-Paraformer clones, piper
   voices — URL pattern verified 200 today), `10_cuda_smoke.sbatch`,
   `01_data_download.sbatch` (resume-safe; full OpenSLR-33 AISHELL-1 chain —
   the HF mirror is PARTIAL 100/400 speakers), `02_data_build.sbatch`
   (EN base + EN scale + zh insertion builds), `20_afgb_zh_firered.sbatch`,
   `21_afgb_en.sbatch`, `30_jepa_multibackbone.sbatch.tmpl` (BLOCKED —
   injection-layer code B1.1/B1.2 not implemented; exits 1 with explanation).
   All shell scripts pass `bash -n`; executable bits set.
3. **Runner path env overrides** (backward compatible; defaults unchanged —
   old-server behavior identical): `JEPA_FR_MODEL_DIR` / `JEPA_AISH_ROOT` /
   `JEPA_SEACO_VOCAB` in `run_afgbias_firered.py`; `JEPA_WHISPER_DIR` in
   `run_afgbias_en.py`. Verified: py_compile OK; **31 unit tests pass**
   (`tests/unit/test_afgbias_firered.py` + `test_afgbias_whisper.py`);
   override-resolution scratch test passed (nano4-style env → correct paths).
4. **Plan tracking** — `docs/V2_2_PIVOT_EXPERIMENT_PLAN.md` header + §10
   ledger gained an overnight-status note. **NO experiment checkbox was
   ticked**: nothing GPU completed locally tonight; all WS-A/WS-B items stay
   open, flagged pending user return (OTP). Runbook morning checklist updated
   to point at the committed scripts.
5. **Git** — `git pull --rebase` (already up to date with origin/main) →
   local commit created. **Push to origin/main is BLOCKED by the cron
   approval policy** (remote writes need user approval) — the commit waits
   locally for the user to push (`git -C /home/apoman123/JEPA-Bias push
   origin main`). Untracked scratch files (`experiments/_*.py`, root-level
   `v2_phase4_ablations/`, `v2_ws5_suite/`) were left alone — not mine to
   commit.

### Blocked on nano4 / user OTP (pending user return — nothing fabricated)

- **All GPU experiments**: WS-A zh track (FireRedASR faithful repro), WS-A
  en track, WS-B multi-backbone (also blocked on code B1.1/B1.2), model
  downloads, CUDA verification on a compute node.
- **Handoff detached download** (nohup PID 3772669, `/work/apoman123/
  download.log`) and **CUDA smoke job 1116071**: status UNKNOWN overnight —
  cannot check without OTP. Verify first thing in the morning.
- **KeSpeech**: still unobtainable from the server (agreement/Baidu Pan);
  zh fallback = AISHELL-1 TRAIN only (deviation #1) stands unless the user
  obtains KeSpeech personally.
- **JEPA encoder/disc-head checkpoints** are not in the repo — a same-
  harness JEPA rerun on nano4 needs them transferred first (otherwise the
  headline table uses the existing WS1/WS3 anchors, clearly labeled).

### Morning checklist (exact commands; user OTP required)

0. **Push tonight's local commit** (cron policy blocked the push):
   `git -C /home/apoman123/JEPA-Bias push origin main`.
1. `ssh apoman123@nano4.nchc.org.tw` (password + OTP).
2. Handoff status: `tail -30 /work/apoman123/download.log`; check CUDA job:
   `sacct -j 1116071` (one `squeue -A MST114506` max — no watch loops).
3. `cd /work/apoman123/JEPA-Bias && git pull --rebase` (get tonight's commit).
4. `bash experiments/slurm/00_setup_login_node.sh`
   (models + repos + piper voices; idempotent).
5. CUDA: read job 1116071's result, else
   `sbatch --account=MST114506 experiments/slurm/10_cuda_smoke.sbatch`.
6. `sbatch --account=MST114506 experiments/slurm/01_data_download.sbatch`
   — resume-safe; the 14.5 GB AISHELL-1 raw corpus exceeds the dev 1h cap →
   **re-submit until the log says the aishell stage finished** (chunks
   resume via HTTP range). Verify: 400 speaker dirs under
   `data/raw/aishell1/data_aishell/wav/`.
7. `sbatch --account=MST114506 experiments/slurm/02_data_build.sbatch`
   (EN base + EN scale + zh insertion data; CPU-heavy).
8. After data ready:
   `sbatch --account=MST114506 experiments/slurm/20_afgb_zh_firered.sbatch`
   and
   `sbatch --account=MST114506 experiments/slurm/21_afgb_en.sbatch`
   (each 1×H200, 2-day cap; mail-type END,FAIL — if a stage approaches the
   cap, shard the zh cache stage per the script's comment).
9. Monitor via email (sparingly); collect
   `outputs/experiments/afgbias_{en,firered}/` artifacts.
10. Fill `outputs/experiments/final_v23/final_headline__v23.json` (schema in
    `scripts/ws6_build_final_report.py`) from the artifacts → rebuild
    `docs/REPORT_V2_FINAL.html` → §F tables fill mechanically. Never
    hand-edit the HTML; never mix protocols in one cell.

### Honesty statement

No nano4 status, download progress, or experiment number was fabricated or
guessed in this run. Every claim above was produced by local tool output
(file reads, builder runs, pytest, bash -n, curl HEAD checks). nano4 items
are marked pending/unknown, not assumed.

---

## 2026-12-25 11:42 trigger / ~12:35 CST executed — backstop run 2
(first successful run after the GPU-503 failure streak)

### Context

Runs at 2026-12-25 04:46 / 07:54 / 08:55 / 10:41 CST all failed with an
agent-runtime GPU error (HTTP 503: "CUDA sees 0 of the 1 GPUs chosen") —
infrastructure, not the task. No work happened during that window; this run
is the first successful backstop since 2026-12-24 22:1x.

### What I did (all local; each verified by real tool output)

1. **Git state** — `git fetch` + `rev-list --left-right --count
   origin/main...HEAD` → **0 / 0**. HEAD == origin/main == `17ef473`:
   the 2026-12-24 overnight commit (report §F templates + slurm suite +
   runner env overrides) **is on origin/main** — run 1's "push blocked by
   cron approval policy" item is RESOLVED (who pushed is unverified).
   Working tree clean except the same untracked scratch files run 1 left
   alone (`experiments/_*.py`, `v2_phase4_ablations/`, `v2_ws5_suite/`,
   `scripts/_ws3_zh_probe.py` — not mine to commit).
2. **Report builder re-verified** — placeholder build to scratch: exit 0,
   1752 KB; §F present; **86 ⟨pending⟩ placeholders; ZERO WIN/LOSS/TIE
   verdict badges inside §F** (the 12 whole-word WIN matches elsewhere in
   the doc are the pre-existing WS1/WS3 anchor results parsed from real
   artifacts — not fabrications). Digit-stripped diff vs the committed
   `docs/REPORT_V2_FINAL.html`: identical except the generation timestamp
   → the committed report is current; left unchanged (no churn commit).
3. **Slurm suite re-verified** — all 6 scripts pass `bash -n`;
   `experiments/slurm/README.md` consistent with the run-1 checklist.
4. **No new artifacts** — `outputs/experiments/` unchanged: no
   `afgbias_en/`, no `afgbias_firered/`, no `final_v23/`. Consistent with
   experiments still waiting on nano4/OTP. Nothing to pull (remote
   unchanged).
5. **Plan tracking** — NO checkbox changes: nothing new completed locally
   during the failure streak; all WS-A/WS-B GPU items stay open, pending
   user return (OTP).

### Blocked on nano4 / user OTP (pending user return — unchanged)

- All GPU experiments (WS-A zh/en tracks, WS-B), model downloads, CUDA
  verification on a compute node.
- Handoff detached download (nohup PID 3772669, `/work/apoman123/
  download.log`) and CUDA smoke job 1116071: status UNKNOWN — cannot check
  without OTP.
- KeSpeech still unobtainable from the server (zh fallback = AISHELL-1
  TRAIN only, deviation #1, stands).
- JEPA encoder/disc-head checkpoints not in the repo — same-harness JEPA
  rerun on nano4 needs them transferred first (otherwise headline table
  uses the existing WS1/WS3 anchors, clearly labeled).

### Checklist status

Run 1's morning checklist above remains valid and exact. **Item 0
(pushed tonight's commit) is DONE — skip it.** Everything else awaits the
user's OTP.

**NEW this run**: the local commit carrying this log entry (latest commit
on `main`, see `git log -1`) is **waiting for the user to push** —
`git push origin main` was again blocked by the cron approval policy
(remote writes need a present user). On return:
`git -C /home/apoman123/JEPA-Bias push origin main`, then follow the
checklist above.

### Honesty statement

No nano4 status, download progress, or experiment number was fabricated
or guessed in this run. The builder re-run produced placeholders only;
all claims verified by local tool output (git rev-list, builder exit 0 +
section-F scan, bash -n, directory listings).