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

---

## 2026-12-25 ~21:00 CST — backstop run 3 (evening verification after user's active day)

### Context

- The 19:43 CST cron run failed with an agent-infrastructure "Connection
  error" before producing output — nothing was logged by that run.
- The user returned ~12:35–13:15 CST and was active on nano4 (OTP OK).
  Per the plan file's own status entries (user-recorded, ~13:15):
  setup 1122113 ✅ done (FireRedASR-LLM-L + Whisper-v3 + clones + piper),
  CUDA smoke 1122220 ✅ passed (H200, torch 2.11.0+cu128), data-dl
  1122112 RUNNING, chain queued: 1122231 (02_data_build) →
  1122232 (20_afgb_zh) + 1122233 (21_afgb_en). WS-C subagent complete
  (f5ecc1b / 7145c1d / e16723b / 7525da3; 281 unit tests pass; C1/C3/C4
  boxes ticked in 3aa4d09). **This run has no OTP → nano4 NOT live-verified;
  the above is quoted from the plan file, not re-checked.**

### What I did (local + git; each verified by real tool output)

1. **Git** — `git fetch` + rev-list → HEAD == origin/main == `3aa4d09`
   (0/0). All user + WS-C work is already pushed; nothing to pull.
2. **STALE REPORT FOUND + FIXED** — WS-C commit `f5ecc1b` changed
   `scripts/ws6_build_final_report.py` (display-layer arm relabels,
   glossary, §7.6 rescope) but `docs/REPORT_V2_FINAL.html` was never
   rebuilt (last built at `17ef473`, 12-24). Rebuilt with the current
   builder: exit 0, 1754 KB. Diff vs the stale committed version:
   **24 lines, wording-only** — CAR-style/AFG-Bias-inspired relabels,
   §7.6 rescoped off "multi-SOTA" with audit disclosures, F.1 title
   rescoped ("faithful AFG-Bias rows fill after WS-A"), done-list text.
   **Zero numeric changes**; §F still renders **86 ⟨pending⟩
   placeholders, no verdict badges — no invented numbers.**
3. **Turnkey suite re-verified** — all 6 `experiments/slurm/` scripts
   pass `bash -n`.
4. **Plan tracking** — NO checkbox changes this run: the WS-C boxes
   (C1.1–C1.4, C3.1–C3.3, C4.1) were already ticked by the user/subagent
   in `3aa4d09`; WS-A/WS-B GPU items remain open.
5. **Untracked leftovers — noted, untouched** (not mine to commit/delete):
   6 underscore-prefixed scratch scripts (Dec 21–24) + root-level
   `v2_phase4_ablations/` and `v2_ws5_suite/`, which are STALE PARTIAL
   copies of `outputs/experiments/v2_*` (the outputs versions are
   supersets, except `ws5_metrics_audit.json` differs). User's call:
   commit or delete.

### Next checklist (for the user at a terminal — needs OTP; not for cron)

1. nano4: `sacct -j 1122112,1122231,1122232,1122233` (+ one
   `squeue -A MST114506` max — no watch loops); tail job logs; verify
   data-dl finished incl. AISHELL-1 400-speaker check before trusting
   1122231→232/233.
2. Collect artifacts locally (`rsync`/`scp`) →
   `outputs/experiments/afgbias_{firered,en}/`.
3. Fill `outputs/experiments/final_v23/final_headline__v23.json`
   (schema in the builder's comment block) → rebuild
   `docs/REPORT_V2_FINAL.html` → §F fills mechanically. Never hand-edit
   the HTML.
4. Decide on the untracked leftovers above.

### Honesty statement

No nano4 status, download progress, or experiment number was fabricated
or guessed in this run. nano4 job claims are explicitly attributed to the
plan file's user-recorded status (~13:15), NOT live-verified (no OTP).
All local claims verified by tool output (git rev-list 0/0, builder exit
0 + placeholder count, normalized HTML diff, bash -n, diff -rq).

**Push status**: this run's commit (the latest commit on `main`, see
`git log -1` — rebuilt report + this log entry) is **1 ahead of
origin/main**; `git push origin main` is blocked by the cron approval
policy (remote writes need a present user). On return:
`git -C /home/apoman123/JEPA-Bias push origin main`, then
`git pull --rebase` on nano4.

---

## 2026-12-25 22:14 CST — backstop run 4 (verification-only; run 3's pending push is RESOLVED)

### Context

Run 3 (~21:00 CST) left commit `eb51215` (rebuilt report + run-3 log)
**1 ahead** of origin/main with the push blocked by the cron approval
policy. This run confirmed via `git ls-remote origin main` (remote
ground truth) that origin/main **now points at `eb51215`** — the push
landed (~21:03 CST; the local remote-tracking ref and FETCH_HEAD were
updated 21:03:54, seconds after the 21:03:44 commit; who/what pushed is
unverified). Run 3's "on return: push" item is **DONE — skip it**.

### What I did (local + git; each verified by real tool output)

1. **Git sync** — `git fetch` + `ls-remote` ground truth + rev-list:
   HEAD == origin/main == `eb51215` (0/0). Nothing to pull; working tree
   clean except the same untracked scratch leftovers (6 `_*` scripts +
   `v2_phase4_ablations/` + `v2_ws5_suite/` — untouched, user's call, as
   noted in runs 1–3).
2. **Report currency** — builder last touched `f5ecc1b` (13:07) < report
   rebuilt in `eb51215` (21:03) → the committed `docs/REPORT_V2_FINAL.html`
   is current; no rebuild, no churn commit. Scoped §F re-verified:
   **86 ⟨pending⟩ placeholders, 0 WIN/LOSS/TIE verdict badges**; doc-wide
   pending count is also 86 → no stray placeholders outside §F. File 1765 KB.
3. **Turnkey suite** — all 7 files in `experiments/slurm/` (6 runnable
   scripts + `30_jepa_multibackbone.sbatch.tmpl`) pass `bash -n`.
4. **Artifacts** — `outputs/experiments/` still has no
   `afgbias_{en,firered}/` and no `final_v23/` — consistent with the GPU
   chain still running/waiting on nano4 (NOT live-verified; no OTP).
5. **Plan tracking** — NO checkbox changes: plan file unchanged since
   `3aa4d09` (13:08); nothing new completed locally since run 3; WS-A/WS-B
   GPU items remain open, pending user return.
6. **This log entry** — committed; push attempted immediately after (see
   push status below).

### Blocked on nano4 / user OTP (unchanged from run 3)

GPU chain per the plan file's user-recorded status (~13:15): data-dl
1122112 running → 02_data_build 1122231 → 20_afgb_zh 1122232 +
21_afgb_en 1122233 queued. Not live-verified by this run. Artifact
collection, `final_headline__v23.json` fill, and report rebuild all await
the user at a terminal.

### Morning checklist

Run 3's checklist above remains valid and exact. **Its push step is no
longer needed — skip.** First nano4 action:
`sacct -j 1122112,1122231,1122232,1122233` (+ at most one
`squeue -A MST114506` — no watch loops); verify data-dl completion incl.
the AISHELL-1 400-speaker check before trusting the 1122231→232/233 chain.

### Honesty statement

No nano4 status, download progress, or experiment number was fabricated
or guessed in this run. nano4 chain claims are attributed to the plan
file's user-recorded status (~13:15), not live-verified. All local claims
verified by tool output (`ls-remote` ground truth, rev-list 0/0,
`bash -n`, scoped §F placeholder/badge counts).

**Push status**: `git push origin main` was attempted right after this
entry was committed. If the cron approval policy blocked it, the commit
stays local — on return: `git -C /home/apoman123/JEPA-Bias push origin
main`. Note: the overnight commits of runs 1–3 all reached origin/main
without observed user action (actor unverified), so this may resolve the
same way.

## 2026-12-25 23:25 CST — backstop run 5 (first WS-A LIVE monitoring run on local 551a-t)

Platform per directive: `ssh apoman@192.168.39.171` (key auth, no OTP);
GPU1 = RTX PRO 6000 Blackwell 97887 MiB; GPU0 = Qwen4 serve — untouched.
**Server logs run on UTC; CST = UTC+8** (a `[exp 15:24]` log line =
23:24 CST) — don't misread staleness.

### Both tracks ALIVE, zero errors, no intervention

`ps`: zh PID 310384 (`run_afgbias_firered.py --stage all --batch 64`),
en PID 310385 (`run_afgbias_en.py --stage all --batch 32`) — both
started 22:22 CST (the batch-escalation restart per `6c220e7`). Grep for
Traceback/OOM/CUDA-error/RuntimeError over both full logs: **0 hits**.

### Stage status (from logs + artifacts, all live-read)

- **zh** (batch 64): smoke ✓ 22:22:42 (TF top-1 agreement 6/6) →
  carprobe ✓ 22:22:53 (**retr@5=0.950 / AUC=0.971**, identical to
  pre-restart → determinism ✓; `carprobe.json` written by this run) →
  **cache RUNNING**: shard 10 done 23:24:59, ~5.6 min/shard @ 10k utts
  (shards 0+2 pre-existing, skipped). Total shard count not printed in
  log — cache-finish ETA unknown from logs alone. Then train → eval →
  analyze.
- **en** (batch 32): cache skip ✓ → trainproj ✓ 22:29:37 (424s, 12
  epochs, loss 4.5954→0.6610, best val_auc **0.9826 @ ep3**; loss
  trajectory identical to pre-restart ✓) → taucal ✓ (**tau=4, AUC=0.9713**
  → `taucal.json`) → **trainmod STARTED 23:23:48** after 53 min TTS-pseudo
  build (19040 items, 18740 TTS pseudo, pool=4685). Remaining: alpha →
  score → e2e → analyze.

### VRAM (GPU1)

Total 27.6 GB / 97.9 GB (28%), util 76%; per-process: zh 19.2 GB (cache
encoding), en 8.9 GB (trainmod just started — peak not yet visible).
§6.1 heavy-stage target ~78 GB: **watch en trainmod VRAM peak next run**;
if it stays far under target, note "could scale batch further" (no
self-restart per policy). GPU0 (PID 285739, 49.5 GB) = serve, untouched.

### Housekeeping

- `git pull --rebase`: already up to date; HEAD == origin/main ==
  `6c220e7` (pivot + escalation commits already on origin — same
  unobserved-actor pattern as runs 1–3). Working tree clean except the
  known untracked leftovers (`_*` scratch + `v2_phase4_ablations/` +
  `v2_ws5_suite/`) — untouched.
- No plan checkboxes touched: cache + trainmod in progress = nothing
  completed. No `final_v23/` artifacts yet (expected — both tracks
  incomplete).
- Honesty: every number above came from this run's live ssh reads (ps,
  nvidia-smi, log tails/heads, artifact jsons). Nothing fabricated; cache
  total-shard count explicitly marked unknown rather than guessed.
## 2026-12-26 00:27 CST — backstop run 6 (EN track DONE; ZH track crashed in eval — vocab-width bug, no restart per policy)

### EN track: COMPLETE (clean exit, zero errors)

Full pipeline finished post-escalation-restart (all times CST): trainproj
✓ 23:29 (424s, trajectory identical ✓) → taucal ✓ (tau=4, AUC=0.9713) →
trainmod ✓ 23:39 (919s; 19040 items, 18740 TTS pseudo, pool=4685) →
alpha ✓ 23:39 (sweep 0.4/0.8/1.6/3.2 → F1 0.133/0.133/0.100/0.067,
anti_fa 0.000 all) → score ✓ → e2e ✓ 23:56 (s20261221/22/23 ×
n0/100/500/1000/2000; recall 0.110–0.140, fa 0.000, wer 0.112–0.140) →
analyze ✓ 23:56:22 (`comparison_en_scale.md/.csv`, 105 rows, 7 arms × 5
N). Artifacts: `outputs/experiments/afgbias_en/` (afgen_results ×3,
alpha.json, taucal.json, car/, checkpoints/, comparison_*). Log grep for
Traceback/error: 0 hits. Process exited on its own.

### ZH track: DIED in eval — deterministic vocab-width bug (flagged, NOT restarted)

- train ✓ DONE 00:17:54 (5 ep, 2790s; L_hw 4.8514→3.7074, L_gate
  0.6486→0.6697, retr@5 0.7464; `module.pt` 175 MB saved).
- eval started 00:17:55; `[eval:dev:base]` ✓ 00:18:58 (recall 0.0382,
  cer 0.073, anti_fa 0.0, 51.1s) → then crash on the seaco-dev **afg**
  arm (first biased `generate()`):
  `RuntimeError: tensor a (152064) must match tensor b (151647) at dim 1`
  at `experiments/afgbias_firered.py:736` (`scores.float() + alpha*bias`).
- Diagnosis (read-only): bias module + mask built with
  `vocab_size=len(tokenizer)=151647` (line 523, incl. <speech> token), but
  the Qwen2-7B-Instruct LM head emits 152064-wide logits (padded vocab;
  417-id gap). Train (teacher-forced, module-internal logits) and carprobe
  (retrieval) never hit the add — eval's biased arm is the first contact,
  hence smoke/carprobe/train all passed. Deterministic → restart would
  re-crash at the same point; per policy NO restart, flagged for user.
- Recovery path after code fix: `--stage eval` then `--stage analyze`
  (stages individually selectable; eval loads `module.pt` — no retrain
  needed). Minimal-fix candidate: zero-pad `bias` to `scores.shape[-1]`
  in `AfgFRBiasProcessor.__call__` (extra ids are padding vocab). Fix
  decision left to user/Edith — not a monitoring intervention.
- No `eval_results.json` (written only after all eval arms); analyze not
  run. `final_v23/` still absent (expected — zh track incomplete).

### GPU1 / GPU0

GPU1 idle (2 MiB, 0%) — both processes gone (en finished, zh crashed);
nothing left to protect. GPU0 serve untouched (52.7 GB, 95%). en
trainmod VRAM peak not observed (stage finished between runs 5 and 6).

### Housekeeping

- `git pull --rebase`: up to date; HEAD `eb6e28a` (run 5) still 1 ahead
  of origin/main `6c220e7` — push blocked by cron policy (hash in report).
  Untracked `experiments/_*.py` scratch: untouched.
- No plan checkboxes touched (zh eval/analyze incomplete; en done but
  final_v23 + report §F are parent's step).
- Honesty: all numbers from this run's live ssh reads (ps, nvidia-smi,
  log greps, artifact ls) + local read-only code inspection. The 417-id
  gap and fix candidate are inferences from the traceback + code, marked
  as such; nothing fabricated.

## 2026-12-26 01:29 CST — backstop run 7 (idle check; vocab fix NOW EXISTS locally, uncommitted, NOT on server)

- No `run_afgbias` processes; GPU1 idle (2 MiB, 0%). GPU0 serve untouched
  (67.9 GB, 90%). EN track unchanged: complete, artifacts in
  `outputs/experiments/afgbias_en/`; `final_v23/` still absent (parent
  step). ZH track unchanged: dead at the same vocab-width bug
  (`afgbias_firered.py:736`); `module.pt` + `carprobe.json` intact; no
  `eval_results.json`.
- NEW since run 6: the zero-pad fix is present in the LOCAL repo
  (`/home/apoman123/JEPA-Bias/experiments/afgbias_firered.py`, unstaged):
  `AfgFRBiasProcessor.__call__` pads `bias` to `scores.shape[-1]` with
  zeros — matches run-6's minimal-fix candidate. Applied by user/Edith,
  not by monitoring. NOT committed, NOT pushed, and the SERVER copy
  (551a-t `~/JEPA-Bias/experiments/afgbias_firered.py`, verified via ssh
  sed) still lacks the pad block. Local `git pull --rebase` blocked by
  these unstaged changes (did not stash — user's work in flight); fetch
  shows origin has nothing new. Local main 2 ahead of origin
  (`eb6e28a` + `134c42c`); push still blocked by cron policy.
- Resume path for zh (unchanged): commit+push fix (parent) → sync to
  server → `--stage eval` then `--stage analyze` (module.pt intact, no
  retrain). No restart attempted this run: server code unfixed → would
  re-crash deterministically.
- Honesty: all claims from this run's live ssh reads + local git diff;
  fix authorship inferred from unstaged diff timestamp/content, marked as
  inference. No plan checkboxes touched.

## 2026-12-26 02:30 CST — backstop run 8 (fix SHIPPED; zh eval+analyze COMPLETED — but results look wrong; flag for diagnosis)
- Since run 7: vocab fix committed `739de45` (01:30:17 CST) and PUSHED to
  origin (local main == origin/main, 0 ahead); server repo synced to
  `739de45` — pad block verified present in server working file
  `~/JEPA-Bias/experiments/afgbias_firered.py` (~L736-743) via ssh.
- ZH track RESUMED (by user/parent/Edith — NOT this backstop): eval ran
  ~01:31-01:44 CST, completed with zero errors (hook/proc mismatch=0 on
  every batch; no new Traceback), wrote `eval_results.json`; analyze stage
  ran 01:44:58 CST and printed final comparison table + Deviations to log;
  process exited cleanly. GPU1 now idle (2 MiB, 0%); GPU0 serve untouched.
- ⚠ FLAG — zh eval numbers are BAD (mechanically fine, scientifically
  suspect): seaco-dev base CER 7.30% / R 3.8 vs paper 1.74% / 71.1;
  afg CER 115.18% / R 4.6 vs paper 1.57% / 79.4. seaco-test base 13.45% /
  3.5; afg 134.26% / 4.0 vs paper 1.91% / 76.4. Harness: recall 0.0 on
  ALL afg arms, anti-false-accept 0.0, CER climbs with n (n0 0.388 →
  n2000 1.736) vs base 0.337. Bias appears to corrupt transcription
  (~16-19x CER) with only marginal recall gain → needs diagnosis (alpha /
  bias direction / harness hotword matching) BEFORE any headline claim.
  Not a backstop fix — flagged for user/Edith.
- Minor: zh analyze printed the table to log but wrote NO comparison_zh*
  file into `outputs/experiments/afgbias_firered/` (EN wrote
  comparison_en_scale.md/.csv) — verify intended.
- EN: unchanged, complete since 23:56 CST; artifacts intact.
- `final_v23/` still absent. Both tracks now mechanically complete →
  headline + §F are parent's next step, WITH the zh caveat above.
- Git: `pull --rebase` clean (fix already on origin). Untracked scratch
  files left untouched. This log entry committed; push likely blocked by
  cron policy → parent please push.
- Honesty: all claims from this run's live ssh reads + local git; who
  resumed zh is inferred (timestamp evidence), marked as such. No plan
  checkboxes touched.

## Run 9 — 2026-12-26 03:32 CST (monitoring backstop)
- All healthy, unchanged since run 8 (~1h ago): no run_afgbias processes;
  GPU1 idle (2 MiB, 0%); GPU0 (foreign serve) untouched.
- ZH: pipeline complete (~01:44 CST); numbers still anomalous (afg CER
  115–134%, recall ~4% vs paper ~76–88%) — diagnosis still outstanding
  (parent/Edith). No comparison_zh* file; final_v23 absent.
- EN: complete since 23:56 CST; artifacts intact.
- Git: pull --rebase clean; local main still 1 ahead of origin
  (acdd079) — parent please `git -C /home/apoman123/JEPA-Bias push origin
  main`. This entry committed; push likely blocked by cron policy.

## Run 10 — 2026-12-26 04:33 CST (monitoring backstop)
- All healthy, unchanged since run 9 (~1h ago): no run_afgbias processes;
  GPU1 idle (2 MiB, 0%); GPU0 (foreign serve) untouched.
- ZH: complete since ~01:44 CST; numbers still anomalous (afg CER
  115–134%, recall ~4% vs paper ~76–88%) — diagnosis still outstanding
  (parent/Edith). No comparison_zh* file; final_v23 absent.
- EN: complete since 23:56 CST; artifacts intact
  (comparison_en_scale.md/.csv, 105 rows).
- Git: pull --rebase clean, up to date with origin; local main now 2
  ahead (acdd079 run-8 log, 1bea0c6 run-9 log) — parent please
  `git -C /home/apoman123/JEPA-Bias push origin main`. This entry
  committed; push likely blocked by cron policy.
- Note: untracked scratch file experiments/_afgb_diag.py (dated
  2026-12-24, gate/bias-flip diagnostic) remains uncommitted —
  pre-existing, left as-is; no plan checkboxes touched.

## Run 11 — 2026-12-26 05:34 CST (monitoring backstop)
- Idle check, all unchanged since run 10. No `run_afgbias` processes;
  GPU1 idle (2 MiB, 0%); GPU0 (foreign Qwen4 serve) untouched.
- ZH: complete since ~01:44 CST; numbers still anomalous (afg CER
  115–134%, recall ~4% vs paper ~76–88%) — diagnosis still
  outstanding (parent/Edith). Server `afgbias_firered/` holds
  carprobe.json, eval_results.json, module.pt; still no
  `comparison_zh*` artifact; `final_v23/` absent.
- EN: complete since 23:56 CST; artifacts intact
  (comparison_en_scale.md/.csv, 105 rows).
- Git: `pull --rebase` clean; this run-11 entry committed; local main
  ahead of origin → parent please
  `git -C /home/apoman123/JEPA-Bias push origin main`. No plan
  checkboxes touched.

## Run 12 — 2026-12-26 06:35 CST (backstop, light touch)
- All healthy, unchanged since run 11. No `run_afgbias` processes; GPU1 idle
  (2 MiB, 0%); GPU0 (foreign Qwen4 serve) untouched.
- ZH: complete; numbers still anomalous (afg CER 115–134%, recall ~4% vs paper
  ~76–88%) — diagnosis still outstanding (parent/Edith). `afgbias_firered/`
  holds carprobe.json / eval_results.json / module.pt; still no
  `comparison_zh*` artifact; `final_v23/` absent.
- EN: complete since 23:56 CST; artifacts intact
  (comparison_en_scale.md/.csv, 105 rows).
- Git: `pull --rebase` clean; this run-12 entry committed; local main
  5 ahead of origin → parent please
  `git -C /home/apoman123/JEPA-Bias push origin main`. No plan
  checkboxes touched.

## Run 13 — 2026-12-26 07:36 CST (backstop, light touch)
- All healthy, unchanged since run 12. No `run_afgbias` processes; GPU1 idle
  (2 MiB, 0%); GPU0 (foreign Qwen4 serve, 72 GB/98%) untouched.
- ZH: complete; numbers still anomalous (afg CER 115–134%, recall ~4% vs paper
  ~76–88%; harness recall 0.0 across all seeds) — diagnosis still outstanding
  (parent/Edith). Still no `comparison_zh*` artifact; `final_v23/` absent.
- EN: complete since 23:56 CST; artifacts intact
  (comparison_en_scale.md/.csv, 105 rows).
- Git: `pull --rebase` clean; this run-13 entry committed; local main
  6 ahead of origin → parent please
  `git -C /home/apoman123/JEPA-Bias push origin main`. No plan
  checkboxes touched.

## Run 14 — 2026-12-26 08:37 CST (backstop, light touch)
- All healthy, unchanged since run 13. No `run_afgbias` processes; GPU1 idle
  (2 MiB, 0%); GPU0 (foreign Qwen4 serve, 72 GB) untouched.
- ZH: complete; numbers still anomalous (afg CER 115–134%, recall ~4% vs paper
  ~76–88%; harness recall 0.0 across all seeds) — diagnosis still outstanding
  (parent/Edith). Still no `comparison_zh*` artifact; `final_v23/` absent.
- EN: complete; artifacts intact (comparison_en_scale.md/.csv, 105 rows).
- Note: untracked `experiments/_afgb_diag.py` is a stale 2026-12-24 EN
  diagnostic scratch file, not new activity.
- Git: `pull --rebase` clean; local main still 6 ahead of origin (parent has
  not pushed yet) → parent please
  `git -C /home/apoman123/JEPA-Bias push origin main`. No plan
  checkboxes touched.

## Run 15 — 2026-12-26 09:38 CST (backstop, light touch)

- No `run_afgbias` processes; GPU1 idle (2 MiB, 0%). GPU0 (foreign Qwen4,
  72 GB) untouched. Nothing to restart — both tracks already complete.
- ZH: complete; numbers still anomalous (afg CER 115–134%, recall ~4% vs
  paper ~76–88%). Diagnosis still pending (parent/Edith). Still no
  `comparison_zh*` artifact; `final_v23/` absent. EN: complete; artifacts
  intact (105 rows).
- Git: `pull --rebase` clean; this log entry committed; local main now 8
  ahead of origin → parent please push. No plan checkboxes touched.
- Note: untracked scratch files grew (`experiments/_investigate_e2e.py`
  appeared) — likely parent's zh-anomaly diagnosis; not committed.

## Run 16 — 2026-12-26 10:39 CST (backstop, light touch)

- No `run_afgbias` processes; GPU1 idle (2 MiB, 0%). GPU0 (foreign Qwen4,
  72 GB) untouched. Nothing to restart — both tracks complete, unchanged
  since run 15.
- ZH: complete; tail still shows anomalous table (SeACo afg CER 115–134%
  vs paper ~1.6–1.9%; harness JSON shows hotword_recall 0.0 across
  afg_n0/n100 variants). Diagnosis appears in progress by parent (new
  untracked scratch: `experiments/_afgb_diag.py`, `_test_modea.py`,
  `_test_prealloc_fill.py`, `_test_gpu_post.py`,
  `scripts/_ws3_zh_probe.py`). No `comparison_zh*` artifact; `final_v23/`
  absent. EN: complete; 105-row comparison intact.
- Git: `pull --rebase` clean; this log entry committed; local main still 9
  ahead of origin after this commit → parent please push. No plan
  checkboxes touched.

### Run 17 — 2026-12-26 11:40 CST (backstop, light touch)
- No `run_afgbias` processes; GPU1 idle (2 MiB, 0%). GPU0 (foreign) 34.8 GB / 99% — untouched.
- Both tracks complete, unchanged since run 16. ZH harness JSON still shows
  hotword_recall 0.0 (anomaly under active diagnosis); EN 105-row comparison intact.
- Parent activity since run 16: committed `46068f7` (zh eval occ-detection fix —
  space-stripped token matching) and **pushed**; local main now IN SYNC with origin
  (0 ahead / 0 behind) — push blocker resolved. Parent still iterating (unstaged
  edits to `experiments/run_afgbias_firered.py`; new scratch probes
  `_investigate_e2e.py`, `_zh_bias_probe.py`) — left alone.
- `pull --rebase` skipped (would stash parent's unstaged WIP); `git fetch` confirms
  no divergence. This log entry committed alone. `final_v23/` still absent.

### Run 18 — 2026-12-26 12:41 CST (backstop, light touch)
- No `run_afgbias` processes; GPU1 idle (2 MiB, 0%). GPU0 (foreign Qwen4) 44 GB /
  91% — untouched. Nothing to restart.
- **ZH rep3.0 eval re-run COMPLETED ~12:27 CST** (log [exp 04:27 UTC] = analyze):
  harness recall no longer pinned at 0.0 (afg variants 0.14–0.1775 vs base
  0.1375 — tokenization fix `5f66c10` effective); SeACo afg CER 3.2–3.9%
  (rep3.0 fixed repetition-loop explosion, was 14%+; paper 1.6–1.9%). Recall
  gap vs paper (25–29 vs 71–88) stands — recorded honestly as deviation.
  `eval_results.json` + `eval_results_rep1_baseline.json` + `bc_probe.json`
  written 12:16–12:27. One historical Traceback in zh log (pre-fix era), none
  in the re-run.
- EN: complete since 12-25 15:56, unchanged (105-row comparison intact).
- Parent activity since run 17: 4 new commits — `5f66c10` (zh harness
  tokenization + decode padding fixes), `884cd15`/`14b867c` (rep_penalty knob),
  `8fd5858` (plan doc: diagnosis→fix journey + B/C findings) — **all pushed**
  (origin/main == local == `8fd5858`). New plan direction (Multi-SOTA pivot):
  Tier-2 reimplementations in flight (4 subagents), ZH utt-gate bug fix in
  progress (Edith), Tier-3 cite_only. Parent WIP (plan doc edit + untracked
  probes) left alone; `pull --rebase` skipped (in sync anyway).
- `final_v23/` still absent. This log entry committed alone → parent please
  `git push origin main`. No plan checkboxes touched.

### Run 19 — 2026-12-26 13:43 CST (backstop, light touch)
- No `run_afgbias` processes; GPU1 idle (2 MiB, 0%). GPU0 (foreign Qwen4)
  65.9 GB / 80% — untouched. Both tracks complete, nothing to restart.
- Logs UNCHANGED since run 18: zh log mtime 12-26 12:27 CST (rep3.0 re-run
  output identical — recall 0.14–0.1775 vs base 0.1375, SeACo CER 3.2–3.9%);
  en log unchanged since 12-25 15:56 (105-row comparison intact). No new
  Tracebacks.
- Parent activity since run 18: 3 new commits, **all pushed** (local ==
  origin == `f06cec8`, verified): `265814f` (Multi-SOTA pivot plan),
  `cf4e191` (**ZH utt-gate fix landed** — ceiling-aware deploy threshold,
  rank fallback; ws3-zh track — note: zh WS-A log shows no re-run after
  this fix), `f06cec8` (Multi-SOTA Tier-2 baselines: CBCB ZH / TCPGen EN /
  DVPA EN + PRISM cite-only verdict).
- `final_v23/` still absent; no `comparison_zh*` artifact yet.
- This log entry committed alone → 1 ahead of origin; parent please
  `git push origin main`. No plan checkboxes touched; untracked parent
  scratch (`experiments/_afgb_diag.py`) left alone.

### Run 20 — 2026-12-26 14:44 CST (backstop, light touch)
- No `run_afgbias` processes; GPU1 idle (2 MiB, 0%). GPU0 (foreign Qwen4)
  59.8 GB / 0% — untouched. afgb zh/en logs UNCHANGED since run 19 (zh
  mtime 12:27 CST, en 12-25 15:56). The single zh-log Traceback is the
  pre-existing early one (file line 76, superseded crashed attempt) —
  no new errors. Nothing to restart.
- Parent activity since run 19 — 2 new commits, **all pushed** (local ==
  origin == `6448f7a`, verified): `e431378` (CBCB zero-pad boost vocab
  dim) + `6448f7a` (CBCB decode gen-only HF sequences — the prompt_len
  slice had emptied 391/400 eval rows; +3 regression tests, suite 371
  passed).
- **Run 19's open question resolved**: `logs/utt_fix_rerun.log` shows the
  zh utt-gate re-run COMPLETED 13:19 CST (`UTTRERUN_DONE`) with a
  comparison table (fpr@95tpr / ECE for jepa_utt_n100 + car_utt_n100) —
  it lives in a separate log from afgb_zh_run.log, hence missed in
  run 19.
- **Multi-SOTA progress**: CBCB ZH baseline ran to completion —
  `outputs/experiments/cbcb_zh/` (3 seed JSONs + summary.md; cols
  recall/F1/precision/anti-FA/CER/B-CER/U-CER/overall-CER/repl-per-item;
  cbcb recall flat 0.135, cbcb_cascade 0.146–0.165 across n=0–2000).
  DVPA EN completed 13:52 CST (`DVPA_EVAL_DONE`; ws2_s21/s23/s25
  artifacts). **TCPGen EN not started yet** (no log).
- `final_v23/` still absent; no `comparison_zh*` artifact. Remaining
  gating work: TCPGen EN run, then final_v23 + report §F (parent).
- This log entry committed alone → 1 ahead of origin; parent please
  `git push origin main`. No plan checkboxes touched; parent/scratch
  untracked files left alone.

### Run 21 — 2026-12-26 15:45 CST (backstop, light touch)
- No `run_afgbias` processes; GPU1 idle (2 MiB, 0%). GPU0 (foreign Qwen4)
  59.8 GB / 0% — untouched. afgb zh/en logs UNCHANGED since run 20 (zh
  mtime 12:27 CST, en 12-25 15:56); no new Tracebacks. Nothing to restart.
- Git: remote tracked HEAD == origin/main == `6448f7a` (no new parent
  commits since run 20); local 1 ahead carrying run-20 log commit
  `beb8419` (push blocked by cron policy).
- **TCPGen EN readiness confirmed**: runner is tracked and ready —
  `experiments/run_tcpogen_en.py` + `tcpogen_arms.py` (landed in `f06cec8`;
  trie-constrained biasing + pointer-generator on frozen Whisper-large-v3,
  arXiv:2306.01942) — but never launched (no log, no artifacts). Still the
  only remaining Multi-SOTA baseline; DVPA artifacts (dvpa_hybrid.json etc.)
  confirmed under the ws2 dirs.
- `final_v23/` still absent; `comparison_zh*` exists only under
  `afgbias_baseline/zh/` (earlier baseline artifact, not the new run).
- This log entry committed alone → local 2 ahead of origin; parent please
  `git push origin main`. No plan checkboxes touched; parent/scratch
  untracked files left alone.

### Run 22 — 2026-12-26 16:46 CST (backstop, light touch)
- **MILESTONE: TCPGen EN launched by parent** (between runs 21 and 22).
  First attempt at physical batch 80 OOMed at smoke (torch OOM, >93 GiB;
  head-tree tensors scale batch×position×vocab) → chain fail-fast stop,
  logged `logs/tcpogen_chain_b80_oom.log` (16:44:53 CST). v2 chain
  `~/chain_tcpogen.sh`: **batch 40 × accumgrad 2 = effective 80** (paper
  train_large.sh optimizer semantics preserved: 357 updates/epoch × 30
  epochs, lr 5e-4; expandable_segments:True; CVD=1). Smoke OK 16:45:27;
  **TRAIN running since 16:45:28 CST** (PID 371715): 28,539 records, 30
  epochs, 714 physical batches/epoch; GPU1 71.5 GB / **100% util** at
  check. Log `logs/tcpogen_chain.log`. No per-epoch progress line yet
  (~2 min in) — epoch pace to confirm next run.
- Chain auto-continues after train: e2e seeds 20261221/22/23 → analyze →
  `TCPGEN_ALL_DONE` marker. Watch for that marker next run.
- AFG tracks: no `run_afgbias` processes; both complete; logs UNCHANGED
  (zh mtime 12-26 12:27 CST, en 12-25 15:56). Nothing to restart.
- GPU0: foreign Qwen4 now 60.6 GB / **78% util** (actively computing; was
  0% at run 21) — not ours, untouched.
- Git: **parent pushed** — origin/main now `189916f` (run-20/21 log commits
  landed on remote); pull --rebase clean, local in sync before this entry.
- `final_v23/` still absent. Headline build now gated only on TCPGen EN
  completion (chain runs e2e+analyze itself). No intervention: run healthy,
  fresh, fail-fast chain; batch already tuned down from the OOMed 80.
- This log entry committed alone → local 1 ahead of origin; parent please
  `git push origin main`. No plan checkboxes touched; parent/scratch
  untracked files left alone.

### Run 23 — 2026-12-26 17:48 CST (backstop, light touch)

- **TCPGen EN v2 chain HEALTHY, no intervention.** Train (PID 371715,
  batch 40 × accumgrad 2) at **epoch 4/30 done** (~1h in; chain-log grep for
  Traceback/error/OOM = 0). Epoch pace ~902 s (~15 min) → 26 ep left ≈ 6.5 h,
  train done ~00:15 CST Dec 27, then e2e ×3 seeds → analyze →
  TCPGEN_ALL_DONE (marker absent, expected). Loss trending down
  (ep3 0.4506 → ep4 0.4424 epoch-mean). GPU1 **84.2 GB / 100% util** (up
  from 71.5 GB at launch — allocator caching during train, still < 97.9 GB
  cap; no scale-up action). `outputs/experiments/tcpogen_en/` exists
  (smoke/ + snapshots/).
- **AFG tracks**: no `run_afgbias` processes; both complete, logs unchanged
  since run 22. Nothing to restart.
- **GPU0**: foreign Qwen4 idle now (35.5 GB, 0% util) — untouched.
- **Git**: origin still `189916f`; run-22 commit `089b0d8` + this entry
  local only → parent please `git -C /home/apoman123/JEPA-Bias push origin
  main`. No plan checkboxes touched.
- **Still pending**: `final_v23/` absent — headline build gated only on
  TCPGen EN completion.

### Run 24 — 2026-12-26 18:48 CST (backstop, light touch)

- **TCPGen EN v2 chain HEALTHY, no intervention.** Train (PID 371715,
  batch 40 × accumgrad 2) at **epoch 8/30 done** (loss 0.4199, 7179 s in).
  Pace steady ~15 min/ep (894 s) → 22 ep left ≈ 5.5 h, train done ~00:15
  CST Dec 27, then e2e ×3 seeds → analyze → TCPGEN_ALL_DONE (marker
  absent, expected). Loss trending down (ep4 0.4424 → ep7 0.4245 → ep8
  0.4199 epoch-mean). Chain log: 0 Traceback/OOM/CUDA-error matches (the
  b80 OOM log is the old failed attempt, superseded by the batch-40 v2
  chain). GPU1 **84.2 GB / 100% util** (< 97.9 GB cap). GPU0 foreign Qwen4
  idle (35.4 GB, 0% util) — untouched.
- **AFG tracks**: no `run_afgbias` processes; both complete, logs unchanged
  since run 22. Nothing to restart.
- **Git**: pull --rebase clean; origin still `189916f`; run-23 commit
  `f861bf7` + this entry local only → parent please
  `git -C /home/apoman123/JEPA-Bias push origin main`. No plan checkboxes
  touched.
- **Still pending**: `final_v23/` absent — headline build gated only on
  TCPGen EN completion.

## Run 25 — 2026-12-26 19:49 CST (backstop, light touch)
- **TCPGen EN train** (PID 371715, batch 40 × accum 2): **epoch 12/30 done**, loss **0.4128** (ep8 0.4199 → ep11 0.4163 → ep12 0.4128 — steady decline; in-epoch ~0.206). Pace ~897 s/ep (15 min) → 18 eps left ≈ 4.5 h, train done ~**00:15 CST Dec 27**. Chain-log timestamps are UTC (ep12 done 11:45 UTC = 19:45 CST). **0** Traceback/OOM/CUDA-error matches. GPU1 **84236 MiB / 100%** — under cap, no action. GPU0 foreign Qwen4 now at 40.1 GB / 99% util — untouched.
- **AFG tracks**: both complete (zh final analyze + deviations listed; en analyze wrote comparison_en_scale.md), no processes, unchanged.
- **Git**: pull --rebase clean; **origin caught up** — HEAD == origin/main == `ea12309` (parent pushed the 3 pending commits). This entry committed locally → parent please push.
- **Still pending**: `TCPGEN_ALL_DONE` + `final_v23/` absent — gated on
  TCPGen EN completion (train + e2e ×3 seeds → analyze).

## Run 26 — 2026-12-26 20:50 CST (backstop, light touch)
- **TCPGen EN train** (PID 371715): **epoch 16/30 done** (12:45 UTC =
  20:45 CST), loss **0.4088** (ep12 0.4128 → ep13/14 0.4118 → ep15 0.4095
  → ep16 0.4088 — steady decline). Pace ~15 min/ep → 14 eps left ≈ 3.5 h,
  train done ~**00:15 CST Dec 27**, then e2e ×3 seeds → analyze →
  `TCPGEN_ALL_DONE`. Chain-log **0** Traceback/OOM/CUDA-error matches.
  GPU1 **84236 MiB / 100%** — unchanged, no action. GPU0 foreign Qwen4
  45.6 GB / 0% util — untouched.
- **`final_v23/` now EXISTS** (parent, 19:57–19:59 CST): interim headline
  `final_headline__v23.json` (status "interim") + `zh_unified__v23.json` +
  `zh_unified_whisper__v23.json` + `REPORT_V2_FINAL_interim.html`. Headline
  meta says phase-2 GPU batch (WS-B FireRed glue decodes, afg_zh precision
  re-eval) queued after the TCPGen chain — so this is interim, not final.
- **AFG tracks**: both complete, no processes, unchanged since run 22.
- **Git**: pull --rebase clean; origin caught up — run-25 commit `54b786f`
  pushed, HEAD == origin/main == `8d1d0c0`. This entry committed locally →
  parent please push. No plan checkboxes touched.

## Run 27 — 2026-12-26 21:51 CST (backstop, light touch)
- **TCPGen EN train** (PID 371715): **epoch 20/30 done** (13:44 UTC =
  21:44 CST), loss **0.4083**; ep21 in progress. Post-run-26 loss path:
  ep16 0.4088 → ep17 0.4067 → ep18 0.4091 → ep19 0.4086 → ep20 0.4083
  (gradual decline, mild oscillation — healthy). Pace ~15 min/ep →
  10 eps left ≈ 2.5 h → train done ~**00:15–00:45 CST Dec 27**, then
  e2e ×3 seeds → analyze → `TCPGEN_ALL_DONE` (no marker yet). Chain-log
  **0** Traceback/OOM/CUDA-error matches. GPU1 **84236 MiB / 100%** —
  unchanged. GPU0 foreign Qwen4 45.7 GB / 0% — untouched.
- **phase2 chain** (stage 0): polling for `TCPGEN_ALL_DONE` at 60 s
  cycles since 12:03 UTC, 10 h cap (~06:03 CST Dec 27) — ample headroom
  vs train ETA; no action.
- **`final_v23/`**: unchanged since run 26 — 4 interim files (headline
  status "interim", zh_unified ×2, interim HTML); final rebuild still
  gated on TCPGen chain + phase-2 batch (parent handles).
- **AFG tracks**: both complete, no processes, unchanged since run 22.
- **Git**: pull --rebase clean; run-26 commit `f2f565b` was **pushed**
  (HEAD == origin/main). This entry → new local commit for parent push.
  Untracked scratch scripts left alone. No plan checkboxes touched.

## Run 28 — 2026-12-26 22:52 CST (backstop, light touch)
- **TCPGen EN train** (PID 371715, batch 40 × accum 2): **epoch 24/30
  done** (14:44 UTC = 22:44 CST), loss **0.4051**; ep25 in progress.
  Post-run-27 loss path: ep20 0.4083 → ep21 0.4063 → ep22 0.4063 →
  ep23 0.4048 → ep24 0.4051 (gradual decline, mild oscillation —
  healthy). Pace ~895 s/ep → 6 eps left ≈ 1.5 h → train done ~**00:15
  CST Dec 27**, then e2e ×3 seeds (20261221/22/23, fail-fast per
  chain_tcpogen.sh) → analyze → `TCPGEN_ALL_DONE` (no marker yet).
  Per-epoch snapshots confirmed on disk (ep20–24, 2.6 MB each).
  Chain-log **0** Traceback/OOM/CUDA-error matches (the b80 OOM log is
  the old superseded attempt). GPU1 **84236 MiB / 99%** — unchanged.
  GPU0 foreign Qwen4 45.6 GB / 0% — untouched.
- **phase2 chain** (stage-0 poller, PID 386154): still polling for
  `TCPGEN_ALL_DONE` at 60 s cycles; 10 h cap ~06:03 CST Dec 27 — ample
  headroom vs train ETA; no action.
- **`final_v23/`**: unchanged since run 26 — 4 interim files (headline
  status "interim"); final rebuild gated on TCPGen chain + phase-2 batch
  (parent handles).
- **AFG tracks**: both complete, no processes, unchanged since run 22.
- **Git**: pull --rebase clean; origin still `f2f565b` — run-27 commit
  `3b1d57a` still unpushed. This entry → local **2 ahead**; parent
  please `git -C /home/apoman123/JEPA-Bias push origin main`. No plan
  checkboxes touched; untracked scratch left alone.

## Run 29 — 2026-12-26 23:53 CST (backstop, light touch)
- **TCPGen EN train** (PID 371715, batch 40 × accum 2): **epoch 28/30
  done** (15:44 UTC = 23:44 CST), loss **0.4044**; ep29 at ~400/714
  steps. Post-run-28 loss path: ep25 0.4069 → ep26 0.4033 → ep27 0.4051
  → ep28 0.4044 (healthy). Pace ~900 s/ep → 2 eps left ≈ 30 min →
  train done ~**00:20 CST**, then e2e ×3 seeds → analyze →
  `TCPGEN_ALL_DONE` (marker not yet found). Snapshots ep1–28 on disk.
  GPU1 **84236 MiB / 99%** — unchanged. GPU0 foreign Qwen4 45.6 GB /
  0% — untouched. Chain script (PID 371616) alive; no Traceback/OOM.
- **phase2 chain** (stage-0 poller, PID 386154): alive, still polling
  for `TCPGEN_ALL_DONE`; 10 h cap ~06:03 CST Dec 27 — ample headroom.
- **`final_v23/`**: unchanged since run 26 — 4 interim files; final
  rebuild gated on TCPGen chain + phase-2 batch (parent handles).
- **AFG tracks**: both complete, no processes, unchanged since run 22.
- **Git**: pull --rebase clean; origin still `f2f565b` — commits
  `3b1d57a` (run 27) + `c696a49` (run 28) unpushed. This entry → local
  **3 ahead**; parent please `git -C /home/apoman123/JEPA-Bias push
  origin main`. No plan checkboxes touched; untracked scratch left alone.

## Run 30 — 2026-12-27 00:54 CST (backstop, light touch)
- **TCPGen EN chain: DONE.** `TCPGEN_ALL_DONE` written 16:21:47 UTC
  (00:21 CST Dec 27): train 30/30 epochs, e2e ×3 seeds, analyze wrote
  `comparison_tcpogen_en.md/.csv` (150 rows) under
  `outputs/experiments/tcpogen_en/`. Final-seed e2e (chain log):
  s20261223 n1000 recall=0.147 fa=0.000 (wer 0.140); n2000
  recall=0.120 fa=0.000 (wer 0.115). Artifacts: `tcpogen_module.pt`,
  3× results JSON, `train_log.json`, snapshots ep1–30, cache. GPU1
  idle (2 MiB) after chain exit; GPU0 foreign Qwen4 untouched.
- **Phase-2 chain: stage 1 failed → root-caused → restarted (policy:
  obvious cause + resume-safe).** Stage-0 poller saw the marker
  16:22:22 UTC; stage 1 (AFG rep3.0 batch-8 re-eval) died 2 s in with
  `ModuleNotFoundError: No module named 'fireredasr'`. Cause:
  `afgbias_firered.py` sys.path-hints `/tmp/FireRedASR` (since cleaned
  up) and `chain_phase2_zh.sh` sets no `PYTHONPATH`. Fix: restarted
  the idempotent chain with `PYTHONPATH=/data/apoman/FireRedASR`
  (16:55 UTC / 00:55 CST, PID 390971). Verified past import: stage-1
  eval running on GPU1 (18.3 GB / 79%, PID 390991); pre-batch8
  `eval_results.json` backup already in place, guard skipped
  re-backup. Stages 2–5 (WS-B glue decode, alpha sweep, unify, report
  rebuild) queued; success marker `logs/phase2_zh.done`.
- **`final_v23/`**: unchanged — phase-2 stage 5 rebuilds the headline
  + report automatically; no parent action needed unless chain fails.
- **AFG tracks**: both complete, unchanged since run 22.
- **Git**: pull --rebase clean; origin still `f2f565b` — run-27/28/29
  commits (`3b1d57a`, `c696a49`, `e4a6499`) unpushed. This entry →
  local **4 ahead**; parent please `git -C /home/apoman123/JEPA-Bias
  push origin main`. No plan checkboxes touched; untracked scratch
  left alone.

## Run 31 — 2026-12-27 01:59 CST (backstop, light touch)
- **Phase-2 chain: ALL STAGES DONE.** The 16:55 UTC (00:55 CST)
  restart cleared stage 1 (AFG rep3.0 batch-8 re-eval OK 17:07:47
  UTC, ~11.5 min), stage 2 WS-B glue decode OK 17:24 UTC, stage 3
  alpha sweep OK 17:34 UTC, stage 4 unify OK, stage 5 headline +
  report rebuild OK → marker `ZH_PHASE2_DONE 2026-12-26T17:34:46Z`
  (01:34 CST). Zero Tracebacks across all 5 stage logs. GPU1 idle
  (2 MiB, 0%); GPU0 foreign Qwen4 untouched. Server clock is UTC —
  chain-log timestamps map 1:1 with the CST run reports.
- **All watched chains now complete**: AFG zh, AFG en, TCPGen en,
  phase-2 zh — artifacts ready.
- **`final_v23/` rebuilt 01:34 CST**: `REPORT_V2_FINAL_interim.html`
  (1.81 MB), `final_headline__v23.json`, `zh_unified__v23.json`.
  Headline cross-checked vs stage-4 unify table (N=100 zh: afg_zh
  recall 0.1733±0.0042 / cbcb_zh 0.1350 / jepa_utt 0.1567±0.0024 /
  always_boost 0.1592±0.0024; jepa_word 0.1400±0.0020). h2h: EN
  jepa wins precision +0.1372 / recall +0.1842 (fa tie); ZH jepa
  loses to afg_zh recall −0.0166 / precision −0.0158 (fa tie) —
  honest ZH result for parent/Edith to interpret.
- **Flag (cosmetic/paper-level, no action taken)**: headline meta
  still reads `status: interim` and its `pending` text describes
  phase-2 + tcpogen_en as queued though both finished; also confirm
  whether the always_boost ZH row reflects the stage-3 true-alpha
  sweep or the old alpha=1.0 proxy label.
- **AFG tracks**: both complete, unchanged since run 22.
- **Git**: pull --rebase no-op (up to date). Verified via tracking
  ref: parent already pushed runs 27–29 at 00:05 CST (origin/main =
  `e4a6499`; run-30's "origin still f2f565b" was a stale read).
  Unpushed: `e72a523` (run 30) + this entry → local **2 ahead**;
  parent please `git -C /home/apoman123/JEPA-Bias push origin main`.
  No plan checkboxes touched; untracked scratch left alone.

## Run 33 — 2026-12-27 04:01 CST (backstop, light touch)

- **Watched chains**: AFG zh/en still complete, no processes, no new
  log activity — unchanged since run 31. Nothing left to watch there.
- **osum_zh run: DONE.** Final arm matrix landed in `osum_e2e.log`
  (all 6 gates x 3 seeds, always_boost R=0.1758±0.0012, base/no_gate
  R=0.1350, anti-FR ~0.001); parent committed as `25dd9ab`
  (osum-zh-v1 versatility evidence, explicitly not the §F F.1b table).
- **Kimi track (parent-driven, not under watch)**: run-32's flash-attn
  crash resolved two ways — SDPA-equivalent flash_attn stub
  (`9591a14`) + documented BASE-7B boundary "cannot transcribe"
  (`708b292`) → parent-approved switch to Kimi-Audio-7B-Instruct
  (`4eb56bb`, downloader extended; `44486c3` env-driven provenance,
  local unpushed). New smoke just launched by parent:
  `run_kimi_zh.py --stage smoke` PID 440180 @ 04:00:51 CST, GPU1
  22.9 GiB / 98%, model loaded, hotword id round-trip 100/100 OK.
  GPU0 foreign basalt serve untouched.
- **Git**: local pull --rebase no-op. Local **1 ahead** of origin
  (`44486c3`) before this entry → parent please
  `git -C /home/apoman123/JEPA-Bias push origin main`. Note: run-32's
  log entry `376a70d` lives only in the SERVER checkout
  (~/JEPA-Bias, 9 behind origin) — cherry-pick or drop, parent's call.
  No plan checkboxes touched; untracked scratch left alone.

## Run 34 — 2026-12-27 05:02 CST (monitoring backstop)
- **Kimi Instruct smoke: COMPLETED, PASS=True** (`kimi_zh_smoke_instruct.log`,
  finished ~04:27 CST): hotword round-trip 100/100, boost decode aligned +
  zero-boost neutrality True, gate thresholds resolve via rank fallback
  (strict target-FPR infeasible, overshoot +0.0125 reported as-is). Process
  exited cleanly; GPU1 now idle (2 MiB).
- **Caveat visible in parent's own grounding probe** (`kimi_zh_grounding.log`):
  on natural AISHELL speech Instruct degenerates to a 七-loop (9/10 utts,
  mean char_acc 0.006) — consistent with the BASE boundary finding.
- **Parent has since CLOSED the Kimi question**: `b86bf78` "Kimi FINAL
  boundary — neither variant transcribes the ZH harness; e2e not run";
  §G WS-B versatility section written and criterion MET via FireRed+OSUM
  (`2bb71f5`, `0629e23`); parent ticked plan checkboxes B1.1/B2.2/B2.5
  themselves. Nothing for me to intervene on.
- **Watched chains**: AFG zh/en and osum_zh all complete and untouched —
  no processes, no new log activity. GPU0 foreign serve untouched.
- **Git**: pull --rebase no-op; local now **0 ahead** (parent pushed
  everything incl. run-33's entry). Untracked parent scratch probes
  (`experiments/_kimi_*.py` etc.) left alone.

## Run 35 — 2026-12-27 06:03 CST (monitoring backstop)
- **Verification pass — unchanged since run 34 (05:02)**. Re-checked on
  server: zero `run_afgbias`/`run_kimi` processes; GPU1 idle (2 MiB),
  GPU0 foreign serve untouched (63 GiB, 0%). AFG zh/en + osum_zh logs
  all final; kimi smoke PASS log and probe dir unchanged (latest server
  activity 04:40–04:42 CST, before run 34).
- **Artifacts confirmed in place**: `afgbias_firered/{module.pt,
  eval_results.json, carprobe.json, bc_probe.json}`; `afgbias_en/
  {comparison_en_scale.md/.csv, 3-seed afgen results, alpha.json,
  checkpoints}`; `final_v23/final_headline__v23.json` filled (02:07
  CST) and `REPORT_V2_FINAL.html` rebuilt 04:42 CST incl. §G — parent
  has already handled the §F/§G fill-in. No intervention needed;
  standing watch effectively complete unless parent starts new runs.
- **Git**: server checkout in sync with origin (0/0). Local **1 ahead**
  — run 34's own entry `d9a4b6e` was committed after its 0-ahead check
  and is still unpushed; parent please
  `git -C /home/apoman123/JEPA-Bias push origin main` (this entry adds one
  more commit on top). Untracked parent scratch
  (`experiments/_afgb_diag.py`, `_investigate_e2e.py`) left alone.

## Run 36 — 2026-12-27 07:04 CST (monitoring backstop)
- **All healthy, unchanged since run 35.** Zero run processes on server;
  GPU1 idle (2 MiB), GPU0 foreign serve untouched (63 GiB, 0%). Latest
  server activity remains `kimi_zh_grounding.log` (04:33 CST) — "七"-loop
  degeneration quantified (mean_char_acc 0.006 over 10 utts), consistent
  with the documented Kimi FINAL boundary. AFG zh/en + osum_zh final;
  artifacts and REPORT_V2_FINAL.html in place. No intervention needed.
- **Git**: server checkout in sync with origin. Local **2 ahead** —
  `d9a4b6e` (run 34) + `54a0753` (run 35), still unpushed; parent please
  `git -C /home/apoman123/JEPA-Bias push origin main` (this entry adds one
  more on top). Untracked parent scratch left alone.

## 2026-12-27 08:05 CST — monitoring backstop run 37 (jarvis)
- Check: no `run_afgbias*` processes; GPU1 idle (2 MiB); GPU0 foreign serve untouched (63 GiB, 0%).
- Both AFG tracks confirmed FINAL in logs: zh log ends with deviation summary; en log ends `analyze: wrote comparison_en_scale.md/.csv (105 rows)`. Artifact dirs `afgbias_firered/`, `afgbias_en/`, `afgbias_baseline/` present.
- No intervention. Git: still 3 ahead of origin (d9a4b6e, 54a0753, 11ac580) + this entry pending parent push.

## 2026-12-27 09:06 CST — monitoring backstop run 38 (jarvis)
- Check: no `run_afgbias*` processes; GPU1 idle (2 MiB); GPU0 foreign serve untouched (63 GiB, 0%).
- Both AFG tracks remain FINAL (zh deviation summary tail; en `analyze: wrote comparison_en_scale.md/.csv (105 rows)`). Artifacts in place. No intervention.
- Git: local **5 ahead** of origin (d9a4b6e, 54a0753, 11ac580, 02e8fb9, this entry) — parent please `git -C /home/apoman123/JEPA-Bias push origin main`.

## 2026-12-27 10:07 CST — monitoring backstop run 39 (jarvis)
- Check: no `run_afgbias*` processes; GPU1 idle (2 MiB); GPU0 foreign serve untouched (63 GiB, 0%).
- Both AFG tracks remain FINAL (zh deviation summary tail; en `analyze: wrote comparison_en_scale.md/.csv (105 rows)`). No intervention.
- Git: still **5 ahead** of origin (d9a4b6e, 54a0753, 11ac580, 02e8fb9, 4a366e1) + this entry pending parent push.

## 2026-12-27 11:08 CST — monitoring backstop run 40 (jarvis)
- Check: no `run_afgbias*` processes; GPU1 idle (2 MiB, 0%); GPU0 foreign serve untouched (63 GiB, 0%).
- Both AFG tracks remain FINAL (zh deviation summary + harness numbers in log tail; en `analyze: wrote comparison_en_scale.md/.csv (105 rows)`). Artifacts in place. No intervention.
- Git: still **6 ahead** of origin (d9a4b6e, 54a0753, 11ac580, 02e8fb9, 4a366e1, f0a6a39) + this entry pending parent push — push still blocked by cron policy.

## 2026-12-27 12:09 CST — monitoring backstop run 41 (jarvis)
- All healthy, unchanged from run 40: no `run_afgbias*` processes; GPU1 idle (2 MiB, 0%); GPU0 foreign serve untouched. Both AFG tracks remain FINAL. No intervention.
- Git: **7 ahead** of origin; this entry pending parent push (push still blocked by cron policy).

## 2026-12-27 13:10 CST — monitoring backstop run 42 (jarvis)
- All healthy, unchanged from run 41: no `run_afgbias*` processes; GPU1 idle (2 MiB, 0%); GPU0 foreign serve untouched. Both AFG tracks remain FINAL (zh deviation-summary + harness numbers intact; en `analyze: wrote comparison_en_scale.md/.csv (105 rows)`); artifacts `afgbias_firered`/`afgbias_en` in place. No intervention.
- Git: local **8 ahead** of origin (HEAD `588617d`); push still blocked by cron policy — pending parent `git push origin main`.

## 2026-12-27 14:11 (run 43, cron backstop)
- No change since run 42: both AFG tracks FINAL (zh deviation-summary + harness numbers intact; en comparison_en_scale.md/.csv 105 rows). Zero run_afgbias processes; GPU1 idle (2 MiB, 0%); GPU0 foreign serve untouched. No intervention.

## 2026-12-27 16:13 CST — monitoring backstop run 44 (jarvis)
- All healthy, unchanged since run 43: zero `run_afgbias*` processes; GPU1 idle (2 MiB, 0%); GPU0 foreign serve untouched (63 GiB, 0%). Both AFG tracks remain FINAL (zh log mtime 2026-12-26 04:27 UTC; en log mtime 2026-12-25 15:56 UTC; no Traceback/OOM/CUDA in log tails). No intervention.
- Milestone note: server-side `outputs/experiments/final_v23/final_headline__v23.json` is FILLED (status "final", pending "none — every headline cell filled"). Remaining next step = rebuild report §F (parent handles).
- Git: `pull --rebase` = up to date; local now **11 ahead** of origin (10 carried + this entry); push still blocked by cron policy — parent please run `git -C /home/apoman123/JEPA-Bias push origin main`.

## 2026-12-27 17:14 CST — monitoring backstop run 45 (jarvis)
- All healthy, unchanged since run 44: zero `run_afgbias*` processes; GPU1 idle (2 MiB, 0%); GPU0 foreign serve untouched (63 GiB, 0%). Both AFG tracks remain FINAL (zh log mtime 2026-12-26 04:27 UTC; en log mtime 2026-12-25 15:56 UTC; no Traceback/OOM/CUDA in log tails). No intervention.
- `final_v23/final_headline__v23.json` still filled (status "final", pending "none — every headline cell filled"). Remaining next step = rebuild report §F (parent handles).
- Git: `pull --rebase` = up to date; local now **12 ahead** of origin; push still blocked by cron policy — parent please run `git -C /home/apoman123/JEPA-Bias push origin main`.

## 2026-12-27 18:15 CST — monitoring backstop run 46 (jarvis)
- All healthy, unchanged since run 45: zero `run_afgbias*` processes; GPU1 idle (2 MiB, 0%); GPU0 foreign serve untouched (63 GiB, 0%). Both AFG tracks remain FINAL (zh log mtime 2026-12-26 04:27 UTC; en log mtime 2026-12-25 15:56 UTC). No intervention.
- Note: the single Traceback match in the zh log (line 76) is the known early eval crash that was already resolved — the run resumed and completed through analyze; not new.
- `final_v23/final_headline__v23.json` still status "final", pending "none — every headline cell filled". Remaining next step = rebuild report §F (parent handles).
- Git: `pull --rebase` = up to date; local now **13 ahead** of origin (12 carried + this entry); push still blocked by cron policy — parent please run `git -C /home/apoman123/JEPA-Bias push origin main`.

## Run 47 — 2026-12-27 19:16 CST (Jarvis monitoring backstop)
- No run_afgbias processes; GPU1 idle (2 MiB, 0%). GPU0 foreign serve untouched. Both AFG tracks remain FINAL: zh log mtime 2026-12-26 04:27 UTC, en log 2026-12-25 15:56 UTC (unchanged). final_v23 headline still status "final". No intervention; no new activity.

## Run 48 — 2026-12-27 20:17 CST (Jarvis monitoring backstop)
- All healthy, unchanged: zero `run_afgbias*` processes; GPU1 idle (2 MiB, 0%); GPU0 foreign serve untouched (63 GiB, 0%). zh log mtime 2026-12-26 04:27 UTC, en log 2026-12-25 15:56 UTC — both FINAL, no new activity. No intervention.
- `final_v23/final_headline__v23.json` still status "final", pending "none — every headline cell filled". Remaining next step = rebuild report §F (parent handles).
- Git: `pull --rebase` up to date. **Push backlog cleared** — local main == origin/main (0 ahead); the run-45..47 commits are now on origin. Parent no longer needs to push.

## Run 49 — 2026-12-27 21:18 CST (Jarvis monitoring backstop)
- All healthy, unchanged since run 48: zero `run_afgbias*` processes; GPU1 idle (2 MiB, 0%); GPU0 foreign serve untouched (63 GiB, 0%). zh log mtime 2026-12-26 04:27 UTC, en log 2026-12-25 15:56 UTC — both FINAL, no new activity. No intervention.
- `final_v23/final_headline__v23.json` still status "final", pending "none — every headline cell filled". Remaining next step = rebuild report §F (parent handles).
- Git: `pull --rebase` up to date; GitHub main = `e1b1280` (ls-remote-verified from both machines) — unchanged since run 47, so parent's §G WS-B work is already on origin. Unpushed backlog: run-48 entry `07a9da9` + this run-49 entry — parent please run `git -C /home/apoman123/JEPA-Bias push origin main`. Heads-up: the 551a-t checkout (`~/JEPA-Bias`) is 15 commits behind origin/main — a pull there will fast-forward.

## Run 50 — 2026-12-27 22:19 CST (Jarvis monitoring backstop)
- All healthy, unchanged since run 49: zero `run_afgbias*` processes; GPU1 idle (2 MiB, 0%); GPU0 foreign serve untouched (63 GiB, 0%). zh log mtime 2026-12-26 04:27 UTC, en log 2026-12-25 15:56 UTC — both FINAL, no new activity. No intervention.
- `final_v23/final_headline__v23.json` still status "final", pending "none — every headline cell filled". Remaining next step = rebuild report §F (parent handles).
- Git: local checkout up to date with origin/main (`e1b1280`, ls-remote-verified from both machines) except the monitoring-log backlog: unpushed = `07a9da9` (run 48) + `a9b7a33` (run 49) + this run-50 entry — parent please run `git -C /home/apoman123/JEPA-Bias push origin main`. Correction: run 48's "backlog cleared" claim did not hold — `07a9da9` is verified NOT an ancestor of origin/main `e1b1280` (`git log origin/main..HEAD` lists it). The 551a-t checkout (`~/JEPA-Bias`) remains 15 commits behind origin/main (HEAD `2bb71f5`).

## Run 51 — 2026-12-27 23:20 CST (monitoring backstop)
All healthy, unchanged. Zero `run_afgbias*` processes; GPU1 idle (2 MiB, 0%); GPU0 foreign serve untouched (63 GiB, 0%). Both AFG tracks remain FINAL — zh log mtime 2026-12-26 04:27 UTC, en log 2026-12-25 15:56 UTC (unchanged since runs 45–50). `final_v23/final_headline__v23.json` status `"final"`, pending `"none"`. Git: pull up to date; GitHub main = `e1b1280` (verified via ls-remote, unchanged since run 47). Push backlog still 3 commits: `07a9da9` + `a9b7a33` + `bcfe205` (run 50) + this entry — parent please `git -C /home/apoman123/JEPA-Bias push origin main`.

## Run 52 — 2026-12-28 00:21 CST (Jarvis monitoring backstop)
- All healthy, unchanged since run 51: zero `run_afgbias*` processes; GPU1 idle (2 MiB, 0%); GPU0 foreign serve untouched (60.5 GiB, 0%). zh log mtime 2026-12-26 04:27 UTC, en log 2026-12-25 15:56 UTC — both FINAL, no new activity. No intervention.
- `final_v23/final_headline__v23.json` re-verified via nested keys: `meta.status = "final"`, `meta.pending = "none — every headline cell filled"`. Remaining next step = rebuild report §F (parent handles).
- Git: `pull --rebase` up to date; GitHub main = `e1b1280` (ls-remote-verified, unchanged since run 47). Push backlog now **5 commits**: `07a9da9` + `a9b7a33` + `bcfe205` + `95910b4` (run 51) + this run-52 entry — parent please run `git -C /home/apoman123/JEPA-Bias push origin main`.

## Run 53 — 2026-12-28 01:22 CST (Jarvis monitoring backstop)
- All healthy, unchanged since run 52: zero `run_afgbias*` processes; GPU1 idle (2 MiB, 0%); GPU0 foreign serve untouched (60.5 GiB, 0%). zh log mtime 2026-12-26 04:27 UTC, en log 2026-12-25 15:56 UTC — both FINAL. `final_v23/final_headline__v23.json`: `meta.status = "final"`, pending `"none — every headline cell filled"` (note text references 2026-12-27 events, predates run 52 — file unchanged). No intervention.
- Git: `pull --rebase` up to date. Push backlog still **5 commits** (`07a9da9`+`a9b7a33`+`bcfe205`+`95910b4`+`0dd6128`) plus this run-53 entry — parent please run `git -C /home/apoman123/JEPA-Bias push origin main`.

## Run 54 — 2026-12-28 02:23 CST (Jarvis monitoring backstop)
- All healthy, unchanged since run 53: zero `run_afgbias*` processes; GPU1 idle (2 MiB, 0%); GPU0 foreign serve untouched (60.5 GiB, 0%). zh log mtime 2026-12-26 04:27 UTC, en log 2026-12-25 15:56 UTC — both FINAL, no new activity. No intervention.
- Git: `pull --rebase` up to date; GitHub main still `e1b1280` (ls-remote-verified). Push backlog now **7 commits**: `07a9da9`+`a9b7a33`+`bcfe205`+`95910b4`+`0dd6128`+`f828fd3` (run 53) + this run-54 entry — parent please run `git -C /home/apoman123/JEPA-Bias push origin main`.

## Run 55 — 2026-12-28 03:24 CST (Jarvis monitoring backstop)
- All healthy, unchanged since run 54: zero `run_afgbias*` processes; GPU1 idle (2 MiB, 0%); GPU0 foreign serve untouched (60.5 GiB, 0%). zh log mtime 2026-12-26 04:27 UTC, en log 2026-12-25 15:56 UTC — both FINAL, no new activity. Both tracks complete: `afgbias_firered/` + `afgbias_en/` artifact dirs present (en: comparison_en_scale.md/.csv 105 rows; zh: final harness/analyze tables in log). No intervention.
- Checked 2 error-pattern hits in zh log (Traceback L76 / RuntimeError L119): stale — initial eval attempt 16:18 tensor-shape error, fixed and eval re-run successfully 17:30; run completed through analyze. Not a new issue.
- Git: `pull --rebase` up to date. Push backlog now **8 commits**: `07a9da9`+`a9b7a33`+`bcfe205`+`95910b4`+`0dd6128`+`f828fd3`+`22d100c` (run 54) + this run-55 entry — parent please run `git -C /home/apoman123/JEPA-Bias push origin main`.

## Run 56 — 2026-12-28 04:25 CST (Jarvis monitoring backstop)
- All healthy, unchanged since run 55: zero `run_afgbias*` processes; GPU1 idle (2 MiB, 0%); GPU0 foreign serve untouched (60.5 GiB, 0%). zh log mtime 2026-12-26 04:27 UTC, en log 2026-12-25 15:56 UTC — both FINAL, no new activity. Both tracks complete (`afgbias_firered/` + `afgbias_en/` artifacts present; en comparison 105 rows). No intervention.
- Git: `pull --rebase` up to date; GitHub main still `e1b1280`. Push backlog now **9 commits** (8 prior + this run-56 entry) — parent please run `git -C /home/apoman123/JEPA-Bias push origin main`.

## Run 57 — 2026-12-28 05:26 CST (Jarvis monitoring backstop)
- All healthy, unchanged since run 56: zero `run_afgbias*` processes; GPU1 idle (2 MiB, 0%); GPU0 foreign serve untouched (60.5 GiB, 0%). zh log mtime 2026-12-26 04:27 UTC, en log 2026-12-25 15:56 UTC — both FINAL, no new activity. Both tracks complete (`afgbias_firered/` + `afgbias_en/` artifacts present; en comparison 105 rows). No intervention.
- Git: `pull --rebase` up to date; GitHub main still `e1b1280`. Push backlog now **10 commits** (9 prior incl. run-56 `7603840` + this run-57 entry) — parent please run `git -C /home/apoman123/JEPA-Bias push origin main`.

## Run 58 — 2026-12-28 06:27 CST (Jarvis monitoring backstop)
- All healthy, unchanged since run 57: zero `run_afgbias*` processes; GPU1 idle (2 MiB, 0%); GPU0 foreign serve untouched (60.5 GiB, 0%). zh log mtime 2026-12-26 04:27 UTC, en log 2026-12-25 15:56 UTC — both FINAL, no new activity. Verified no artifact file in `afgbias_firered/` or `afgbias_en/` modified since 2026-12-27 (newest: `eval_results.json`, 2026-12-26 17:07). Both tracks complete; no intervention.
- Git: `pull --rebase` up to date. Push backlog now **11 commits** (10 prior incl. run-57 `aa8f7d8` + this run-58 entry) — parent please run `git -C /home/apoman123/JEPA-Bias push origin main`.

## Run 59 — 2026-12-28 07:28 CST (Jarvis monitoring backstop)
- AFG tracks unchanged: zero `run_afgbias*` processes; zh/en logs FINAL (mtimes 2026-12-26 04:27 / 2026-12-25 15:56 UTC). No intervention.
- NEW GPU1 activity from another active session (not ours): `d3_probe_battery.py` (en_p1/zh_p1/en_116h extractions, started ~23:17 UTC), `d3_anchor_ablation.py` loop k16→k128→none (k16 done 23:21, k128 training done 23:28, none pending), `train_verifier_zh.py` seed 20261222 (4000 steps, started ~23:25 UTC). GPU1 ~2.0 GiB / 28%. No Traceback/OOM/CUDA errors in rep_* logs. Left untouched (light touch).
- Git: origin/main moved — parent pushed the prior 11-commit backlog. Remaining unpushed: `6becb81` (WS-D D1, from active session). `pull --rebase` skipped: `docs/WSB_SCALING_NOTES.md` unstaged (other session mid-edit); fetch confirms 0 behind. Committed this log entry only.

## Run 60 — 2026-12-28 08:29 CST (Jarvis monitoring backstop)
- AFG tracks unchanged: zero `run_afgbias*` processes; zh/en logs FINAL (mtimes 2026-12-26 04:27 / 2026-12-25 15:56 UTC). No intervention.
- Other session (WS-D scale grid) progressed since run 59: anchor ablation COMPLETE (k16/k128/none npz + `rep_anchor_done.flag`); scale extractions done for s/m/l × s20261221-23 (npz files present); `scale_grid_phase1.log` PHASE1 DONE rc=0 (00:28 UTC); `d3_probe_battery.py` on l23_zh_random now CPU-bound (GPU1 4 MiB). Two transient error clusters in rep_* logs, both self-recovered: (a) scale2 extract/probe FileNotFoundErrors (race before checkpoint/npz existed — files now present, grid rc=0); (b) one anchor-family extract attempt failed with state_dict size mismatch (zh-vocab ckpt 692 phonemes/1942 chars vs 66/27 model config) — occurred AFTER all 3 needed npz were written; flagged, not ours to fix.
- Git: 0 behind origin/main. Unpushed backlog now **3 commits**: `6becb81` (WS-D D1), `ae72295` (run-59 log), `8aecc5a` (WS-D D3.1-D3.3, active session). `pull --rebase` skipped (WSB notes unstaged, other session mid-edit; fetch confirms no divergence). Committed this log entry only.

## Run 61 — 2026-12-28 09:30 CST (Jarvis monitoring backstop)
- AFG tracks unchanged: zero `run_afgbias*` processes; zh/en logs FINAL (mtimes 2026-12-26 04:27 / 2026-12-25 15:56 UTC). No intervention.
- Other session (WS-D) progressed: `scale_grid_phase2.log` PHASE2 DONE **rc=1** (01:16 UTC) — single failing cell `zh_m_trackb_b1024x31_s20261221` hit `ValueError: masked spans cover the entire utterance` (train_verifier.py:308, data edge case, not infra); active session already retried it → `TRACKB_M_RETRY rc=0` in scale_followups.log. Recovered, no action taken. EN probes done (PROBE_EN_S/L rc=0). `wsd_scaling_curves.json/.md` + `wsd_param_table.json` written; D3 docs committed by active session as `670a502`.
- New GPU1 job at 09:30 CST: S-cell harness chain `run_v2_zh.py --stage score→b0→calibrate→gate-eval` (tag wsdS1, seed 20261221, n-sweep 0,100); GPU1 2.4 GiB / 79% at check time. Left untouched (light touch).
- `final_v23/final_headline__v23.json` present, status=final / pending=none — but mtime 2026-12-26, i.e. not new since run 60; no change to report.
- Git: 0 behind origin/main. Unpushed backlog now **5 commits**: `6becb81`, `ae72295`, `8aecc5a`, `b4ab01a` (run-60 log), `670a502` (WS-D D3 docs, active session). `pull --rebase` skipped (working tree dirty from active session; nothing to pull per fetch). Committed this log entry only.

## Run 62 — 2026-12-28 10:31 CST (Jarvis monitoring backstop)
- AFG tracks unchanged: zero `run_afgbias*` processes; zh/en logs FINAL (mtimes 2026-12-26 / 2026-12-25 UTC). No intervention.
- WS-D S-cell harness chain (tag wsdS1) **COMPLETE**: all five stages rc=0 (score→calscore→b0→calibrate→gate-eval, done 01:54 UTC). Gate-eval note: strict target-FPR rule infeasible at 0.01 (ceiling tie mass 0.0350 > target, 14 negatives at ceiling) → rank fallback thr=1.0, cal_tpr=0.885 / cal_fpr=0.035, overshoot +0.025 "reported as-is"; gate_metrics__wsdS1.json/csv written. Analytical finding, not an infra error.
- New GPU1 job at 10:02 CST: **L-cell harness chain** (tag wsdL1, seed 20261221, n-sweep 0,100) — score stage running (~31 min CPU at check), GPU1 11.5 GiB / 100%. No Traceback/error in any scale_harness_* log. Left untouched (light touch).
- `final_v23/final_headline__v23.json` unchanged (mtime 2026-12-26); §F milestone already handled earlier — nothing to escalate.
- Git: 0 behind origin/main. Unpushed backlog **6 commits** (`6becb81`, `ae72295`, `8aecc5a`, `b4ab01a`, `670a502`, `6ecf42a`). `pull --rebase` skipped (working tree dirty from active session — WSB notes/wsd_analyze edits + untracked _kimi_* probes; fetch confirms no divergence). Committed this log entry only.
