# WS7 Homophone-Distractor Data — Construction Report (S1 EN + S2 zh)

> **Status**: S1+S2 DONE 2026-12-23. Builder: `scripts/ws7_homophone_data.py`
> (CPU-only, no GPU/TTS/audio). Plan: `docs/WS7_HOMOPHONE_STRESS_PLAN.md` §2.1/§2.2/§4.
> All numbers below are real outputs of the builder (seed **20261223**), verified by
> independent re-check (tier/ED/pinyin recomputation, substring-filter leak check,
> caps, fill order) and a determinism re-run (byte-identical apart from timestamps).

## 1. Files

| File | Content |
|---|---|
| `outputs/experiments/ws7_homophone/en_homophone_distractors.json` | meta (definitions, filters, TTS voice plan, balance protocol, stats) + 500 per-target records |
| `outputs/experiments/ws7_homophone/zh_homophone_distractors.json` | same for zh (1500 per-target records, per-item pinyin + provenance) |
| `outputs/experiments/ws7_homophone/en_homophone_distractors.csv` | flat per-item (target, block, tier, ed, distractor, phonemes) — 3,438 rows |
| `outputs/experiments/ws7_homophone/zh_homophone_distractors.csv` | flat per-item (+ pinyin_tone3/toneless, source) — 18,448 rows |
| `outputs/experiments/ws7_homophone/coverage_stats.json` | aggregated EN+zh coverage stats |

`outputs/` is gitignored by repo convention (machine-local artifacts); the data is
additionally synced to the server at `~/PreVer-Bias/outputs/experiments/ws7_homophone/`
for S3 harness work. Inputs (gitignored, copied from server):
`experiments/data/ws7_homophone/inputs/` — `vocab.json`, `vocab_zh_nm.json`,
`cmudict-0.7b`, `aishell_transcript_v0.8.txt`, `segments/test.json`,
`segments/aishell_test.json`.

## 2. EN (S1) — CMU phoneme-ED tiers over the LibriSpeech rare5k pool

- **Targets**: `vocab.json` core, 500 words (blocks: train 300 / gate 100 / e2e 100).
- **Candidate pool**: `rare_pool` (4,859) minus core → **4,359** words (same pool the
  repo near-miss stage used, `pool_size=4359`).
- **Phonemes**: `experiments/g2p_cmudict.py::load_cmudict` (cmudict-0.7b, stress digits
  stripped, first pronunciation — repo convention).
- **Retrieval**: reused `experiments/nearmiss.py::build_cmu_near_miss`, called once per
  tier with `min_ed == max_ed` (ED 0 / 1 / 2), full candidate capture.
- **Tiers** (mutually exclusive): **P0** phoneme-string identical (ED 0, different word —
  true homophone) / **P1** phoneme Levenshtein == 1 / **P2** == 2.
- **OOV policy**: targets missing from CMU (26) get an empty set and are listed — the
  stub-G2P inverse map produces junk words (`build_nearmiss_e2e.py` explicitly excluded
  those), so no stub variants are fabricated.
- **Substring filter (UGPCB)**: candidate dropped when its word token (case-folded)
  appears in the base transcript pool = `segments/test.json` (1,200 test-clean e2e
  background utterances). Dropped: **721** candidates.
- **Fill**: per target, candidates sorted then shuffled with `random.Random("20261223|<target>")`,
  filled P0→P1→P2 up to 20.

### EN coverage (honest, no padding)

| Metric | Value |
|---|---|
| targets | 500 |
| targets with ≥1 distractor | **370** |
| targets at full 20 | **87** |
| targets empty | **130** = 26 CMU-OOV + 104 in-CMU with no ED≤2 relative in the 4,359-word rare pool after filtering |
| mean / median distractors per target | 6.88 / 3 |
| total distractor items | **3,438** |
| tier totals | **P0 = 8 (0.23%) / P1 = 365 (10.6%) / P2 = 3,065 (89.2%)** |
| histogram (0 / 1-4 / 5-9 / 10-14 / 15-19 / 20) | 130 / 153 / 58 / 44 / 28 / 87 |
| by block (mean, n<20) | train 6.65 (253/300) · gate 7.12 (79/100) · e2e 7.31 (81/100) |

The 8 P0 true homophones (phoneme-string verified): guilt~gilt, harry~hairy, oar~ore,
sarah~sara, armour~armor, heel~heal, minor~miner, shoe~shew — consistent with the plan's
expectation that EN true homophones are rare (0-3/word). EN near-homophone coverage is
thin for low-frequency hotwords: the rare5k pool is sparse in phoneme-ED≤2 neighborhoods,
so most targets land in P2 and 26% of targets get nothing. This is the honest regime
boundary for the experiment (reported per-target in the JSON, `n_distractors`).

## 3. zh (S2) — pinyin tiers over the AISHELL-1 pool

- **Targets**: `vocab_zh_nm.json` core, 1,500 words (blocks: train 900 / val 300 / test 300;
  roles train/gate/e2e).
- **Candidate pool**: unique CJK words (len ≥ 2) of the AISHELL v0.8 transcripts
  (space-separated; all splits — pronunciation inventory resource, same convention as
  `scripts/ws3_zh_nm.py`) **∪ nm_map homophone variants** (repo asset, 1,488), minus
  core → **41,475** words.
- **Pinyin**: `pypinyin` Style.TONE3, phrase context (ws3_zh_nm call convention);
  toneless = digits stripped.
- **Tiers** (mutually exclusive by construction — TONE3-equal implies toneless-equal):
  - **T1**: TONE3 sequence identical — true 同音词.
  - **T2**: toneless sequence identical, TONE3 differs (tone-only difference).
  - **T3**: toneless syllable-sequence Levenshtein == 1 (sub/ins/del), retrieved via
    deletion-variant inverted index (sub/ins) + full-word index on deletion variants
    (del), exact ED verified with `prever_bias.data.hotwords.levenshtein`.
- **nm_map reuse**: variants enter the pool as candidates and are re-verified by
  recomputed pinyin (tier assigned by recomputation, not construction intent); per-item
  `source` field records `nm_map` vs `transcript` provenance.
- **Substring filter (UGPCB)**: candidate dropped when its text is a strict substring of
  any base transcript (whitespace-stripped) = texts of the 1,200 AISHELL test e2e
  background segments (`segments/aishell_test.json` ids joined to the transcript).
  Dropped: **23,071** candidates.
- **Fill**: T1→T2→T3, per-target seeded shuffle (`random.Random("20261223|<target>")`), ≤20.

### zh coverage

| Metric | Value |
|---|---|
| targets | 1,500 |
| targets with ≥1 distractor | **1,500 (100%)** |
| targets at full 20 | **747** |
| mean / median distractors per target | 12.3 / 18 |
| total distractor items | **18,448** |
| tier totals | **T1 = 1,366 (7.4%) / T2 = 413 (2.2%) / T3 = 16,669 (90.4%)** |
| T1 provenance | nm_map 1,269 + transcript 97 |
| histogram (1-4 / 5-9 / 10-14 / 15-19 / 20) | 439 / 231 / 72 / 11 / 747 |
| by block (mean, n<20) | train 12.92 (421/900) · val 11.62 (160/300) · test 11.12 (172/300) |

Word-level true homophones (T1) are rare in natural transcript vocabulary (97 items);
the nm_map single-char homophone substitutions (the WS3 asset) are the main T1 source —
exactly the fallback structure the plan anticipated (「单字/低频词 fallback T2/T3」).
439 targets (mostly low-frequency transliterated entities) have only 1-4 distractors;
reported per-target, not padded.

## 4. 1:1 balance prep + TTS voice plan (both languages)

Per-target records carry `balance_seed` (= 20261223 + target_index). Global protocol in
each JSON's `meta`:

- **Condition A (pos)**: target spoken in audio; the k homophone distractors are in the
  bias list but NOT spoken.
- **Condition B (anti)**: neither target nor distractors spoken; same bias list
  (target + k distractors) → per-item false-accept probe.
- **Invariant**: n_pos == n_anti per target (default 4/4; S3 owns final counts, run
  seeds 20261221-22-23 per plan §2.2).
- **Same-voice rule**: one TTS voice per item covers target + any spoken distractor.
  EN voices: piper en_US-lessac-high / ryan-medium / amy-medium / danny-low (+ joe-medium
  holdout). zh voices: piper zh_CN-huayan-medium + edge-tts zh-CN-{Xiaoxiao,Yunxi,Yunyang}Neural
  (+ YunjianNeural holdout). Actual TTS rendering deferred to S3.
- **Caveat recorded**: TTS-domain shift (LLM-Synth4KWS confidence drop at FAR<1%;
  BR-ASR synth/real mismatch) — report mixed real+TTS check or note caveat.

## 5. Verification performed

- Every distractor re-checked: tier ↔ recomputed ED (CMU phonemes / pinyin sequences),
  phoneme/pinyin metadata consistency, ≤20 cap, no duplicate/target-self distractors,
  tier fill order, no core-hotword distractors.
- Substring-filter leak check: zero distractors present in the base transcript pools.
- Determinism: full re-run produced byte-identical files (modulo `generated_at`).
- All checks passed (`RESULT: ALL CHECKS PASSED`).

## 6. Known limitations (honest record)

1. EN: 130/500 targets empty (26 OOV + 104 pool-sparse); P2 dominates (89%) — EN
   "homophone" stress is really a phoneme-ED-2 stress for most targets. Tier labels make
   this explicit for tiered FA reporting (plan §2.3).
2. zh: T3 (toneless ED-1) dominates (90%); T1 true homophones are only 7.4% of items.
   Pinyin uses pypinyin's default (most-frequent) reading — polyphone context effects
   are not enumerated (same convention as ws3_zh_nm).
3. Substring filter bases are the existing e2e background pools (1,200 utterances each);
   if S3 uses different backgrounds, re-run the filter against them.
4. nm_map-derived zh candidates are constructed homophone words (repo-approved WS3
   asset), not necessarily natural vocabulary — provenance is recorded per item.