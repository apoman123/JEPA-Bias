# WS-B Kimi-Audio ZH track — design, deviations, runbook (basis `kimi-zh-v1`)

Mission: WS-B §4 B1.1 (injection layer / per-backbone tokenizer adaptation)
+ B2.2 (same-protocol e2e) for the second new frozen backbone of the
versatility claim ("One calibrated gate, N frozen backbones"):
**Kimi-Audio-7B (BASE, moonshotai/Kimi-Audio-7B, arXiv:2504.18425)**,
alongside the Whisper anchor, FireRedASR-LLM-L (`firered-zh-v1`,
`run_wsb_zh_firered.py`) and the OSUM runner (parallel agent).

Runner: `experiments/run_kimi_zh.py` (mirrors `run_wsb_zh_firered.py`).
Tests: `tests/unit/test_run_kimi_zh.py` (mirrors
`tests/unit/test_wsb_zh_firered.py`). Vendor repo: `~/Kimi-Audio`
(official MoonshotAI/Kimi-Audio clone, submodule `glm4` = THUDM/GLM-4-Voice
speech tokenizer initialized). Model dir: `~/models_hf/moonshotai--Kimi-Audio-7B`
(parent-managed curl-resume download; directory-style load, NOT hub ids).

## 1. Architecture facts that shaped the design (verified against the vendor code)

* **Dual-stream decode.** Kimi-Audio is one 7B LLM (Qwen2-shaped, 28 layers,
  hidden 3584) emitting BOTH `audio_logits` and `text_logits` per step
  (remote code `modeling_moonshot_kimia.py`: text head =
  `kimia_text_output_vocab` 152064, audio head = `kimia_audio_output_vocab`
  16896 at `kimia_token_offset` 152064). ASR = the text stream; audio
  tokens are blanked for `output_type="text"` (upstream `infer.py` flow).
* **No HF `generate`.** Decoding runs through a hand-rolled single-stream
  loop `KimiAudio._generate_loop` + `KimiASampler` (`.item()` sampling,
  4096-token generation buffers). There is NO `logits_processor` hook in
  the decode path — hence the sampler-level injection hook (§3).
* **Input path per utterance** (all arm-independent): GLM-4-Voice
  semantic audio codes (~12.5 Hz; preflight measured 12.6 Hz on e2e_pos
  item 0) + bundled whisper-large-v3 CONTINUOUS features
  (`kimia_adaptor_input_dim` 5120) + the chat-template prompt
  (instruction + audio + assistant-start, `KimiAPromptManager.get_prompt`).
* **Text tokenizer is Kimi's own BPE** (`TikTokenTokenizer` remote code:
  `tiktoken.model`, 151643 base + 421 special = 152064 ids;
  `encode(s, bos=False, eos=False)` API) — NOT the Qwen2/HF convention the
  FireRed runner uses. This is the B1.1 "Qwen2 系 vs Kimi 自有 tokenizer"
  adaptation.
* **Heads & widths.** Both output heads (`lm_head`, `mimo_output`) are
  `config.vocab_size`-wide (168448); `kimia_text_output_vocab` 152064 /
  `kimia_audio_output_vocab` 16896 are the semantic split (text BPE space
  vs audio-code space at the 152064 offset), not head widths. The boost
  is BUILT at the text-vocab width (hotword ids < 151643 < 152064) and
  `apply_text_boost` zero-pads to the runtime logits width. The vendor
  loop feeds back UNFILTERED sampled ids; `KimiAudio.generate` drops
  ids >= offset before detokenizing — `decode_prompt` replicates that
  filter exactly. The vendor tuple order `(text_logits, audio_logits,
  cache)` vs `_generate_loop`'s `(audio, text, cache)` unpacking is
  upstream's shipped combination and is used VERBATIM (never "fixed"):
  transcription tokens are whatever `sample_text_logits` receives, and
  the boost hook sits on exactly that call.

## 2. Gate protocol: reuse, verbatim (backbone-agnostic)

Identical to the FireRed WSB runner (phase-2 audited): disc/CAR gate
scores are hypothesis-free (waveform + bias list + frozen verifier +
TTS CAR templates + g2p), so the runner REUSES

* the Dec-23 score caches `v2_ws3_bilingual/cache/e2e_scores_zh_s*_n*__v2zh_*.json`
  (fails loudly when missing — never rescores silently), and
* `run_v2_zh.compute_gate_thresholds_zh` (cf4e191 rank-fallback rule),
* `run_v2_core.injection_lists` for ALL SIX arms (`no_gate` included:
  empty lists at every N),
* `build_bias_lists_zh_local` bias lists (text/g2p-based).

The gate decides WHICH words to inject from acoustics+text only; the
Kimi backbone appears solely at the injection/decode step. Parity
unit-tested (threshold delegation + injection delegation identity).

## 3. Injection layer (B1.1): Kimi tokenizer adaptation + sampler hook

* **Hotword → Kimi ids**: `kimi_word_ids(tok, word)` = bare
  `tok.encode(word, bos=False, eos=False)` (cached per process).
  Adaptation correctness = decode(encode(word)) == word round-trip
  (smoke gate: 100-word pool sample; CPU test: stub tokenizer).
* **Boost vector**: `kimi_build_boost` — dense (B, 152064) float32,
  `alpha` on the UNION of each item's hotword ids (same union discipline
  as `cbcb_arms.build_boost_matrix`; out-of-range ids dropped).
* **Hook**: `install_sampler_boost_hook` monkey-patches
  `KimiASampler.sample_text_logits` so the ACTIVE boost vector (module
  slot set by the `text_boost()` context manager around each
  `_generate_loop` call) is added to the text logits immediately before
  the native sampler body (before its rep-penalty/log_softmax/argmax).
  Semantics == `HotwordBoostProcessor` (uniform logits-domain boost).
* **Neutrality**: no active boost → the native method receives the
  EXACT logits object (bit-identical, unit-tested with a fake sampler);
  all-zero vector → exact float no-op (`x + 0.0 == x`, and the native
  sampler log_softmax-es in float32 anyway); empty injection list →
  NO vector for that utterance (native decode). Smoke additionally
  verifies zero-boost decode == first-pass decode end-to-end.
* Width mismatches zero-pad/trim (739de45 padded-vocab discipline;
  unit-tested, incl. 1D-broadcast vs 2D row-specific semantics).

## 4. Generation config (pinned; stamped in every cache + results meta)

`GEN_CONFIG` in the runner: text_temperature 0.0 (greedy — official
`infer.py` ASR values), text_repetition_penalty 1.0, text_top_k 5 (inert
under greedy), audio_temperature 0.0 (inert: audio tokens blanked for
text output), output_type "text", instruction "请将音频内容转换为文字。"
(official repo ASR prompt), max_new_tokens cap 4000, bf16, batch **1**.
The decode-cache loader enforces `gen_config` equality (provenance).

## 5. Caches & provenance (wsb_zh convention)

* **Prompt disk cache** (`cache/prompt_cache_zh_{pos,anti}.pt`, built
  once by `--stage prompts`): native upstream `get_prompt` output per
  utterance (audio/text ids, continuous mask, whisper features) + wav
  files under `wavs/{set}_{idx}.wav`. Meta-stamped
  {set, n_items, instruction, output_type, basis_id, rev}; loader
  enforces; arm-independent → shared by all decode workers.
* **Decode caches** (`cache/dec_kimi_{arm}_a{alpha}_s{seed}_n{n_tag}_b1_{set}_rev1_n{rows}.json`):
  tag carries arm/alpha/seed/N/batch/set/rev/rows; blob carries
  gen_config/basis_id; loader enforces alpha/batch/gen_config/rows.
  `no_gate` decodes are N-invariant (empty injection) → cached once per
  (seed, set) under the canonical `n0` tag (`n_tag_for`).
* **Results**: `outputs/experiments/kimi_zh/kimi_zh_results_s{seed}__kimizh.json`
  (per-seed, merge-safe, EXACTLY the wsb_zh schema: meta +
  seed_results{N}{arm_key} blocks with hotword_recall/f1/precision,
  anti_false_accept, cer, overall_cer, per_item) +
  `kimi_zh_summary.{json,md}` (mean±std over seeds).
  `WSB_METHOD_MAP` identical to the FireRed runner for
  `scripts/unify_zh_numbers.py` / the cross-backbone versatility builder.
* Meta stamp: basis_id `kimi-zh-v1`, model dir, gen_config, batch, git
  head (JEPA-Bias + vendor repo), fixes era, gate-protocol description.

## 6. Metric boundary (shared)

`evaluate_blocks` == `run_afgbias_firered._harness_metrics` (via
`_harness_hyp_tokens` tokenization) == `run_v2_zh.evaluate_block_zh`
aggregates — parity unit-tested 3 ways + punctuation-strip guard +
per_item export schema. inserted_zh e2e_pos(400)/e2e_anti(300) full
subsets, refs via `zh_lang.build_spoken_reference_zh` (segment
durations + wav-length fallback), anti-FA via `_count_subseq`.

## 7. Deviations (honest list)

1. **Batch pinned 1** — the upstream loop is single-stream by
   construction; the FireRed batch-composition sensitivity class does
   not exist here. Throughput parallelism = worker PROCESSES
   (`--shard/--workers`, disjoint config partitions, one writer per
   cache file).
2. **max_new_tokens capped at 4000** — upstream `7500 - prompt_len`
   overflows its own 4096-token generation buffers if a decode rambles
   (IndexError mid-run). The cap converts a crash into a visible
   truncation (CER-penalized). ASR text for ≤30 s clips never approaches
   it in practice.
3. **flash_attn unavailable → working SDPA-equivalent stub + declared
   dist-info.** No torch-2.11 wheel exists and the shared `.venv-gpu`
   must not be touched; the vendored stack hard-requires flash_attn in
   THREE places (whisper_Lv3 continuous-feature encoder, the model
   remote code's `MoonshotAttention` varlen path, glm4's guarded flash
   import). `install_flash_attn_shims` provides: (a) a `flash_attn`
   stub whose `flash_attn_func`/`flash_attn_varlen_func` are exact
   softmax SDPA equivalents (bottom-right causal alignment == flash
   >= 2.1 semantics) + a pure-torch `flash_attn.bert_padding` submodule
   + `__version__`; (b) a declared stub dist-info
   (`~/wsb_kimi_deps/flash_attn-2.8.3.dist-info`, runbook §9) so v5's
   `is_flash_attn_2_available()` (distribution-mapping + version + CUDA
   gated, lru_cache'd) reports AVAILABLE and the vendor remote code
   binds the WORKING stub instead of raising; (c) the whisper_Lv3
   encoder's `forward_flash_attn` replaced by the same math (its layer
   contract returns an (out, attn_probs) tuple). Mathematically
   identical attention to the flash kernels; FP accumulation order
   differs -- kernel-level deviation. glm4 runs its sdpa/eager default
   (verified: audio codes identical across the detection flip);
   transformers-internal attention paths are stock sdpa/eager,
   unshimmed. Unused stub kernels raise loudly.
4. **α = 1.0 on Kimi text logits** — harness-side hyperparameter; no
   per-backbone grid was run for the ZH track (same documented deviation
   class as the FireRed/CBCB runners; v2's alpha_gate=4.0 is
   Whisper-side and does not transfer).
5. **BASE 7B (not Instruct)** per mission constraint; the parent
   APPROVED the Instruct switch after the BASE boundary (both variants
   exhausted — final boundary in §10, no numbers forced).
6. **audio_detokenizer/vocoder NOT loaded** (19 GB + 1 GB TTS stack;
   ASR text output never touches them; `load_detokenizer=False`).
7. **glm4 local-dir shim** — upstream hardcodes the
   `THUDM/glm-4-voice-tokenizer` hub id; the runner redirects it to
   `~/models_hf/THUDM--glm-4-voice-tokenizer` (parent infra:
   directory-style loads; no hub re-download at runtime).
8. **tqdm bars suppressed** (23k decodes of log spam; cosmetics only).
9. **SDPA kwarg**: this environment's torch builds accept `is_causal=`
   but reject `causal=` (verified empirically on both servers).
10. **transformers-5 tokenizer compat shim**: the vendor
    `TikTokenTokenizer` (written for 4.44, never calls
    `super().__init__()`) trips v5's `__setattr__` (special-token attrs
    write into `_special_tokens_map`, which only the v5 base `__init__`
    creates) and v5's `__len__` reads `total_vocab_size` (vendor lacks
    it). `load_kimi_text_tokenizer` instantiates the vendor class
    directly with `_special_tokens_map` pre-set (a behavior-identical
    path for everything inference uses: the vendor `__init__` hardcodes
    all token config; the `tokenizer_config.json` kwargs are ignored by
    the class body) and the runner never calls `len(tokenizer)` (uses
    `n_words`/config `kimia_text_output_vocab`). Verified: full-pool
    round-trip 2500/2500, ids all in text space, `n_words` ==
    `kimia_token_offset` == 152064.
11. **rope-buffer repair after load** (`repair_rope_buffers`): v5's
    `from_pretrained` leaves the vendor `RotaryEmbedding`'s
    non-persistent buffers (inv_freq/cos/sin — absent from the
    state_dict, and the checkpoint stores inv_freq under keys the
    model never reads) uninitialized → every layer ran with zeroed
    rope. The repair rebuilds all 34 modules from
    (base=config.rope_theta, dim=head_dim); verified equal to the
    checkpoint's stored inv_freq within bf16 quantization (maxdiff
    0.00115). Necessary but NOT sufficient — §10.3.

## 8. B3 honest scope: per-backbone candidate-source statement

The bias lists are built from TEXT + g2p only
(`build_bias_lists_zh_local`: vocab_zh_nm pool minus words present in
the utterance text, seeded distractors; true word first). The gate
scores (disc/CAR) are computed from waveforms + those same lists with
the frozen verifier + TTS templates. Therefore **the candidate sets and
the gate decisions are IDENTICAL across backbones** (FireRed, Kimi,
OSUM consume the same per-(seed,N,item) injection lists from the same
caches). What differs per backbone is ONLY the injection path
(tokenizer ids + logits domain) and the decoder itself. Whether an
injected word HELPS is a property of the method per backbone — that is
the versatility claim's object of measurement, not a basis deviation.
AFG-Bias paper (arXiv:2512.21828) self-reported Kimi numbers never
enter our tables (Tier-3 discipline).

## 9. Runbook (server; GPU1 only — check nvidia-smi vs the OSUM agent
first: proceed unless used memory > 80 GB; GPU0 is foreign, never touch)

```bash
# one-time deps (NEVER pip-install into .venv-gpu)
~/JEPA-Bias/.venv-gpu/bin/python -m pip install --target ~/wsb_kimi_deps \
  --no-deps librosa audioread numba llvmlite scipy soxr msgpack decorator \
  joblib lazy_loader platformdirs pooch scikit-learn threadpoolctl \
  requests urllib3 charset_normalizer cachetools cloudpickle narwhals \
  loguru tiktoken
~/JEPA-Bias/.venv-gpu/bin/python -m pip install --target ~/wsb_kimi_deps \
  --no-deps torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
# (PyPI torchaudio 2.11.1's libtorchaudio.so fails against torch 2.11.0+cu128)

# declared stub dist-info: v5's is_flash_attn_2_available() requires the
# distribution mapping (packages_distributions) to know flash_attn ->
# flash-attn, so the working stub in install_flash_attn_shims is seen
# as a real 2.8.3 install (NOT the real kernels -- see deviation #3)
D=~/wsb_kimi_deps/flash_attn-2.8.3.dist-info; mkdir -p $D
printf 'Metadata-Version: 2.1\nName: flash-attn\nVersion: 2.8.3\nSummary: SDPA-equivalent stub for the Kimi-Audio vendor stack; NOT the real flash-attn kernels.\n' > $D/METADATA
printf 'flash_attn\n' > $D/top_level.txt
printf 'METADATA,,\ntop_level.txt,,\nRECORD,,\n' > $D/RECORD

export PYTHONPATH=$HOME/wsb_kimi_deps
cd ~/JEPA-Bias

# 0. CPU tests (no GPU needed)
.venv-gpu/bin/python -m pytest tests/unit/test_run_kimi_zh.py -q

# 1. preflight (vendor stack + glm4 tokenization, no main weights)
CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/_kimi_preflight.py

# 2. smoke (needs config/tokenizer/shards/whisper-large-v3 landed)
CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/run_kimi_zh.py --stage smoke

# 3. one-time prompt preprocessing (GPU, single process)
CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/run_kimi_zh.py --stage prompts

# 4. decode (shard across workers AFTER nvidia-smi check; ~20 GB/worker)
for k in 0 1 2; do
  CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/run_kimi_zh.py \
    --stage decode --shard $k --workers 3 &
done; wait

# 5. eval + analyze (CPU-only)
.venv-gpu/bin/python experiments/run_kimi_zh.py --stage eval
.venv-gpu/bin/python experiments/run_kimi_zh.py --stage analyze
```

Artifacts: `outputs/experiments/kimi_zh/` (gitignored) — decode/prompt
caches under `cache/`, wavs under `wavs/`, per-seed results
`kimi_zh_results_s*__kimizh.json`, `kimi_zh_summary.{json,md}`,
`preflight.json`. Logs: `~/JEPA-Bias/logs/kimi_zh_*.log`.

## 10. BOUNDARY RESULT (2026-12-27, final): NEITHER Kimi variant transcribes the ZH harness in this environment — full e2e NOT run

Two boundary results, in mission order. All artifacts:
`outputs/experiments/kimi_zh/*.json`, logs `~/JEPA-Bias/logs/kimi_zh_*.log`.

### 10.1 BASE-7B (mission default; no silent switch)

* Official-instruction smoke (e2e_pos 0-3): punctuation/zero garbage
  (`',,,\n的,,,,,,,,,,,,,00000000 verschiedene0 ...'`), text stream
  NEVER emits EOS (4000-cap ≈ 2.5 min/utterance).
* Teacher-forced prefill (`head_ab_probe.json`): transcription head
  (lm_head) p=2.7e-5 on the reference's first token; mimo head argmax
  = 160584 (≥ 152064 offset → mimo is the AUDIO head; the modeling
  file's variable NAMES are the misleading artifact — the vendor
  caller's unpacking is functionally correct; a head swap terminates
  immediately).
* Alt prompts (`alt_prompt_probe.json`): audio-only and English
  instruction degenerate identically.
* **Re-verified on the repaired stack** (`base_repaired_probe.json`,
  post §10.2): still degenerate (`10 10 10...` / `.1.1.1...`, no EOS).
  The BASE boundary does NOT depend on the rope bug — BASE is
  pretrained (Apr 27 release), not SFT for instruction ASR. Boundary
  stands.

### 10.2 Stack fix discovered en route: v5 meta-init corrupts the vendor rope buffers

transformers-5 `from_pretrained` initializes the remote-code model with
uninitialized (meta-style) memory for anything that is not a
parameter; the vendor `RotaryEmbedding` registers `inv_freq`/
`cos_cached`/`sin_cached` **persistent=False** → absent from the
state_dict → never loaded → every attention layer ran with zeroed/denormal
rope (fingerprint: inv_freq NaN/denormals, cos rows all-zero; standalone
CPU construction bit-exact, loaded model garbage — `_kimi_rope_bisect`).
`repair_rope_buffers` (runner, deviation #11) rebuilds all 34 modules
from (base=rope_theta, dim) — verified equal to the checkpoint's own
stored inv_freq within bf16 quantization (maxdiff 0.00115 vs 0.148 for
base=1e4; `_kimi_invfreq_check`). Full weight integrity EXHAUSTIVE
after repair (`weight_integrity.json`): 419/419 tensors compared vs
shards, 0 missing, 0 mismatched, 0 meta, 0 NaN. This fix was necessary
but NOT sufficient — see 10.3.

### 10.3 Kimi-Audio-7B-Instruct (parent-approved switch, ~04:00 CST)

Download completed (40 GB, parent-managed; `[dl] ALL_DONE`). Re-verification per plan:

* (a) loads with the SDPA-stub stack ✓; rope repair active ✓.
* (d) tokenizer: tiktoken.model md5-IDENTICAL to BASE; full-pool
  **2500/2500** round-trips on the Instruct dir ✓.
* (c) injection neutrality: **bit-identical** zero-boost vs native on
  real Instruct weights ✓ (smoke PASS=True: neutrality + alignment
  扎纳尔迪→[100506,99458,99079,100222] + gate thresholds).
* (b) **EOS/transcription: FAILED — the boundary.** Smoke hypotheses:
  七-repetition (`七七七...`), no meaningful transcription on any
  harness utterance. The official demo audio (`asr_example.wav`)
  transcribes perfectly (`我想要买一件衬衫。`, 6 tokens, EOS) — the
  ONLY audio that does.

**Evidence ladder (all probes committed under experiments/_kimi_*.py,
JSONs in outputs/experiments/kimi_zh/):**

1. **Raw AISHELL (natural speech, no TTS), 10 utterances, real
   references** (`grounding_probe.json`): 9/10 七-loop (char_acc 0.0);
   the 10th (W0124, ref 为了规避三四线城市明显过剩的市场风险)
   hallucinates `我想要买一件polp的衣服。` (acc 0.056) — a corrupted
   replay of the demo-demo pattern, NOT the reference.
2. **First-step logits** (`instr_loc_probe.json`): 七 p=0.30 attractor,
   BUT the reference's first char 一 ranks 4 (p=0.028) and 二 is in the
   top-10 — the model partially HEARS the reference yet cannot convert
   it to transcription under the ASR instruction.
3. **Instruction variants** (请将音频内容转换为文字。/ 请转录这段音频的
   内容。/ Transcribe the speech... / Please transcribe the audio
   content into text [evalkit README wording] / empty): all loop or
   hallucinate.
4. **Official evalkit protocol** (MoonshotAI/Kimi-Audio-Evalkit cloned
   to ~/Kimi-Audio-Evalkit; almeval/models/kimi_audio.py:
   text_repetition_penalty=**1.1**, window 16, greedy text): loop
   becomes bounded (七七…七。+EOS, 18 tokens) but STILL no
   transcription (`rep11_probe.json`). The paper's AISHELL-1 WER 0.60
   (arXiv:2504.18425 Table 4, produced with this toolkit) is NOT
   reproducible here.
5. **Gain sweep** (×0.25/×0.5/×2): no effect. **Length dose-response**
   (`length_probe.json`): demo audio 10.38s ✓ → 8s truncated gives a
   corrupted skeleton (`我想要买一件polp的衣服。`) → 5s loops; padding/
   stretching failing audio to 8-9s hallucinates unrelated content
   (泰坦尼克号) — length alone does not enable transcription.
6. **Stream ablation** (`final_diag.json`): codes-only (features
   zeroed) on W0122 → `一二三四五六七。` — the model enumerates numbers
   starting at the reference's actual opening (一二!): discrete codes
   ARE partially grounded. Features-only (codes constant) → same as
   full (codes barely move the failing output). Demo audio breaks
   under feature-zeroing → its transcription is feature-dependent.
7. **Chat-mode contrast** (`grounding_battery.json`): audio-only (no
   instruction) on repo QA/multiturn audio → contextually coherent
   replies (我可不会唱歌… / 我可不会玩这种游戏…) — **audio grounding
   WORKS at the semantic level**; the failure is specific to ASR
   instruction-mode transcription.

**Static verification all clean** (so this is not a stack bug I can
find): weights 419/419 exact; rope == checkpoint formula; glm4 mel
v5 == 4.44.1 (the vendor-pinned version, probe venv
~/wsb_probe_venv444; maxdiff 3e-5); eager-float32 attention == SDPA
stub (post-repair, identical outputs); prompt structure == infer.py ==
evalkit; sampling == evalkit exact; VQ encoder/whisper_Lv3 self-
contained (no buffer risk; whisper shim bidirectional per vendored
`causal=self.is_decoder`).

**Residual hypotheses (unverifiable in scope):** environment numerics
(torch 2.11/Blackwell-sm_120 vs the official torch 2.3/A100 Docker
stack) plausibly preserve chat-level semantics while degrading
phonetic-precision transcription; or an element of the vendor eval
data pipeline (not in the public clone) conditions ASR-mode decoding.
Either way: **do NOT force numbers** — per the honest gate, this is
the final Kimi boundary.

### 10.4 What IS verified and portable (the B1.1 layer works)

* Injection neutrality end-to-end on REAL Instruct weights:
  bit-identical; boost aligned; values exact.
* Tokenizer adaptation: 2500/2500 full-pool round-trips (both
  variants; identical tiktoken), union-id boost required (1392
  multi-token words), ids all in text space.
* Gate protocol: thresholds resolve (cf4e191 rule); all six arms'
  injection lists derive from the shared caches; CPU dry-run of the
  full decode→eval→analyze wiring PASSED (22 configs, cache tags,
  wsb_zh schema, no_gate N-invariance).
* Decode machinery runs on real weights of both variants (SDPA stub
  math unit-tested; eager==stub verified).

**Versatility claim status:** the pre-registered criterion (≥2 new
frozen backbones) is met by **FireRedASR-LLM (firered-zh-v1) + OSUM
(osum-zh-v1)**. Kimi is documented here as a third-backbone ATTEMPT
that failed at the transcription level in this environment — the
runner, caches, injection layer and metric wiring remain ready to
execute unchanged should a future environment (official
torch/flash-attn stack) or checkpoint make Kimi viable.

## 11. Preflight evidence (2026-12-27, GPU1, before main-weight landing)

* vendor imports OK under PYTHONPATH=~/wsb_kimi_deps with the working
  SDPA stub + declared dist-info; `is_flash_attn_2_available()` == True
  (the vendor remote code binds the stub instead of raising -- deviation
  #3; the stub math is unit-tested against exact-softmax references).
* glm4 audio tokenizer from the local mirror dir: e2e_pos item 0
  (5.33 s) → 67 codes = 12.6 Hz (paper: 12.5 Hz), ids ∈ [241, 15890]
  (raw codes below the 152064 offset, as designed).
* **B1.1 full-pool tokenizer adaptation**: 2500/2500 vocab_zh_nm words
  round-trip through the real Kimi TikTokenTokenizer
  (decode(encode(w)) == w), 0 id-range violations (all ids < 152064 =
  text space), 1392 multi-token words (union-id boost is required, not
  optional), `n_words` = 152064 = `kimia_token_offset` =
  `kimia_text_output_vocab`. Artifact:
  `outputs/experiments/kimi_zh/tokenizer_roundtrip.json`.
* remote code parses + loads under transformers 5.27:
  `KimiAudioConfig` OK (text_vocab 152064, offset 152064).
* CPU tests: 20/20 on the server venv (incl. transformers flash
  detection + SDPA-vs-softmax reference); 19/20 + 1 skip on the dev
  mirror (no transformers locally).