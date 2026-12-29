# V2.2 Pivot 實驗計畫：AFG-Bias 忠實複現（原骨幹＋web-scale 訓練）× JEPA-Bias 多骨幹通用性

> **Status**: 🆕 新計畫（2026-12-24 pivot）——隨執行進度更新 checkbox（做完打勾）
> **Last updated**: 2026-12-24（**v2.3 revision**：雙語對稱複現 scope——使用者第二輪修正，見 §0.3；取代 v2.2 的「zh-only 忠实複現／AFG-Bias EN=OOD caveat」假設）
> **對應**: proposal v2.3（v2.2→v2.3：bilingual scope 修正）＋ `docs/AFG_BIAS_WHISPER_ADAPTATION.md`（被取代的 Whisper 適配，保留為 deviation/ablation）＋ `docs/NOVELTY_VERIFICATION.md`（commit 63099a4）＋ `docs/BASELINE_FAITHFULNESS_AUDIT.md`（commit 25a5cd0）
> **算力**: **nano4 H200（NCHC 晶創26、Slurm、account MST114506）— 現行，見 §6**；H200 141GB VRAM + batch size 政策見 §6.1（使用者指示 2026-12-25：batch 開到填滿 VRAM ~85%、不要 small batch 燒經費）。旧本地 server GPU0/GPU1（RTX PRO 6000 95GB + serve guard）已 superseded（本地 GPU1 清空、GPU0 serve 保留未動）
> **git 紀律**: 本 pivot 文件任務只碰 `docs/`；另一 subagent 同時在 `experiments/` 工作——push 前一律 `git pull --rebase`
> **Overnight 2026-12-24 ~22:00–22:1x CST（autonomous cron backstop，local+git only）**: nano4 不可達（login 需使用者 password+OTP）→ 夜間只做 local prep，**未打勾任何實驗 checkbox**（無 GPU 項目新增完成）。① 最終報告 builder 加入 ready-to-fill bilingual headline 表模板（§F：EN rare5k＋ZH AISHELL-1 單一表 main results ＋ AFG-Bias precision/recall/false-accept head-to-head；artifact 缺席時渲染 ⟨pending⟩ placeholder——無造假數字）；② nano4 turnkey scripts committed：`experiments/slurm/`（README＋login-node setup＋CUDA smoke＋data download＋data build＋zh/en AFG-Bias job scripts）＋ runner 路徑 env overrides（`JEPA_FR_MODEL_DIR`/`JEPA_AISH_ROOT`/`JEPA_SEACO_VOCAB`/`JEPA_WHISPER_DIR`，預設值不變、向後兼容；31 unit tests 通過）；③ **全部 GPU 實驗項（A1–A5、B1–B2）＝ pending user return（OTP）**。Morning checklist ＋ honest log：`docs/OVERNIGHT_LOG.md`。
> **Execution 2026-12-25（nano4 live — OTP 登入成功）**: repo @ `5250a8c`（含 §6.1 batch 政策）；Slurm pipeline 已启动：**1122112** data download（RUNNING、8gpus/8h — librispeech convert resume + AISHELL-1 OpenSLR-33 全链 + verify + vocabs + selfbuilt + 1500 热词表）、**1122113** setup（models：FireRedASR-LLM-L+Qwen2-7B、Whisper-v3、clone、piper、8gpus/4h）、**1122109** CUDA smoke（dev、PENDING）。nano4 新规：所有分区都要求 `--gpus-per-node=N`（连 CPU 作业也要）。Next：02_data_build → 20/21 实验（`--batch 64`、§6.1）→ artifacts → `final_headline__v23.json` → §F 填数 → report rebuild；WS-C（CPU）并行。
> **Execution update 2026-12-25 ~13:15**: ✅ setup（1122113）完成（FireRedASR-LLM-L 18G + Whisper-v3 24G + FireRedASR/SeACo clone + piper EN/ZH voices）；✅ CUDA smoke（1122220）通過（H200 + torch 2.11.0+cu128 + matmul OK）；🔄 1122112 data-dl RUNNING（librispeech convert 中）；chain 已排：1122231 02_data_build（afterok:1122112）→ 1122232 20_afgb_zh + 1122233 21_afgb_en（afterok:1122231、`--batch 64`）。✅ WS-C C1/C3/C4 完成（subagent deleg_dbdb18f2；commits f5ecc1b/7145c1d/e16723b/7525da3；281 unit tests pass；C1.1-C1.4、C3.1-C3.3、C4.1 checkbox 已打勾；C3.4 LTT/CRC 仍 stretch 未做）。
> **Pivot 2026-12-25 ~21:30（使用者指示）：nano4 停用（OTP 连续失败）→ 转回本地 server `551a-t`（ssh apoman@192.168.39.171、key auth）GPU1**。GPU0=Qwen4 serve 不动；GPU1=RTX PRO 6000 Blackwell 97887 MiB 全用。**WS-A 双语 track 已 LAUNCHED**（setsid+nohup、resume-safe、logs `~/JEPA-Bias/logs/afgb_{zh,en}_run.log`）：**zh** `run_afgbias_firered.py --stage all --batch 32` — smoke✓ → carprobe✓（**retr@5=0.950 / AUC=0.971**、native adapter space、frozen、NO training）→ cache（17G 既有、resume）→ train → eval → analyze；**en** `run_afgbias_en.py --stage all --batch 16` — cache✓（既有 skipped）→ trainproj（17,148 pairs；epoch1 **val_auc=0.9776**）→ taucal → trainmod → alpha → score → e2e → analyze。§6.1 batch 政策适用 GPU1 95GB（目标 ~80%≈78GB；train 阶段 VRAM 有余量就上调）。nano4 残留 chain（1122112→1122231→1122232/233）无法 cancel（OTP 坏）— 使用者可自行 scancel。**cron/session 监控现已可行**：直接 ssh 192.168.39.171（key auth、无 OTP 墙）。**22:25 更新（使用者指示「batch size 可以大一點、96GB VRAM 請善用」）→ 两条 track 已加大 batch 重启**：zh 32→**64**、en 16→**32**（en 挑在 trainmod 重阶段前重启＝最佳时机、只损失 385s trainproj 重跑）。重启后 carprobe（0.950/0.971）与 trainproj loss 轨迹与重启前完全一致（确定性验证 ✓）；GPU1 99% util、VRAM 现 23GB（轻阶段）——**train/trainmod/eval 阶段盯 VRAM 峰值、有余量就继续上推**（§6.1 目标 ~80%≈78GB）。
> **Execution update 2026-12-26（zh 异常诊断→修复 + B/C）**：首轮 zh eval 完成后数字异常（seaco afg CER 115-134%、recall ~4、harness recall 全 0、anti-FA 钉死 0）。runtime probe（`experiments/_zh_bias_probe.py`）+ Edith subagent 静态分析 + 原论文对照，锁定三个根因、全部已修：**(1) occ 检测 bug**——`w in ref` raw 子串在空格分段的 AISHELL ref 上漏检 85.4% 热词 occurrence → recall 被人为压低（`46068f7` 改用 tokenized `_count_subseq` 检测）。**(2) harness metric 型别不匹配**——`eval_harness` 把 `_decode_harness` 回的 raw batch_decode 字符串直接喂给期待 token LIST 的 `zh_hotword_recall_f1`/`_count_subseq`/`zh_cer`；`_count_subseq` 的 `hay[i:i+m]==needle`（str slice vs list-of-chars）恒 False → harness recall/anti-FA 钉死 0.0、CER 被标点灌水（`5f66c10` 在 metric boundary 加 `_harness_hyp_tokens` tokenize）。**(3) 批量 decode padding 破坏**——released `FireRedAsrLlm._merge_input_ids_with_speech_features` 硬编码 `speech_lens=None` + Adapter 不 mask pad → batch>1 时 pad speech 帧既被 splice 进 LLM embeddings 又被标记 attended，破坏自由生成；corrupted hidden states 还喂 gate（Eq.4-5）放大 bias corruption。**EN/Whisper 用 HF generate（正确 mask pad）→ EN 干净（WER 0.11-0.14）、zh 爆——解释 zh-vs-en 不对称**（`5f66c10` `_zero_speech_padding` mitigation）。**B（CER 爆炸）结论**：根因 = 重复循环（1334 条里 18 条 CER>100% 拉爆均值）；`repetition_penalty=3.0`（FireRedASR 官方例子默认、`JEPA_REP_PENALTY` env knob `14b867c`）→ seaco afg CER **14.0%→3.2%**、recall 几乎不掉（-0.9 点）；batch=1 也干净（2.65%）但慢、rep3.0+batch64 已≈batch1。**C（recall gap）结论**：phonetic（同音字 pinyin）匹配只解释 ~7 点（base exact 27.1%→phon 33.9%）；与论文（base 71.6）的差距是**实质**的——frozen FireRedASR-LLM-L 的 NE 转写能力（论文 base 疑在 1720h NE-rich 数据 fine-tune、我们是 frozen released model）+ 9% bias 数据规模 → 诚实记录为 deviation。rep3.0 eval 重跑进行中拿干净 §F 数字（module.pt 不重训）。
> **Execution update 2026-12-26（Multi-SOTA pivot + zh/en track 分組 + ZH utt gate 修复中）**：① 使用者否決「scope 限縮」——Multi-SOTA 比較重要、要執行（前一次 double-check 建議限縮係誤讀「就這樣吧」＝只係接受 AFG-Bias 复现现状、非放棄多家比較）。② **Track 分組結構（使用者指示）**：實驗分 **EN track**（frozen Whisper-large-v3 ＋ LibriSpeech rare5k）＋ **ZH track**（frozen FireRedASR-LLM-L ＋ AISHELL-1）、每條 track 內各家方法喺**同一起跑線**（同 backbone/數據/protocol）公平比較；§F 主表呈現為兩條 track 表、head-to-head 分 track、單-track 方法喺另一 track 標 N/A。③ **Multi-SOTA ＝ Tier-2 重实作**（registry `TIER_STRATEGY {1:rerun, 2:reimplement, 3:cite_only}`）：CBCB（Interspeech 2024、ZH Mandarin 同音字）、Dyn Vocab（P&A 2025）、PRISM（EMNLP 2023）、Trie deep biasing（Meta 2021、無碼+RNN-T 不合）→**轉 TCPGen/WhisperBiasing**（github BriansIDP/WhisperBiasing、MIT、arXiv 2306.01942、Whisper-native tree-constrained、frozen-Whisper 對口＝feasible EN 替代）；4 個 subagent 平行重实作中（`deleg_e4532877`；Trie subagent 已 steer 轉 TCPGen）。④ **近期 SOTA 驗證**：TCPGen/WhisperBiasing verified（open code、EN feasible、repo 2026-11 維護）；GLCLAP+GRPO（arXiv 2512.21828、Alibaba Tongyi Lab 2025-12-26、GLCLAP retrieval＋GRPO fine-tune LLM-ASR）＝近期 ZH/LLM-ASR 但需 GRPO fine-tune（非 frozen、偏離 harness）＋無公開 code→**positioning table**（cite、非重跑）。⑤ **ZH utt gate bug**：`jepa_utt_gate` 喺 ZH gate_tpr=0（never fires、recall==no_gate），而 EN utt（tpr 0.92）＋ZH word（tpr 0.41）正常→ZH-utt-specific statistic/threshold 退化（raw threshold ~0.9998 sentinel）→Edith subagent 深诊断＋修复中（`deleg_1e38077a`）、硬约束＝唔可削弱 calibrated FPR control。⑥ **Tier-3（21 個 closed-code：BR-ASR/UGPCB/EHRA/GLCLAP+GRPO/NAM+…）＝cite_only positioning table**（硬条款：不可比自報數字禁入主表＝學術誠信、非限縮）。⑦ 主表方法時效：AFG-Bias＝Interspeech 2026（最直接對手、超近）、Dyn Vocab 2025、CBCB 2024、TCPGen（2023 paper/2026 維護 code）＋JEPA＋CAR/LM/CTC。

---

## 0. Pivot 背景與使用者指示（2026-12-24，verbatim intent）

使用者說「**我犯了個錯**」——先前把 AFG-Bias 適配到 Whisper 的決定是錯的。新方向：

- **(a) 完全照原論文執行複現 AFG-Bias**（faithful reproduction per the ORIGINAL paper）：
  原始骨幹 **FireRedASR / OSUM / Kimi-Audio** ＋ web-scale 訓練資料 **AISHELL-1 + KeSpeech（≈1720h）**，
  但**在我們的資料集上跑**（評估协议用我們的 held-out 設定）。
- **(b) 我們的方法（JEPA-Bias）也要能 fit FireRedASR / OSUM / Kimi / Whisper**——
  **backbone 通用性/多變性（versatility）成為新的貢獻**。
- **(c) 實驗要補做這些**（本計畫 WS-A / WS-B / WS-C）。
- **(d) revise plan + start implementing**（本檔案＝修訂後計畫）。
- **(e) update the proposal**（proposal v2.1 → v2.2，changelog 见 proposal 頁首）。

### 0.1 為什麼 Whisper 適配是錯的（root cause，照實記錄）

`docs/AFG_BIAS_WHISPER_ADAPTATION.md` §8 已診斷：原論文的 CAR/gate 建立在 **web-scale 預訓練
adapter＋embedding 幾何**之上；Whisper 沒有 adapter 共享空間，我們只能用 ~1.3–2.8k 詞的 TTS/插入資料
對比訓練 projector 補一個共享空間 → **資料規模限制**（deviation #1 具現化）：

- unseen e2e 詞的 retrieval recall@5 只有 **0.35（EN）/ 0.77（zh）**；
- EN：learned bias direction 不轉移到未見 BPE 詞 → **recall-inert**（0.117–0.140 ≈ no_gate，
  perfect retrieval 下 conversion ≈ 0.003）；
- zh：retrieval 強處 mechanism 會convert（retr@5 0.77 → recall 0.413 @N=100）。

**在原骨幹上忠实複現 eliminates deviation #1**：FireRedASR-LLM / OSUM / Kimi-Audio  themselves
自带 web-scale 預訓練的跨模態幾何（FireRedASR-LLM 的 Encoder-**Adapter**-LLM 架構中的 adapter
即論文 CAR 所用的 E_s/E_h 來源），AFG-Bias module 只需在 paper-scale 訓練資料上訓 gate/fusion，
不必從頭造共享空間。

### 0.2 什麼保留、什麼被取代

| 資產 | 狀態 |
|---|---|
| `experiments/afgbias_whisper.py`、`run_afgbias_baseline.py`、`docs/AFG_BIAS_WHISPER_ADAPTATION.md`（commits 8f81cdb..bf802d4） | **SUPERSEDED as headline baseline**——保留為 **documented deviation/ablation**：「learned-space 資料規模限制」的證據，正好 motivate WS-A 的忠实複現。其 module 實作（CAR Eq1-2、HotwordBiasModule、fusion、unit tests 9b96ebf）在骨幹 adapter 可 reused 時直接复用 |
| JEPA-Bias 自己的實驗（WS1 core、WS3 bilingual、WS4 scaling；`run_v2_core.py`/`run_v2_zh.py`） | **全部有效，不用重跑**——disc-head gate 獨立於 strawman CAR baseline（audit 結論） |
| `car_baseline.py`（hand-crafted CAR proxy） | audit 判定 **strawman as AFG-Bias representative**——relabel（WS-C P0），忠实複現由 WS-A 補上 |
| Whisper-adapted AFG 的 EN/zh 3-seed 結果（bf802d4） | 入論文當 deviation/ablation 證據，**不当 headline baseline** |

### 0.3 v2.3 修正（2026-12-24，使用者第二輪指示——取代 §1 的 v2.2 假設 #1）

使用者在 bda740b（plan/proposal 最後更新）之後兩度修正實驗設計（verbatim）：

1. 「**我們的datasets也要一起比較**」——比較必須涵蓋我們的資料集 **一起**
   （英文 LibriSpeech rare5k ＋ 中文 AISHELL-1，bilingual），不是只有中文。
2. 「**AFG-Bias's method should be transferable to English——the same setup trained in
   English is feasible**」——AFG-Bias 的**方法**（CAR＋gating＋sparse-mask logits fusion）是
   **language-agnostic** 的；同一套 recipe 用英文資料訓練就是可行的 EN 複現。

**被取代（v2.2 §1 假設 #1，WRONG）**：「忠实複現在中文 AISHELL-1 only；AFG-Bias 是
Mandarin 方法；EN 側由 JEPA-Bias 覆蓋；AFG-Bias 的 EN 結果一律標 OOD caveat、不與 zh
結果混講。」

**修正後設計——雙語對稱複現（symmetric bilingual reproduction）**：

| Track | 訓練資料 | Backbone | 評估（我們的資料集） |
|---|---|---|---|
| **zh** | AISHELL-1＋KeSpeech（per paper） | FireRedASR（論文主要骨幹，native adapter 共享空間） | 我們的 AISHELL-1 held-out |
| **en** | 英文資料（LibriSpeech 或更大英文語料＋英文熱詞） | English-capable backbone（same recipe） | 我們的 LibriSpeech rare5k held-out |

JEPA-Bias（bilingual＋multi-backbone FireRedASR/OSUM/Kimi/Whisper）＋baselines 在
**兩個資料集上一起比較**（§4 WS-B）。兩個複現 subagent（zh FireRedASR＋en）正在以這個
scope 续跑中（resume point：commit 761c243，見 §3 A5）。

---

## 1. 設計假設（v2.3 修正：使用者第二輪指示已確認雙語對稱 scope，見 §0.3）

1. **雙語對稱複現（v2.3 修正——原「忠实 AFG-Bias 複現在中文（AISHELL-1）上跑；AFG-Bias 是
   Mandarin 方法；英文（LibriSpeech rare5k）對 AFG-Bias 是 out-of-domain→EN 側由 JEPA-Bias
   覆蓋、AFG EN 標 OOD caveat」假設 WRONG、SUPERSEDED，見 §0.3）**：AFG-Bias 的方法
   （CAR Eq.1-2＋HotwordBiasModule gating＋sparse-mask logits fusion）是 **language-agnostic**
   的——**zh track**：AISHELL-1＋KeSpeech（per paper）訓練→我們的 AISHELL-1 held-out 評估；
   **en track**：**同一套 recipe** 在英文資料（LibriSpeech 或更大英文語料＋英文熱詞、
   English-capable backbone）上訓練→我們的 LibriSpeech rare5k held-out 評估。
2. **Train/test  separation**：AFG-Bias module 在 **AISHELL-1 TRAIN split + KeSpeech** 上訓練；
   評估在 **held-out test**（我們的 AISHELL-1 test set，與訓練 disjoint——避免 AISHELL-1 leakage）。
   附加檢查：(i) KeSpeech 27,237 speakers 與 AISHELL-1 400 speakers 的 overlap 掃描（預期極低但
   要實測記錄）；(ii) 沿用 WS3 熱詞詞表紀律（1500 詞，train 900/val 300/test 300 disjoint blocks、
   distractors 1000、0-overlap 斷言）；(iii) **en track 同等紀律（v2.3）**：EN 訓練熱詞池
   （rare-domain ~4.7k 詞）與我們 rare5k 評估 target blocks（gate/e2e）disjoint 硬斷言——
   resume code `afgbias_en.py` 已實作。
3. **FireRedASR 優先**（論文主要骨幹——AFG-Bias 自報 FireRedASR 相對 CER −51.0%），OSUM/Kimi 跟進；
   **en track 用 English-capable backbone**（resume code：frozen Whisper-large-v3，dev 實測
   WER ~1.25%）——same recipe，只差訓練語言與 backbone 語言能力。

---

## 2. 資產清單與可行性驗證（2026-12-24 已驗證，全部 open）✅

| 資產 | 來源 | 授權/規模 | 備註 | 狀態 |
|---|---|---|---|---|
| **FireRedASR** | HF `FireRedTeam/FireRedASR-LLM-L` ＋ `FireRedTeam/FireRedASR-AED-L`；GitHub `FireRedTeam/FireRedASR`；ModelScope | Apache-2.0；tech report arXiv:2501.14350 | AED-L 1.1B 參數；LLM-L 總計 8.3B（encoder 710M + adapter 22M + **Qwen2-7B-Instruct 依賴**）；Mandarin＋方言＋EN | ✅ 驗證 |
| **OSUM** | GitHub `ASLP-lab/OSUM`；HF `ASLP-lab/OSUM` | Apache-2.0（per repo）；arXiv:2501.13306 | Whisper-encoder + Qwen2-LLM；論文自報 50.5K hr 訓練 | ✅ 驗證 |
| **Kimi-Audio** | GitHub `MoonshotAI/Kimi-Audio`；HF `moonshotai/Kimi-Audio-7B(-Instruct)` | weights released；arXiv:2504.18425 | 12.5Hz audio tokenizer + LLM（7B） | ✅ 驗證 |
| **KeSpeech** | GitHub `tzyll/KeSpeech` | NeurIPS 2021 Datasets & Benchmarks | **1542h、27,237 speakers、34 cities**；國語＋8 子方言；⚠ **需接受 usage agreement**——resume subagent 實查（761c243）：**本 server 無法拉取**（官方 distributes Baidu Pan behind agreement；HF mirrors 僅 test-split；modelscope.cn unreachable）→ 已實作 fallback：AISHELL-1 TRAIN only（~150h、120,418 utts ≈ paper 9% 數據量），如實標 **deviation #1** | ⚠ fallback 已 real |
| **AISHELL-1** | 已在手（OpenSLR-33） | ~178h（141,600 rows / 178.97h，`data/hf/aishell1/`） | WS3 已下載＋前處理＋1500 詞熱詞表（`docs/WS3_BILINGUAL_DATA_PREP.md`） | ✅ 完成 |
| **LibriSpeech rare5k（EN 評估場，v2.3）** | 已在手（WS3） | 36,801 utt / 116.72h（`data/hf/librispeech_rare5k/`） | 我們的 EN held-out 協議（N-sweep＋anti-FA，`run_v2_core.py` 譜系） | ✅ 完成 |
| **EN 訓練語料＋熱詞（v2.3）** | resume code `afgbias_en.py`（761c243） | rare-domain ~4.7k 詞（piper TTS 已 render，free）＋LibriSpeech 自然背景 crops | **HARD ASSERTION**：訓練詞池與評估 target blocks（gate/e2e）disjoint（防背詞表）；insertion 協議與 zh track 對齊（SNR 5–25dB、speed 0.9–1.1、RIR 0.3、4s crops、4 piper voices） | ✅ builder 已 preserved |
| **訓練規模** | AISHELL-1 + KeSpeech | **≈1720h = 論文訓練規模** | 178.97 + 1542 ≈ 1721h；⚠ KeSpeech 拉取受阻→zh fallback AISHELL-1 TRAIN only（deviation #1，見上） | ⚠ 部分 |

**已完成項目（check off）**：
- [x] 可行性驗證（FireRedASR/OSUM/Kimi/KeSpeech 全部 open，2026-12-24）
- [x] AISHELL-1 下載＋前處理＋中文熱詞表（WS3 S3.2/S3.3）
- [x] AFG-Bias→Whisper 適配（完成後被 pivot 取代——保留為 deviation/ablation）
- [x] Novelty verification（`docs/NOVELTY_VERIFICATION.md`，63099a4）
- [x] Baseline faithfulness audit（`docs/BASELINE_FAITHFULNESS_AUDIT.md`，25a5cd0）
- [x] JEPA-Bias 核心實驗（WS1/WS3/WS4——有效，不需重跑）
- [x] **複現 code resume point 保存（commit 761c243，stalled subagents 的產物 preserved）**：
      zh——`afgbias_firered.py`＋`run_afgbias_firered.py`（**20 unit tests 通過**；carprobe 早期訊號：
      SeACo Dev items、真熱詞 vs 20 distractors、**retrieval@5=0.950、pairwise AUC=0.971**，τ=3、
      **native FireRedASR adapter 空間、frozen backbone、NO training**）；en——`afgbias_en.py`＋
      `run_afgbias_en.py`＋`afgbias_en_verify.py`（EN-scale smoke：feature cache 8/80 時 subagent 停頓，
      当时在 GPU1 上跑）。兩個複現 subagent 正以雙語對稱 scope resume 中。

---

## 3. Workstream A — 忠实 AFG-Bias 複現（WS-A）【headline baseline，取代 Whisper 適配；v2.3：雙語對稱 zh＋en 兩 track】

### A0. 可行性驗證 ✅（2026-12-24，見 §2）

### A1. 環境＋權重下载（依優先序）
- [ ] **A1.1** FireRedASR-AED-L（1.1B，最先——VRAM 需求最低）：HF 下載＋推理 smoke（AISHELL-1 dev 幾句，CER sanity）
- [ ] **A1.2** FireRedASR-LLM-L（8.3B；需另抓 Qwen2-7B-Instruct ~15–16GB fp16，估算、runtime 驗證）
- [ ] **A1.3** OSUM（Whisper-encoder + Qwen2-LLM）
- [ ] **A1.4** Kimi-Audio-7B（12.5Hz tokenizer）
- 每个骨幹：凍結、frozen-base 紀律（AFG-Bias module 是唯一可訓練組件——與原論文一致）

### A2. KeSpeech 取得＋訓練語料整合
- [ ] **A2.1** 接受 usage agreement——**v2.3 狀態更新（resume subagent 實查，761c243）**：本 server
      無法拉取 KeSpeech（官方 distributes 在 Baidu Pan behind agreement；HF mirrors 僅含 test-split；
      modelscope.cn unreachable）。**已實作 fallback 並如實標記**：zh track 先用 AISHELL-1 TRAIN only
      （~150h、120,418 utts ≈ paper 數據量的 ~9%）＝ **deviation #1**；若使用者能親自取得 KeSpeech
      （agreement＋檔案），再升級回 paper-scale（≈1720h）重跑
- [ ] **A2.2** 下載＋前處理（16kHz 單聲道統一；speaker/subdialect metadata 記錄——8 子方言是
      paper 訓練分佈的一部分，忠实複現不.filter，但评估时记录分布）
- [ ] **A2.3** AISHELL-1 TRAIN + KeSpeech 合并训练池（≈1720h）；**speaker-overlap 掃描**
      （AISHELL-1 test/dev speakers ∉ KeSpeech 訓練池——實測記錄，預期乾淨）
- [ ] **A2.4** 词表隔离复验：训练池熱詞取样 vs 我們 test blocks（900/300/300）disjoint 斷言

### A3. 忠实 AFG-Bias module 訓練（per 原論文 spec）
原論文組件（ISCA wu26i；spec 細節以論文原文為準，实作前逐條對照）：
- **CAR（Cross-Modal Acoustic Retrieval）**：backbone adapter 的共享跨模態空間（E_s：adapter
  acoustic features；E_h：hotword subword embeddings）——**與 Whisper 適配的关键差异：空間是
  backbone 自带的 web-scale 幾何，不是我們訓練的 projector**；sliding-window token-level max
  cosine（Eq.1-2）＋ max-mean 聚合——Eq.1-2 实作已在 `afgbias_whisper.py`（unit-tested），可复用
- **HotwordModule**：per-hotword unidirectional LSTM → C=LayerNorm(H+HotWordAttn(H,A))；
  g_t=AcousticAttn(h_LLM_t, A)；p_t=σ(GateMLP(h⊕g))——BCE 訓練（λg=0.2）
- **Fusion**：Z_asr + α·b，b=M⊙ReLU(W_vocab(p_t·C)+b_vocab)，sparse mask M；L_hw=CE at
  hotword positions
- **論文超參**：α=0.4、K=5、τ=3、λg=0.2、inner dim 256、backbone frozen——忠实起點；
  ⚠ τ 是 adapter frame 單位，**逐骨幹可能需 recalibration**（記錄為 deviation 若 recal）；
  α/K 若我們协议需 grid → val 上選、記錄
- **訓練資料取样**：論文用 natural transcripts 的 dynamic char-span sampling（Whisper 適配用的
  是插入集——deviation #8）→ 忠实版改跟論文：AISHELL-1 train + KeSpeech natural transcripts
- [ ] **A3.1** FireRedASR（AED-L 先、LLM-L 後）：CAR 空間接 adapter 输出、module 訓練跑通
      （train split = AISHELL-1 TRAIN + KeSpeech；held-out val 詞 for τ/α 校準）
- [ ] **A3.2** mechanism sanity（沿 Whisper 適配的診斷鏈）：gate 判別力、FA suppression、
      retrieval recall@5/@50 on unseen e2e words、in-distribution conversion
- [ ] **A3.3** OSUM 重复（論文自報 OSUM −74.1% 相對 CER——方向性對照，非数字 parity）
- [ ] **A3.4** Kimi-Audio 重复（第三骨幹；tokenizer 差异记录）

### A4. 評估（我們的資料集＋held-out 协议；v2.3：**EN＋ZH 一起比較**）
- **zh track**：AISHELL-1 held-out test（與訓練 disjoint）；沿用 WS3 資產（1500 詞熱詞表、
  插入 e2e sets、背景池）＋可選自然語音熱詞評估（對齊 AFG-Bias AISHELL-1 設定）
- **en track（v2.3）**：我們的 **LibriSpeech rare5k** held-out 協議（N-sweep＋anti-FA，
  `run_v2_core.py` 譜系）——與 zh 結果**同一張比較表**呈现（使用者指示：「我們的datasets也要
  一起比較」）
- [ ] **A4.1** 协议：同 bias lists / seeds（20261221-22-23）/ subsets / 指標 blocks；
      arms = no_gate / always_boost / **faithful AFG（per backbone×language）** / JEPA gate（WS-B）
- [ ] **A4.2** 指標：CER 族（overall / bias-region / non-bias）、hotword recall・F1、
      false-accept、retrieval recall@5/@50、gate AUC/FPR@95%TPR/ECE；3 seeds
- [ ] **A4.3** 结果如實呈現：**不期待與論文表格数字 parity**（協議不同：我們的 insertion-based
      e2e vs 他們的 domain sets）——success = 方向性複現（見 §7）＋ mechanism 診斷
- [ ] **A4.4** **bilingual 比較表（v2.3）**：同一 harness 下 faithful AFG-Bias（zh track＋en track）
      vs JEPA-Bias vs controls，EN（rare5k）與 ZH（AISHELL-1）两欄併列——這是 headline 比較圖

### A5. EN track——同一 recipe 在英文上重訓（v2.3 新增，使用者指示 (2)）
**前提**：AFG-Bias 的方法（CAR Eq.1-2＋gating＋sparse-mask logits fusion）是 **language-agnostic**
的——「the same setup trained in English is feasible」。EN 不是 OOD caveat，而是對稱複現 track。
- [ ] **A5.1** EN 訓練資料 builder（resume code `afgbias_en.py`，761c243 已 preserved）：
      rare-domain 詞池扩充至 ~4.7k 詞（`train_vocab_en_scale.json`；piper TTS 已 render）＋
      in-context insertion items（自然 LibriSpeech 背景 crops；SNR 5–25dB、speed 0.9–1.1、
      RIR 0.3、4s crops、4 piper train voices——與 zh track insertion 協議對齊）；
      **HARD ASSERTION**：訓練詞池與評估 target blocks（gate/e2e）disjoint（防背詞表）
- [ ] **A5.2** Backbone：**English-capable、frozen**（resume code 採 Whisper-large-v3，dev 實測
      WER ~1.25%）；mechanism 复用 `afgbias_whisper.py` 的 unit-tested 實作（CAR Eq.1-2、
      HotwordBiasModule、fusion）——**關鍵差异 vs 舊 Whisper 適配**：舊版 train vocab 只有
      ~1.3–2.3k 詞（learned-space 資料規模限制→EN recall-inert）；EN track 把訓練詞池扩到
      全 rare-domain pool 並在 EN 資料上重訓 module/projector，directly attacking 那個限制
- [ ] **A5.3** 訓練 stages（`run_afgbias_en.py`，resume code 已 preserved）：cache（encoder feats
      ＋teacher-forced decoder hidden states）→ trainproj → taucal → trainmod → alpha →
      score/e2e/analyze；frozen-backbone 紀律（module 是唯一可訓練組件）
- [ ] **A5.4** 評估：我們的 LibriSpeech rare5k held-out（N-sweep＋anti-FA），3 seeds
      （20261221-22-23），arms 與 zh track/A4.1 一致——结果入 A4.4 bilingual 比較表
- [ ] **A5.5** honest deviation flag（resume code docstring 已記）：論文用 natural transcripts 的
      dynamic char-span sampling；自然 LibriSpeech transcripts 無 word-level timestamps 且本環境無
      forced-alignment 工具→EN track 用 insertion 协议（known-span TTS hotword on 自然背景）。
      CAR retrieval 本身 span-free（sliding-window over full-utterance frames），natural-transcript
      module training 列為可行 extension——如實記錄，不隱瞞
- **resume point（761c243）**：EN-scale smoke（feature cache 8/80）当时在 GPU1 上跑、subagent
  停頓時的代碼已 preserved；resume subagent 正以本 scope 续跑

### 诚实预期（pre-registered）
- web-scale adapter 幾何应大幅改善 unseen-word retrieval（vs Whisper 適配的 0.35/0.77 retr@5）；
  **若沒有改善，如實記錄**——那會是比「資料規模限制」更深的發現（骨幹幾何本身不transfer 到
  我們的詞表域）。**zh track 早期訊號（carprobe，761c243，frozen backbone、NO training）**：
  native FireRedASR adapter 空間 retrieval@5=**0.950**、pairwise AUC=**0.971**（SeACo Dev、
  真熱詞 vs 20 distractors、τ=3）——远优于 Whisper 適配的 learned-space 基线，支持「inherited
  幾何」假設；但 carprobe≠端到端 conversion，仍須 A3/A4 實測。
- FA suppression（gate+sparse mask）在 Whisper 適配已雙語完美（0.000–0.013）——原骨幹上預期
  复现，但必须实測。
- **EN track（v2.3）**：同一 recipe 在 EN 資料上重訓后，预期 mechanism 至少達到 zh track 的
  方向性結果（recall 增益 vs no_gate＋FA suppression）；**若 EN recall 仍 inert**，如實記錄——
  那將是「language-agnostic 假設的邊界」發現（方法可 transfer 但 EN 詞域幾何 differently），
  不是复现失敗掩蓋的理由。

---

## 4. Workstream B — JEPA-Bias 多骨幹通用性（WS-B）【NEW CONTRIBUTION】

### B0. 貢獻定位
**「One calibrated gate, N frozen backbones」**：JEPA-Bias 的闸（JEPA 表徵判別頭 → isotonic/Platt
校準 → target-FPR 運行點）是 **backbone-agnostic** 的——它計分的是「音訊×熱詞」對，不是骨幹內部
信號；骨幹只影響 (i) 候选生成（retrieval/bias list）與 (ii) 注入路徑。versatility claim 的證據
表＝**同一闸協議在 ≥2 個新骨幹上維持 precision/false-accept 優勢**（跨骨幹一致性）。

### B1. 注入層設計（per backbone family）
- [x] **B1.1** LLM-ASR family（FireRedASR-LLM、OSUM、Kimi-Audio）：logits-domain fusion /
      prompt-side 注入到凍結 LLM；per-backbone tokenizer 適配（Qwen2 系 vs Kimi 自有 tokenizer）
      ——injection layer proven on all three（FireRed phase-2 e2e、OSUM full e2e、Kimi
      neutrality/tokenizer gates）；Kimi backbone transcription = documented boundary
      （docs/WSB_KIMI_NOTES.md §10）——2026-12-27
- [x] **B1.2** AED family（FireRedASR-AED）：動態詞表 / span boosting——复用
      `src/jepa_bias/integration/dyn_vocab.py` 路徑
      ——完成（Agent D、81df740）：FireRedASR-AED-L acquired（4.68GB resilient hf-mirror；
      smoke CER 0.0083 dev）；wiring＝`tgt_word_prj` forward-hook fusion（no third-party edits；
      span-boost remains CTC-base——documented scoping）；zh eval N=100：no_gate 0.265/0.0、
      always_boost 0.3725/0.0033、**jepa_word_gated 0.315/0.0——injection path works on AED
      family**；attribution：own path、NOT DVPA（registry/docstrings  carry the distinction）。
      AED OOM incident（32GB accumulation at decode_max_len=0）fixed（decode cap 128）＋documented。
- [x] **B1.3** Whisper：既有 logits fusion（已完成——WS1/WS3 结果即錨點）
- 闸本体（JEPA encoder ~57M + disc head + calibrator）跨骨幹共享；**校準 split 紀律逐骨幹維持**
  （校準集凍結版本化；骨幹-specific recal 若需→記錄為 deviation＋ablation「transfer vs recal」）

### B2. 實驗（v2.3：**EN＋ZH 兩個資料集一起比較**）
- [ ] **B2.1** JEPA gate × FireRedASR（AED-L + LLM-L）：與 WS-A 完全相同的 zh 协议
      （同 held-out test、同 seeds、同 arms）——head-to-head：faithful AFG vs JEPA gate vs controls
- [x] **B2.2** JEPA gate × OSUM、× Kimi-Audio（同协议）
      ——OSUM full e2e landed（osum-zh-v1、25.2k decodes）；Kimi = B3 honest boundary：
      BASE+Instruct 皆無法在當前環境轉錄、e2e deliberately NOT run、無捏造 cell——2026-12-27
- [ ] **B2.3** **EN 側（v2.3 升格為对称 track，非「JEPA 代打」）**：JEPA gate × Whisper（既有结果）
      ＋可選 FireRedASR-EN（FireRedASR 支援英文）——與 WS-A en track（A5）頭對頭，
      评估在我們的 LibriSpeech rare5k；JEPA-Bias bilingual×multibackbone 矩陣
- [x] **B2.4** **Bilingual headline 比較表（v2.3，使用者指示 (1))**：同一 harness 下
      {faithful AFG-Bias zh track、faithful AFG-Bias en track、JEPA-Bias、controls} ×
      {EN rare5k、ZH AISHELL-1} 两欄併列——「我們的datasets一起比較」的落地形式
- [x] **B2.5** Versatility 證據表：cross-backbone × {FPR@95%TPR、AUC、ECE、anti-FA、recall}
      ——判據沿用 v2 core（FPR@95%TPR −30% 或 AUC +0.05 vs CAR-style、ECE<0.05）
      ——table built（outputs/experiments/wsb_versatility/ + report §G）；criterion MET on
      ≥2 backbones（FireRed + OSUM）；gate criteria met at primary operating point——2026-12-27

### B3. 诚实 scope
- 候選生成 per backbone 不同（retrieval 骨架 vs bias list）——JEPA gate 計分对象随之不同，
  文內必須說清每个骨幹的 candidate 來源；
- gate transfer 失敗的骨幹 → 列為 boundary result（如實），不硬救。

---

## 5. Workstream C — 補充實驗（WS-C）【audit + novelty 落地】

### C1. P0 relabel（baseline audit §5，no GPU，先做）
- [x] **C1.1** `car_word/car_utt_gate` → 「CAR-style heuristic gate (AFG-Bias-inspired)」；
      所有「vs AFG-Bias」claim 移除（忠实複現 WS-A 完成後才恢复 AFG-Bias 對比资格）
- [x] **C1.2** `ctc_ws_gate` → 「off-the-shelf CTC spotter-score gate (CTC-WS-inspired)」；
      弱點 claim scope 照 audit §3.1（genuine weakness，非 misimplementation）
- [x] **C1.3** `lm_shallow_fusion` → 「LM-weighted static hotword boosting (ungated)」；
       disclose β boundary-selection + 2× magnitude mismatch
- [x] **C1.4** 「multi-SOTA」表述 rescopes：統一 harness 下 = {boosting proxy, CTC-score gate,
      CAR-style gate, controls}（EN）＋ WS-A/WS-B 補上忠实骨幹對比後才升级措辭

### C2. P1 強化（moderate GPU/engineering，排序依资源）
- [x] **C2.1** LM arm：β grid 延伸＋anti-inclusive selection＋magnitude-match 或改報
      recall-vs-FA tradeoff curves
      ——完成（Agent D、81df740/713d608）：grid {1..32}、anti-inclusive 60/60@50：**β=4 selected、
      NOT at boundary（C1.3 disclosure resolved）**；magnitude-match full protocol：β=4 N=0 recall
      0.3375 = always_boost exactly（2× artifact resolved）；tradeoff curve quantified（β=8：
      +recall、FA 0→0.07 with N）。
- [x] **C2.2** prefix-trie-constrained boosting variant（同時充当 Le-2021 trie analog）
      ——完成（Agent D、81df740/713d608）：new `trie_boost.py`（Le-2021 h_start/h_continue
      decode-time analog）＋8 tests＋β sweep 4/8/12。**Measured NULL on FA-suppression**：
      constraint recall/FA-neutral at matched magnitudes（β=12：0.42/0.1033 vs unconstrained
      0.405/0.0867 ≈ 5 items noise；b_wer identical 2.07）。Failure analysis：high-β FA is
      ENTRY-driven、not fixable by continuation gating。Bonus：uniform weighting recovers recall
      under constraint（0.325 vs 0.2375）。No promotion case——honest negative result documented。
- [x] **C2.3** CTC faithful-gate variant：first-pass comparison（复用 `_first_pass` cache）
      ——完成（Agent D、6ee94f7）：CPU-only、12/12 cells。Faithful conjunctive variant halves
      recall（0.05-0.084）but kills gate-level FA（0.02-0.32→0-0.04）；decode-FA already 0 →
      **promotion not justified（measured）**。X-LANCE-style pure filtering dominated（ceiling
      0.1275-0.16）。Conversion-relevant decomposition：~2/3 of fires。
- [x] **C2.4** WS2 arms zh parity（zh LM trivial；zh CTC 需選模型或明確 EN-only scope）
      ——完成（Agent D、81df740）：**zh CTC availability RESOLVED——not blocked**：
      `wav2vec2-large-xlsr-53-chinese-zh-cn` acquired（char-level CJK vocab verified
      pre-download、3439/3503）。Both zh gates wired（ctc_score + DVPA §2.3 activation、one
      forward pass、hybrid-cal discipline）：N=100 ctc 0.4475/FA 0.0、dvpa 0.43/0.0 ≈
      always_boost 0.47/0.0033。zh LM arm：β=4 selected interior；full-set e2e done；honest
      finding——LM prior down-weights rare hotwords → ~zero over no_gate at N=100。**EN-only
      fallback NOT needed**。
- [x] **C2.5** Registry hygiene：X-LANCE demote/implement、Dyn Vocab attribution 驗證、
      Le-2021 code note 修正（fbai-speech `is21_deep_bias` 存在）
      ——完成（Agent D、27cbcb6）：X-LANCE demoted Tier-1→Tier-3（trained stack infeasible
      frozen；code public MIT、URL corrected）；Le-2021 note fixed（fbai-speech is21_deep_bias =
      eval assets only、repo archived）；DVPA attribution re-verified（lin25g）、D1-D4 range +
      B1.2 coordination note added。

### C3. Novelty caveats 落地（paper framing，`docs/NOVELTY_VERIFICATION.md` §6）
- [x] **C3.1** 必引＋必 differentiate 四條：Kwok 2025（kwok25b，P_igen fixed-0.5，FAR/TAR 是
      diagnostic 非 operating-point contract）、Alexandridis 2023（gated contextual adapters，
      frame-level 未校準「probability of biasing necessary」）、One Gate Two Channels
      （arXiv:2612.26099，operating-point discipline 但 explicitly no calibration）、
      KWS FA-operating-point line（Kumar 2020、MACR IS 2026、MALEFA、LLM-Synth4KWS）
- [x] **C3.2** 「probabilistic guarantee」措辭 → 「**calibrated empirical false-accept control**」
      （除非走 C3.4 LTT/CRC）；report 阈值 rank-rule overshoot limitation（WS7：N=1000 分數饱和
      tie mass 1.33% > 1% target）
- [x] **C3.3** P-c framing：說「calibrated verification gate on JEPA representations」——
      **残差是 design motivation + ablated component，不是 empirically active signal**
      （我們自己的 P4.2：残差 AUC 0.24–0.32 符號反轉、disc-head AUC 0.981–0.992（carries discrimination））
      ——不過度 claim JEPA residual
- [x] **C3.4**（stretch）LTT/CRC conformal threshold selection：给「guarantee」措辭真正的
      distribution-free backing（exchangeability 假設下；ICLR 2026 LTT-GER 先例——reviewer 會問）
      ——完成（Agent D、27cbcb6）：new `conformal_threshold.py`＋18 tests。Harness tie-mass
      overshoot replicated EXACT（+0.0125 v2zh / +0.025 wsdS1）。**Atomless logit space restores
      control**：conformal covers target（crossfit FPR 0.0083-0.0093 ≤ 0.01）；prob-space rank
      overshoots catastrophically（+0.21/+0.24——saturation pathology quantified）；LTT
      conservative（FPR 0.0033-0.0045）。Cross-TTS stress：5× drift on EN p1 → **exchangeability
      assumption is binding（paper 必须 state）**。Citations corrected：LTT=arXiv:2110.01052、
      CRC=arXiv:2208.02814。Boundary：stored prob artifacts censored（tie mass = float32
      saturation artifact）——exact control 需 harness-level logits wiring（optional、parent
      decision——scientific point already made in logit space）。

### C4. Whisper 適配結果的論文角色
- [x] **C4.1** 入 deviation/ablation 節：learned-space（~1.3–2.8k 詞）vs web-scale adapter 幾何
      的对照——EN inert / zh converts 的 root-cause 證據，directly motivate WS-A

---

## 5b. Workstream D — Scaling Law & Representation 分析（WS-D）【使用者指示 2026-12-28】

> 使用者指示 (2026-12-28)：(1) scaling law 在我們的方法成立不成立——JEPA 模型從現在大小到更大，
> performance 是否更好？(2) data 量已足夠（學習曲線亦已排除 data scale 為 ModeB 瓶頸），
> **模型大小**是需要探索的軸；(3) representation 能力——如何取到我們要的 feature、去掉不要的
> ——深入研究的問題；(4) 擬定 plan 並執行，做完的部分打勾。
> 執行平台：本地 server GPU1（2026-12-25 平台決定；GPU0 外進程絕不動）。

### 背景事實（2026-12-28 實測——code/checkpoint/log 驗證，非記憶）
- **生產 p1 verifier = 我們自己 random-init 從頭訓的，無任何 third-party pretrain weight**（scope: p1 runs only — pre960h arms 載入 960h 預訓練 encoder，非 random-init）：
  ZH `verifier_zh_p1`（train_verifier_zh.py L133 "random-init encoder (p1-matched)"、docstring
  L16-19 "the p1 reference was random-init"；5,536,097 params、4000 steps、seed 20261221、
  inserted_zh AISHELL-based TTS、pinyin g2p、vocab core 1500 + distractors 1000 + homophone-nm）
  ＋ EN `verifier_p1_improved`（run_v2_core.py L257 預設；5.48M；EN insertion 3000 train/1800
  gate items、CMU/piper TTS）。架構＝我們自己的 S-JEPA/GMM-Anchored recipe 實作（log-mel →
  frame-level Transformer + GMM anchor head + conditional predictor + phoneme/char tower + disc
  head）；GLaS-JEPA 57M/960h（arXiv:2609.37798）是「單實驗室可行」設計先例引用、非權重來源。
- **設計目標 vs 現實**：Appendix D 12/768 ≈ 57M encoder（實測 encoder **57.03M** 吻合）但 total
  229M 超出 verifier 預算（~50-100M，proposal L416）→ ladder 必須固定 predictor/tower。現行
  EXP_CONFIG＝"Scaled-down proposal Appendix D values (single-GPU budget)"：192/4/6/ffn2。
- **尺寸階梯實測参数量**（ffn_mult=2、disc_head=True、pred_n_layers=n_layers）：192/4→total
  5.19M（encoder 1.27M）；384/6→total 29.41M（encoder 7.26M）；768/12→total 229.46M（encoder
  57.03M）。
- **Representation 證據已在**（docs/archive/MODEB_DIAGNOSIS_AND_IMPROVEMENTS.md v1 ＋ Phase-1
  快速驗證 ＋ C3.3）：D1 probe（z_W present-vs-nearmiss：test AUC 0.5389 ed-1 / 0.5775 ed-2、
  train 0.93-1.0 過擬合）；D2-D4；ED-sweep（pred_sim 隨 ED 0.79→0.56——predictor 有用 e_h；
  res_gap ~0.03 噪聲 0.27）；Phase-1：disc head p-vs-rest **0.744** [0.722,0.766] / p-vs-nm
  chance（0.494-0.497）；phoneme_max 無效；CED 對比無效；C3.3：殘差 AUC 0.24-0.32 符號反轉、
  **disc-head AUC 0.981-0.992（carries discrimination）**（我們自己的 P4.2）→ scaling 主軸对准 disc-head
  路徑。RC1＝encoder 解析度不足（d_model 192/patch 3/軟接地）；方向 2a（更高解析度、~57M 內、
  成功準則＝D1 probe＋ModeB AUC 提升）**已提案未執行**。
- **ModeB＝rigorous negative result**（ED-sweep＋學習曲線＋probe 三重證據）：聲學全等 ed-1
  同音詞任何聲學驗證器分不開（資訊論邊界）→ 語言上下文（v1.5 pivot：Mode A＋LM 消歧）。
  學習曲線已排除 data scale——與使用者「data 已足夠」判斷一致。
- **Pretrain 資產**：encoder_pretrain_116h（我們自己的資料、12k steps/14min/3.2M encoder、anchor
  entropy 4.09 無坍塌）；encoder_pretrain_960h_crashed_step499（log：logs/pretrain_960h_v2.log、
  待診斷）；ws4_gate_960h_s20261221-22-23（WS4 時期 encoder-checkpoint ladder、3 seeds、內容
  待盤點）；`--pretrained-encoder` CLI 路徑已存在（train_verifier_exp.py L252-255、Phase 2）。
- **A16_scale 軸已_declare 未 wiring**（configs/ablations.yaml：encoder_small 256/4、encoder_base
  768/12、predictor_shallow 2、predictor_deep 12；demo pipeline 只認 training.*/gate.*/frontend.*）。
  訓練腳本無 size flags（EXP_CONFIG 硬編碼）。
- **現有評估基建**：gate2 三類（residual s＋disc logit＋s_contrast 之 AUC/sep/ECE/target-FPR＋
  CAR baseline 同窗＋cross-TTS slices——train_verifier_exp.py / train_verifier_zh.py）；D1 probe
  （experiments/diagnose_modeb.py、diagnose_modeb_edsweep.py）；harness gate（run_v2_zh.py /
  run_v2_core.py 讀 checkpoint → disc scores → gate metrics「0.9749 家族」）；e2e（wsb/firered
  runner 之 gate-delegation 模式）。

### D0. 現狀盤點（已完成——打勾；細節見上方背景事實）
- [x] D0.1 架構＋參數量確認：生產 p1 192/4 ≈ 5.5M random-init（自訓、無 third-party weights；pre960h arms 載入預訓練 encoder）；
      設計 12/768 encoder＝57.03M 實測吻合；total 預算 50-100M → predictor 需固定
- [x] D0.2 Data 盤點：EN 3000 train/1800 gate items（CMU/piper TTS）；ZH inserted_zh（AISHELL-
      based TTS、pinyin）；pretrain segments 9h/116h/960h（crashed step499）；學習曲線已排除
      data scale（ModeB）——「data 已足夠」與現有證據一致
- [x] D0.3 現有 representation 診斷：D1-D4＋ED-sweep＋Phase-1 快速驗證（disc/phoneme_max/CED）
      ＋C3.3（disc-head AUC 0.981-0.992、殘差符號反轉）——ModeB 負結果三重證據
- [x] D0.4 現有 gate 基線：ZH harness AUC 0.9749/FPR@95T 0.1125/ECE iso 0.0466（jepa_utt_n100）；
      EN 診斷 gate2 disc p-vs-rest 0.744 [0.722,0.766]；residual s 0.5462；CAR 0.5994
- [x] D0.5 A16_scale 已declare未wiring；訓練腳本無 size flags；--pretrained-encoder 路徑存在
      （我們自己的 116h pretrain 可用）
- [x] D0.6 N-sweep（WS4）：distractor 數 scaling 已完成（不同軸）；ws4_gate_960h_s* encoder-
      checkpoint ladder 存在（內容 D1.6 盤點）

### D1. Scaling 實驗設計＋wiring
- [x] D1.1 尺寸階梯定案：S=192/4（5.2M 現行）→ M=384/6（29.4M）→ L=768/12（encoder 57M）；
      **predictor/tower 固定**（pred_n_layers=4 生產值或 bottleneck）守 total 50-100M 預算——
      輸出各級精確参数表；次軸：patch_frames 3→1（RC1 解析度）、predictor 深度（A16）
      ——【done 2026-12-28：精确参数表＝WSB_SCALING_NOTES.md §1（wsd_param_table.py；
      pred+mask_pred 固定 4 層後 L active 87.3M ≤100M 預算；總量含 pretrain-only
      masked_predictor 116.6M）】
- [x] D1.2 訓練腳本 size wiring：train_verifier_exp.py＋train_verifier_zh.py 加
      --d-model/--n-layers/--n-heads/--pred-n-layers/--patch-frames（或 --config override）；
      A16 model.* → VerifierConfig 接通；unit tests
      ——【done 2026-12-28：wiring＋--config-override JSON＋mask_pred_n_layers knob；
      tests/unit/test_verifier_scale_wiring.py（server suite green, 12 passed）；notes §2】
- [x] D1.3 Data-fixed 協議：EN 固定 3000/1800 items、ZH 固定 inserted_zh train/gate（所有 level
      同 items）；seeds ≥3（Gate 4/A18：20261221-22-23）；steps 固定 4000（生產值）；val_fpr_at_95tpr 為 monitor-only（不 early stop、不做 checkpoint 選擇，final checkpoint 使用；Wave-1 F-4 更正）；**init 軸（使用者指示 2026-12-28：用 960h 確保資料充足）**：random vs
      我們自己的 **960h** pretrain（encoder_pretrain_960h 已存在且完整：28k steps/batch 1024/
      258.3min/anchor entropy 4.06-4.09 健康；S-size；M/L 需 size-matched 960h pretrain——
      D1.7）；**VRAM 效率（standing 使用者指示）**：各級 batch 調到飽和 VRAM（~85-95GB/96GB；
      960h S pretrain batch 1024 即此精神），公平性約束＝data-fixed 協議不變＋batch/steps/
      exposure 語意逐級記錄在 provenance（建議：固定總 sample 預算——S 級对照生產 4000×8=32k
      ——batch＝VRAM-optimal、steps＝預算/batch；選擇預註冊在 notes）
      ——【done 2026-12-28：協議執行＋預註冊＝notes §3。VRAM-vs-comparability 張力實測後
      採兩軌：Track A（各級 batch8×4000＝生產協議、update 數對齊，verdict track）＋
      Track B（32k sample 預算、VRAM 飽和 regime，L b512×62＝79% VRAM、結果落在
      Track A band 內→verdict 對 batch regime robust）。init 軸 960h、scope 到 S（D1.7）。
      偏離詳載 notes §7.1】
- [x] D1.4 評估協議：(a) gate2 三類（residual＋disc＋contrast AUC/sep/ECE/target-FPR/cross-TTS
      ——现有 harness）；(b) D1 probe（diagnose_modeb.py）；(c) harness gate 重打分（run_v2_zh/
      run_v2_core → disc scores → AUC/FPR@95T/ECE——0.9749 家族）；(d) e2e spot（anchor track
      N=100 ≥1 seed——wsb delegation 模式）；(e) 訓練成本（time/VRAM/steps）
      ——【done（scoped）2026-12-28：(a) 全 runs✓；(b) EN S/L random＋960h-init probes✓
      （diagnose_modeb history-config 扩展→M/L checkpoints 可 probe）；(c) harness S-cell
      ✓（21min/ckpt，utt_n100 0.9709 vs baseline 0.9749）；(c-L) 原 45min cost-gate abort
      → **parent override → overnight COMPLETE 07:00 UTC**（4h17m：score 116min+calscore
      139min+fast stages；utt_n100 **0.9935**/FPR@95T 0.035/ECE iso 0.0272；strict 1% FPR
      rule FEASIBLE（tie mass 落below target、無 fallback）；results＝notes §6.6）；
      (c-xTTS) cross-TTS guard 欄位已自既有 gate2 artifacts 補算（notes §6.3c：sep_xTTS
      隨 size 上升、sep_trainV 下降——leakage 成長、content 平）；(d) e2e spot skipped
      per cost（optional/last；ASR 链小时级）；(e) ✓ 每 run history.json（time/VRAM/
      steps-to-best）＝notes §6.2】
- [x] D1.5 預註冊判據：scaling 成立＝L vs S：disc p-vs-rest AUC ≥+0.01 OR harness AUC
      ≥+0.005 OR D1 probe ed-2 AUC ≥+0.03，且 ECE iso <0.05 且 ModeA 無回退；plateau＝所有 Δ
      在 3-seed CI 內；negative＝退化。誠實 scope：ModeB ed-1 聲學全等＝資訊論邊界（scaling
      不能修）；ceiling effect（0.9749 已高）如實面對
      ——【done 2026-12-28：判據已套用（跑前預註冊於 notes §5）→ **verdict＝HOLDS via
      registered harness OR-branch**（notes §6.5，07:05 UTC 更新）：harness Δ+0.0226≥+0.005 ✓
      （utt_n100 0.9935 vs 0.9709，single-seed caveat）、ECE iso 0.0422/0.0272<0.05 ✓、
      ModeA Δ−0.0068 無回退✓；disc Δ+0.0001 與 probe ed-2 Δ+0.0023 兩 branch 未達；
      item-level 3-seed gate2 仍平——gain 在 utt-aggregated gate/calibration 層，
      建議 harness cells 3-seed 複刻後才 productize】
- [x] D1.6 960h 資產盤點：ws4_gate_960h_s20261221-22-23＝**既有的 3-seed verifier runs with
      960h pretrain init**（meta config 核對→若合協議即為 init 軸現成數據點、直接复用）；
      segments_960h 位置定位（pretrain_encoder.py docstring：LibriSpeech rare5k clean segments；
      成功 run 在舊路徑 /home/apoman/PreVer-Bias 執行——查 ~/PreVer-Bias/experiments/data/ 或
      兩 repo 的 common.DATA_DIR）；encoder_pretrain_960h sanity check（load/shape/anchor
      entropy）。crashed_step499 目錄＝舊嘗試、已被 v2 成功取代（pretrain_960h_v2.log：
      258.3min done）——**無需 crash 診斷**
      ——【done 2026-12-28＝notes §4：ws4 三 run 核對合協議（EN/S/192-4/4000 steps/disc/
      seeds 21-23）→ 直接复用為 EN init 軸數據點（disc 0.7474±0.0018）；segments_960h 在
      本 repo experiments/data/segments_960h/（train/dev/test npz+json）；encoder_pretrain_960h
      sanity✓（step 27999、S-size shapes、l_pred 46.3→3.47、anchor_ent 97.7%、258.3min）】
- [x] D1.7 M/L size-matched 960h pretrain：pretrain_encoder.py 以 M/L encoder 尺寸重跑
      （param-scaled (compute-proxy) 預算 vs S 的 28k steps（曝光 1/4.61 of S，param-count proxy 非實測 FLOPs）——先估成本、預註冊；VRAM 飽和 batch）；若 L
      造價過高→文件化 boundary＋init 軸 scope 到 S（＋M 若便宜），primary size ladder
      （random init）不受影響
      ——【done（scoping→overnight override **COMPLETE**）2026-12-28：M size-matched 960h
      pretrain（b2048 probe-clean、3,036 param-scaled (compute-proxy) steps、79.4min、VRAM 77.9GB=79.5%、
      stability PASS anchor 0.969）＋ L size-matched（b512、2,068 steps、**51.8min**、VRAM
      67.5GB、stability PASS anchor 0.984）——線性成本estimate over-stated ~2.3-5×（實測
      修正記錄＝notes §9）；init-axis M/L ×3 seeds 全 rc=0（11:31 UTC chain done）。
      **Size×init interaction：S +0.0034 → M +0.0015 → L −0.0037（monotone decline、
      bands 內）——960h data 不會在更大 sizes 幫助更多（相反方向）**；primary ladder
      （random init）不受影響✓】

### D2. Scaling 執行（GPU1）
- [x] D2.1 S 級基線重跑（3 seeds、現行 config——新協議基線；現有 p1 為單 seed 診斷）
      ——【done：verifier_scale_s__random__s{21,22,23}（disc 0.7644±0.0013；notes §6.3）】
- [x] D2.2 M 級（384/6、3 seeds × {random, 960h pretrain——size-matched、D1.7}）
      ——【done（**兩 arm 全完成**）：random 0.7646±0.0007；size-matched 960h pretrain
      （M encoder、param-scaled (compute-proxy) 3,036 steps/b2048）init 0.7661±0.0027——init effect
      +0.0015（bands 內）；overnight 09:47 UTC】
- [x] D2.3 L 級（768/12＋predictor 固定、3 seeds × {random, pretrain；VRAM/time 先估——bf16；
      **cost-first scoping**：各 run 時間估算後決定完整 grid vs 縮小 grid，縮小決定預註冊在 notes）
      ——【done（**兩 arm 全完成**）：probe 先估（L b8＝0.064 s/step→4000 steps ≈4.3min）→
      完整 grid 無需縮小；random 0.7645±0.0030（2.99GB VRAM）；size-matched 960h pretrain
      （L encoder、param-scaled (compute-proxy) 2,068 steps/b512、51.8min、VRAM 67.5GB）init
      0.7608±0.0037——init effect −0.0037（bands 內、方向負）；overnight 11:31 UTC】
- [x] D2.4 各級全評估（D1.4）→ scaling curves（size × {gate2 disc AUC、harness AUC、D1 probe
      AUC、ECE、cost}）
      ——【done：outputs/experiments/wsd_scaling_curves.{json,md}（wsd_analyze.py）；
      gate2 全 family＋cost 全組＋cross-TTS guard 欄＋harness S/L cells（composite
      verdict 含 harness branch）＋D1 probe EN S/L＋**init-axis-by-size COMPLETE
      （S/M/L × {random, 960h size-matched} 全 3-seed；init_interaction 入 curves
      JSON）**——overnight chain 02:43→11:31 UTC 全 done】
- [x] D2.5 解析度軸：最佳 level 上 patch_frames 3→1（RC1）——D1 probe＋gate metrics
      ——【done：plateau→「最佳 level」未定義→S＋L 兩端各 1 seed（zh_s/zh_l__patch1）：
      disc 0.7660/0.7615（ladder patch1 run；harness default verifier_zh_p1 為 0.7637）（band 內）且 wall time 下降（GPU 利用率↑）；notes §6.3】
- [x] D2.6 分析：單調性/plateau/拐點＋compute-performance tradeoff＋pretrain-init 效應＋
      誠實結論（成立/plateau/negative）
      ——【done：**verdict＝HOLDS via registered harness OR-branch**（notes §6.5；
      item-level gate2 3-seed 仍 flat——disc 0.7644/0.7646/0.7645 全在 bands、無單調上升、
      無拐點、無退化）；compute：S→L +39% wall/21× active params 買不到 item-level 收益、
      但 utt-aggregated gate 層 +0.0226（single-seed、建議 3-seed 複刻）；
      **pretrain-init 效應＋size×init interaction：S +0.0034→M +0.0015→L −0.0037
      （monotone decline——960h init 不隨 size 放大）**；cross-TTS guard：leakage 隨 size
      成長、content 平（"scale buys leakage, not content"）；Track B 证明 gate2 verdict
      對 batch regime robust；詳＝notes §6.3/§6.3c/§6.5/§9】

### D3. Representation 分析（取我們要的 feature、去掉不要的）
> 使用者定義 (2026-12-28)：「我們要的」＝**context＋語音所代表的文字資訊**（linguistic/text
> content）；「不要的」＝speaker/TTS 音色、channel、SNR/noise 等聲學 nuisance。方向：表徵保留
> context＋文字內容、抑制 nuisance 洩漏——v1.5 pivot 哲學（聲學全等邊界由語言 context 解決、
> 不追聲學細節）的 representation 層落地。
- [x] D3.1 Probe battery extension：linear probe 目標＝{presence (p-vs-rest)、nearmiss 可分性
      （ED 1-5）、**context 可解性、phoneme/syllable/word identity（文字內容）**、speaker/TTS
      backend 洩漏、SNR/channel}——captured vs rejected（**保留軸＝context＋文字內容；抑制軸＝
      nuisance 洩漏**——headline metric＝content captured-AUC vs nuisance leakage-AUC）；
      cross-voice holdout slices（separation_cross_tts 已在 gate2——extend 到 probe 層）；
      layer-wise probe（哪一層帶信號→RC1 解析度問題）；Agent A 的 verifier_scale_* checkpoint
      出現後對其跑同一 battery（scaling × captured/rejected——size 是否增加內容捕捉、減少
      nuisance 洩漏）
      ——**完成（B report 2026-12-28、14 checkpoints）**：CAPTURED（使用者「要的」都在）：
      presence 0.73-0.77、word identity macro-OvR 0.82-0.85（EN 84 cls）、phoneme identity
      0.71-0.75、background-word context decode 0.67-0.73——文字內容＋context 皆被捕捉
      （window pool＝word/phoneme、context pool＝bg-word、空間分離如預期）；**LEAKED（nuisance
      未被抑制）**：speaker 5-class 0.78-0.86、**TTS backend 高達 0.91（ZH）**、SNR proxy
      ρ 0.87-0.95、segment identity 0.95+；layer map：presence 自 patch-embed 即有、S 大致平坦、
      **M/L 衰減（mid-layer 0.72-0.73 > last-layer readout 0.69-0.73——mid-layer readout
      候選）**；nearmiss 信號所有層皆無；voice slices：presence holdout-voice 僅衰 −0.03…−0.06、
      disc-score voice-invariant（EN Δ≈0.001）、**Mode-B s 有 voice-dependent offsets
      ±0.06-0.11——calibration risk 註冊**；ED-pair probe 發現 confounded（shared TTS renders＋
      67% same-voice）——排除於結論、gate-ED-strata＋word-identity 為誠實.measurements；
      **scaling×taxonomy headline：content capture 平坦 S→M→L 而 nuisance leakage 增長
      （speaker-holdout 0.65-0.73 → 0.73-0.79 → 0.79-0.81）——更大的 encoder 保留更多
      nuisance、買不到內容**
- [x] D3.2 Attribution：disc head 輸入 occlusion/gradient——哪些表徵維度驅動 presence 決策
      （disc-head AUC 0.981-0.992——其輸入空間＝「要的 feature」；对照使用者
      定義：輸入中 context/文字內容維度 vs nuisance 維度的貢獻比）
      ——**完成（B report）**：exact autograd＋block occlusion（sanity：rebuilt logits ≤6e-6）；
      **z_W occlusion 使 p-vs-rest  collapses to chance**（EN 0.745→0.500、ZH 0.7615（ladder patch1 run；harness default verifier_zh_p1 0.7637）→0.500）；
      e_h interaction blocks saliency ≈0（combined mass 0.03-0.12 vs z_W 0.82-0.88）——
      **disc head＝z_W-only acoustic presence detector**，解釋 p-vs-nearmiss chance＋C3.3
      precision；near-miss precision 需要 hard-nm-negatives 經 head 訓練、非表徵變更
- [x] D3.3 Anchor 分析：GMM entropy/utilization（觀測 3.93-4.0）＋A15 軸（n_clusters
      16/64/128/none）——anchor capacity vs collapse vs 表徵結構
      ——**完成（B report）**：A15 ladder 重訓（k16/k128/none、p1 recipe、~3min each；
      "none"＝anchor-loss-off、documented deviation——DiagonalGMM 無法定-fit K=0）；
      **anchor capacity 不移動 gate metrics**（disc 0.744±0.001  across ladder；probes
      0.732-0.748）；grounding 塑形 anchor-head utilization（grounded effective clusters
      12-75、norm-util 0.89-0.90 EN；anchor-off 集中 10.8/0.57）；GMM-side 健康全 K
      （0.94-0.97、無 collapse）
- [x] D3.4 Nuisance 移除實驗（若 D3.1 顯示 speaker/TTS 洩漏）：adversarial speaker-invariance
      （gradient reversal on nuisance probes）或 nuisance-subspace projection 或
      speaker-invariance contrast（同文字跨 voice 拉近、不同文字推開）→ 重訓 → gate metrics＋
      probe battery 變化——目標函數＝maximize context/text capture、minimize nuisance leakage
      （使用者的「去掉不要的」之 representation 層落地）
      ——**完成（Agent C、14f3255、三機制全跑——誠實 negatives）**：projection：content PASS
      （≤0.013 drop vs ≤0.02）但 nuisance **FAIL**（speaker ≤0.019、backend ≤0.009 vs ≥0.15；
      rank-100 ensemble 仍 ≤0.028）；GRL：ZH 方向性真（holdout −0.100/backend −0.131）但短於
      ≥0.15、EN ≈無 effect；contrast：stage-1 pull 過弱（cos_same +0.025/−0.024 vs 0.8 target）、
      stage-2 disc = baseline ±0.001。**Cross-cutting 診斷：nuisance code 高維擴散——無低秩
      子空間、無 cheap adversarial/contrast 槓桿可移除**。B 核心讀法維持：production disc-head
      gate 已 voice-invariant→不採用任何槓桿無損失。另執行：hard-nm-negatives（head-only p_nm
      +0.014 EN/−0.037 ZH；full retrain disc p_nm 0.4928/0.5021 vs baselines 0.4967/0.5288
      ＝chance）——**從訓練側確認 B 的 D3.5 ModeB 邊界**；per-voice calibration：E1 mean-centering
      全 criteria 通過（sep +0.002…+0.003、ECE −0.000…−0.004）但 **valid but marginal——非
      gate 槓桿**；mid-layer readout：probe 層 mid 優勢重現（L +0.040）但重訓 head **layer-robust**
      （mid−final ≤+0.003）——head MLP 吸收 depth decay、不採用。**新發現：31.8%/34.9% 的
      gate s 恰為 0（z_clip=3 飽和——解釋 weak s-AUC；与 C3.4 prob-space 飽和病理成對）**。
      細節：docs/WSB_FOLLOWUP_NOTES.md＋outputs/experiments/wsb_followup/（64 files、19 logs）。
- [x] D3.5 ModeB 邊界在更大 sizes 複驗：M/L 是否擠出 ed-2+ 信號（ed-2 微可分 0.5775）？
      ed-1 全等邊界維持（誠實）
      ——**完成（B report、representation 層回答）**：ed-2+ 未被擠出——ED-strata probes 全
      checkpoints 在 chance（EN ed1 0.50-0.51、ed2 0.47-0.54；ZH ed0-homophone 0.51；train
      AUC 0.86-1.0＝overfitting）；**M/L 上 ed-1  fall 到 chance 之下（0.36-0.42、train 1.0
      ＝memorization signature）**——ed-1 資訊論邊界確認且加固；scaling 不產生 fine-grained
      聲學信號
- [x] D3.6 Representation engineering follow-up（若 D3.4 正面）：winning manipulation 整合進
      生產 gate；否則負結果存檔
      ——**完成（D3.4 非正面→依本項「否則負結果存檔」分支）**：全部負結果存檔於
      docs/WSB_FOLLOWUP_NOTES.md（14f3255：7 scripts＋notes、3654 insertions；64 artifact
      files；19 logs）。Production gate 不變（B 讀法：disc head 已 voice-invariant——不採用
      無損失）。論文級結論待 final report 轮（Agent A 完成後折入 §I）：diffuse-nuisance
      診斷＋s==0 飽和發現＋ModeB 訓練側確認＝三個待折入的敘事項。

### D4. 報告與論文整合
- [x] D4.1 Scaling law findings 節（成立/plateau/negative＋curves＋cost 表）
      ——完成（Edith D4、60b3c69）：§H wsd_scaling_html——computed PLATEAU verdict（Δ L−S +0.0001
      vs +0.01 bar；probe ed-2 Δ +0.0023 vs +0.03；EN +0.0005；ECE 0.0422<0.05 ✓；ModeA Δ−0.0068
      ——全在 code 計算＋artifact verdict 交叉核對）；ladder×cost 表（9 curves groups＋Track A/B
      dual-regime rationale）；init 軸 ZH +0.0034/EN +0.0049；cross-TTS guard 從既有 gate2 JSON
      rendered（f5c87c4——real numbers 非 pending）；harness S-cell 0.9709 vs 0.9749 基線；pending
      cells（L-cell harness＋M/L 960h init）＝pending-cell markers ×11 rendered（HTML entity）＋
      wsd_scaling_followup.json／gate_metrics__wsdL1 auto-parse 設計供 Phase 2 折入——無捏造。
      Param ratio 更正：active 24.1×（3.62→87.29M）、total 21.1×、encoder 44.8×（「21×」＝total
      shorthand）。
- [x] D4.2 Representation 分析節（captured/rejected features——supports「why the gate works」
      ＋模糊性保留敘事）
      ——完成（Edith D4、60b3c69）：§I wsd_representation_html——user feature-definition banner
      （KEEP context+content / REMOVE nuisance）；computed headline「scale buys leakage, not
      content」（speaker-holdout 0.65-0.73 → 0.73-0.79 → 0.79-0.81、9 ladder batteries）；
      captured-vs-leaked taxonomy；layer map（mid-layer readout 候選——Agent C 實驗 in flight）；
      disc-head attribution（z_W occlusion → chance EN 0.745→0.500/ZH 0.7615（ladder patch1 run；harness default verifier_zh_p1 0.7637）→0.500；e_h mass
      ≤0.18）；anchor inertness（disc spread 0.0007）；ModeB 邊界（M/L ed-1 below chance＋train
      1.0 memorization signature）；calibration risk（disc voice-invariant vs s voice-offsets
      ±0.06-0.11——Agent C per-voice calibration in flight）；caveats。
- [x] D4.3 圖表 → report（§ 新節）＋ paper analysis 節
      ——完成（Edith D4、60b3c69）：§H＋§I 入 REPORT_V2_FINAL.html（1,845,414 B rebuilt＋verified：
      verdict computed strings、pending markers ×11、nan leaks 0；server builder md5 == local；
      scp 回本地 mirror＋commit 於此）；paper prose＝docs/PAPER_ANALYSIS_SCALING_REPRESENTATION.md
      （260 行——every number artifact-traceable 或 notes-cited inline）。
- [x] D4.4 Plan 打勾＋誠實邊界總結
      ——完成（Edith final round、0978972）：§H verdict flip PLATEAU→HOLDS via registered
      harness OR-branch（computed in code、artifact call_partial cross-checked）；H.3 init
      interaction（S +0.0034 → M +0.0015 → L −0.0037）；H.4b param-scaled (compute-proxy) pretrain
      telemetry；H.5 L-cell flip paragraph；§I.9 Agent C wave；§J new Agent D wave；paper md
      verdict update（+225/−102）。Rebuilt REPORT_V2_FINAL.html 1,863,121 B（pending cells
      resolved、nan leaks 0——pending-cell grep hit = CSS class def only）。誠實邊界總結：
      single-seed harness cells（3-seed replication recommended）；item-level gate2 FLAT；
      L pretrain b1024 OOM boundary；harness L-cell 4h17m replication cost；n0/word/car
      identical-gates flag；diffuse-nuisance diagnosis（no cheap lever）；conformal
      exchangeability binding；stored-prob censoring（logits wiring deferred）。Source-code
      validity audit in flight（deleg_2d15c90e、5 workstreams）——findings may trigger a
      correction round before paper content selection。
      ——Correction round 2 完成（Edith、e2e2cab）：Wave 2 re-runs 全部折入（§H：gate2
      fixed-window re-score ZH −0.0070/EN −0.0003；logit-wired S-fix 0.9832；L-cell 3-seed
      replication 0.9957±0.0026、Δ vs S-fix +0.0125、strict-rule 全數；init interaction
      fixed-window S +0.0024 → M +0.0019 → L −0.0017；b1024 OOM 確認；§I.10 final-layer
      batteries + true voice transfer + seg-grouped + joint e_h + anchor replication 3-seed；
      §I.9.1/9.4 head-arm refit + voicecal train-fit；§J beta consensus 8.0 + CRC offset +
      blank unidentifiable）＋~15 個 audit MAJOR 修正（precision→AUC、z_w-necessary、
      compute-proxy、magnitude-match、holdout-voice decodability、noise-floor proxy、
      ed-1 layer-4 artifact、anchor replication、random-init scope、early-stop claims、
      VRAM provenance、d1probe delta artifact-sourced、within_sampling_error_frac 等）。
      Rebuilt REPORT_V2_FINAL.html 1,873,141 B（pending cells resolved、nan leaks 0、
      stale phrases 0——pending-cell grep hit = CSS class def only；1 個 speaker-holdout
      cross-reference 殘留於 §H 敘事、§I.5 本身已修正）。誠實邊界總結 v2：single-seed
      caveat 已解決（3-seed replication）；item-level gate2 FLAT（disc Δ +0.0008）；
      L b1024 OOM；L-cell replication ~17h wall；diffuse-nuisance diagnosis（train-fit
      驗證）；conformal exchangeability binding；stored-prob censoring（logits wiring
      已完成、harness 預設 logit space）。Final report 為最正確版本——paper content
      selection 待用戶對齊。

### 排程（使用者指示 2026-12-28：報告整合先做、follow-up 實驗都做、mid-layer readout 做、
### plan 剩餘全做、cron 殺掉）
> **Phase 0（now、GPU-light 并行）**：**D4 報告整合（Edith）**——scaling findings 節＋
> representation 分析節入 report/paper（數字只從 artifacts/notes、pending 格標 pending 不捏造）；
> **Agent C**——mid-layer readout probe、per-voice calibration for s-offsets、nuisance-subspace
> projection（B 判據：content ≤−0.02 而 nuisance ≥−0.15）；**Agent D**——C3.4 conformal
> LTT/CRC、C2.5 registry hygiene、C2.3 CTC first-pass comparison、C2.4 zh LM（＋zh CTC
> spotter 可得性檢查→若仍不可得则 EN-only scope 文件化）。
> **Phase 1（memory-permitting／A 的 960h pretrain 之後）**：**Agent C**——hard near-miss
> negatives 經 disc head 重訓、GRL adversarial、speaker-invariance contrast；**Agent D**——
> C2.1 LM arm（β grid＋anti-inclusive＋magnitude-match/tradeoff curve）、C2.2 prefix-trie
> constrained boosting、B1.2 AED dyn_vocab（FireRedASR-AED 取得＋wiring＋attribution 驗證）。
> **Phase 2（Agent A 夜間 runs 完成、估今晚 ~21:00-24:00）**：L-cell harness metrics at L＋
> M/L 960h size-matched init axis＋cross-TTS guard → 折入 D4 各節（report 更新輪）。
> **Phase 3**：final integration——**用戶指示 2026-12-28：實驗全部做完→update final report**
> （REPORT_V2_FINAL.html）：A 的 pending cells（L-cell harness＋M/L 960h init、经
> wsd_scaling_followup.json/auto-parse）＋C/D 全部結果（mid-layer readout、per-voice
> calibration、nuisance removal 系、conformal guarantees、LM arm/prefix-trie/AED 等 injection
> 變體）折入——新 subsection 或 §H/§I 擴充由 builder owner（Edith）決定＋D4.4 打勾＋誠實
> 邊界總結。**觸發機制**：各 agent completion report 回來→review＋tick（中間轮、不动 final
> report）；**最後一個 agent 完成→final report update 轮（Edith）**。
> **Fix wave 順序（用戶指示 2026-12-28：最後才 update final report）**：source-code validity
> audit（deleg_2d15c90e，無 BLOCKER）→ Fix Wave 1 code+doc（done、pushed）→ Fix Wave 2
> re-runs（含 Tier 3：harness logits wiring、L b1024 probe、L-cell 3-seed replication）→
> **最後才 update final report**（Edith 修正輪：折入所有 re-run 結果＋audit MAJOR 修正），
> 如此用戶看到的才是**最正確的結果**；Wave 1/2 期間不动 final report（中間轮只 review＋tick）。
> **論文撰寫延後（用戶指示 2026-12-28：所有實驗做完再寫論文——先決定放什麼/不放什麼）**：
> 全部完成後先做 paper content selection（與用戶對齊取捨），再動筆論文本體；
> docs/PAPER_ANALYSIS_SCALING_REPRESENTATION.md 等現有文件視為 working material（數字可追溯、
> 供論文取用）、非最終論文文本。
> **GPU 規則（所有 agents）**：GPU 工作前必查 nvidia-smi/ps；A 的 M/L 960h pretrain＝VRAM
> 飽和（standing 使用者指示）→ 重Allocation 延後；light probes ≤10GB 当 used <60GB 可行；
> 重訓 ≥20GB 当 used <40GB 且無 pretrain 在跑。禁止長 sleep 乾等——被阻擋者先做其他項目、
> 回頭再試。
> **Ownership**：agents commit locally NO push；agents 不改本 plan 檔（parent 自報告打勾）；
> parent push＋tick。Cron 2c8b51322d11 已依使用者指示刪除（monitoring 改由 agent reports＋
> parent 接手）。

---

## 6. 算力與 GPU 使用策略（nano4 H200 — 現行）

> **算力已迁移至 nano4**（NCHC 晶創26：每節點 8× NVIDIA **H200 141GB VRAM**、112 CPUs、~1.9TB RAM；Slurm 排程、account `MST114506`、分區 `dev`(1h)/`8gpus`(2d)/`16gpus`(2d)、149 節點）。
> 旧本地 server 的 GPU0/GPU1（RTX PRO 6000 95GB + Qwen4 serve guard）分段為**歷史記錄、已被 nano4 取代**（本地 GPU1 已清空、GPU0 serve 保留未動）。

### 6.1 ⭐ H200 VRAM 運用 / batch size 政策（經費效率優先 — 使用者指示 2026-12-25）

**核心原則：H200 有 141GB VRAM，batch size 要開到填滿 VRAM（目標 ~85% 運用率 ≈ 115–125GB），不要用 Small batch 浪費昂貴算力。**

- **Backbone 全部 frozen、相對 VRAM 很小**：FireRedASR-LLM-L ~20GB、OSUM ~18–22GB、Kimi-Audio-7B ~16–18GB、Whisper-large-v3 ~4–6GB、JEPA encoder(~57M) 可忽略 → 每张 H200 有 **~110–120GB 空餘**給 activation / batch / module 訓練。
- **❌ 不要用保守的 `--batch 8` 預設值**（那是舊 95GB RTX PRO 6000 時代調的）——在 141GB H200 上只用到 ~20–30GB、**浪費 ~80% VRAM + 拖慢訓練 = 燒經費**（SU_BALANCE ~48828，H200 時間很貴）。
- **✅ Batch 縮放程序**（訓練 + decoding/eval 都適用）：
  1. 起始中等 batch（例如 32–64）；
  2. 监控 `nvidia-smi` 或 `torch.cuda.max_memory_allocated()`；
  3. 逐步上调（64 → 128 → 256 → …）直到 **VRAM 運用率 ~85%（~115–125GB）或吞吐停滯**；
  4. OOM 就退一格；把最终 batch 写进 Slurm 脚本 / runner 參數（可重現）。
- **訓練端**（AFG enhancement module、JEPA verifier/projector、encoder pretrain）：frozen backbone + 小 module → 大 batch 通常安全且更快；若有效 batch 設 Changes 很大，確認 LR/convergence（必要時 linear scaling rule）。
- **Decoding/eval 端**（`transcribe`/`scoring` 的 batch_size，多處硬編碼 8）：同样上调；大 decode batch 显著加快 eval。
- **Slurm 作业形状**：每个作业 `--gres=gpu:1`（一张 H200 就够放 backbone+module+大 batch）+ 让 Slurm packing 多个 1–2 GPU 小作业到 149 节点（不抢 8-GPU 整节点做单卡工作）；**batch size 是作业内的 VRAM 運用槓桿**，不是靠多卡。
- **送訓練作业前必 check**：batch 已缩放到填 VRAM（看作业 log 的 memory allocated / nvidia-smi）。低運用率 = 燒錢。

### 6.2 VRAM 预算（估算，runtime 以 nvidia-smi 实测为准——不写死数字进论文）
- FireRedASR-AED-L（1.1B fp16）：~3–4GB ＋ features
- FireRedASR-LLM-L（Qwen2-7B fp16 ~15–16GB ＋ encoder 710M ~2GB ＋ KV cache）：~20GB 級
- OSUM（Whisper-large encoder + Qwen2-LLM）：~18–22GB 級（估算）
- Kimi-Audio-7B：~16–18GB 級（估算）
- JEPA encoder（~57M）＋ disc head：可忽略；Whisper-large-v3：~4–6GB
- AFG/JEPA module 訓練（frozen backbone + 小 module）：backbone 推理显存 + module 訓練開銷
- **→ 以上 backbone 都遠低於 141GB；剩餘 ~110GB+ 就是留給大 batch / activations 的空間（見 6.1）**

### 6.3 并行策略（nano4 Slurm）
- WS-A：zh FireRedASR 訓練/評估（`experiments/slurm/20`）＋ en track（`21`）各送一個 1-GPU 作业；
- WS-B（多骨幹）：整合开发 CPU-first、实验错峰上 1-GPU 作业；
- WS-C relabel（C1/C3/C4）纯 CPU 立即做；
- 多个 1–2 GPU 小作业让 Slurm packing 到 149 节点；每个作业内用大 batch 填滿 141GB VRAM（6.1）。

---

## 7. 成功標準（開跑前寫死、可證偽）

**WS-A（忠实複現——v2.3：雙語對稱 zh＋en 兩 track）**：
1. faithful pipeline 在 **FireRedASR（zh track）＋English-capable backbone（en track，resume code：
   Whisper-large-v3）** 上各自 end-to-end 跑通（paper-scale/对应語言訓練資料、held-out 评估、
   train/test 分离断言通過；zh fallback deviation #1＝AISHELL-1 TRAIN only 如實標記）；
2. **方向性複现（雙語各一）**：held-out（disjoint）詞上 hotword recall 相对 no_gate 有增益 ＋
   FA suppression（anti-FA ≈ 0，gate+mask as designed）——zh track 在 AISHELL-1、en track 在
   LibriSpeech rare5k，**两結果入同一張比較表**；
3. web-scale adapter 幾何的 retrieval recall@5（unseen e2e words）**显著优于** Whisper 適配的
   learned-space 基线（0.35 EN / 0.77 zh）——若不然，如實記錄為更深發現；
   zh track 早期 carprobe 訊號（761c243：retr@5=0.950、AUC=0.971，frozen、no training）支持此項，
   但端到端仍須實測；
4. **不要求**與論文表格数字 parity（協議不同）——方向＋机制 diagnostic 即達標。

**WS-B（多骨幹通用性）**：
5. JEPA-Bias 闸在 **≥2 個新骨幹**（FireRedASR ＋ OSUM/Kimi 其一）上維持 precision 优势
   （FPR@95%TPR −30% 或 AUC +0.05 vs CAR-style、ECE<0.05——沿用 v2 core 判據）
   → versatility claim 成立；
6. 某骨幹 transfer 失敗 → boundary result 如實入論文（不算 fail，算 scope）。

**WS-C（补充）**：
7. P0 relabel 在 paper draft 前全部完成；所有 claim scope 与 audit verdict 一致；
8. novelty 四條必引全部進 related work，「guarantee」措辭按 C3.2 处理。

---

## 8. 時程與里程碑（压缩，使用者時間有限）

| 里程碑 | 內容 | 依赖 |
|---|---|---|
| **M-A0** ✅ | 可行性驗證＋資產清單（本計畫 §2） | — |
| **M-A-resume** ✅（部分） | 複現 code resume point 保存（761c243）：zh FireRedASR pipeline＋20 unit tests＋carprobe 訊號（retr@5=0.950/AUC=0.971）；en builder＋runner＋verify（smoke 中斷點：feature cache 8/80） | — |
| **M-A1/A2**（先行） | 骨幹權重下载＋smoke；KeSpeech agreement＋整合（受阻→fallback deviation #1 已 real）；speaker-overlap 掃描 | A2.1 可能需 user |
| **M-A3/A4（zh track）** | FireRedASR 忠实訓練＋held-out 评估（AED-L→LLM-L）；3 seeds；诊断链 | M-A1/A2 |
| **M-A5（en track，v2.3）** | EN 訓練資料 builder 完成→module/projector 訓練→rare5k held-out 评估（3 seeds）；**與 zh track 入同一張 bilingual 比較表（A4.4/B2.4）** | resume code 已 preserved；GPU1 |
| **M-A5b** | OSUM＋Kimi-Audio 重复 | M-A3/A4 跑通 |
| **M-B1–B4** | 注入層適配→JEPA gate × 各骨幹→versatility 證據表＋bilingual headline 比較表 | M-A4/A5 协议就緒 |
| **M-C1**（立即，CPU） | P0 relabel＋novelty 措辭落地＋Whisper 適配 reframe | — |
| **M-C2**（资源允许时） | P1 強化＋LTT/CRC stretch | — |

---

## 9. 風險與備案

| # | 風險 | 備案 |
|---|---|---|
| R1 | **KeSpeech usage agreement 阻塞**——**已实现（resume subagent 实查，761c243）**：本 server 無法拉取（Baidu Pan behind agreement；HF mirrors 僅 test-split；modelscope unreachable） | **fallback 已 real**：zh track 先用 AISHELL-1 TRAIN only（~150h ≈ paper 9%）＝deviation #1 如實標記、结论降级为 preliminary；若 user 能取得 KeSpeech→升級 paper-scale 重跑 |
| R2 | GPU0 serve 冲突 | serve guard（已验证机制）＋ GPU1-only fallback；本任务本身 CPU-only |
| R3 | FireRedASR-LLM 显存/依赖（Qwen2-7B） | AED-L 先行（1.1B）；LLM-L 排后 |
| R4 | OSUM/Kimi 整合工作量（tokenizer/注入路径差异） | minimum viable versatility = FireRedASR + Whisper（2 骨幹）；OSUM/Kimi 为 stretch，如实标注覆盖度 |
| R5 | τ/adapter frame 單位逐骨幹不可直接搬 | per-backbone recalibration＋記錄 deviation（Whisper 適配已有先例：τ=3→10/12）；en track 的 τ 校準 stage（taucal）已在 resume code 内 |
| R6 | 論文超參（α=0.4、K=5）在我們协议下需調 | val 上 grid、記錄 selection 協議；忠实起点照報 |
| R7 | web-scale 幾何對我們詞表域不 transfer（retr@5 仍差） | 如實記錄＝比資料規模限制更深發現；WS-B 不受影响（JEPA gate 不依赖骨幹幾何）；zh carprobe 早期訊號（0.950/0.971）目前支持 transfer，端到端待驗 |
| R8 | **EN track：language-agnostic 假設边界**（同一 recipe 重訓後 EN recall 仍 inert） | 如實記錄＝「方法可 transfer 但 EN 詞域幾何 differently」的邊界發現；bilingual 比較表兩語言结果都报，不挑好写的讲 |

---

## 10. 诚实账本（completed vs planned，2026-12-24；v2.3 更新）

**已完成**：可行性驗證（§2 全表）；AISHELL-1 资产＋zh 熱詞表；LibriSpeech rare5k 资产（WS3）；
AFG-Bias→Whisper 適配（完成→被取代→保留為 deviation/ablation）；novelty verification（63099a4）；
baseline audit（25a5cd0）；JEPA-Bias 核心实验（WS1/WS3/WS4——有效）；本计划＋proposal v2.2→
**v2.3（雙語對稱 scope 修正，2026-12-24）**；**複現 code resume point（761c243）**：zh
`afgbias_firered.py`＋`run_afgbias_firered.py`（20 unit tests 通過；carprobe retrieval@5=0.950、
pairwise AUC=0.971，native FireRedASR adapter 空間、frozen backbone、NO training）；en
`afgbias_en.py`＋`run_afgbias_en.py`＋`afgbias_en_verify.py`（builder/runner/verify preserved；
EN-scale smoke feature cache 8/80 中斷點）；KeSpeech 取得性实查（受阻→fallback deviation #1）。

**计划中（未做，checkbox 见上）**：WS-A zh track 全部实跑（cache/train/eval）；WS-A en track 全部
实跑（A5.1–A5.4，builder 已 preserved、训练未跑）；WS-B 全部；WS-C P0/P1；KeSpeech 升级重跑
（若 user 能取得）。

**Overnight prep（2026-12-24 cron backstop，local only——非实验完成项）**：最终报告 §F bilingual
headline 表模板（ready-to-fill，无造假数字）；`experiments/slurm/` nano4 turnkey scripts；runner
路径 env overrides（向后兼容）。以上皆 local 工程准备，**不抵扣任何 GPU checkbox**——WS-A/WS-B
实验项全部 pending user return（nano4 OTP）。详见 `docs/OVERNIGHT_LOG.md`。

**红线**：不 fabricate 数字/引用；論文自報数字（AFG-Bias −51.0%/−74.1%、OSUM 50.5K hr 等）永不进
我们的结果表（Tier-3 discipline）；对手协议数字与本计划结果分表呈现；carprobe 0.950/0.971 是
**frozen-backbone retrieval 探针**數字、非端到端結果——引用時必須標明。

---

*V2.2 Pivot Experiment Plan（v2.3 revision：雙語對稱複現 scope）｜2026-12-24｜docs-only 任務（CPU）；experiments/ 由并发 subagent 管理*