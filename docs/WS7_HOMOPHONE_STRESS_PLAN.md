# WS7 — Homophone-Distractor Stress Experiment Plan（EN + zh，≤20/target）

> **User-directed supplemental experiment（2026-12-23）**：distractor 全部为目标热词的**同音字/phonetically-similar 词**（≤20/target），英文（LibriSpeech rare5k）+ 简体中文（AISHELL-1）。目标：在**最难的 false-accept 案例**（phonetically-identical confusers）下体现我们 JEPA 校準闸的重要性。
>
> **依据**：深度 literature survey（verified ~16 primary sources，见 §1 + survey synthesis）+ 项目已有资产（RC1、`build_cmu_near_miss`、`ws3_zh_nm.py`、nm_map 1488/1500、`build_nearmiss_e2e.py`）+ 用户约束（≤20 distractors）。
>
> **状态**：S1+S2 data construction DONE（2026-12-23，`scripts/ws7_homophone_data.py`，详见 `docs/WS7_HOMOPHONE_DATA.md`）；S3+ 待 implement。

---

## 0. Motivation 与 positioning（为什么做这个实验）

- **领域瓶颈 = precision/false-accept**：当今所有 gating 全是 heuristic（AFG-Bias BCE gate、UGPCB entropy gate、CTC-WS spotter score）、无一把校准、无 false-accept 概率保证。
- **同音 distractor = 最难的 false-accept 案例**：distractor 与目标声学全同 → heuristic 声学闸（CAR 余弦）会混淆；我们的 JEPA 校準闸靠上下文/语言信号 + 给出校準概率。
- **Survey 验证的 gap**：**没有任何 prior work 在全同音 distractor 集下报告校準的 false-accept 概率**（BR-ASR/PARCO/CBCB/UGPCB 把同音词当 training hard-negative / detection / penalty——从不是 calibrated probability）。本实验填这个缺口。
- **接上 RC1（诚实边界）**：我们 RC1 已发现声学近错词消歧不可行（pv-nearmiss AUC ~0.525、l_disc 平台 0.56；「聲學模糊、語言消歧」）。**外部佐证**：ATPC 同音 DTW disparity 仅 12-29%（speech embeddings 几乎不分 zh 同音词）、HearInContext 只有 informative context 才消歧同音（+11.4pp implicit recall）。→ **诚实 framing：本实验是 precision/false-accept 边界刻画，不是 recall 改进 claim**（random-background insertion 下 context 信息论为空 → 声学全同候选不可分，闸应「知道自己不可分」+ 输出校準概率/正确 abstain，而非 heuristic 分数）。
- **≤20 regime = novel 标准化 stress protocol**：prior works 混淆 list-scale 效应（大 N sweep：UGPCB 100-1000、GA-loss 0-2000、PARCO 0-5000、VISH 2000、NAM 150-3000）。最接近的小集先例：PARCO hard-case **1 correct + 9 distractors**、GLCLAP **top-2 optimal**（更多候选=更多干扰）、LLM-Synth4KWS confusable groups ≥3、Deferred NAM **ANTI set**（最干净的 false-accept probe）。≤20 全同音隔离 phonetic-confusion 轴、不被 list-scale 混淆。

## 1. Related-work grounding（verified survey — construction methods）

| Work | Distractor 构造 | 关键 precision/FA 发现 |
|---|---|---|
| **AFG-Bias**（我们的骨架，Interspeech 2026） | random irrelevant entities（非 phonetic）、list-level（非 audio insertion） | 无同音 stress test；CAR cosine 峰分离 target/distractor（qualitative） |
| **UGPCB**（Interspeech 2026） | synthetic random + random char composition + **homophone bypass gate + Contrastive Homophone Penalty (CHP)** | pinyin 通道 precision 98.57→95.73%、FA 11→33 @N=100→1000（phonetic search 扩大 FA 空间） |
| **CBCB**（Interspeech 2024） | post-hoc 同音错误检测（confidence-CV + pinyin matching） | 同音替换 = Mandarin biasing 主导失败模式；31.2% rel. CER 改善 |
| **BR-ASR**（Interspeech 2025） | **phoneme-Levenshtein near-miss 同音（θ=2）** + curriculum | 定义 **Recall_H**（homophone retrieval recall）；top-50 误检索同音词是观察到的失败 |
| **PARCO**（arXiv 2509.04357） | **phoneme-ED hard negatives（1-3/entity）「phonetically confusable yet semantically incorrect」** + CED InfoNCE + HEF | hard-case test **1 correct + 9 distractors**；zh pypinyin / en g2pE |
| **VISH/M-VISH**（arXiv 2610.27867） | random distractors + **Best-F1**（target-distractor separability） | Best-F1 = 最接近我们 calibration/separability 的 prior 指标 |
| **EHRA**（ROCLING 2026） | retrieval-precision gating + Smith-Waterman on toneless pinyin | 引用同音混淆为主导错误类型；retrieval *precision*（非 recall）是瓶颈 |
| **NAM / Deferred NAM**（IEEE SLT 2022 / NAACL 2024） | random + 显式 **ANTI set**（distractor-only） | ANTI-set WER = false-accept probe；⚠️ **NAM+ 实际是 IEEE SLT 2022（docs 误标 ICASSP 2023）——需修** |
| **GA loss**（ICASSP 2024） | random rare-word distractors | 「bottleneck ... ability to **distinguish similar bias phrases**」= similar-phrase 弱点的 canonical 引用 |
| **LLM-Synth4KWS**（Interspeech 2025） | **vowel-grouped confusables（EN）** + c-AUC | TTS prior-shift 在 FAR<1% 降confidence（诚实报告模板） |
| **ATPC**（ICASSP 2025） | data-driven pronunciation-correlation matrix | 同音 DTW disparity 仅 12-29%（外部佐证 RC1） |
| **HearInContext**（arXiv 2609.18680） | homophone-centric benchmark | informative context 消歧同音（+11.4pp）→ 支持 RC1「聲學模糊、語言消歧」 |

- **EN 构造**：CMU phoneme-ED neighborhood（BR-ASR Lev≤2；PARCO top-K ED filtered to differ in meaning）。**Repo 已有**：`experiments/nearmiss.py::build_cmu_near_miss`（ED∈[1,2] over CMU）+ `hotwords.phoneme_substitution_variants`（max_edits=2, limit=20）。
- **zh 构造**：pinyin 三 tier——T1 exact tone-marked（TONE3，真同音字；repo `ws3_zh_nm.py` 单字同音替换、nm_map 覆盖 1488/1500）、T2 toneless-only、T3 pinyin-ED-1。
- **Citation hygiene**：NAM+ venue 修（SLT 2022）；survey 中几个 2026 arXiv ID（26xx.xxxxx）search-derived、pre-submission 需二次确认。

## 2. Experiment design

### 2.1 Conditions（EN + zh，≤20 distractors/target，tiered）

- **EN（LibriSpeech rare5k）**：per target hotword，distractors = **phonetically-identical（CMU phoneme-string match，有则用）+ phoneme-ED-1 near-miss + phoneme-ED-2 补足到 ≤20**。**Tier 标签**：P0 phoneme-identical / P1 ED-1 / P2 ED-2。⚠️ **不轻言 EN「真同音」**，除非 per-item 验证 phoneme-string identity（EN 真同音字每词仅 0-3 个）。
- **zh（AISHELL-1）**：per target hotword，distractors = pinyin 同音词，**tier**：T1 exact TONE3（真同音词）/ T2 toneless-only / T3 pinyin-ED-1。≤20/target（tiered；单字/低频词 fallback T2/T3、per-item 记 tier）。
- **≤20 distractors/target**（用户约束）。**Balanced 1:1 insertion**（见 2.2）。

### 2.2 Protocol（与 v2.0 core 一致 + 同音特化）

- 同 harness/protocol：6 臂（no_gate / always_boost / car_word / car_utt / jepa_word / jepa_utt）、seeds 20261221-22-23、deploy FPR 1%、alpha_gate 4.0。
- **Insertion balance**：per utterance — condition A（pos）= target present（音频含 target）+ k 同音 distractors in bias list（音频不含）；condition B（anti）= target absent + k 同音 distractors absent。Seeds fixed。
- **Substring filter（UGPCB）**：剔除任何 text 与 base transcript 有 substring/overlap 的 distractor 同音词（防 trivially「正确」的 false accept）。
- **Same TTS voice/prosody** for target + distractors（within-domain 比较）。⚠️ 注 TTS-domain caveat（LLM-Synth4KWS：TTS prior-shift 在低 FAR 降 confidence；BR-ASR：synth/real mismatch）——报告 mixed real+TTS check 或至少注 caveat。

### 2.3 Metrics

- **Per-item false-accept**（primary——匹配我们现有 per-item FA / anti-context machinery + Deferred NAM ANTI 设计）。
- **Best-F1-style target-vs-distractor separability**（VISH analogue）。
- **Homophone-recall-of-gate**（BR-ASR Recall_H analogue）：闸是否把真 target 检索/接受优先于同音 distractors。
- **FAR at fixed operating points**（不只 F1——全同音列表下 FA 会主导；UGPCB）。
- **Tiered FA rate**（EN P0/P1/P2；zh T1/T2/T3）——per tier 报告。这是 RC1 说性能必须 collapse 的粒度（acoustic equivalence ⇒ chance）→ **tiered reporting 把负面结果变成 calibrated boundary statement**（而非模糊失败）。
- 标准：recall、anti-FA、AUC、ECE、FPR@95TPR（现有）。

### 2.4 Arms / comparison

- 我们的 JEPA 校準闸（jepa_utt / jepa_word）vs SOTA baselines（CAR word/utt、always_boost、no_gate）——同 harness。
- （Stretch，若可行）UGPCB-style CHP / CBCB-style confidence detector 作额外 baseline。

## 3. Success criteria（falsifiable、pre-registered）

- **Primary（precision/FA 边界）**：全同音 distractors（≤20）下，我们校準闸的 per-item false-accept 保持在 target operating point（deploy FPR 1%）内 + 给出校準概率；heuristic 闸（CAR）在 phonetic identity 下 FA 升高 / 分数 uncalibrated。**Tiered FA 报告**。
- **Boundary characterization（RC1-consistent）**：在 phonetically-identical tier（EN P0 / zh T1），acoustically-equivalent 候选对 acoustic-only 信号是 at/near chance——闸的校準输出应反映这点（high uncertainty / abstain）而非 confident wrong score。**这是 thesis：闸知道自己不可分什么。**
- **Linguistic/context disambiguation（when informative，secondary/stretch）**：context informative（非 random background）时，闸（或 linguistic-signal variant）消歧同音优于 acoustic-only——echo HearInContext（+11.4pp）。
- **NOT a recall-improvement claim**（诚实 framing——random background 下 recall gain 信息论为空）。

## 4. Implementation steps（checkable）

- [ ] **S0. Venue hygiene**：修 NAM+ citation（IEEE SLT 2022）in docs/proposal.md + benchmarks registry。
- [x] **S1. Data construction — EN**：CMU phoneme-ED neighborhood（P0/P1/P2 tiers）over rare5k pool，via `build_cmu_near_miss`；≤20/target；substring filter；1:1 balance。
  - **DONE 2026-12-23**（`scripts/ws7_homophone_data.py`，seed 20261223）：500 targets → **370 有 ≥1 distractor**（honest gaps：26 CMU-OOV 不造假 + 104 在 4359 词 rare5k pool 内无 ED≤2 近亲）、**87 full-20**、mean 6.88 / median 3、total **3438** items；tiers **P0=8（0.2%，真同音稀缺如预期：guilt~gilt / harry~hairy / oar~ore / sarah~sara / armour~armor / heel~heal / minor~miner / shoe~shew）/ P1=365（10.6%）/ P2=3065（89.2%）**；substring filter（1200 test-clean e2e transcripts，word-token）dropped 721。1:1 balance prep：per-target `balance_seed`=20261223+idx、pos/anti default 4/4、same-voice rule 记于 meta。
- [x] **S2. Data construction — zh**：pinyin homophone tiers（T1/T2/T3）via `ws3_zh_nm.py` / pypinyin；≤20/target；substring filter；1:1 balance。
  - **DONE 2026-12-23**（同脚本，seed 20261223）：1500 targets → **1500 全部有 ≥1 distractor**、**747 full-20**、mean 12.3 / median 18、total **18448** items；tiers **T1=1366（7.4%；nm_map 复用 1269 + transcript 97——词级真同音稀缺，nm_map 单字同音替换为主力，per-item source 记 provenance）/ T2=413（2.2%）/ T3=16669（90.4%）**；pool=41475（AISHELL v0.8 transcript 词表 ∪ nm_map − core）；substring filter（1200 AISHELL test e2e transcripts，strict substring）dropped 23071；439 targets 仅 1-4 个（低频/音译热词 phonetic 近亲少，如实报告不 padding）。1:1 balance prep 同 EN。
  - **Data 位置**：`outputs/experiments/ws7_homophone/{en,zh}_homophone_distractors.{json,csv}` + `coverage_stats.json`（machine-local，gitignored；server 同步 `~/JEPA-Bias/outputs/experiments/ws7_homophone/`）；统计报告 `docs/WS7_HOMOPHONE_DATA.md`。
- [x] **S3. Harness integration**：homophone-distractor insertion condition（复用 `build_nearmiss_e2e.py` / insertion infra）；per-item tier 标签；same TTS voice。
  - **DONE 2026-12-23**（`experiments/ws7_condition.py` + `experiments/run_ws7_homophone.py`，`--lang en|zh`，stages templates/build/calscore/calibrate/score/e2e/metrics/analyze）。
  - **Condition**：复用现有 e2e 音频（pos = e2e_pos target-insertion utts；anti = e2e_anti background utts + seeded target 指派——Deferred-NAM ANTI 式 per-item FA probe；distractors 永不入音频 → same-voice 规则平凡满足）。per-item bias list = `[target] + 同音 distractors(≤20, tier 标签)`，order seeded per run seed（`random.Random(f"{seed}|{target}")`）。
  - **1:1 balance（S3 final counts）**：EN 74/100 e2e targets eligible（26 无 ED≤2 近亲，如实缺口）→ **296 pos / 296 anti**（74×4，无 reuse）；zh **300/300 targets**（coverage-first round-robin deal；100 双 item targets trim 到 1）→ **300 pos / 300 anti**。两语 leak check（target+distractor ∉ assigned background）+ bg-pool check（所有 background ∈ 1,200-utt filter base）passed → **substring filter 无需重跑**（S3 复用同一 e2e background pools；filter base 是 superset）。
  - **CAR templates**：EN = base 4-voice cache + WS2 ext 4-voice cache（**2000/2000 = 100% coverage**，同 protocol）；zh = 新建 `car_templates_ws7_zh.npz` **单 voice piper zh_CN-huayan-medium × 全部 14,753 WS7 词**（targets+distractors 一致；edge-tts 无法 scale 到 13k 词；condition 内部一致 + 同 templates 上校准）。
- [x] **S4. Verifier/gate training**：config-matched to v2.0（disc-head）；calibrate（isotonic）。
  - **DECISION 2026-12-23：不重训 disc head；在 WS7 同音 calibration split 上重新校准（isotonic）**。依据：(1) ≤20 distractors regime 恰为 v2.0 word-level hybrid 校准尺寸（`HYBRID_N_CAND=21` = query+20）；disc-head 候选分数 candidate-count invariant（每词独立 sliding window）→ 无 list-size 重训需求。(2) WS7 distractor 词从不出现在训练音频（永不 speak）→ 重训无法给它们 learned embeddings；text tower `_masked_mean` 对 OOV 符号 graceful drop（实测：EN 0% OOV；zh targets 0%；zh distractors 24.7% 含 ≥1 OOV char / 9.3% OOV pinyin，集中 T2/T3，**T1 仅 0.8%**——boundary tier 基本不受影响）。(3) word-list isolation 保持（e2e targets 对 head unseen，同 v2.0）。(4) 必须做的：candidate 分布从 random-pool → homophone（分布移位）→ utt-level 阈值改在 **pooled variable-k**（deployment k 1-21/item）homophone split 上拟合（v2 per-N 协议不适用）。
  - **EN 实测（616 cal items，k_dist 1-20）**：jepa_utt AUC 0.9763 / ECE(iso,CV5) 0.0449 / TPR@FPR1% 0.7468；jepa_word AUC 0.7227 / ECE 0.0258；car_utt AUC 0.5902 / ECE 0.0943；car_word AUC 0.55——CAR 在近同音分数上接近不可分且 uncalibrated（thesis 预期方向）。
- [x] **S5. Run experiments**（EN + zh、3 seeds、≤20 distractors、6 臂 + tiered metrics）。GPU：轻负载（≤20）——与 WS2（GPU1）/ serve（GPU0 guard）协调。
  - **DONE 2026-12-23**（GPU1，WS2 完成后；GPU0 serve guard 未触碰）：EN 296 pos/296 anti × 3 seeds + zh 300/300 × 3 seeds，6 臂全跑（`run_ws7_homophone.py --lang en|zh --stage all`，tag `ws7`）。结果 + 数字见 `docs/WS7_HOMOPHONE_RESULTS.md`。
- [x] **S6. Metrics**：per-item FA、Best-F1 separability、Recall_H analogue、FAR@operating-point、tiered FA + 标准（recall/anti-FA/AUC/ECE）。
  - **DONE**：全部实现于 runner（`ws7_tier_decode_fa` / `ws7_tier_inject_fa` / `ws7_pos_separability` 含 permutation null / `ws7_gate_probs_anti`；cal split AUC/ECE/FPR@95TPR/ops）。**关键发现（诚实）**：(1) decode-level per-item FA = 0.0000 对所有臂含 always_boost（α=4.0 fusion ceiling——验证：任何 anti 假设中零 bias 词出现）→ decode 层判据满足但不判别；binding 证据在 gate-level injection @1% operating point（jepa_utt 0.90% EN / 1.45% zh anti candidates）+ 校准（JEPA ECE 0.021-0.053 vs CAR 0.066-0.094 uncalibrated；AUC 0.72-0.97 vs CAR 0.55-0.64）。(2) tiered separability 用 chance-reference 校正：Best-F1 小 k 有高 floor（k=1 时 ~0.67-0.75），boundary 判据用 Recall_H vs 精确 chance 1/(1+k̄)：dominant tiers（EN P2 n=2676 / zh T3 n=3008）AT/near-below chance；zh T1（真同音 n=265）Recall_H 0.557 vs chance 0.492（+0.065 ≈ coin flip，非可靠分离）；EN P0 n=8 不承载 verdict（诚实缺口）。
- [x] **S7. Analysis + figures**（tiered FA、calibrated-vs-heuristic under phonetic identity）。
  - **DONE**：`results/{en,zh}/ws7_summary__ws7.md`（tables + falsifiable verdict C1/C2/C3）+ 4 figures/语（tiered FA 双面板 decode-ceiling + injection-level；separability Best-F1/Recall_H by tier + null line；reliability 4 gates；gate P vs injection by tier）+ `ws7_metrics__ws7.{json,csv}`。综合报告 `docs/WS7_HOMOPHONE_RESULTS.md`。
- [x] **S8. Report integration**（§ new section）+ docs update + checkboxes。（§7.5 subsection + PPT §4.5 landed in ae00298）
- [ ] **S9.（Stretch）** linguistic/context-informative condition；UGPCB-CHP / CBCB-detector baselines。

## 5. Risks / pitfalls（from verified survey）

1. **Acoustic equivalence 不可声学 resolve**（RC1；ATPC 12-29%；UGPCB bypass；CBCB confidence/LM）→ frame 为 boundary characterization、非 recall gain。
2. **Phonetic search 扩大 FA 空间**（UGPCB precision 98.57→95.73 @N=1000）→ 预期 FA 主导；report FAR at fixed operating points。
3. **Contrastive objective 与同音冲突**（BR-ASR Recall_H；PARCO CED）→ 若闸用 retrieval/cosine，同音 distractor 分数接近 target（这正是实验目的）。
4. **TTS domain shift**（LLM-Synth4KWS FAR<1% 降；BR-ASR modality mismatch）→ same voice for target/distractors；注 caveat。
5. **Substring/leakage contamination**（UGPCB filter）→ 剔除与 base transcript overlap 的 distractor。
6. **EN 真同音字稀缺** → 用 phoneme-ED tiers；不 overclaim「真同音」。

## 6. Positioning for the paper

- **Gap**：no prior calibrated FA probability under all-homophone distractor set。
- **Our thesis**：闸应知道自己不可分 acoustically-equivalent 候选 + 输出校準 presence probability（非 heuristic score）。
- **Tiered FA characterization** 把 RC1 负面结果变成 calibrated boundary statement。
- **Citations**：BR-ASR（Recall_H）、PARCO（CED、hard-case 1+9）、CBCB（homophone dominance）、UGPCB（CHP、precision numbers）、VISH（Best-F1）、NAM ANTI、GA-loss（similar-phrase bottleneck）、HearInContext（informative context）、ATPC（DTW disparity）、LLM-Synth4KWS（c-AUC、TTS caveat）。

## 7. Timeline / resources

- **轻实验**（≤20 distractors）——快（无 heavy N=2000 load）。
- **GPU**：与 WS2（GPU1 运行中）/ serve（GPU0 guard）协调。可用 GPU0 + serve guard（如 WS3）或等 WS2 完。
- 估计：data construction（S1-S2）+ harness（S3）+ run（S5）——比 WS2 轻得多（≤20 vs N=2000）。

---

*Draft for user review — 待 OK 后 implement（per 用户 preference：plan → review → execute）。*