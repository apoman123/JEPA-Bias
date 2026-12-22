# Mode B 失敗：完整診斷與改進提案（v1）

整理：Jarvis（Hermes Agent）｜2026-12-22｜基礎：verifier_116h checkpoint 上的四項診斷（D1–D4）+ ED-sweep
對話：`docs/proposal.md` v1.5（Mode B 列為 rigorous 負面結果）；本文件是「為什麼失敗 + 怎麼改進」的完整技術紀錄。

---

## 0. TL;DR

Mode B（反事實差 `s = z(r_nm) − z(r_a)`）在 gate 上 AUC ~0.50–0.52（近隨機）、跨 encoder 規模（9.75h 0.527 / 116h 0.515）與 config（CED、調參）皆然。四項診斷 + ED-sweep 顯示失败是**兩層根因疊加**：

1. **聲學等價 + encoder 解析度不足**：gate 近錯詞全為 phoneme ed-1/ed-2（聲學極相似），encoder 表徵 z_W 只帶微弱、非穩健的判别信号（linear probe test AUC 僅 0.54–0.58、會過擬合）。
2. **殘差機制太粗、稀釋了訊號**：predictor 確實在用 e_h（ED-sweep：pred_sim 隨 ED 從 0.79 降到 0.56），但 cosine 殘差對「整窗約 40 幀」平均，把音素級差異稀釋；即使 ED=5（很不像），殘差差 r_nm−r_a 也只有 ~0.03（噪聲 std 0.27）。ed-1 甚至反向。

**不是**資料規模問題（學習曲線已排除）、**不是**調參問題（CED/λ_m 無效）、**不是** predictor 完全忽略 e_h（它有響應）、**不是** bug（Mode A 正常）。CED 沒救回是因為它作用在 `ced_proj` 表徵空間、與被評分的 `s`（殘差差）**脱鉤**。

改進着力的三個槓桿：**①修計分機制**（音素對齊殘差 / 判別式驗證頭 / 把 CED 接上計分）、**②修 encoder 細粒度**（判別微調 / 更高解析度）、**③借 base ASR 的判別力**（CTC posterior）。同時誠實面對边界：**真正聲學全等的 ed-1 同音詞，任何聲學驗證器都分不開——必須交給語言上下文（Mode A + LM 消歧，即 v1.5 pivot）。**

---

## 1. 診斷結果（verifier_116h checkpoint、gate 1800 項：present/absent/nearmiss 各 600）

### D1 — encoder 聲學可分性 probe（pooled z_W，present vs nearmiss）
| ED | n | probe test AUC | probe train AUC | permutation baseline |
|----|---|----------------|-----------------|----------------------|
| ed-1 | 748 | 0.5389 | 0.9253 | 0.4976 |
| ed-2 | 452 | 0.5775 | 1.0000 | 0.4871 |

解讀：test AUC 僅 0.54–0.58（剛高於 chance 0.50）、train AUC 0.93–1.0（嚴重過擬合）→ **z_W 表徵帶的信號微弱且不可穩健線性解碼**。ed-2 > ed-1（較不聲學相似 → 較可分），支持「聲學相似是變數」。

### D2 — 分數分布（present vs nearmiss 重疊）
- present-vs-nearmiss AUC = **0.5169**，permutation null baseline mean 0.5002、**p95 = 0.5266** → 真實 AUC 落在 null 內、**不顯著**。
- separation（pooled σ）= **0.0578**（遠低於 2σ 門檻）；mean gap 0.083。
- per-class：present r_a=0.510 / r_nm=0.503；absent r_a=0.743 / r_nm=0.749；nearmiss r_a=0.523 / r_nm=0.508。
  → **absent（0.74）與 present/nearmiss（~0.51）可分（Mode A 有效）；但 present ≈ nearmiss（Mode B 無效）**。

### D3 — ED 分層 Mode B AUC
| ED | n | present_vs_rest | present_vs_nearmiss |
|----|---|-----------------|---------------------|
| ed-1 | 1122 | 0.4892 | 0.4984 |
| ed-2 | 678 | 0.5012 | 0.5447 |
| ed-3+ | 0 | —（gate 無 ed-3+ 對） | — |

解讀：ed-1 與 ed-2 **都失敗**（ed-2 的 present_vs_nearmiss 0.545 略好但仍不可用）。gate 近錯詞池全為 ed-1/ed-2、沒有「不相似」對可對照。

### D4 — 訊號死在哪（cosine 相似度，by ED）
| ED | emb_sim cos(e_h,e_h_nm) | pred_sim cos(pred_pos,pred_nm) | res_gap r_nm−r_a |
|----|--------------------------|--------------------------------|-------------------|
| ed-1 | 0.777 ± 0.114 | 0.807 ± 0.198 | −0.008 ± 0.137 |
| ed-2 | 0.653 ± 0.171 | 0.715 ± 0.249 | −0.000 ± 0.168 |

- corr(emb_sim, res_gap) = 0.149、corr(pred_sim, res_gap) = 0.159（皆弱）。
- 解讀：**嵌入與預測輸出「有差異」（emb_sim/pred_sim < 1），但殘差差 ≈ 0** → 差異沒有轉化成「對 z_W 的差异化對齊」。

### ED-sweep — 殘差差 vs 近錯詞距離（present 音訊固定、nm_word 換成 ED 1→5）
| ED | n | res_gap(mean±std) | \|s\|(mean) | pred_sim | r_a | r_nm |
|----|---|-------------------|-------------|----------|-----|------|
| 1 | 121 | −0.0315 ± 0.2013 | 0.4675 | 0.7864 | 0.4600 | 0.4285 |
| 2 | 253 | +0.0031 ± 0.2313 | 0.9915 | 0.6675 | 0.5422 | 0.5453 |
| 3 | 357 | +0.0298 ± 0.3088 | 1.2744 | 0.5766 | 0.5186 | 0.5484 |
| 4 | 385 | +0.0278 ± 0.2907 | 1.2089 | 0.5802 | 0.5123 | 0.5402 |
| 5 | 393 | +0.0378 ± 0.2672 | 1.2073 | 0.5608 | 0.5162 | 0.5539 |

解讀（決定性）：
- **pred_sim 隨 ED 下降（0.79→0.56）** → predictor **確實在用 e_h**（換先驗、輸出真的變）；排除「predictor 完全忽略 e_h」。
- **res_gap 始终 ~0.03、噪聲大（std 0.27）**，ed-1 甚至反向（r_nm < r_a）→ **殘差對齊差異即使在不相似時也極弱**。
- |s| 隨 ED 增長（0.47→1.27）是小 σ_ctrl 放大、非真判別力。

---

## 2. 根因綜合（evidence-based）

**RC1 — 聲學等價 + encoder 解析度不足**（D1、D3、ED-sweep ed-1 反向）
gate 近錯詞全為 phoneme ed-1/ed-2，聲學極相似。encoder（d_model 192、patch_frames 3、軟接地保留模糊）表徵 z_W 只帶微弱判别信号（probe 0.54–0.58、過擬合）。ed-1 近錯詞與真詞聲學近乎全等 → 真詞先驗無法把 z_W 預測得明顯更好（ED-sweep ed-1 res_gap 反向）。這是 Audio-JEPA 自報 fine-grained 弱點 + 小 encoder + 軟接地保留模糊的合力。

**RC2 — 殘差機制太粗、稀釋訊號**（D4、ED-sweep）
predictor 有在用 e_h（pred_sim 隨 ED 下降），但 `window_residual = mean_over_window(1 − cos(pred, z_W))` 對整窗約 40 幀平均，音素級差異（1–2 個音素、佔窗口小比例）被稀釋。cos(pred_pos, z_W) 與 cos(pred_nm, z_W) 幾乎相等 → res_gap ~0.03（噪聲淹沒）。**e_h 條件化改變了預測方向，但那個改變沒有對齊到 z_W、無法產生差异化殘差。**

**RC3 — 訊號埋在噪聲裡**（D2、ED-sweep std）
res_gap std（0.2–0.3）>> mean（0.03）；separation 0.058σ；present-vs-nearmiss 落在 permutation null 內。單窗計分 + 控制窗 z-score 正規化帶來變異。

**為何 CED（improvement 1）沒救回**：`contrastive_entity_loss` 訓練 `ced_proj(pred_pos)` 靠近 e_h_pos、推開 e_h_nm——但被評分的 `s = z(r_nm) − z(r_a)` 是殘差差、**不用 ced_proj**。CED 可能在 ced_proj 空間制造了 Separation，但沒餵進計分 → CED run 仍 0.5165。**計分與訓練目標脱鉤。**

**為何 Mode A 有效、Mode B 無效**：Mode A 用 r_a 絶対值偵測 presence——absent（0.74）vs present（0.51）是大間距（詞在不在，先驗與聲學大範圍匹配/衝突）。Mode B 需要「相似詞之間的微差」（r_a vs r_nm）——這需要 encoder 保留音素級細節（RC1）+ 殘差機制放大微差（RC2），兩者皆缺。

---

## 3. 改進提案（五個方向，各標根因對映 + 實作 + 成本/風險 + 成功準則 + 文獻）

### 方向 1：修計分機制（對映 RC2、RC3）——最直接、成本最低
**1a. 音素對齊局部殘差（phoneme-aligned local residual）**
- 機制：把 query 詞音素序列對齊到窗口幀（§12.3 的 ms_per_phoneme 时长估計已存在），找出 w/w′ 差異音素對應的幀；殘差改為「逐音素段計算 + 對差別音素段.focus（max 或 learned attention pooling）」，而非整窗平均。
- 對映：RC2（稀釋）。把訊號濃縮到判别音素區。
- 實作：`losses.py` 加 phoneme-aligned residual（需 phoneme→frame 對齊 + 差別音素位置）；`score()` 着個 pooling。
- 成本：低-中。風險：時長對齊 jitter（對齊不準→局部殘差噪）。
- 成功準則：ed-1/ed-2 present-vs-nearmiss AUC > 0.60。
- 文獻：biasing 的 phoneme-level verification；proposal §4.2 窗口遮罩。

**1b. 判別式驗證頭（discriminative head，取代殘差差計分）**
- 機制：訓練一個頭 `h(z_W, e_h, e_h_nm) → P(w 在場)`，輸入 pooled z_W（或音素對齊表徵）+ e_h + e_h_nm + 交互項（e_h−e_h_nm、cos），用 BCE 直接學 present vs nearmiss 決策邊界。
- 對映：RC2（殘差差沒放大訊號）——頭直接從表徵學決策、不走粗殘差。
- 實作：`VerifierModel` 加頭（small MLP/transformer）；要嘛與 verifier loss 联合訓練（加判別損失項）、要嘛在凍結表徵上另訓頭。
- 成本：中。風險：若 z_W 根本沒訊號（D1 弱），頭也变不出來（garbage in）；但頭 + e_h/e_h_nm 交互可能榨出比殘差更多。
- 成功準則：頭 AUC > 殘差差 AUC；目標 > 0.60。
- 文獻：這才是 proposal 核心「learned verifier」的完整形態——殘差只是一種特徵，頭能用更多。

**1c. 把 CED 對比接上計分（修復脱鉤）**
- 機制：CED 已訓練 `ced_proj(pred_pos)` 靠近 e_h_pos / 推開 e_h_nm。把 Mode B 計分改用對比表徵：`s_contrast = cos(ced_proj(pred_pos), e_h_pos) − cos(ced_proj(pred_pos), e_h_nm)`，或把 CED separation 加進計分。讓 CED 學到的 Separation 直接成為分數。
- 對映：RC2 + CED 脱鉤。
- 實作：改計分用 ced_proj 相似度；以 lam_c > 0 重訓 + 評對比計分。
- 成本：低-中。風險：對比 Separation 與 presence 的相關性需驗證。
- 成功準則：CED + 對比計分 AUC > 殘差差 AUC。
- 文獻：**PARCO（arXiv 2509.04357，CED/contrastive entity disambiguation）**——把 proposal 既有的 CED（improvement 1）正確接上計分。

**1d. 逐音素殘差 + max/min pooling**（1a 變體，可合併）：逐音素段殘差、max pooling（最判别音素）。

### 方向 2：修 encoder 細粒度（對映 RC1）
**2a. 更高解析度 encoder**：patch_frames=1（frame-level、不平均）或 d_model 192→384 / 更多層。保留音素時序細節。成本中（重訓 encoder+verifier）；風險：可能傷模糊性保留 / Mode A；proposal 上限 ~57M 內。成功：D1 probe + Mode B AUC 提升。

**2b. 判別微調 encoder（discriminative fine-tune）**：軟接地預訓後，用近錯詞判別任務 + 判別損失微調（sharpen z_W）。對映 R1「插入資料微調」緩衝。成本中；風險：可能破壞模糊性保留 / 過擬合 / 傷 Mode A——需小 LR + 正則 + RQ3 消融。成功：D1 probe + Mode B 提升且不傷 Mode A。

**2c. 音素感知前端/特徵**：concat 一個音素motivated 特徵（phone posterior、formant track、音素邊界特徵）到encoder 輸入或表徵。成本中-高；風險：phone recognizer 自身誤差。

**2d. 兩階段：軟接地預訓 + 判別微調**：stage1 保留模糊（已做）、stage2 小 LR 判別微調 + anchor 仍開（平衡）。對映 RQ3（JEPA vs 對比）的混合路線。成功：Mode B 提升 + anchor entropy/Mode A 保留。

### 方向 3：借 base ASR 判別力（務實、leverage 凍結強模型）
**3a. CTC/token posterior 比對**：凍結 base ASR（Whisper-large-v3 / Parakeet）跑 gate 音訊，對 w vs w′ 比較 ASR 的 token/CTC 路徑 posterior 似然。base ASR 被訓練來判別相似詞（它的強項），補 JEPA encoder 之缺。Mode A 殘差閘 presence、ASR posterior 分辨近錯詞。成本中（ASR inference pipeline、E2E 基建已有）；風險：ASR 可能也分不清 ed-1 全等詞、延遲。成功：ASR-posterior 判別 AUC > Mode B 殘差；hybrid（Mode A 閘 + ASR posterior）贏 CAR。文獻：AFG-Bias/CAR 聲學比對但 token/phone 級；proposal §4.3 base-ASR 整合。

**3b. Phone recognizer 對齊**：phone-level recognizer（或 CTC 幀後驗）對齊 w/w′ 音素序列、比對齊似然。成本中-高。

### 方向 4：重構任務（誠實面對聲學边界）——v1.5 pivot 的深化
**4a. Mode A + LM/上下文消歧**：Mode A（presence 殘差）閘「聲學上可能出現的詞」；對聲學等價的 w/w′，交給語言上下文（base ASR 的 LM prior / contextual LM score）決定「哪個候選語言上正確」。这就是 proposal「聲學模糊、語言消歧」哲學的落地。成本低（Mode A 已有、加 LM prior）；成功：端到端 B-WER 改善 + false-accept 可控（RQ2）。文獻：NAM+/shallow fusion（LM prior）、proposal §4.3。

**4b. 重定義近錯詞難度 / 真實負例**：gate 的 ed-1/ed-2 可能不真實地難（聲學全等）。用真實挖礦（base ASR 實際混淆）重定義負例分布——真實 false-accept 未必是 ed-1 同音詞。成本低-中。

### 方向 5：降噪聲（對映 RC3）
**5a. 多對齊/jitter 平均**：殘差/計分對多個窗口對齊（jitter ±）平均降變異。**5b. 重審正規化**：控制窗 z-score 可能放大噪聲（小 σ_ctrl），改更穩健正規化。**5c. 集成/校準**：結合多訊號（殘差、音素對齊、ASR posterior）+ 校準。成本低；邊際收益。

---

## 4. 建議優先執行 plan

**Phase 1（機制修復——最可能產出正面 Mode B、成本最低、對映 RC2）**
1. **1c（CED 接上計分）**：成本最低、直接修脱鉤、文獻紮實（PARCO）。实验：CED + 對比計分 vs 殘差計分 AUC。
2. **1a（音素對齊殘差）**：成本低-中、對映稀釋問題。实验：音素對齊殘差 vs 整窗殘差 AUC。
3. **1b（判別式驗證頭）**：成本中、最直接的機制修復。实验：頭 vs 殘差 AUC。
→ 這三者可并行 prototype（共享 gate scoring 基建）。任一让 present-vs-nearmiss AUC > 0.60 即為正面信號。

**Phase 2（表徵修復——對映 RC1，成本中）**
4. **2b（判別微調）**：实验：微調前後 D1 probe + Mode B AUC；RQ3 消融（軟接地 vs 判別微調）。
5. **2a（更高解析度）**：实验：patch_frames=1 / d_model 384 的 D1 probe + Mode B。

**Phase 3（務實強基線）**
6. **3a（base ASR CTC posterior）**：实验：ASR-posterior 判別 AUC + hybrid（Mode A 閘 + ASR posterior）vs CAR。

**Phase 4（誠實 pivot，並行）**
7. **4a（Mode A + LM 消歧）**：v1.5 已定位；develop 端到端 + LM 消歧、報 RQ2。

**統計 rigor（沿用 proposal §6.5）**：每 config ≥3 seeds、報 mean±std + paired bootstrap 95% CI、AUC 報 bootstrap CI；所有比較統一 harness（§6.6.5 條件對齊）。

---

## 5. 誠實边界（論文必須白紙黑字）

1. **真正聲學全等的 ed-1 同音詞，任何聲學驗證器都分不開**（資訊論上 Ambiguous）——方向 1/2/3 能榨出「存在的聲學訊號」（ed-2+、部分 ed-1），但無法resolve 全等；全等cases 必須靠語言上下文（方向 4a）。這是 Mode B 的根本边界、不是工程可解。
2. **encoder 表徵是硬限制**：學習曲線（規模無效）+ D1（probe 弱）顯示 z_W 的细粒度判別力有上限；方向 2 能改善但代價是模糊性保留（RQ3 trade-off）。
3. **論文定位建議**：Mode B（聲學近錯詞判別）有根本限制 → 誠實列為 rigorous 負面結果（ED-sweep + 學習曲線 + probe 三重證據）；正面貢獻 = Mode A presence 偵測 + 校準門控 + 失败診斷方法論 + hybrid（LM 消歧）。這符合 ACL 對「rigorous negative result + analysis」的口味。
4. **若 Phase 1/2 任何一個讓 Mode B 显著 > 0.6**：可升格為「我們找到讓反事實差可行的計分/表徵條件」正面結果（比純負面更強）。

---

## 附：診斷重現指令
```
# D1–D4（verifier_116h checkpoint）
CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/diagnose_modeb.py \
    --checkpoint outputs/experiments/verifier_116h/checkpoint.pt
# ED-sweep（present 音訊固定、nm_word ED 1→5）
CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/python experiments/diagnose_modeb_edsweep.py \
    --checkpoint outputs/experiments/verifier_116h/checkpoint.pt
```
結果 JSON：`outputs/experiments/diagnose_modeb/diagnose_modeb_results.json`、`diagnose_modeb_edsweep.json`。

---

## 6. Phase-1 快速驗證結果（2026-12-22，單 seed 20261221、4000 steps、GPU1）

**實作**（全部 config-gated、預設关闭、baseline 不變；235 個 unit+integration+system 測試通過）：
- **P1a 負例資料修復**：`build_training_batches(include_negatives=True)` 納入 578 個 absent-type 負例（presence_label=0）；負例無紀錄 span → `sample_negative_span_s` 以「均勻隨機起始幀 + 音素時長窗」 constructing（seed 決定）；margin loss 改為 label-aware（負例推往 s ≤ −margin）。
- **P1b 判別式頭**：`config.disc_head` + `lam_disc`，MLP([z_W_pooled, e_h_pos, e_h_nm, e_h_pos−e_h_nm]) → presence logit，BCE 訓練。
- **P2 音素對齊殘差**：`config.residual_mode="phoneme_max"`，`phoneme_aligned_residual` 逐音素段 (1−cos) max-pooling。
- **P3 CED 接上計分**：score() 輸出 `s_contrast = cos(ced_proj(pred), e_h_pos) − cos(ced_proj(pred), e_h_nm)`（診斷輸出）。

**結果**（gate 1800；p-vs-nm = present(600) vs nearmiss(600)；[] = 2000× bootstrap 95% CI）：

| Run | s p-vs-rest | s p-vs-nm | disc p-vs-rest | disc p-vs-nm | s_contrast p-vs-nm |
|---|---|---|---|---|---|
| baseline（預設） | 0.5274 | 0.5228 [0.491, 0.554] | — | — | 0.5035 |
| +負例+判別頭 | 0.5462 | 0.5354 [0.504, 0.566] | 0.7440 [0.722, 0.766] | 0.4967 [0.464, 0.530] | 0.4903 |
| +負例+判別頭+CED(λ=1) | 0.5604 | 0.5425 [0.513, 0.574] | 0.7427 | 0.4944 | 0.4944 |
| 僅 phoneme_max | 0.5066 | 0.5200 | — | — | 0.5092 |
| 全 stack + phoneme_max | 0.5418 | 0.5338 | 0.7438 | 0.4955 | 0.4903 |

**誠實結論**：Mode B（present-vs-nearmiss）**沒有實質改善**。
1. 判別頭在 present-vs-absent 上強（0.744，Mode A 領域），但 present-vs-nearmiss 完全 chance（0.494–0.497，CI 含 0.5）。訓練負例是真 absent（無 w′ 音訊），頭從未見過「相似詞在場」的負例；且 z_W 對 ed-1/2 本來就無判别信號（RC1/D1）——頭也榨不出來。
2. s 的小幅提升（p-vs-nm +0.013、p-vs-rest +0.019；+CED +0.020/+0.033）落在歷史 seed 噪音範圍內（0.496–0.540，見 §1 verifier_116h/9h 各 seed），單 seed、CI 重疊 → **不顯著**，需多 seed 確認。
3. P2 phoneme_max 無幫助（0.520 vs baseline 0.523；全 stack 0.534 vs 0.535）：稀釋不是唯一瓶頸，信号本身不在 z_W 裡。
4. P3 s_contrast 全 chance（0.490–0.499），即使 l_ced 收斂（0.73→0.03）：CED 在 ced_proj 空間制造的 separation 與 presence 不相關。
→ **§5 誠實边界維持**：聲學近全等的 ed-1/2 近錯詞，三種獨立機制修復（ learned head / phoneme pooling / CED 對比計分）皆失敗，負結果進一步加固；v1.5 pivot（Mode A + LM 消歧）仍是正確路線。

**重現**（server ~/PreVer-Bias，GPU1）：
```
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 .venv-gpu/bin/python experiments/train_verifier_exp.py \
    --steps 4000 --seed 20261221 [--include-negatives] [--disc-head] [--lam-c 1.0] [--residual-mode phoneme_max] \
    --output-dir outputs/experiments/verifier_p1_*
```
結果：`outputs/experiments/verifier_p1_{baseline,improved,improved_ced,phoneme,phoneme_full}/gate2_results.json`（`modeb` 欄含全部 AUC）。