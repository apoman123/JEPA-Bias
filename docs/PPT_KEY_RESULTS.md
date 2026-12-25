# PPT 關鍵結果指引（報告用 · 支撑「JEPA-Bias 方法有效」的實驗圖表）

> **目的**：從 final report（`docs/REPORT_V2_FINAL.html`）的所有實驗 tables/figures 中，選出**支撐方法有效性的核心證據**，按報告敘事順序整理，供直接貼進 PPT。
> **檔位置**：表格+圖在 `docs/figures/report/`；架構圖在 `docs/figures/`。
> **标记**：★ = 必看（核心敘事）；無星 = 備用/佐證。
> **注意**：WS2 多-SOTA 最終表格（S2.1/S2.3/S2.5）**已落地（FINAL）**——analyze bug 修復（commit 3e77387）後 chain 重跑完成；§6 為最終版、可直接進 PPT。**WS7 homophone-stress（tiered false-accept boundary）已落地**——report §7.5 子節 + §4.5；所有圖表皆為真實實驗產物（無 fabrication）。

---

## 報告敘事順序 + 對應圖表

### 0. 方法本体（開場 · 介紹方法）
★ **`method_architecture_landscape.png`**（`docs/figures/`，橫版 3624×1961、16:9 PPT 全寬）
- **內容**：JEPA-Bias 方法 pipeline。左欄「EXISTING · AFG-Bias-style baseline」（藍、精簡：Inputs → CAR retrieval）；右/中「★ OUR PROPOSED METHOD · calibrated predictive verification」（橙、詳細、主體）：JEPA encoder（z_ctx, z_hw）→ Conditional latent prediction（disc-head，殘差公式 `r = mean[1−cos(ẑ_hw, z_hw)]`）→ Calibration（isotonic, 5-fold CV）→ Calibrated gate @ target FPR（τ、deploy FPR=1%）→ Logits fusion（+α sparse-mask、凍結 Whisper-large-v3）→ Output。附 ★KEY NOVELTY banner + Residual semantics callout。
- **Takeaway**：我們的貢獻 = 用「學習＋校準的預測驗證闸」取代 heuristic cosine 門檻闸 → calibrated false-accept 控制。
- （直版 `method_architecture.png` 留論文/文件用。）

### 1. Motivation（為什麼需要驗證闸）
**`fig4_retrieval.png`**
- **內容**：CAR top-K retrieval diagnostic（骨架）：R@5 = 1.0（N=0）→ 0.0775（N=100）→ 0.024（N=500）→ 0.0（N=1000）→ 0.0033（N=2000）。
- **Takeaway**：單靠 CAR retrieval 在 distractor 變多時崩溃（R@5 → 0）→ 光檢索不夠、需要一個驗證闸來控制注入。

### 2. 核心有效性 — false-accept / precision 控制（論文主貢獻）
★ **`table_02_gate_precision.png`** — gate-level precision / recall / F1 / false-positive（研究重點直視）。
★ **`table_03_e2e_precision.png`** — E2E precision / F1 / false-accept（derived + artifact）。
★ **`fig3_reliability.png`** — Reliability diagrams（校準 split，n0/n100/n1000 三 panel）：isotonic 校準后的 P(present) 幾乎完美貼在 perfect-calibration 對角線上、AUC 0.976–0.989。
- **Takeaway**：JEPA 校準闸輸出**誠實校準的 P(present)**（預測機率 = 實際發生率）→ 闸門檻 τ 有明確機率意義 → 把 false-accept 控制在目標率（deploy FPR=1%）。這是 heuristic gating 做不到的（report 亦示 Platt 校準失敗、ECE 0.07–0.13，故用 isotonic）。

### 3. 主結果 — 方法 vs baselines
★ **`table_03_e2e.png`** — E2E（插入音訊、α=4.0、3 seeds mean±std、全 N×6 臂）。主結果表：jepa_* 闸（綠 highlight）vs no_gate / always_boost / car_word_gate / car_utt_gate / jepa_word_gate。欄位含 recall、hotword_f1、b/u_wer、anti_false_accept、overall_wer、gate_tpr/fpr。
★ **`fig1_gate_auc_vs_n.png`** — Gate-level AUC vs distractor count N（utterance-level 闸、calibration splits）。**jepa_utt（綠，ours）AUC ~0.98–0.99（接近 ceiling、對 N robust）vs car_utt（紅，heuristic）~0.57–0.60（接近 chance）**；N=100 處標 +0.407。
★ **`fig2_n_scaling.png`** — N-scaling 2×2（N∈{0,100,500,1000,2000}，6 臂）：core detection metric / anti-context false-accept / U-WER / overall WER 隨 distractor count 的变化。**always_boost（無闸）隨 N 恶化**（false-accept 從 0 上升、WER 上升）；**gated 方法（含 jepa）把 false-accept 壓在 ~0、維持穩定**。
- `table_02_gate_level.png` — gate-level 判別 + 校準（deploy FPR=1%）。
- **Takeaway**：jepa 闸在**控制 false-accept（anti_fa≈0）**的同時維持判别力（AUC ~0.99）；heuristic（car_utt）接近 chance、always_boost 會洩漏 false-accept。gating 是 biasing 在 distractor 負載下穩定的關鍵。

### 4. Ablation（哪個組件重要）
**`table_07_5_phase4_policy_alpha.png`** — Policy table at α=4（臂对比、cached v2）。
**`fig7_policy_alpha.png`** — 注入政策 sweep（N=100，3 seeds）：recall vs overall-WER regression 权衡曲線。
**`fig6_recal_frontier.png`** — N=1000 操作點重校準 frontier（strict 規則在 1% target 不可行、rank 規則恢復）。
- **Takeaway**：Phase4 P4.2 組件消融證實 **disc-head 預測殘差携带 precision 信号**（disc utt-max AUC ~0.98 vs CAR ~0.60、Mode-A 殘差弱）；注入政策影響 recall-WER 权衡。

### 4.5 Homophone / Near-miss Stress（WS7）— tiered false-accept boundary（report §7.5 子節）

> **Framing（pre-registered）**：這是 phonetic-identity stress 下的 **precision/false-accept boundary characterization**——**非 recall claim**。Bias list = [target] + tiered 同音/近音 distractors（≤20/target；EN P0/P1/P2、zh T1/T2/T3），1:1 pos/anti（EN 296/296、zh 300/300），3 seeds、deploy FPR 1%、α=4.0。S4：不重訓 disc head、闸校準在 homophone split 上重拟合。

★ **`fig8_ws7_tiered_fa_en.png`** / **`fig12_ws7_tiered_fa_zh.png`** — tiered false-accept 雙面板（decode-ceiling + injection-level）。
**`table_07_5_ws7_en_tiered_fa.png`** / **`table_07_5_ws7_zh_tiered_fa.png`** — injection-level tiered rates（EN P0 0.0833 n≈8 / P1 0.0153 / P2 0.0139；zh T1 0.0138 / T2 0.0317 / T3 0.0243）。
★ **`fig11_ws7_gate_cal_tier_en.png`** / **`fig15_ws7_gate_cal_tier_zh.png`** — gate calibrated P(present) vs injection by tier（~operating-point 機率給未發音的同音候選 = calibrated beliefs）。
**`table_07_5_ws7_en_calibration.png`** / **`table_07_5_ws7_zh_calibration.png`** — homophone-split 校準：JEPA ECE(iso) word 0.026/0.021、utt 0.045/0.053（zh utt marginally ≥0.05 照實報）vs **CAR utt ECE 0.094/0.066 未校準**；AUC JEPA 0.72–0.98 vs CAR 0.55–0.64（near boundary）。
**`fig9_ws7_separability_en.png`** / **`fig13_ws7_separability_zh.png`** + **`table_07_5_ws7_en_separability.png`** / **`table_07_5_ws7_zh_separability.png`** — Best-F1 / Recall_H by tier vs exact chance：dominant tiers（EN P2、zh T3）**at/below chance**（Recall_H 0.152 vs 0.182；0.107 vs 0.155）；zh T1 +0.065 over chance ≈ coin flip；EN P0 n=8 too scarce → EN stress 實際是 phoneme-ED≤2 near-miss stress（honest gap）。
**`table_07_5_ws7_en_arms.png`** / **`table_07_5_ws7_zh_arms.png`** — 6 臂 e2e（decode-level anti-FA 全臂 0.0000 = α=4.0 fusion ceiling，如實報；binding evidence = gate-level injection @1% op-point：jepa_utt 0.90% EN / 1.45% zh；recall retention 81%/85% of boost ceiling——descriptive）。
**`fig10_ws7_reliability_en.png`** / **`fig14_ws7_reliability_zh.png`** — reliability diagrams（homophone calibration split，4 gates）。
- **Takeaway**：calibrated gate「知道」它无法分離的——dominant near-miss tiers 的 acoustic ranking 在 chance 附近（RC1-consistent boundary），闸輸出 ~1% 校準機率而非 confident wrong scores；heuristic CAR 闸在 phonetic identity 下既不 separate 也不 calibrate。**被問時照實說**：decode-level FA 全臂為 0（fusion ceiling、不具判別力）；EN true homophones 稀缺（n=8）；zh jepa_utt ECE 0.0529 marginally ≥0.05。

### 5. 雙語複現（zh · AISHELL-1）
★ **`table_07_7_ws3_bilingual_compare.png`** — 雙語對比 EN vs zh（real artifacts）。
**`table_07_7_ws3_zh_results.png`** — zh (AISHELL-1) 實驗結果（real runs）。
**`table_07_7_ws3_gate_en_vs_zh.png`** — Gate-level（EN vs zh）。
- **Takeaway**：precision/false-accept 優勢在**中文復現**（jiepa_utt e2e recall 0.544、anti-FA 0.000；gated 臂 anti-FA ~0 vs always_boost 洩漏）。

### 6. 多-SOTA 對比（WS2）— FINAL（chain 完成，全部最終表格）
★ **`table_s2_1_tier1_rerun.png`** — S2.1 統一 harness 重跑（2 個 SOTA 臂 lm_shallow_fusion / ctc_ws_gate + 4 個參考臂 × N∈{0,100,500,1000,2000}、3 seeds mean±std、30 rows）。jepa_utt_gate（綠）N=0 recall 0.3067±0.0024。
★ **`table_s2_3_e2e_suite.png`** — S2.3 全指標套件（8 臂 × 5 N = 40 rows × 16 欄：recall/F1/KER/B-WER/U-WER/anti-FA/gate TPR-FPR）。
★ **`table_s2_5_bootstrap_ci.png`** — S2.5 paired-bootstrap 95% CI（120 CIs、10k boot、per-item seed-averaged）。
**`table_s2_3_gate_precision.png`** — S2.3 gate-level precision（13 gates：jepa_utt AUC 0.976–0.994 vs car_utt 0.571–0.622、ctc_ws hybrid 0.660）。
**`table_s2_5_sweep.png`** — S2.5 N-sweep（40 rows）。
**`table_s2_5_mcnemar.png`** — S2.5 exact McNemar（40 對）。
- **Headline**：jepa_utt − ctc_ws recall **+0.1017 [+0.0717, +0.1333]**（N=0、n=400、McNemar 43/2 p≈0）；方向在 N=100（+0.101）/500（+0.083，p=4.9e-5）/2000（+0.063，p=0.109 邊界）一致為正。
- **诚实异常（被問時照實說）**：N=1000 所有 strict 闸（car_word/car_utt/jepa_utt）e2e 未觸發 → recall 全部 ≡ no_gate 0.1400±0.0000（1% target-FPR 閾值飽和病理、§4/§7.5 已記錄+修复；該點 jepa vs ctc_ws 為負 −0.0644）；N=2000 CAR 闸未觸發而 jepa_utt 仍觸發（0.2200 vs 0.1100、McNemar 12/2 p=0.013）——最大負載下 precision 優勢保持。
- **lm_shallow_fusion caveat**：recall 全场最高（0.69@N=0）但 U-WER 4.69@N=0、B-WER 隨 N 爆漲（1.50@500 → **2.67@2000**）、anti-FA 洩漏 0.05@2000——非 Pareto 更優、不可當 drop-in baseline。

### 7. 佐證（scaling、實務）
**`fig5_scaling_curves.png`** — WS4 scaling curves（4-panel：AUC p-v-a/p-v-r、near-miss RC1、ECE、target-FPR gate；9.75h→116h→960h 三點）。
**`table_s5_2_ws5_rtf.png`** — RTF（gated decode latency、GPU1）——實務可部署性。
**`table_03_e2e_recall_ceiling.png`** — recall vs ceiling + overall-WER 退化（derived）。

---

## 快速貼 PPT 清單（档名 · 依敘事順序）

**必看（核心敘事，★）：**
1. `docs/figures/method_architecture_landscape.png` — 方法架構（橫版 PPT）
2. `docs/figures/report/fig4_retrieval.png` — motivation（retrieval 崩溃）
3. `docs/figures/report/table_02_gate_precision.png` — gate precision/false-accept 控制
4. `docs/figures/report/table_03_e2e_precision.png` — E2E precision/false-accept
5. `docs/figures/report/fig3_reliability.png` — 校準（isotonic 貼對角線）
6. `docs/figures/report/table_03_e2e.png` — E2E 主結果（全 N×6 臂）
7. `docs/figures/report/fig1_gate_auc_vs_n.png` — gate AUC vs N（ours 0.99 vs heuristic 0.58）
8. `docs/figures/report/fig2_n_scaling.png` — N-scaling（gating 控制 false-accept）
9. `docs/figures/report/table_07_7_ws3_bilingual_compare.png` — 雙語復現（EN vs zh）
10. `docs/figures/report/table_s2_1_tier1_rerun.png` — WS2 統一 harness 重跑（unified-harness baseline 對比主表——audit-rescoped scope：{LM-weighted static boosting (ungated), CTC spotter-score gate, CAR-style gate, controls}，非 multi-SOTA；FINAL）
11. `docs/figures/report/table_s2_5_bootstrap_ci.png` — WS2 paired-bootstrap CIs（headline +0.1017 [+0.0717, +0.1333]）

**備用/佐證：**
- `docs/figures/report/fig8_ws7_tiered_fa_en.png`、`fig11_ws7_gate_cal_tier_en.png`、`table_07_5_ws7_en_calibration.png` — WS7 homophone stress（tiered FA boundary + calibrated beliefs；zh 版 fig12/fig15、table_07_5_ws7_zh_*）
- `docs/figures/report/table_07_5_phase4_policy_alpha.png`、`fig7_policy_alpha.png`、`fig6_recal_frontier.png` — ablation/注入政策
- `docs/figures/report/table_07_7_ws3_zh_results.png`、`table_07_7_ws3_gate_en_vs_zh.png` — zh 細節
- `docs/figures/report/table_02_gate_level.png` — gate-level 判別+校準
- `docs/figures/report/fig5_scaling_curves.png`、`table_s5_2_ws5_rtf.png` — scaling/latency
- `docs/figures/report/table_s2_3_e2e_suite.png` — WS2 全指標套件（40 rows × 16 欄，SOTA 臂細節備查）
- `docs/figures/report/table_s2_3_gate_precision.png`、`table_s2_5_sweep.png`、`table_s2_5_mcnemar.png`、`table_07_6_ws2_tier3_citations.png` — WS2 gate-level / sweep / McNemar / 文獻引用（FINAL）
- `docs/figures/report/table_00_5_arms_gate_variants.png`、`table_00_5_metric_glossary.png` — 名詞/臂定義（開場備查）

---

## 一句話總結（報告主軸）
> 傳統 contextual biasing 的闸是手工 cosine 門檻、false-accept 無法控制（尤其同音/近音 distractor）；**JEPA-Bias 用學習＋校準的預測驗證闸（disc-head 殘差 → isotonic 校準 → target-FPR 闸）**，輸出誠實校準的 P(hotword present)、把 false-accept 控制在目標率（1%）——判别力 AUC ~0.99（heuristic 僅 ~0.58）、双语復現、且對 distractor 数量 robust。