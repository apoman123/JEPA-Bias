# 提案 ↔ 程式碼對照（Proposal Mapping）

論文提案（[proposal.md](proposal.md) / [proposal.html](proposal.html)，v1.4/v2.4）§4（方法＋圖 1–4）/§6.5/§6.6/§6.6.5/§12 的每個實作步驟、
Gate 判據、與本 repo 的對應位置及目前狀態。

## 步驟對照

| 提案步驟 | 程式碼位置 | 狀態 |
|---|---|---|
| §12.0 Repo 骨架 | 整份 repo；`configs/`、`scripts/`、`src/prever_bias/`、`tests/` | ✅ 完成（Gate 0 smoke 可跑） |
| §12.1 語料準備 | `data/synthetic.py`（合成）、`audio/vad.py`、`audio/resample.py` | ✅ 管線完成；真實語料下載待 M1 |
| §12.1 詞表構造（不相交切分） | `data/hotwords.py: split_vocab / assert_disjoint` | ✅ 完成（頻率分層 70/10/20） |
| §12.1 TTS 插入（SNR/擾動/RIR/位置） | `data/insertion.py: InsertionPipeline / SyntheticTTSBackend` | ✅ 管線完成；真實 TTS backend 待接（介面已定） |
| §12.1 近義負例 | `data/hotwords.py: build_near_miss_pairs / phoneme_substitution_variants` | ✅ stub G2P 版完成；真 G2P 待接 |
| §12.1 false-accept 挖礦 | `data/mining.py: mine_false_accepts / audit_sample` | ✅ 管線完成（需真實 base ASR 跑量） |
| §12.2 編碼器（軟接地） | `models/encoder.py: JEPAEncoder` + `data/gmm.py` + `training/losses.py: anchor_kl_loss` | ✅ 結構完成；S-JEPA checkpoint 微調/預訓待 M2 |
| §12.3 驗證器訓練 | `models/predictor.py`、`models/text_tower.py`、`training/masking.py`、`training/train_verifier.py` | ✅ 完成（Mode A/B + 控制窗口正規化 + 分組 lr + 排程） |
| §12.4 校準與門控 | `models/calibrator.py: Isotonic/Platt/CalibratedGate` | ✅ 完成（閾值在機率空間選、目標 FPR） |
| §12.5 整合：logits fusion | `integration/logits_fusion.py` | ✅ 完成（稀疏掩陣 + Mock 驗證）；真實凍結模型接線待 M3 |
| §12.5 整合：CTC boosting | `integration/dyn_vocab.py` | ✅ 完成（span 靶向 boosting） |
| §12.6 消融/歸因/寫作 | `eval/attribution.py`、`eval/cbias_harness.py`、`docs/` | ✅ 归因工具完成；cbias 真實 fork 待 M1 |
| §6.4 評測協議 | `configs/eval_protocol.yaml` + `eval/e2e_eval.py` + `eval/verifier_eval.py` | ✅ 協議與指標完成 |
| §6.5 消融矩陣＋統計協議 | `ablations/matrix.py` / `ablations/stats.py` / `ablations/runner.py` / `configs/ablations.yaml` / `scripts/run_ablations.py` | ✅ 完成（22 specs / 239 runs；demo 管線為 plumbing，`--real` 待 M1+） |
| §6.6 Benchmarks 與 SOTA 對比 | `benchmarks/registry.py`（11 資料集 / 32 基線 / 3 tier）/ `docs/benchmarks.md` | ✅ registry＋一致性測試完成；M1 程式碼可用性驗證待做 |
| §6.6.1 資料集來源與 HF 轉換 | `data/download.py` + `scripts/download_datasets.py` + `configs/datasets.yaml` | ✅ 來源已驗證（2026-12-21：HF API/OpenSLR/GitHub）；下載/轉換管線完成，真實下載待 M1 執行 |
| §6.6.5 條件對齊硬條款 | `eval/conditions.py` + `configs/experiment_conditions.yaml` + `tests/unit/test_conditions.py` | ✅ 完成（7 個對手 profiles；CI 強制） |

## Gate 判據 ↔ 測試/腳本

| Gate | 判據（提案 §12.7） | 本 repo 的自動驗證 |
|---|---|---|
| Gate 0 | smoke test 端到端跑通；同 config 結果一致 | `scripts/run_smoke.py` + `tests/system/test_system_smoke_script.py`；determinism：`tests/integration/test_training_step.py::test_training_determinism_same_seed` |
| Gate 1 | 插入位置抽檢 ≥95%；挖礦池審計 ≥90%；詞表/發聲人不相交；cross-TTS ≥20% | `tests/integration/test_insertion_pipeline.py`（位置/SNR/中斷性）、`test_batch_building.py`、`data/mining.py: audit_sample`（人工審計工具）；真實語料規模待 M1 |
| Gate 2 | 驗證器 AUC ≥ CAR+0.03 或間隔 ≥2σ | `eval/verifier_eval.py: roc_auc / score_separation / fpr_at_tpr`（判據工具）；數值門檻需真實訓練（M2） |
| Gate 3 | RQ2 主表達標（B-WER ≥ 基線、U-WER 退化 ≤0.2、遷移一致） | `eval/cbias_harness.py: run_protocol` + `eval/e2e_eval.py`（協議Runner）；真實 base model 待 M3–M4 |
| Gate 4 | 消融齊 + RQ4 Spearman ≥0.4 或負結果記錄 | `eval/attribution.py: residual_outcome_correlation / attribution_table`；`configs/eval_protocol.yaml: seeds_per_config=3` |
| Gate 5 | 附錄 C checklist + 一鍵重現 | `docs/proposal_mapping.md`（本檔）+ `scripts/reproduce.sh` + `tests/`（三級測試全綠） |

## 提案 §12.9「坑」↔ 防線

| 坑 | 程式碼防線 |
|---|---|
| 殘差尺度漂移 | `training/masking.py: residual_normalize`（每語句 K 控制窗口 z-score；numpy 式中位數） |
| TTS 發聲人外洩 | `SyntheticTTSBackend.voice_id` + `insert_utterance` meta 記錄；hold-out 切分工具待真實 TTS（M1） |
| 窗口時長錯配 | `estimate_window_frames`（phoneme 數 × ms 區間 + jitter ±30%） |
| 挖礦池偏差 | `data/mining.py` 與合成負例 50:50 混合（`configs/verifier_base.yaml: mined_negative_mix`） |
| 校準資料外洩 | `CalibratedGate` 只在 val 上選閾值；test anti-context 嚴格隔離（評測協議層） |
| 詞表背誦 | `split_vocab` + `assert_disjoint`（Gate 1 腳本檢查）；train/val 詞表不相交已內建於 smoke 管線 |