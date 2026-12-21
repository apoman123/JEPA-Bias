# Roadmap：從 current repo 到論文實驗（M1+）

本 repo 完成的是提案 §12.0 的 Gate 0 範圍：**全部機件在合成語料上端到端轉起來、
三級測試全綠、一鍵重現**。以下是往真實實驗的路線（對應提案 §9 時間表）。

## M1（2027-01）：真實資料基建

- [ ] 語料下載與 prep：LibriSpeech（train-clean-100/360）、AISHELL-1、ST-CMDS；
      重取樣 16 kHz、VAD 分段 5–30 s、等長 collate（或實作 padding mask 支援變長）
- [ ] 真實 TTS backend：接 edge-tts（快速）或 FastSpeech2/GPT-SoVITS（可控發聲人）；
      實作 `synthesize(word)` 介面 + 3–5 個 voice_id；**發聲人 train/test 保留切分**
- [ ] 真實 G2P：espeak/ngs（英）、pypinyin（中）；近義詞生成改用真 phoneme 編輯距離；
      中文同音詞壓力集構造（提案附錄 B 五步）
- [ ] 詞表構造：Rare Words 500/5k（英，對齊 cbias）、Earnings-22 詞表、
      AISHELL-1 熱詞集（中）；`split_vocab` 带真實 freq rank
- [ ] false-accept 挖礦量產：凍結 base ASR 跑 ~500 h，目標 ≥50k occurrences（Gate 1）
- [ ] cbias toolkit fork：vendored 後替換 `eval/cbias_harness.py::run_protocol` 內部
- [ ] 變長 batch：encoder/predictor 支援 key_padding_mask 傳播（目前等長約束）
- [ ] 基線程式碼可用性驗證（`benchmarks/registry.py` 的 `pending_verification` 項：
      BR-ASR / EHRA / VISH / CopyNE / DARAG / FireRedASR / CTC-Assisted LLM repo）；
      結果回寫 registry（code 是 source of truth，tier 據實升降）
- [ ] 資料集落地：目標機器跑 `scripts/download_datasets.py --download`（子集策略：
      LibriSpeech test/dev-clean/train-clean-100、WenetSpeech DEV+TEST cuts、MUSAN 只 noise；
      resumable；`--make-vocabs` ＋ `--generate-selfbuilt` ＋ `--verify` 跟進）
- [ ] 條件待驗證清單（`configs/experiment_conditions.yaml: pending_verification`）：
      beam widths、Earnings-22 splits、SlideSpeech 語言組成、MER normalization、cbcb 級聯強度——
      逐項驗證前，受影響的比較降級 cite-only（§6.6.5）

## M2（2027-02）：編碼器 + 驗證器 v0（Gate 2 go/no-go）

- [ ] 編碼器：優先微調公開 S-JEPA checkpoint（英）；中文從頭預訓（S-JEPA 配方，
      1–10k h）或直接用錨定損失在插入資料上凍結/微調
- [ ] 驗證器訓練：真實插入資料 ≥1k h（英）/ ≥300 h（中）；`train_verifier` 已就緒，
      需要加：資料索引 dataset、val 回呼（early stopping on val FPR@95TPR）、
      checkpoint 排程、多 GPU（DDP）若需要
- [ ] **Gate 2 判據**：val 三類判別 AUC ≥ AFG-Bias CAR + 0.03，或 Mode B 間隔 ≥2σ；
      未達 → 提案 §8 R1 備案（殘差降級為輔助門控信號）
- [ ] GMM 錨定：在真實語料 log-mel 上 fit（K=64–128），確認 entropy 雙峰診斷

## M3–M4（2027-03~04）：主實驗（Gate 3）

- [ ] 整合：凍結 Whisper-large-v3 / Parakeet-CTC-0.6B；接真實 tokenizer 做
      subword 映射（`words_to_token_ids` 的真實版）；SpeechLLM logits hook
- [ ] RQ2 主表：base model × 資料集 × N 掃描；基線重現（shallow fusion、CTC-WS、
      AFG-Bias、BR-ASR、VISH、CLAS/NAM+、裸 prompt 負控）；統一 harness 用
      `comparison_plan(tiers=(1,2))` ＋ `to_markdown_table()` 報表骨架；
      pre-registration P-a/P-b 與結果一併入 ledger
- [ ] RQ3 受控消融 A1：JEPA 軟接地 vs 對比 vs hard-cluster（同架構同資料）
- [ ] 延遲量測：RTF overhead ≤1.5×（§12.5）
- [ ] **Gate 3**：B-WER ≥ strongest baseline；U-WER 退化 ≤0.2；Earnings-22 遷移一致

## M5（2027-05）：分析（Gate 4）

- [ ] 消融全矩陣：`configs/ablations.yaml` 22 specs × ≥3 seeds（239 runs，含
      A7–A18 魯棒性軸與 S1–S4 壓力測試）；統計按 §6.5.4（paired bootstrap /
      McNemar / Holm-Bonferroni）；config hash 入 ledger（`ablations/runner.py`）
- [ ] RQ4：残差 × occurrence 成敗 Spearman；幻覺率-vs-詞表規模曲線（加/不加驗證器）
- [ ] 中文同音詞壓力集實驗（對 CBCB 級联基準）
- [ ] 校準曲線 + ECE + α 敏感度（{0.5%, 1%, 2%} 三段運行點）

## M6（2027-06）：投稿（Gate 5）

- [ ] 論文寫作（語音版敘事）；附錄 C reporting checklist 逐項自檢
- [ ] ASRU 2027 投稿（截稿日查 CFP）；或壓縮時程衝 ICASSP 2028（預計 2027-09）
- [ ] 代码/詞表/管線開源（除非保密約束）
- [ ] Stretch：表徵學習敘事版投 NeurIPS 2027 / ICLR 2028

## 工程 debt（已知、刻意留白）

| 項目 | 現狀 | 影響 |
|---|---|---|
| 變長 batch | 等長約束（collate 會 raise） | M1 前真實語料需先等長分段 |
| `MaskedLatentPredictor` | 已実作但未接訓練路徑 | M2 編碼器預訓才用到 |
| DDP/多 GPU | 未実作 | M2 若需 10k h 預訓再加 |
| 串流 scoring | 未実作（提案列為 future work） | 論文 scope 外 |
| `run_protocol` 的 runner 介面 | in-memory words | M1 接真實 ASR 時換成 audio->hypothesis |
| `run_ablations.py --real` | 未実作（demo 為 plumbing only） | M1–M2 真實語料＋TTS＋GPU |
| stress spec 消費者 | S1–S4 的 `data.*` keys 尚無消費者 | M4+ 專門協議（長音頻/噪聲/熱更新/多說話人） |
| KeyASRBench 資料未公開 | interim 協議（occurrence-KER on Earnings-22＋自建集） | M1 複查作者發布狀態 |