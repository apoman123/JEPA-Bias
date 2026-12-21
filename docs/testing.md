# 測試文件（Testing）

## 測試分級

| 級別 | 目錄 | 標記 | 內容 | 典型耗時 |
|---|---|---|---|---|
| Unit | `tests/unit/` | `unit` | 單一函式/類別：frontend、GMM、校準器、損失、masking、詞表、挖礦、各指標、模型 shapes | ~1 s |
| Integration | `tests/integration/` | `integration` | 跨模組：插入管線、batch collation、訓練迴圈（確定性/checkpoint/錨定）、fusion、CTC boosting、harness | ~30 s |
| System | `tests/system/` | `system` | 端到端：in-process mini 管線 + `run_smoke.py` 子程序（Gate 0 契約） | ~1–3 min |

標記由 `tests/conftest.py::pytest_collection_modifyitems` 依目錄自動加上，不需要在
測試函式上decorator。

## 怎麼跑

```bash
uv sync                      # 首次：建 venv、裝 torch(CPU) + deps
uv run pytest -m unit        # 快 (~1s)，日常開發
uv run pytest -m integration # 跨模組
uv run pytest -m system      # 端到端（含 smoke 子程序）
uv run pytest                # 全部
bash scripts/run_tests.sh    # = uv run pytest（可帶參數，如 -m unit -x）
bash scripts/reproduce.sh    # 完整重現：sync -> unit -> integration -> system -> smoke
```

## 各級覆蓋重點

### Unit（105 項）
- `test_frontend.py`：mel shapes/正則、確定性、幀數換算、輸入守衛
- `test_resample_vad.py`：重取樣/速度擾斷、能量 VAD 爆音偵測、純靜音為空
- `test_gmm.py`：EM 收斂到雙 blob、後驗和為 1、集群利用率 entropy、未擬合守衛
- `test_text_tower.py`：stub G2P 確定性/反推一致性、詞表 pad 保留、編碼 padding、
  e_h 單位範數、不同詞嵌入可分
- `test_encoder_predictor.py`：encoder/predictor shapes、奇數 patch 守衛、
  **遮罩內容不影響預測**（memory mask 正確性）、padding mask 有限性
- `test_calibrator.py`：PAVA 單調、isotonic/platt 行為、**閾值在機率空間**、
  目標 FPR 達成、單類/量不足守衛
- `test_losses_masking.py`：各損失性質（零值/正值/排程端點）、窗口估計範圍、
  控制窗口不重叠、遮罩不改輸入、**殘差正規化已知解**（含偶數 K 中位數）
- `test_e2e_metrics.py`：edit distance/WER 已知解、B/U 錯誤歸因（含 insertion 歸屬
  前-token 規則）、anti-context、count-aware KER、hotword R/P/F1
- `test_verifier_eval_attribution.py`：AUC（完全可分/全 tie/反向）、FPR@TPR 構造、
  ECE 已知解、separation 符號/零變異、Spearman（單調/tie/零變異 nan）、
  歸因表四象限診斷
- `test_hotwords_mining.py`：Levenshtein、切分不相交+分層、近義編輯距離 ≤2、
  distractor 排除、挖礦 set-difference 規則、審計抽樣確定性、合成語料確定性

### Integration
- `test_insertion_pipeline.py`：backend 確定性、插入改變音頻/長度守衛、
  **SNR 命中目標 ±0.5 dB**、pos/nm 中斷性、metadata 完整、超長詞 zero-pad、
  occurrence 秒↔幀對齊
- `test_batch_building.py`：batch shapes、spans 範圍/不重叠、無 pos 守衛、
  混長守衛、自訂 spans collation、misaligned 守衛
- `test_training_step.py`：損失有限+參數移動、**同種子兩次訓練損失一致**、
  checkpoint round-trip 分數 identical、GMM 錨定損失参与、score shapes/正則化幅度
- `test_fusion_and_dynvocab.py`：Mock ASR flip/no-flip/遮陣保護/非驗證詞順序保持、
  EOS 停止、CTC collapse、span 靶向 boosting（含 blank span no-op、越界 clamp）
- `test_harness.py`：run_protocol 結構/確定性、eval_protocol.yaml 載入

### System
- `test_system_pipeline.py`：in-process 端到端（語料→插入→訓練→評分→校準→門控→
  fusion→指標），Gate 0 機制的_library 層驗證
- `test_system_smoke_script.py`：子程序跑 `scripts/run_smoke.py`，驗證 exit 0、
  `outputs/smoke_report.json` 契約（status=PASS、所有 section、checks 全綠）

## 新增測試的慣例

1. 檔名 `test_<module>.py` 放對目錄（自動獲得 marker）。
2. 數值斷言用已知解構造（構造資料讓期望值可手算），避開浮點Equal 用 `pytest.approx`。
3. 守衛路徑（ValueError/RuntimeError）也要測。
4. 涉及隨機：注入 seeded Generator 或 `set_global_seed`，不靠全域運氣。
5. 慢測試（>10 s）放 system，不要污染 unit/integration 的快速回路的。