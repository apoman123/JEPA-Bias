# 消融研究：矩陣、統計、Runner（提案 §6.5）

對應論文提案 v1.2 §6.5（Robustness-First 消融設計）。本文件是程式碼使用說明；
設計理由與完整矩陣論述見 [proposal.md](proposal.md) §6.5。

## 設計原則

1. 每個消融回答「這個設計選擇在什麼條件下會壞」，不是只報「加了更好」。
2. 每 config ≥3 seeds（Gate 4）；報 mean ± std ＋ paired bootstrap 95% CI。
3. 魯棒性軸 ＝ 提案 §12.9「坑」× survey 魯棒性缺口（P9 噪聲/遠場/長音頻、P10 詞表漂移）。
4. 矩陣是宣告性 YAML；同一個 runner 驅動今天的合成 demo 與將來的 M1+ 真實管線。

## 檔案-map

| 檔案 | 職責 |
|---|---|
| `configs/ablations.yaml` | 全矩陣：22 specs（核心 A1–A6/A15–A17、魯棒性 A7–A14/A18、壓力 S1–S4） |
| `src/prever_bias/ablations/matrix.py` | `load_matrix` / `merge_overrides`（dot-key 深合併）/ `expand_runs`（spec×level×seed）/ `sweep_spec` |
| `src/prever_bias/ablations/stats.py` | `paired_bootstrap_ci` / `mcnemar_pvalue` / `holm_bonferroni` / `mean_std` |
| `src/prever_bias/ablations/runner.py` | `run_matrix`（pipeline 注入＋聚合＋config hash 帳本）/ `config_hash` |
| `scripts/run_ablations.py` | CLI：`--dry-run` / `--demo` / `--real`（M1+） |
| `scripts/run_smoke.py::ablations_plumbing` | Gate-0 機件驗證：A7 子集 {K=2,4}×2 seeds 走真實 tiny 管線 |

## 使用方式

```bash
# 看完整(run plan)：22 specs → 239 runs（core 90 / robustness 122 / stress 27）
uv run python scripts/run_ablations.py --dry-run

# 合成 demo（CPU、確定性、無下載）：走真實 tiny 管線，寫 outputs/ablations_demo.json
uv run python scripts/run_ablations.py --demo --output outputs/ablations_demo.json

# 真實管線：M1+ 實作（需真實語料/TTS/GPU）；現在會明確報錯 exit 2
uv run python scripts/run_ablations.py --real
```

Smoke 報告也含 `ablations_plumbing` 節（`scripts/run_smoke.py` §6.5），system test
驗證其契約（n_runs=4、聚合指標有限值）。

## Override key 約定

- key 是 dot-path，深合併進 run config：`training.control_windows: 8` →
  `config["training"]["control_windows"] = 8`；path 撞上行非 dict 節會 raise。
- Gate-0 demo 管線消費：`training.*`、`gate.*`、`frontend.*`。
- 其餘（`data.*`、`model.*`、`integration.*`、`scoring.*`）由 M1+ 真實管線消費——
  key 先在 YAML  declaring 是刻意設計： experiment plan 本身就是可執行文件。
- 每個 level 的值是 starting point（以 val 校準，§12.9），不是結論。

## 統計協議（§6.5.4，開跑前寫死）

| 統計 | 工具 | 規則 |
|---|---|---|
| WER 差異 CI | `paired_bootstrap_ci` | occurrence 級 paired diffs、1000 次重取樣、percentile 95%；無 CI 不做顯著性聲明 |
| occurrence 級決策 | `mcnemar_pvalue` | b+c ≤ 60 精確二項；否则常數近似＋連續性修正 |
| 多重比較 | `holm_bonferroni` | A 矩陣家族內調整，報調整後 α |
| 重現帳本 | `config_hash` + `run_matrix` ledger | 每條結果綁 config hash＋seed＋資料版本 |

`run_matrix` 的聚合輸出：每個 (spec, level) 給 `n_seeds`、每指標 `mean/std`（跨 seeds）、
對 reference level（每 spec 第一級）的 `paired_ci_vs_reference`。pipeline_fn 契約：
回傳 `{"metrics": {name: float}, "paired_diffs": [float] | None}`。

## 與提案 §6.5 的對照

| 提案 | YAML spec | 備註 |
|---|---|---|
| A1–A6（核心） | `A1_objective` … `A6_integration` | RQ3 對決、防作弊、接地排程、資料混合、校準、整合路徑 |
| A7–A14（魯棒性） | `A7_control_windows` … `A14_gate_operating_point` | 每軸對應 §12.9 一個坑或 survey 一個缺口 |
| A15–A17（核心） | `A15_gmm_components`、`A16_scale`、`A17_near_miss_sampling` | 錨定容量、規模、Mode B 信號品質 |
| A18（seed 變異） | `A18_seed_variance` | 5 seeds 釘死 |
| S1–S4（壓力測試） | `S1_longform_drift` … `S4_multitalker_preview` | 超出矩陣的專門協議 |

## 已知限制（誠實標註）

- demo 管線的 training batches 用 base config 預建（K override 只影響 scoring 側）；
  真實管線（M1+）會 per-run 重建 batches。demo 數字是 sanity values，不是結果
  （報告標 `plumbing_only: true`）。
- `--real` 未實作：需要真實語料下載、TTS/G2P backend、GPU 訓練（docs/roadmap.md M1–M2）。
- stress specs（S1–S4）的 `data.*` keys 尚無消費者；它們是 M4+ 實驗的宣告性佔位。