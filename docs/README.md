# docs/ 索引

> **Last updated**: 2026-12-22（docs 清理：旧方向 plan 归檔至 `archive/`；现行文件留顶层）

## 现行文件（顶层）

| 文件 | 说明 |
|------|------|
| `proposal.md` | **论文提案（v2.1）** — JEPA 校準式预测验证 × SOTA biasing，解 precision/false-accept；含完整实验设计（§6）+ scaling laws（§6.7） |
| `V2_FULL_EXPERIMENT_PROGRAM.md` | **完整实验计划（master）** — WS1–WS6：核心 / 多 SOTA 同基准（3 层可比性）/ bilingual EN+简中 / scaling laws 小→大 1k hr / 完整 suite / tables-figures；checkbox |
| `V2_PRECISION_PLAN.md` | **核心实验 plan** — Phase 0–6：SOTA 骨架 + JEPA 校准闸 + precision/false-accept 评测；checkbox |
| `RESEARCH_DIRECTION_SURVEY.md` | **方向 survey** — 5 路线分类、领域 gap（precision/false-accept gating 全 heuristic）、JEPA 适配性、重定位建议 |
| `benchmarks.md` | Benchmark / SOTA registry（参考） |
| `datasets.md` | 资料集说明（参考） |
| `architecture.md` | 系统架构（参考） |
| `config.md` | 配置说明（参考） |
| `ablations.md` | 消融设计（参考） |
| `experiment_conditions.md` | 实验条件（参考） |
| `testing.md` | 测试策略（参考） |
| `proposal_mapping.md` | proposal § ↔ 实作步骤映射（参考） |
| `roadmap.md` | Roadmap（参考） |

> 注：标「参考」的文件来自 proposal 初始 setup（2026-12-21），部分可能需随 v2.0 刷新。

## 归檔文件（`archive/`，历史记录）

> 已被 v2.0 方向（JEPA 校准闸 × SOTA precision）取代；结论已整合进 `proposal.md` v2.1 + `V2_FULL_EXPERIMENT_PROGRAM.md`。**保留作研究轨迹 + RC1 边界结果**（不删除）。

| 文件 | 历史阶段 |
|------|----------|
| `EXPERIMENT_PLAN.md` | 旧 master 实验 plan（Phase 1–6；被 `V2_FULL_EXPERIMENT_PROGRAM.md` 取代） |
| `MODEB_DIAGNOSIS_AND_IMPROVEMENTS.md` | Mode B 根因诊断（D1–D4 + ED-sweep，RC1/RC2/RC3）+ Phase 1 改进 — **RC1 边界结果出处** |
| `PHASE1_MODEB_EXPERIMENT_PLAN.md` | Mode B Phase 1 实验协议 |
| `PHASE2_PLAN.md` | Phase 2 计划 |
| `PIVOT_EXPERIMENT_PLAN.md` | pivot（v1.7）实验 plan：Mode A presence 闸 + LM 消歧 + hybrid |
| `PIVOT_E2E_PLAN.md` | pivot E2E 协议 |
| `PIVOT_LITERATURE_CONTEXT.md` | pivot 文献 context |
| `CONTEXT_DISAMBIQ_PLAN.md` | context 特征升级（v1.8）plan：真 LM 消歧 |
| `proposal.html` | 旧 HTML 渲染版 proposal（被 `proposal.md` 取代） |

## 说明

- **研究轨迹**：Mode B（死，RC1 声学近错词消歧不可行）→ pivot（Mode A presence + LM 消歧）→ context 升级（真 LM）→ **v2.0 重新锚定（JEPA 校准闸 × SOTA precision）**。各阶段结论已整合进现行文件。
- **交叉引用**：现行文件（尤其 `proposal.md` 版本注记）可能以**清理前文件名**引用归檔文件（如 `docs/MODEB_DIAGNOSIS_AND_IMPROVEMENTS.md`）；实际位置现为 `docs/archive/...`。