"""Benchmark datasets and SOTA baseline registry (proposal §6.6).

Honesty rules encoded here (proposal §6.6.2, survey evidence 1):

- Numbers from different papers are NOT comparable (different base models /
  vocabularies / metrics). ``reported`` strings are positioning context only
  and must carry the ⚠ marker; they never enter our results tables.
- Any method we claim comparison against must be rerun under the unified
  harness (``eval/cbias_harness.py`` + ``configs/eval_protocol.yaml``).
- Tier/strategy consistency is enforced by ``validate_registry()``:
  tier 1 <-> rerun, tier 2 <-> reimplement, tier 3 <-> cite_only.

M1 task: verify code availability for tier 2/3 entries (arXiv page + GitHub +
author page) and promote/demote accordingly; update this module, not the docs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

CODE_STATUSES = ("public", "open_paper", "closed", "pending_verification")
TIER_STRATEGY = {1: "rerun", 2: "reimplement", 3: "cite_only"}


@dataclass(frozen=True)
class DatasetSpec:
    """One benchmark dataset in the unified protocol.

    Attributes:
        id: Machine key (used in configs/ablations.yaml bindings).
        name: Display name.
        lang: Language tag(s): en / zh / en+zh / zh_cs.
        role: Role in the study (main benchmark, transfer, robustness, ...).
        vocab_protocol: How the hotword list is constructed (alignment ref).
        notes: Extra protocol notes.
        url: Optional public download/link (None = verify in M1).
    """

    id: str
    name: str
    lang: str
    role: str
    vocab_protocol: str
    notes: str = ""
    url: Optional[str] = None


@dataclass(frozen=True)
class BaselineSpec:
    """One SOTA baseline entry in the comparison registry.

    Attributes:
        name: Method name.
        venue: Publication venue.
        year: Publication year (int).
        route: One of the 12 biasing routes (proposal §3 framing).
        tier: 1 rerun / 2 reimplement / 3 cite_only.
        code_status: public / open_paper / closed / pending_verification.
        url: Optional verified link (None = verify in M1; never guess).
        reported: Paper-reported numbers, positioning only, must contain ⚠.
        notes: Reimplementation strategy / caveats.
    """

    name: str
    venue: str
    year: int
    route: str
    tier: int
    code_status: str
    url: Optional[str] = None
    reported: Optional[str] = None
    notes: str = ""

    @property
    def strategy(self) -> str:
        """Comparison strategy implied by the tier (rerun/reimplement/cite_only)."""
        return TIER_STRATEGY[self.tier]


DATASETS: dict[str, DatasetSpec] = {
    d.id: d
    for d in (
        DatasetSpec(
            id="librispeech_seamless",
            name="LibriSpeech-SEAMLESS",
            lang="en",
            role="主benchmark",
            vocab_protocol="Rare Words 500/5k（對齊 cbias）",
            notes="+ test-clean/other 作一般 WER guard",
            url="https://www.openslr.org/12",
        ),
        DatasetSpec(
            id="contextual_earnings22",
            name="Contextual Earnings-22",
            lang="en",
            role="真實域迁移",
            vocab_protocol="Earnings 實體列表",
            notes="cbias 證明排名不迁移 → RQ2 迁移測試",
        ),
        DatasetSpec(
            id="aishell1",
            name="AISHELL-1（＋熱詞集）",
            lang="zh",
            role="國語主benchmark",
            vocab_protocol="對齊 AFG-Bias 500–2000 詞",
            notes="搭配 ST-CMDS",
        ),
        DatasetSpec(
            id="slidespeech",
            name="SlideSpeech",
            lang="zh_cs",
            role="語碼切換場景",
            vocab_protocol="對齊 SAP²",
            notes="與 LLM-HB/XCB 可比",
        ),
        DatasetSpec(
            id="wenespeech_subset",
            name="WenetSpeech（子集）",
            lang="zh",
            role="大詞表",
            vocab_protocol="對齊 Dyn Vocab P&A",
            notes="短語級 WER",
        ),
        DatasetSpec(
            id="keyasrbench",
            name="KeyASRBench",
            lang="en",
            role="occurrence 級 KER",
            vocab_protocol="production 短語集",
            notes="P9 协议",
        ),
        DatasetSpec(
            id="zh_homophone_stress",
            name="自建：中文同音詞压力集",
            lang="zh",
            role="同音判別",
            vocab_protocol="附錄 B 五步法",
            notes="200–500 對人工確認",
        ),
        DatasetSpec(
            id="anti_context",
            name="自建：anti-context 集",
            lang="en+zh",
            role="false accept",
            vocab_protocol="Zhao 2019 ＋ ED≤2 近義",
            notes="所有方法都必須同報",
        ),
        DatasetSpec(
            id="noise_rir_aug",
            name="自建：噪聲/RIR 增廣",
            lang="en+zh",
            role="魯棒性（S2）",
            vocab_protocol="鏡像主benchmark詞表",
            notes="噪聲語料 mix ＋ RIR 卷積",
        ),
    )
}


def _b(name, venue, year, route, tier, code_status, url=None, reported=None, notes=""):
    """Shorthand for a BaselineSpec entry."""
    return BaselineSpec(
        name=name, venue=venue, year=year, route=route, tier=tier,
        code_status=code_status, url=url, reported=reported, notes=notes,
    )


BASELINES: tuple[BaselineSpec, ...] = (
    # ---- Tier 1: rerun (public code) -------------------------------------
    _b("CTC-WS", "Interspeech 2024", 2024, "ctc_word_spotting", 1, "public",
      url="https://github.com/NVIDIA/NeMo",
      reported="分數比對壓制 false accept、免重訓 ⚠ 不可比",
      notes="NeMo 內建 CTC word-spotting；統一 harness 重跑"),
    _b("LM shallow fusion / boosting", "IS 2024-2025 (NGPU-LM/KMP/TurboBias)", 2025,
      "decoding_side_boosting", 1, "public",
      reported="NGPU-LM 消除 greedy/beam >50% 差距、overhead <7%；cbias：唯一跨模型＋跨域穩定改善 ⚠ 不可比",
      notes="NeMo 生態；M1 驗證確切 repo"),
    _b("CTC-Assisted LLM (X-LANCE)", "arXiv 2024-11", 2024, "speechllm_ctc_filter", 1, "public",
      url="https://github.com/SLAM-LLM",
      reported="LibriSpeech WER/B-WER 1.27/3.67 (clean)、2.72/8.02 (other)；2000 詞表仍穩 ⚠ 不可比",
      notes="SLAM-LLM 組織公開；M1 驗證確切 repo"),
    _b("Whisper-large-v3 (base)", "open source", 2023, "base_model", 1, "public",
      url="https://github.com/openai/whisper",
      notes="cbias 协议 base 之一"),
    _b("Parakeet-CTC-0.6B (base)", "NeMo", 2024, "base_model", 1, "public",
      url="https://github.com/NVIDIA/NeMo",
      notes="cbias 协议 base 之一"),
    _b("FireRedASR (base)", "open source", 2024, "base_model", 1, "pending_verification",
      notes="cbias 协议 base 候選；M1 驗證 repo/授權"),
    # ---- Tier 2: reimplement (open paper, sufficient spec) ----------------
    _b("AFG-Bias", "Interspeech 2026", 2026, "acoustic_fusion_gating", 2, "open_paper",
      url="https://www.isca-archive.org/interspeech_2026/wu26i.html",
      reported="FireRedASR 相對 CER -51.0%、OSUM -74.1%、AISHELL-1 F1 +5.4 ⚠ 不可比",
      notes="最直接對手；ISCA OA；CAR+gating+sparse mask spec 完整；與我們 fusion 路徑共享骨架"),
    _b("CBCB", "Interspeech 2024", 2024, "mandarin_homophone_detection", 2, "open_paper",
      url="https://www.isca-archive.org/interspeech_2024/yang24j.html",
      reported="國語 CER -31.2%、B-CER -52% ⚠ 不可比",
      notes="ISCA OA；confidence 变异係數檢測＋級聯 SF spec 明確"),
    _b("Trie deep biasing + SF", "Interspeech 2021 (Meta)", 2021, "trie_deep_biasing", 2,
      "open_paper",
      url="https://www.isca-archive.org/interspeech_2021/le21_interspeech.html",
      notes="Meta 未公開碼；ISCA OA spec；串流設計（link 来自 survey v3，M1 複驗）"),
    _b("動態詞表激活 (Dyn Vocab)", "P&A 2025", 2025, "dynamic_vocab", 2, "open_paper",
      reported="相對 WER -28.31% (LibriSpeech) / -23.49% (WenetSpeech)、短語 WER -72.04%/-75.69% ⚠ 他們的协议",
      notes="phrase-token 激活 spec；M1 確認 venue 精確出處"),
    _b("PRISM", "EMNLP 2023", 2023, "inference_time_adaptation", 2, "open_paper",
      reported="免重訓、實體錯誤 -36% ⚠ 不可比",
      notes="ACL Anthology OA；M1 確認精確 link"),
    # ---- Tier 3: cite-only (closed / pending verification) ----------------
    _b("NAM+", "ICASSP 2023", 2023, "neural_biasing", 3, "closed",
      reported="in-domain -12.6% 但 OOD +20%（域外代價）⚠ 不可比",
      notes="工業內部；引用為 OOD 對照"),
    _b("CALM", "ICASSP 2026", 2026, "neural_biasing", 3, "closed"),
    _b("GLCLAP+GRPO", "arXiv 2025-12 (Alibaba)", 2025, "retrieval", 3, "closed",
      reported="top-2 最优（top-10 反伤：Media KER 11.99→15.21）、GRPO KER 8.29、句准 72.99→85.78 ⚠ 不可比",
      notes="檢索式 SOTA 定位用"),
    _b("RLBR", "ICASSP 2026 (Microsoft)", 2026, "reinforcement_learning", 3, "closed"),
    _b("DARAG", "ACL 2025", 2025, "gec_correction", 3, "pending_verification"),
    _b("SAP²", "AAAI 2026", 2026, "long_context_pruning", 3, "closed"),
    _b("OWSM-Biasing", "Interspeech 2025", 2025, "dynamic_vocab", 3, "closed"),
    _b("DYNAC", "pending", 0, "non_autoregressive", 3, "closed",
      notes="M1 確認 venue/年"),
    _b("WCTC", "Interspeech 2025", 2025, "ctc_word_spotting", 3, "closed"),
    _b("Streaming CTC-WS", "2026", 2026, "ctc_word_spotting", 3, "closed"),
    _b("IBM common-word cues", "ICASSP 2026", 2026, "pronunciation_aware", 3, "closed"),
    _b("UGPCB", "Interspeech 2026", 2026, "pronunciation_aware", 3, "closed"),
    _b("PronCFT", "2026", 2026, "pronunciation_aware", 3, "closed"),
    _b("多發音 trie", "APSIPA 2025", 2025, "pronunciation_aware", 3, "closed"),
    _b("Gong prompt injection", "Interspeech 2024", 2024, "speechllm_prompt", 3, "closed"),
    _b("Retrieve-and-Copy", "EMNLP 2023 (Google)", 2023, "retrieval", 3, "closed"),
    _b("VISH", "arXiv 2026-10", 2026, "retrieval", 3, "pending_verification",
      reported="Best-F1 +11.7 ⚠ 不可比", notes="M1 驗證程式碼可用性，可升級 tier"),
    _b("BR-ASR", "Interspeech 2025", 2025, "retrieval", 3, "pending_verification",
      reported="2000 詞表 B-WER SOTA 2.8%/7.1%（相對改善 45%）、200K 詞表僅退化 0.3/2.9% ⚠ 不可比",
      notes="M1 驗證；ISCA archive link 待複驗"),
    _b("EHRA", "LREC-COLING 2026", 2026, "retrieval", 3, "pending_verification",
      reported="B-CER 39.16→16.96 且 O-CER 2.09→1.88 ⚠ 不可比",
      notes="M1 驗證"),
    _b("CopyNE", "ACL 2024", 2024, "copy_mechanism", 3, "pending_verification",
      notes="M1 驗證社群重實作"),
)


def comparison_plan(
    tiers: tuple[int, ...] = (1, 2),
    lang: Optional[str] = None,
) -> list[BaselineSpec]:
    """Select baselines for the unified-harness comparison plan.

    Args:
        tiers: Which tiers to include (default: rerun + reimplement).
        lang: Optional dataset language filter (informational binding; the
            registry itself is language-agnostic).

    Returns:
        Baseline specs in registry order.
    """
    del lang  # binding is resolved per-dataset in configs/eval_protocol.yaml
    return [b for b in BASELINES if b.tier in tiers]


def tier_summary() -> dict[int, int]:
    """Count baselines per tier.

    Returns:
        Mapping tier -> count (all tiers present, possibly 0).
    """
    return {t: sum(1 for b in BASELINES if b.tier == t) for t in (1, 2, 3)}


def to_markdown_table(specs: list[BaselineSpec], title: str = "Baselines") -> str:
    """Render baseline specs as a markdown table (reporting skeleton).

    Args:
        specs: Baseline specs to render.
        title: Table title line.

    Returns:
        Markdown string; empty specs render a placeholder row.
    """
    lines = [
        f"### {title}",
        "",
        "| Method | Venue | Year | Route | Tier | Code | Reported (⚠ not comparable) |",
        "|---|---|---|---|---|---|---|",
    ]
    if not specs:
        lines.append("| _(empty)_ | | | | | | |")
    for b in specs:
        reported = (b.reported or "—").replace("|", "\\|")
        lines.append(
            f"| {b.name} | {b.venue} | {b.year or '—'} | {b.route} | {b.tier} "
            f"| {b.code_status} | {reported} |"
        )
    return "\n".join(lines)


def validate_registry() -> list[str]:
    """Check registry self-consistency (run in unit tests + CI).

    Returns:
        List of problem strings; empty list means the registry is consistent.
    """
    problems: list[str] = []
    names = [b.name for b in BASELINES]
    if len(set(names)) != len(names):
        problems.append(f"duplicate baseline names: {names}")
    for b in BASELINES:
        if b.tier not in TIER_STRATEGY:
            problems.append(f"{b.name}: bad tier {b.tier}")
            continue
        if b.code_status not in CODE_STATUSES:
            problems.append(f"{b.name}: bad code_status {b.code_status!r}")
        if b.reported is not None and "⚠" not in b.reported:
            problems.append(f"{b.name}: reported numbers must carry the ⚠ marker")
        if b.url is not None and not b.url.startswith("http"):
            problems.append(f"{b.name}: url must start with http: {b.url!r}")
        if b.tier == 1 and b.code_status not in ("public", "pending_verification"):
            problems.append(f"{b.name}: tier 1 requires public code")
        if b.tier == 2 and b.code_status == "closed":
            problems.append(f"{b.name}: tier 2 requires an open paper to reimplement from")
    for d in DATASETS.values():
        if not d.lang or not d.role:
            problems.append(f"dataset {d.id}: missing lang/role")
        if d.url is not None and not d.url.startswith("http"):
            problems.append(f"dataset {d.id}: bad url {d.url!r}")
    return problems