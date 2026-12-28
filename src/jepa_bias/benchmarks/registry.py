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

from jepa_bias.data.download import SPECIAL_BASELINE_TOKENS, STATUSES

CODE_STATUSES = ("public", "open_paper", "closed", "pending_verification")
TIER_STRATEGY = {1: "rerun", 2: "reimplement", 3: "cite_only"}


@dataclass(frozen=True)
class DatasetSpec:
    """One benchmark dataset in the unified protocol.

    Attributes:
        id: Machine key (matches configs/datasets.yaml + eval_protocol.yaml).
        name: Display name.
        lang: Language tag(s): en / zh / en+zh / multi / zh_cs.
        role: Role in the study (main benchmark, transfer, robustness, ...).
        vocab_protocol: How the hotword list is constructed (alignment ref).
        notes: Extra protocol notes.
        url: Optional public download/link (None = verify in M1).
        hf_id: HuggingFace dataset id (None when not HF-hosted).
        official_url: Official source page (OpenSLR/GitHub/arXiv).
        size_gb: Verified full-repo size in GB (None = measure at download).
        size_verified: True when size_gb was measured via HF API (2026-12-21).
        baselines_using: Registry baseline names (+ special tokens) using it.
        status: downloadable / selfbuilt / pending_release.
    """

    id: str
    name: str
    lang: str
    role: str
    vocab_protocol: str
    notes: str = ""
    url: Optional[str] = None
    hf_id: Optional[str] = None
    official_url: Optional[str] = None
    size_gb: Optional[float] = None
    size_verified: bool = False
    baselines_using: tuple[str, ...] = ()
    status: str = "downloadable"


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
            id="librispeech_rare5k",
            name="LibriSpeech + Rare5k bias vocab (cbias protocol)",
            lang="en",
            role="主benchmark",
            vocab_protocol="Rare5k：去掉訓練集最常見 5000 詞後的低頻詞（Pundak 2018 / Han 2022 譜系，對齊 cbias）",
            notes="＋ test-clean/other 作一般 WER guard；survey 未見 SEAMLESS 之名，2026-12-21 正名",
            url="https://www.openslr.org/12",
            hf_id="openslr/librispeech_asr",
            official_url="https://www.openslr.org/12",
            size_gb=123.68,
            size_verified=True,
            baselines_using=("cbias-unified-eval", "動態詞表激活 (Dyn Vocab)", "SAP²", "CTC-WS"),
            status="downloadable",
        ),
        DatasetSpec(
            id="contextual_earnings22",
            name="Contextual Earnings-22",
            lang="en",
            role="真實域遷移",
            vocab_protocol="Earnings 實體列表（轉寫中專有名詞候選）",
            notes="cbias 證明排名在此不遷移 → RQ2 遷移測試；119 h、125 mp3（GitHub LFS）",
            url="https://github.com/revdotcom/speech-datasets/tree/main/earnings22",
            hf_id="revdotcom/earnings22",
            official_url="https://github.com/revdotcom/speech-datasets/tree/main/earnings22",
            baselines_using=("cbias-unified-eval",),
            status="downloadable",
        ),
        DatasetSpec(
            id="aishell1",
            name="AISHELL-1（＋熱詞集）",
            lang="zh",
            role="國語主benchmark",
            vocab_protocol="對齊 AFG-Bias 500–2000 詞",
            notes="搭配 ST-CMDS；簡體轉寫；400 說話人、安靜室內、16 kHz",
            url="https://www.openslr.org/33/",
            hf_id="AISHELL/AISHELL-1",
            official_url="https://www.openslr.org/33/",
            size_gb=3.72,
            size_verified=True,
            baselines_using=("AFG-Bias", "CBCB", "CopyNE", "LLM-HB"),
            status="downloadable",
        ),
        DatasetSpec(
            id="st_cmds",
            name="ST-CMDS (Free ST Chinese Mandarin Corpus)",
            lang="zh",
            role="國語次要benchmark",
            vocab_protocol="國語熱詞表（對齊 CopyNE）",
            notes="Surfingtech；855 說話人、102600 句；約 100–110 h（文獻）",
            url="https://www.openslr.org/38/",
            official_url="https://www.openslr.org/38/",
            baselines_using=("CopyNE",),
            status="downloadable",
        ),
        DatasetSpec(
            id="wenespeech_subset",
            name="WenetSpeech（DEV+TEST cuts 子集）",
            lang="zh",
            role="大詞表",
            vocab_protocol="短語級 bias 列表（對齊 Dyn Vocab, Lin et al. IS 2025）",
            notes="只下載 DEV+TEST cuts——絕不碰全庫 354 GB",
            url="https://www.openslr.org/121/",
            hf_id="wenet-e2e/wenetspeech",
            official_url="https://www.openslr.org/121/",
            size_gb=354.10,
            size_verified=True,
            baselines_using=("動態詞表激活 (Dyn Vocab)",),
            status="downloadable",
        ),
        DatasetSpec(
            id="slidespeech",
            name="SlideSpeech (slide-enriched speech)",
            lang="en",
            role="長上下文簡報場景（次要）",
            vocab_protocol="簡報關鍵字列表（對齊 SAP²）",
            notes="OpenSLR SLR144 描述為英文；SAP²/LLM-HB 用法暗示可能含 zh/CS——M1 複驗；只抓音頻 tar、跳過影片",
            url="https://www.openslr.org/144/",
            official_url="https://www.openslr.org/144/",
            baselines_using=("SAP²", "LLM-HB"),
            status="downloadable",
        ),
        DatasetSpec(
            id="keyasrbench",
            name="KeyASRBench (occurrence-level KER)",
            lang="en",
            role="occurrence 級 KER 協議",
            vocab_protocol="凍結整短語 production 標註",
            notes="資料未公開（2026-12-21 驗證，arXiv 2611.10852）；interim：occurrence-KER 協議先在 Earnings-22＋自建集實作",
            url="https://arxiv.org/abs/2611.10852",
            official_url="https://arxiv.org/abs/2611.10852",
            baselines_using=(),
            status="pending_release",
        ),
        DatasetSpec(
            id="musan_noise",
            name="MUSAN（僅 noise 子集）",
            lang="multi",
            role="魯棒性支援（S2）",
            vocab_protocol="（支援語料，無詞表）",
            notes="全庫含音樂/語音/噪聲；S2 只用 noise 子集；未下載時用 data/download.py 合成噪聲 fallback",
            url="https://www.openslr.org/17/",
            official_url="https://www.openslr.org/17/",
            baselines_using=(),
            status="downloadable",
        ),
        DatasetSpec(
            id="zh_homophone_stress",
            name="自建：中文同音詞壓力集",
            lang="zh",
            role="同音判別",
            vocab_protocol="附錄 B 五步法",
            notes="200–500 對人工確認；簡體字池（pypinyin，無時用自帶 fallback 表）",
            baselines_using=(),
            status="selfbuilt",
        ),
        DatasetSpec(
            id="anti_context",
            name="自建：anti-context 集",
            lang="en+zh",
            role="false accept",
            vocab_protocol="Zhao 2019 ＋ ED≤2 近義",
            notes="所有方法都必須同報",
            baselines_using=(),
            status="selfbuilt",
        ),
        DatasetSpec(
            id="noise_rir_aug",
            name="自建：噪聲/RIR 增廣資產",
            lang="en+zh",
            role="魯棒性（S2）",
            vocab_protocol="鏡像主benchmark詞表",
            notes="確定性合成噪聲＋合成 RIR（seeded）；混合由插入管線施加（M1+）",
            baselines_using=(),
            status="selfbuilt",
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
    # NOTE: X-LANCE below was demoted to tier=3 (cite-only, 2026-12-28);
    # it is listed here only for historical ordering -- do not treat its
    # position in this section as Tier-1 status.
    _b("CTC-WS", "Interspeech 2024", 2024, "ctc_word_spotting", 1, "public",
      url="https://github.com/NVIDIA/NeMo",
      reported="分數比對壓制 false accept、免重訓 ⚠ 不可比",
      notes="NeMo 內建 CTC word-spotting；統一 harness 重跑"),
    _b("LM shallow fusion / boosting", "IS 2024-2025 (NGPU-LM/KMP/TurboBias)", 2025,
      "decoding_side_boosting", 1, "public",
      reported="NGPU-LM 消除 greedy/beam >50% 差距、overhead <7%；cbias：唯一跨模型＋跨域穩定改善 ⚠ 不可比",
      notes="NeMo 生態；M1 驗證確切 repo"),
    _b("CTC-Assisted LLM (X-LANCE)", "SLT 2024 (arXiv 2411.06437)", 2024,
      "speechllm_ctc_filter", 3, "public",
      url="https://github.com/X-LANCE/SLAM-LLM/tree/main/examples/contextual_asr",
      reported="LibriSpeech WER/B-WER 1.27/3.67 (clean)、2.72/8.02 (other)；2000 詞表仍穩 ⚠ 不可比",
      notes="C2.5 decision (2026-12-28): Tier-1 rerun promise DEMOTED to Tier-3 "
            "cite-only — faithful rerun infeasible under the frozen-backbone clause: the "
            "recipe is a TRAINED stack (CTC-finetuned WavLM-Large encoder + projector + "
            "Vicuna-7B; Yang/Ma/Gao/Zhang/Chen, \"CTC-Assisted LLM-Based Contextual ASR\", "
            "Proc. IEEE SLT 2024, doi:10.1109/slt61566.2024.10832154, arXiv:2411.06437). "
            "Code verified public (MIT; X-LANCE/SLAM-LLM examples/contextual_asr, recipe "
            "supported since 2024-11) — old url github.com/SLAM-LLM corrected. Mechanism "
            "(coarse CTC Viterbi pass → 2-gram index → edit-distance filter → prompt "
            "inject) is covered in-harness by the CTC-evidence gate family (ctc_ws_gate "
            "score gating + dvpa_conf_gate §2.3 activation + C2.3 first-pass variants); a "
            "frozen-backbone adapted filtering arm (off-the-shelf CTC spotter + "
            "edit-distance filter + standard injection path) stays a documented feasible "
            "extension (docs/WSB_PLAN_REMAINING_NOTES.md §C2.5). Their bias-list protocol "
            "= the Le-2021 rare+distractor family (N={100..2000})."),
    _b("Whisper-large-v3 (base)", "open source", 2023, "base_model", 1, "public",
      url="https://github.com/openai/whisper",
      notes="cbias 協议 base 之一"),
    _b("Parakeet-CTC-0.6B (base)", "NeMo", 2024, "base_model", 1, "public",
      url="https://github.com/NVIDIA/NeMo",
      notes="cbias 協议 base 之一"),
    _b("FireRedASR (base)", "open source", 2024, "base_model", 1, "pending_verification",
      notes="cbias 協议 base 候選；M1 驗證 repo/授權"),
    # ---- Tier 2: reimplement (open paper, sufficient spec) ----------------
    _b("AFG-Bias", "Interspeech 2026", 2026, "acoustic_fusion_gating", 2, "open_paper",
      url="https://www.isca-archive.org/interspeech_2026/wu26i.html",
      reported="FireRedASR 相對 CER -51.0%、OSUM -74.1%、AISHELL-1 F1 +5.4 ⚠ 不可比",
      notes="最直接對手；ISCA OA；CAR+gating+sparse mask spec 完整；與我們 fusion 路徑共享骨架"),
    _b("CBCB", "Interspeech 2024", 2024, "mandarin_homophone_detection", 2, "open_paper",
      url="https://www.isca-archive.org/interspeech_2024/yang24j.html",
      reported="國語 CER -31.2%、B-CER -52% ⚠ 不可比",
      notes="ISCA OA；confidence 變異係數檢測＋級聯 SF spec 明確。忠實複現已落地"
            "（2026-12-26）：experiments/cbcb_arms.py + run_cbcb_zh.py（ZH track，"
            "FireRedASR-LLM-L/AISHELL-1）；演算法 1/Eq.1/4/5/§4.2 超參逐项對紙本；"
            "syllable bias model 未重現（Table 4 ablation 界定其貢獻 ~5% rel B-CER）；"
            "EN 不適用（國語特定，WS7：EN 真同音詞稀少 0-3/word）"),
    _b("Trie deep biasing + SF", "Interspeech 2021 (Meta)", 2021, "trie_deep_biasing", 2,
      "open_paper",
      url="https://www.isca-archive.org/interspeech_2021/le21_interspeech.html",
      notes="C2.5 code-note fix (2026-12-28, verified): old note 'Meta 未公開碼' "
            "INACCURATE — facebookresearch/fbai-speech (MIT; repo now ARCHIVED, default "
            "branch main; the paper's footnote-1 'master' path redirects) contains "
            "is21_deep_bias: evaluation-protocol assets ONLY (words/all_rare_words.txt "
            "1.8MB rare-word vocab; ref/ per-utterance bias lists with N={100,500,1000,"
            "2000} distractors from the 209.2K rare vocab — Wenet PR 1982 reuses these "
            "lists), NOT a runnable implementation (the deep-biasing module f_bias trains "
            "jointly with their internal Conformer-streaming RNN-T, unreleased). "
            "Attribution: Le/Jain/Keren/Kim/Shi/Mahadeokar/Chan/Shangguan/Fuegen/"
            "Kalinli/Saraf/Seltzer, Interspeech 2021, arXiv:2104.02194, "
            "doi:10.21437/interspeech.2021-1566. Frozen-backbone analog = C2.2 "
            "prefix-trie-constrained boosting (audit §2.1(d)/§2.5: one implementation "
            "serves both fixes); the trained deep-biasing half is out of frozen-backbone "
            "scope — documented deviation."),
    _b("動態詞表激活 (Dyn Vocab)", "Interspeech 2025", 2025, "dynamic_vocab", 2, "open_paper",
      url="https://www.isca-archive.org/interspeech_2025/lin25g_interspeech.html",
      reported="相對 WER -28.31% (LibriSpeech) / -23.49% (WenetSpeech)、短語 WER -72.04%/-75.69% ⚠ 他們的協議（與摘要逐字吻合；§1 內文作 28.26%/71.16%，以摘要/表2為準）",
      notes="M1 venue 已確認 (2026-12-26)：Lin/Huang/Ren/Yang/Xie, \"Contextualized Automatic "
            "Speech Recognition with Dynamic Vocabulary Prediction and Activation\", Proc. "
            "Interspeech 2025, pp. 3174-3178, doi:10.21437/Interspeech.2025-1785（ISCA lin25g；"
            "arXiv:2505.23077）。Attribution RE-VERIFIED 2026-12-28 (C2.5, task-7 coordination): "
            "arXiv:2505.23077 metadata matches the citation block (Lin/Huang/Ren/Yang/Xie ✓; "
            "docs/DVPA_ARM_NOTES.md numbers match the abstract verbatim)。統一 harness 臂 "
            "dvpa_conf_gate 實作 §2.3 confidence-activated decoding（EN track；frozen-backbone "
            "適配——§2.1-2.2 trained bias module 不可在凍結骨幹下重現，偏差 D1-D3 + "
            "unnumbered actuation deviation 見 "
            "src/jepa_bias/integration/dyn_vocab.py + docs/DVPA_ARM_NOTES.md"
            "（dyn_vocab.py 只編號 D1-D3，actuation deviation 未編號）。"
            "B1.2 (AED)  coordination: "
            "dyn_vocab.py 的 span-boost 路徑是 JEPA-Bias 自己的 CTC/AED injection 路徑"
            "（proposal §4.3 path b），非 DVPA paper 机制——DVPA attribution 只涵蓋 §2.3 "
            "activation 臂；AED wiring 文件必須維持此區分。ZH track 阻塞於中文 CTC "
            "posteriors 資產（FireRedASR-LLM/Whisper 無 CTC head）"),
    _b("PRISM", "EMNLP 2023", 2023, "inference_time_adaptation", 2, "open_paper",
      url="https://aclanthology.org/2023.emnlp-main.916/",
      reported="免重訓、實體錯誤最多相對 -36%（RNN-T track；Whisper track ≤19.3%）⚠ 不可比",
      notes="M1 已驗證 (2026-12-26)：Mittal et al., EMNLP 2023 main pp.14820-14835, "
            "DOI 10.18653/v1/2023.emnlp-main.916；GitHub AshishMittal/PRISM 僅含 "
            "Entity-Rich 資料集（無實作碼）。可行性評估：docs/PRISM_FEASIBILITY_VERDICT.md"
            " — EN 需自建 beam search（演算法 1 的 s/s_θ backoff 無法經 LogitsProcessor"
            "表達）且 large-v3 1280-d 門檻值不相容；ZH FireRedASR-LLM 無 cross-attention"
            " decoder states → 按表不忠實。維持 cite-only；tier 降級與否留給 parent 決定。"),
    # ---- Tier 3: cite-only (closed / pending verification) ----------------
    _b("NAM+", "ICASSP 2023", 2023, "neural_biasing", 3, "closed",
      reported="in-domain -12.6% 但 OOD +20%（域外代價）⚠ 不可比",
      notes="工業內部；引用為 OOD 對照"),
    _b("CALM", "ICASSP 2026", 2026, "neural_biasing", 3, "closed"),
    _b("GLCLAP+GRPO", "arXiv 2025-12 (Alibaba)", 2025, "retrieval", 3, "closed",
      reported="top-2 最優（top-10 反傷：Media KER 11.99→15.21）、GRPO KER 8.29、句准 72.99→85.78 ⚠ 不可比",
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
    _b("LLM-HB", "Interspeech 2026", 2026, "codeswitching_hotword", 3, "pending_verification",
      notes="MER/B-MER/B-CER 指標；AISHELL/SlideSpeech CS 場景；M1 驗證"),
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
        if d.status not in STATUSES:
            problems.append(f"dataset {d.id}: bad status {d.status!r}")
        if d.status == "downloadable" and not (d.hf_id or d.official_url):
            problems.append(f"dataset {d.id}: downloadable requires hf_id or official_url")
        if d.size_gb is not None and d.size_gb < 0:
            problems.append(f"dataset {d.id}: negative size_gb")
        if d.size_verified and d.size_gb is None:
            problems.append(f"dataset {d.id}: size_verified without size_gb")
        for b in d.baselines_using:
            if b not in names and b not in SPECIAL_BASELINE_TOKENS:
                problems.append(f"dataset {d.id}: baselines_using {b!r} not in registry")
    return problems