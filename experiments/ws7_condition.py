"""WS7 homophone-stress condition builder (plan S3).

Builds the per-seed evaluation condition from the S1/S2 homophone
distractor data (``outputs/experiments/ws7_homophone/``) on top of the
EXISTING e2e audio sets -- no new audio is synthesized for the condition:

- pos items reuse the ``e2e_pos`` target-insertion utterances (the target
  IS spoken; the k homophone distractors sit in the bias list unspoken);
- anti items reuse the ``e2e_anti`` background utterances with a
  SEEDED target-word assignment (neither target nor distractors spoken;
  the Deferred-NAM ANTI-style per-item false-accept probe).

Protocol (docs/WS7_HOMOPHONE_STRESS_PLAN.md §2.2):

- per-item bias list = ``[target] + distractors(target)`` (≤20, tier
  labels P0/P1/P2 for EN, T1/T2/T3 for zh), order seeded per run seed
  (``random.Random(f"{seed}|{target}")`` -- identical list for every item
  of a target, so the 1:1 balance compares identical lists);
- 1:1 balance per target: n_pos == n_anti (S3 owns the final counts; the
  data builder's default 4/4 prep is trimmed to what the audio pools
  support -- EN 300/300, zh 300/300);
- word-list isolation: the e2e condition uses e2e-block targets only;
  calibration (``build_ws7_cal_lists``) uses the gate/pivot words;
- substring-filter provenance: the S1/S2 filters were built against the
  SAME 1,200-utterance e2e background pools this condition reuses
  (segments/test.json EN / segments/aishell_test.json zh -- every
  background seg_id here is verified to be inside that pool), so the
  filter is NOT re-run; a per-item leak check (target/distractor present
  in the assigned background text) is asserted anyway.

The builder is pure CPU (no torch/GPU) and deterministic per seed.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import DATA_DIR, OUT_DIR, log  # noqa: F401  (paths + logging)

WS7_DIR = OUT_DIR / "ws7_homophone"
CAL_SEED = 20261223  # data-builder seed; calibration lists are seed-stable
SEEDS_DEFAULT = (20261221, 20261222, 20261223)


# ---------------------------------------------------------------------------
# data loading
# ---------------------------------------------------------------------------

def load_ws7(lang: str) -> tuple[list[dict], dict]:
    """Load the S1/S2 homophone distractor records for one language.

    Args:
        lang: ``en`` or ``zh``.

    Returns:
        Tuple (per-target records, meta dict).

    Raises:
        FileNotFoundError: When the data file is missing.
    """
    path = WS7_DIR / f"{lang}_homophone_distractors.json"
    if not path.exists():
        raise FileNotFoundError(f"WS7 data missing: {path} (run S1/S2 first)")
    blob = json.loads(path.read_text(encoding="utf-8"))
    return blob["targets"], blob["meta"]


def target_dist_map(records: list[dict]) -> dict[str, dict]:
    """Map target word -> its WS7 record (distractors + tiers)."""
    return {str(r["target"]): r for r in records}


def e2e_condition_words(vocab: dict, lang: str) -> list[str]:
    """The e2e-block hotword words for one language (index-based blocks).

    EN blocks are train/gate/e2e slices of the 500-word core; zh blocks
    are train/val/test slices of the 1500-word core (the zh e2e role is
    the test block). Returns the block words in core order.
    """
    core = vocab["core"]
    key = "e2e" if lang == "en" else "test"
    # EN blocks store core INDICES; zh blocks store the words directly.
    return [core[i] if isinstance(i, int) else str(i)
            for i in vocab["blocks"][key]]


def load_bg_pool_ids(lang: str) -> set[str]:
    """Seg ids of the 1,200-utterance substring-filter base pool.

    EN: ``segments/test.json`` (test-clean); zh: ``segments/
    aishell_test.json``. These are the bases the S1/S2 substring filters
    were run against; the condition verifies its backgrounds are inside.
    """
    name = "test" if lang == "en" else "aishell_test"
    metas = json.loads((DATA_DIR / "segments" / f"{name}.json")
                       .read_text(encoding="utf-8"))
    return {str(m["id"]) for m in metas}


# ---------------------------------------------------------------------------
# background-membership checks (EN token set / zh strict substring)
# ---------------------------------------------------------------------------

def _bg_en(text: str) -> set:
    """Case-folded word tokens of an EN background transcript."""
    from whisper_asr import tokenize_words

    return {w.lower() for w in tokenize_words(text)}


def _bg_zh(text: str) -> str:
    """Punctuation/whitespace-stripped zh background text (S2 filter form)."""
    from zh_lang import _DROP_RE

    return _DROP_RE.sub("", text)


def word_in_bg(word: str, bg, lang: str) -> bool:
    """True when ``word`` occurs in the prepared background object.

    Args:
        word: Candidate hotword/distractor.
        bg: Prepared background (EN: token set; zh: stripped string).
        lang: ``en`` or ``zh``.
    """
    if lang == "en":
        return word.lower() in bg
    return word in bg


# ---------------------------------------------------------------------------
# per-seed condition construction
# ---------------------------------------------------------------------------

def build_ws7_condition(lang: str, seed: int, ws7_map: dict[str, dict],
                        pos_items: list[dict], anti_items: list[dict],
                        cond_words: list[str],
                        bg_pool_ids: set[str] | None = None) -> dict:
    """Build the per-seed WS7 evaluation condition.

    Selection: pos items whose target is an e2e-block word with >=1
    distractor; anti backgrounds get seeded target assignments (target
    absent from the background text, verified). Strict 1:1 balance per
    target: each target keeps min(n_pos_available, n_anti_assigned)
    items on both sides (the audio pools bound the counts).

    Args:
        lang: ``en`` or ``zh``.
        seed: Run seed (anti assignment + bias-list order).
        ws7_map: target -> WS7 record (from :func:`target_dist_map`).
        pos_items: e2e_pos metas (``text`` / ``word``).
        anti_items: e2e_anti metas (``text``; ``word`` is None).
        cond_words: the e2e-block words (from :func:`e2e_condition_words`).
        bg_pool_ids: optional set of legal background seg_ids (the
            1,200-utterance substring-filter base); verified, not assumed.

    Returns:
        Dict with ``pos_items`` / ``anti_items`` (anti items carry the
        assigned ``word`` + ``_src_idx``), ``bias_pos`` / ``bias_anti``
        (per-item ``[target] + distractors``), ``tiers_pos`` /
        ``tiers_anti`` (per-item tier labels aligned with the bias lists
        EXCLUDING the target), ``pos_wave_idx`` / ``anti_wave_idx``
        (indices into the original e2e sets), and ``stats``.

    Raises:
        RuntimeError: On a substring-filter leak or an out-of-pool
            background (the S1/S2 filter would need a re-run).
    """
    eligible = [w for w in cond_words
                if ws7_map.get(w, {}).get("n_distractors", 0) > 0]
    n_eligible_pre = len(eligible)

    # ---- pos selection (stable order; index into the original set) ----
    pos_sel: list[tuple[int, dict]] = [
        (i, it) for i, it in enumerate(pos_items)
        if str(it.get("word")) in set(eligible)
    ]
    n_pos_eligible = len(pos_sel)
    want: dict[str, int] = {}
    for _i, it in pos_sel:
        want[str(it["word"])] = want.get(str(it["word"]), 0) + 1

    # ---- anti assignment (seeded round-robin deal, conflict-skipping) ----
    rng = random.Random(seed)
    pool = list(range(len(anti_items)))
    rng.shuffle(pool)
    bg_prepared = ([_bg_en(it.get("text", "")) for it in anti_items]
                   if lang == "en"
                   else [_bg_zh(it.get("text", "")) for it in anti_items])

    targets_shuffled = sorted(eligible)
    rng.shuffle(targets_shuffled)
    assigned: dict[str, list[int]] = {w: [] for w in eligible}
    ptr = 0
    # Pass 1 (coverage first): one clean background per target, in the
    # seeded shuffled order. Colliding backgrounds are consumed (skipped)
    # so later targets do not retry them.
    for t in targets_shuffled:
        while ptr < len(pool):
            j = pool[ptr]
            ptr += 1
            if word_in_bg(t, bg_prepared[j], lang):
                continue  # target naturally present in this background
            assigned[t].append(j)
            break
    # Pass 2: remaining want (targets with n_pos > 1) round-robin while
    # the pool lasts.
    for t in targets_shuffled:
        while len(assigned[t]) < want.get(t, 0) and ptr < len(pool):
            j = pool[ptr]
            ptr += 1
            if word_in_bg(t, bg_prepared[j], lang):
                continue
            assigned[t].append(j)
    # Pass 3 (reuse fallback): targets that drew zero backgrounds (the
    # pool was exhausted by colliding frequent words) get the least-used
    # clean background -- background REUSE across targets keeps full
    # target coverage; FA probes are per (target list, background) pair,
    # so a shared background correlates only its own FA events.
    usage = Counter(j for js in assigned.values() for j in js)
    n_reused = 0
    for t in targets_shuffled:
        if assigned[t]:
            continue
        clean = [(usage.get(j, 0), j) for j in range(len(pool))
                 if not word_in_bg(t, bg_prepared[j], lang)]
        if not clean:
            continue  # target occurs in EVERY background: drop (reported)
        usage[min(clean)[1]] += 1
        assigned[t].append(min(clean)[1])
        n_reused += 1
    eligible = [t for t in eligible if assigned[t]]
    assigned = {t: assigned[t] for t in eligible}

    # ---- strict 1:1 trim: keep first min(n_pos, n_anti) pos items ----
    keep_counts = {t: min(want.get(t, 0), len(assigned[t])) for t in eligible}
    pos_keep: list[tuple[int, dict]] = []
    per_target_seen: dict[str, int] = {}
    for i, it in pos_sel:
        t = str(it["word"])
        if t not in keep_counts:
            continue
        k = per_target_seen.get(t, 0)
        if k < keep_counts[t]:
            pos_keep.append((i, it))
            per_target_seen[t] = k + 1

    # ---- anti item metas (assigned target word; _src_idx into e2e_anti) --
    anti_sel: list[tuple[int, dict]] = []
    for t in sorted(assigned, key=lambda w: assigned[w][0]):
        for j in sorted(assigned[t]):
            it = dict(anti_items[j])
            it["word"] = t
            it["_src_idx"] = j
            anti_sel.append((j, it))

    # ---- bias lists (target first, seeded distractor order) ----
    def _bias_list(t: str) -> tuple[list[str], list[str]]:
        rec = ws7_map[t]
        dists = [d["word"] for d in rec["distractors"]]
        tiers = [d["tier"] for d in rec["distractors"]]
        order = list(range(len(dists)))
        random.Random(f"{seed}|{t}").shuffle(order)
        return [t] + [dists[k] for k in order], [tiers[k] for k in order]

    bias_pos: list[list[str]] = []
    tiers_pos: list[list[str]] = []
    for _i, it in pos_keep:
        bl, tr = _bias_list(str(it["word"]))
        bias_pos.append(bl)
        tiers_pos.append(tr)
    bias_anti: list[list[str]] = []
    tiers_anti: list[list[str]] = []
    for _j, it in anti_sel:
        bl, tr = _bias_list(str(it["word"]))
        bias_anti.append(bl)
        tiers_anti.append(tr)

    # ---- leak checks (target + distractors vs assigned backgrounds) ----
    leaks: list[str] = []
    for bl, (_i, it) in zip(bias_pos, pos_keep):
        bg = _bg_en(it.get("text", "")) if lang == "en" \
            else _bg_zh(it.get("text", ""))
        for w in bl:
            if word_in_bg(w, bg, lang):
                leaks.append(f"pos: {w!r} in background {it.get('seg_id')}")
    for bl, (j, _it) in zip(bias_anti, anti_sel):
        for w in bl:
            if word_in_bg(w, bg_prepared[j], lang):
                leaks.append(f"anti: {w!r} in background "
                             f"{anti_items[j].get('seg_id')}")
    if leaks:
        raise RuntimeError(
            f"WS7 {lang} s{seed}: substring-filter leak ({len(leaks)}): "
            + "; ".join(leaks[:5]) + ("..." if len(leaks) > 5 else ""))

    # ---- background-pool membership (substring-filter base coverage) ----
    if bg_pool_ids is not None:
        outside = [str(it.get("seg_id")) for _i, it in pos_keep
                   if str(it.get("seg_id")) not in bg_pool_ids]
        outside += [str(anti_items[j].get("seg_id")) for j, _it in anti_sel
                    if str(anti_items[j].get("seg_id")) not in bg_pool_ids]
        if outside:
            raise RuntimeError(
                f"WS7 {lang} s{seed}: {len(outside)} backgrounds outside "
                f"the substring-filter base pool -- re-run the S1/S2 filter")

    stats = {
        "lang": lang, "seed": seed,
        "n_e2e_words": len(cond_words),
        "n_eligible_words_pre_deal": n_eligible_pre,
        "n_targets_with_anti": len(assigned),
        "n_targets_dropped_no_clean_bg": n_eligible_pre - len(assigned),
        "n_reused_backgrounds": n_reused,
        "n_pos_eligible_before_trim": n_pos_eligible,
        "n_pos": len(pos_keep), "n_anti": len(anti_sel),
        "n_targets": len(assigned),
        "balance_1to1": all(
            sum(1 for _i, it in pos_keep if str(it["word"]) == t)
            == len(assigned[t]) for t in assigned),
        "mean_k": round(float(np.mean([len(bl) - 1 for bl in bias_anti])), 3)
        if bias_anti else 0.0,
        "leak_check": "passed",
        "bg_pool_check": "passed" if bg_pool_ids is not None else "skipped",
        "n_dropped_pos_by_trim": n_pos_eligible - len(pos_keep),
    }
    return {
        "pos_items": [it for _i, it in pos_keep],
        "pos_wave_idx": [i for i, _it in pos_keep],
        "anti_items": [it for _j, it in anti_sel],
        "anti_wave_idx": [j for j, _it in anti_sel],
        "bias_pos": bias_pos, "bias_anti": bias_anti,
        "tiers_pos": tiers_pos, "tiers_anti": tiers_anti,
        "stats": stats,
    }


# ---------------------------------------------------------------------------
# calibration split (seed-stable homophone candidate lists)
# ---------------------------------------------------------------------------

def build_ws7_cal_lists(cal_items: list[dict], ws7_map: dict[str, dict],
                        cal_seed: int = CAL_SEED) -> tuple[list[int], list, list]:
    """Build the WS7 homophone calibration candidate lists.

    Eligible calibration items: query word has >=1 WS7 distractor. The
    candidate list is ``[word] + distractors(word)`` in a seeded shuffle
    (single ``default_rng(cal_seed)`` stream in item order -- the v2
    hybrid convention). Calibration is seed-stable: the same lists serve
    every run seed (deployment protocol; thresholds fit once).

    Args:
        cal_items: pivot_cal metas (``word`` / ``class``).
        ws7_map: target -> WS7 record.
        cal_seed: fixed calibration seed (data-builder seed).

    Returns:
        Tuple (eligible item indices, candidate word lists, per-item
        query labels 1=present / 0=absent).
    """
    rng = np.random.default_rng(cal_seed)
    idx: list[int] = []
    cand: list[list[str]] = []
    labels: list[int] = []
    for i, it in enumerate(cal_items):
        w = str(it.get("word") or "")
        rec = ws7_map.get(w)
        if not rec or rec.get("n_distractors", 0) == 0:
            continue
        dists = [d["word"] for d in rec["distractors"]]
        order = rng.permutation(len(dists)).tolist()
        cand.append([w] + [dists[k] for k in order])
        labels.append(1 if it.get("class") == "present" else 0)
        idx.append(i)
    return idx, cand, labels