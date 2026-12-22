"""Near-miss disambiguation set builders (docs/CONTEXT_DISAMBIQ_PLAN.md §2.2).

NM-A (in-protocol): utterances whose audio contains the near-miss w' of the
e2e-block query hotword w (TTS overlay, same insertion pipeline/SNR/speed/RIR
ranges as e2e_pos; backgrounds utterance-disjoint from e2e_pos/e2e_anti/
pivot_cal). The query w is NOT spoken; conditions decide whether w' also
appears in the bias list.

NM-B (semantically-informative controlled probe): template sentences whose
slot is filled by one member of a curated (w, w') pair (both real words,
phoneme-ED 1-2), TTS-synthesized as full sentences; balanced (each pair
contributes one sentence speaking w and one speaking w'). The linguistic
context favours the spoken member -- the regime where 「语言消歧」 is
testable. Clean synthetic probe: NOT mixed into protocol tables.

Pair/template curation notes:
- NM-A pairs: both members real, pronounceable English (CMU-covered);
  proper-noun/junk variants (des, oorhala, nersonage, ...) excluded.
- NM-B templates: hand-written so the slot member is unambiguously correct
  in context and the alternative is a real word that is semantically odd
  there; both pronunciations TTS-renderable.

Usage:
    CUDA_VISIBLE_DEVICES=1 python experiments/build_nearmiss_e2e.py --stage all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
from common import DATA_DIR, log

# ---------------------------------------------------------------------------
# curated pair lists
# ---------------------------------------------------------------------------

# NM-A: (query w, spoken near-miss w') -- both real words, CMU-covered.
NM_PAIRS_A: list[tuple[str, str]] = [
    ("minor", "manor"), ("model", "models"), ("monarch", "monarchy"),
    ("naughty", "kitty"), ("pickets", "thickets"), ("pleaded", "flooded"),
    ("purchased", "perched"), ("puts", "pits"), ("ragged", "rugged"),
    ("rags", "bags"), ("refined", "resigned"), ("refreshed", "refresh"),
    ("remainder", "retained"), ("repay", "reap"), ("rider", "wider"),
    ("robber", "robbers"), ("rosy", "hazy"), ("saluted", "selected"),
    ("screaming", "streaming"), ("serene", "marine"), ("settling", "stealing"),
    ("shared", "fared"), ("sheltered", "shattered"), ("shivered", "shiver"),
    ("speeches", "spaces"), ("spell", "cell"), ("spending", "ending"),
    ("squirrel", "skull"), ("statue", "stitch"), ("stepping", "stooping"),
    ("sticking", "kicking"), ("stormy", "swarmed"), ("strait", "stray"),
    ("strict", "stripped"), ("sweetest", "sweetness"), ("talks", "toss"),
    ("teapot", "peeped"), ("terrace", "tennis"), ("thatched", "matched"),
    ("theories", "peers"), ("thrill", "shrill"), ("tidings", "guiding"),
    ("traced", "crust"), ("trout", "trot"), ("types", "tips"),
    ("unity", "unit"), ("vine", "vile"), ("voted", "patted"),
    ("votes", "coats"), ("warmed", "ward"),
]

# NM-B: (pair, sentence speaking member[0], sentence speaking member[1]).
# Each sentence: the slot member is unambiguously correct in context; the
# alternative is a real word that is semantically odd in the slot.
NM_TEMPLATES_B: list[tuple[tuple[str, str], str, str]] = [
    (("minor", "manor"),
     "The minor players were substituted at halftime",
     "The manor had been owned by the family for centuries"),
    (("monarch", "monarchy"),
     "The monarch waved to the crowd from the balcony",
     "The monarchy was abolished after the revolution"),
    (("naughty", "kitty"),
     "The naughty child was sent to his room early",
     "The kitty purred on the windowsill all afternoon"),
    (("ragged", "rugged"),
     "He wore a ragged coat full of holes and tears",
     "They climbed the rugged mountains for three days"),
    (("rags", "bags"),
     "The poor man collected rags to sell for money",
     "She packed her bags for the long trip north"),
    (("sheltered", "shattered"),
     "The plants were sheltered from the wind by the wall",
     "The glass shattered when the ball hit the window"),
    (("spell", "cell"),
     "The wizard cast a spell over the ancient cauldron",
     "The prisoners were kept in a cell beneath the tower"),
    (("terrace", "tennis"),
     "They had dinner on the terrace overlooking the sea",
     "We played tennis at the club every Saturday morning"),
    (("thrill", "shrill"),
     "The roller coaster was quite a thrill for the kids",
     "A shrill whistle cut through the cold night air"),
    (("trout", "trot"),
     "We caught a brown trout in the shallow river",
     "The horse broke into a trot down the dusty path"),
    (("unity", "unit"),
     "The unity of the nation impressed the foreign delegates",
     "Each unit of the company reported to headquarters"),
    (("vine", "vile"),
     "A green vine climbed over the garden fence",
     "His behavior at the meeting was absolutely vile"),
    (("voted", "patted"),
     "The council voted for the new construction law",
     "She gently patted the dog on the head"),
    (("votes", "coats"),
     "The final votes were counted late last night",
     "He hung his warm coats on the hall hook"),
    (("stepping", "stooping"),
     "Be careful when stepping on the broken glass",
     "By stooping he reached the key under the table"),
    (("screaming", "streaming"),
     "The screaming from the haunted house terrified us",
     "The video was streaming over the hotel network"),
    (("pleaded", "flooded"),
     "The defendant pleaded for mercy from the judge",
     "The basement was flooded after the heavy storm"),
    (("pickets", "thickets"),
     "The pickets guarded the factory gate all night",
     "The thickets of the forest were dark and dense"),
    (("statue", "stitch"),
     "A bronze statue stood in the middle of the square",
     "The dress required a final stitch at the hem"),
    (("stormy", "swarmed"),
     "It was a stormy night with heavy rain and wind",
     "Bees swarmed around the hive in the summer heat"),
    (("objective", "subjective"),
     "The report was objective and based on the data",
     "His judgment of the painting was highly subjective"),
    (("repay", "reap"),
     "He promised to repay the favor someday",
     "Farmers reap what they sow during the harvest"),
    (("robber", "robbers"),
     "The robber was caught on the security camera",
     "The robbers escaped in a stolen van"),
    (("saluted", "selected"),
     "The guard saluted at the palace gate",
     "She selected the best candidates for the program"),
    (("theories", "peers"),
     "His theories were eventually proven wrong",
     "He was deeply respected by his peers"),
    (("types", "tips"),
     "She wrote two types of articles for the journal",
     "Waiters and drivers rely on tips for income"),
    (("sweetest", "sweetness"),
     "She sang the sweetest melody I have ever heard",
     "The sweetness of the candy made him wince"),
    (("traced", "crust"),
     "The detective traced the path through the woods",
     "The pizza had a thin crust and fresh toppings"),
    (("trifling", "trailing"),
     "It was a trifling sum of money to him",
     "A green vine was trailing along the stone wall"),
    (("thatched", "matched"),
     "The thatched cottage looked cozy in the rain",
     "The tiles were carefully matched along the roof"),
]

NM_A_NAME = "e2e_nm_a"
NM_B_NAME = "e2e_nm_b"


def _excluded_seg_ids() -> set:
    """Segment ids used by e2e_pos / e2e_anti / pivot_cal (utterance isolation).

    Returns:
        Set of seg_ids present in any of those sets.
    """
    import json

    excluded = set()
    for name in ("e2e_pos", "e2e_anti", "pivot_cal", "pivot_cal_quick"):
        path = DATA_DIR / "inserted" / f"{name}.json"
        if path.exists():
            for it in json.loads(path.read_text(encoding="utf-8")):
                sid = it.get("seg_id")
                if sid:
                    excluded.add(sid)
    return excluded


def stage_nm_a(n_items: int = 240, seed: int = 70000) -> None:
    """Build the NM-A audio set (w'-inserted utterances, query w unspoken).

    Args:
        n_items: Number of utterances to build.
        seed: Builder seed (voice/pipeline RNG streams).
    """
    import json

    from build_experiment_data import (
        PIPER_CACHE,
        PIPER_MODELS,
        VOICE_HOLDOUT,
        VOICES_TRAIN,
        _block_words,
        _load_npz,
        _save_npz,
    )
    from prever_bias.data.insertion import InsertionPipeline
    from tts_backend import make_backend

    out = DATA_DIR / "inserted" / NM_A_NAME
    if out.with_suffix(".npz").exists():
        log(f"{NM_A_NAME}: exists, skip build")
        return

    vocab = json.loads((DATA_DIR / "vocab" / "vocab.json").read_text(encoding="utf-8"))
    # keep only curated pairs whose members are both in the e2e block words
    e2e_words = set(_block_words(vocab, "e2e"))
    pairs = [(w, wp) for (w, wp) in NM_PAIRS_A if w in e2e_words or wp in e2e_words]
    if not pairs:
        raise RuntimeError("no NM-A pairs available")
    test_waves, test_items = _load_npz(DATA_DIR / "segments" / "test")
    excluded = _excluded_seg_ids()
    import re

    seg_tokens = [
        set(re.findall(r"[a-z0-9]+", str(it.get("text", "")).lower()))
        for it in test_items
    ]
    pool = [
        i for i, it in enumerate(test_items)
        if it.get("id") not in excluded and test_waves[i].size >= int(2.0 * 16000)
    ]
    rng = np.random.default_rng(seed)
    backends = {
        v: make_backend(v, PIPER_CACHE, PIPER_MODELS)
        for v in VOICES_TRAIN + [VOICE_HOLDOUT]
    }
    waves: list[np.ndarray] = []
    items: list[dict] = []
    for i in range(n_items):
        w, wp = pairs[i % len(pairs)]
        # background must not naturally contain w or the spoken w' (else the
        # leakage/recall measurement is confounded; same spirit as the
        # _ref_contains_core filter used for e2e_pos)
        eligible = [
            j for j in pool
            if seg_tokens[j].isdisjoint({w.lower(), wp.lower()})
        ]
        seg_i = eligible[int(rng.integers(0, len(eligible)))]
        bg = test_waves[seg_i]
        cross = bool(rng.uniform() < 0.2)
        voice = VOICE_HOLDOUT if cross else VOICES_TRAIN[i % len(VOICES_TRAIN)]
        pipeline = InsertionPipeline(
            sample_rate=16000,
            snr_db=(5.0, 25.0),
            speed_perturb_range=(0.9, 1.1),
            rir_prob=0.3,
            rng=np.random.default_rng(seed + 500 + i),
        )
        res = pipeline.insert_utterance(bg, wp, None, backends[voice])
        pos = next(o for o in res.occurrences if o.kind == "pos")
        items.append({
            "seg_id": test_items[seg_i]["id"], "text": test_items[seg_i]["text"],
            "word": w, "spoken_word": wp, "voice": voice,
            "cross_tts": cross, "pos_span_s": [pos.start_s, pos.end_s],
        })
        waves.append(res.audio)
    _save_npz(out, waves, items)
    log(f"{NM_A_NAME}: built {len(waves)} items ({len(pairs)} pairs)")


def stage_nm_b() -> None:
    """Build the NM-B semantically-informative sentence set (clean TTS)."""
    from build_experiment_data import PIPER_CACHE, PIPER_MODELS, VOICES_TRAIN
    from tts_backend import make_backend

    out = DATA_DIR / "inserted" / NM_B_NAME
    if out.with_suffix(".npz").exists():
        log(f"{NM_B_NAME}: exists, skip build")
        return

    waves: list[np.ndarray] = []
    items: list[dict] = []
    backends = {v: make_backend(v, PIPER_CACHE, PIPER_MODELS) for v in VOICES_TRAIN}
    voices = list(VOICES_TRAIN)
    k = 0
    for pair_id, ((a, b), sent_a, sent_b) in enumerate(NM_TEMPLATES_B):
        for spoken, sentence in ((a, sent_a), (b, sent_b)):
            voice = voices[k % len(voices)]
            k += 1
            wav = backends[voice].synthesize(sentence)
            items.append({
                "pair_id": pair_id, "pair": [a, b], "spoken": spoken,
                "alt": b if spoken == a else a, "sentence": sentence,
                "voice": voice, "pos_span_s": None, "word": None,
                "text": sentence,
            })
            waves.append(wav)
    from build_experiment_data import _save_npz

    _save_npz(out, waves, items)
    log(f"{NM_B_NAME}: built {len(waves)} sentences ({len(NM_TEMPLATES_B)} pairs)")


def main() -> int:
    """Run the requested builder stage(s).

    Returns:
        Exit code (0 ok).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="all", choices=["nm_a", "nm_b", "all"])
    parser.add_argument("--n-items", type=int, default=240)
    parser.add_argument("--seed", type=int, default=70000)
    args = parser.parse_args()
    common.get_device()  # enforce the single-GPU rule even for CPU-heavy builds
    if args.stage in ("nm_a", "all"):
        stage_nm_a(n_items=args.n_items, seed=args.seed)
    if args.stage in ("nm_b", "all"):
        stage_nm_b()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())