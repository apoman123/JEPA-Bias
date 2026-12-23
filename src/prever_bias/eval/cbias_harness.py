"""Minimal evaluation harness mirroring the cbias unified-eval protocol.

Honest status: this is a protocol-shaped scaffold, NOT the cbias toolkit
itself (arXiv:2612.12661). It fixes base model, vocab construction, and the
metric set so method rankings are comparable (survey v3 §7 P1). Drop-in fork
point: replace :func:`run_protocol` internals with the real cbias evaluator
when vendored (docs/roadmap.md, M1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import yaml

from prever_bias.data.hotwords import distractor_sampling
from prever_bias.eval.e2e_eval import (
    anti_context_score,
    b_wer,
    hotword_recall_f1,
    occurrence_ker,
    u_wer,
    wer,
)


@dataclass
class Sample:
    """One evaluation utterance.

    Attributes:
        audio_id: Unique identifier.
        audio: Waveform (opaque to the harness; passed to the runner).
        reference: Reference word list.
        occurrences: (word, start, end) tuples present in the reference.
        is_anti_context: True when bias words must NOT appear.
        bias_words: Optional per-item bias list (v2 per-item protocol mode).
            When set, this list -- not the global hotword+distractor
            construction -- defines the item's bias set for b_wer/u_wer and
            is what the runner receives.
    """

    audio_id: str
    audio: object
    reference: list[str]
    occurrences: list[tuple[str, int, int]] = field(default_factory=list)
    is_anti_context: bool = False
    bias_words: list[str] | None = None


# Sample-aware runner: receives the full Sample (audio_id / bias_words /
# is_anti_context metadata) alongside the effective bias list and seed.
SampleRunner = Callable[["Sample", list[str], int], list[str]]
"""sample_runner(sample, bias_words, seed) -> hypothesis words."""


@dataclass
class ProtocolConfig:
    """Evaluation protocol configuration (configs/eval_protocol.yaml).

    Attributes:
        metrics: Metric names to compute.
        distractor_sweep_n: Vocabulary sizes N for the sweep.
        seeds: Repetition seeds per config (Gate: >= 3).
    """

    metrics: list[str] = field(
        default_factory=lambda: ["wer", "b_wer", "u_wer", "anti_context", "occurrence_ker"]
    )
    distractor_sweep_n: list[int] = field(default_factory=lambda: [0, 500, 1000, 2000, 5000])
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ProtocolConfig":
        """Load a protocol config from YAML.

        Args:
            path: Path to eval_protocol.yaml.

        Returns:
            ProtocolConfig instance. ``seeds_per_config`` is a count and is
            expanded to ``list(range(count))``.
        """
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        seeds = data.get("seeds")
        if seeds is None:
            seeds = list(range(int(data.get("seeds_per_config", 3))))
        return cls(
            metrics=list(data.get("metrics", ["wer", "b_wer", "u_wer", "occurrence_ker"])),
            distractor_sweep_n=list(
                data.get("distractor_sweep_n", [0, 500, 1000, 2000, 5000])
            ),
            seeds=list(seeds),
        )


Runner = Callable[[object, list[str], int], list[str]]
"""model_runner(audio, bias_words, seed) -> hypothesis words."""


def run_protocol(
    model_runner: Runner,
    dataset: Iterable[Sample],
    hotword_set: list[str],
    distractor_pool: list[str],
    config: ProtocolConfig,
    sample_runner: SampleRunner | None = None,
) -> dict:
    """Run the unified protocol over a dataset.

    Two bias-construction modes:

    - global (default): for each N in the distractor sweep, the active bias
      set is the hotword set plus (N - |hotword_set|) distractors sampled
      (seeded) from the pool; every sample shares that list.
    - per-item: when a ``Sample`` carries ``bias_words``, that per-item list
      (v2 protocol convention: true word first + seeded distractors) defines
      the item's bias set for b_wer/u_wer/anti-context, and the runner
      receives it instead of the global construction.

    Every sample is run once per seed and metrics aggregated by mean.
    ``sample_runner`` (sample, bias_words, seed) -> hyps optionally replaces
    ``model_runner`` and receives the full Sample metadata.

    Args:
        model_runner: Callable producing hypothesis words.
        dataset: Iterable of Sample records.
        hotword_set: Core hotwords always in the bias set (global mode).
        distractor_pool: Words available for distractor augmentation.
        config: Protocol configuration.
        sample_runner: Optional sample-aware runner (per-item mode friendly).

    Returns:
        Nested dict {str(N): {metric: value, "n_samples": ...}}.
    """
    samples = list(dataset)
    results: dict[str, dict] = {}
    for n in config.distractor_sweep_n:
        per_seed: dict[str, list[float]] = {}
        for seed in config.seeds:
            extra = max(0, n - len(hotword_set))
            bias_words = list(hotword_set) + distractor_sampling(
                distractor_pool, extra, exclude=set(hotword_set), seed=seed
            )
            acc: dict[str, list[float]] = {}
            anti_refs, anti_hyps, anti_bias_sets = [], [], []
            for sample in samples:
                eff_bias = (
                    list(sample.bias_words)
                    if sample.bias_words is not None
                    else bias_words
                )
                bias_set = set(eff_bias)
                hyp = (
                    sample_runner(sample, eff_bias, seed)
                    if sample_runner is not None
                    else model_runner(sample.audio, eff_bias, seed)
                )
                if sample.is_anti_context:
                    anti_refs.append(sample.reference)
                    anti_hyps.append(hyp)
                    anti_bias_sets.append(bias_set)
                acc.setdefault("wer", []).append(wer(sample.reference, hyp))
                acc.setdefault("b_wer", []).append(b_wer(sample.reference, hyp, bias_set))
                acc.setdefault("u_wer", []).append(u_wer(sample.reference, hyp, bias_set))
                acc.setdefault("occurrence_ker", []).append(
                    occurrence_ker(sample.occurrences, hyp)
                )
                rec, _prec, f1 = hotword_recall_f1(sample.occurrences, sample.reference, hyp, bias_set)
                acc.setdefault("hotword_recall", []).append(rec)
                acc.setdefault("hotword_f1", []).append(f1)
            if anti_refs:
                if any(anti_bias_sets):
                    # per-item mode: false-accept measured against each
                    # item's OWN bias list (matches evaluate_block's
                    # anti_false_accept convention), not one global set.
                    hits = 0
                    for ref, hyp, bs in zip(anti_refs, anti_hyps, anti_bias_sets):
                        ref_cf = {w.casefold() for w in ref}
                        if any(
                            w.casefold() in {b.casefold() for b in bs}
                            and w.casefold() not in ref_cf
                            for w in hyp
                        ):
                            hits += 1
                    acc["anti_context"] = [hits / len(anti_refs)]
                else:
                    acc["anti_context"] = [
                        anti_context_score(anti_refs, anti_hyps, set(bias_words))
                    ]
            for metric, values in acc.items():
                if metric in config.metrics or metric in ("wer",):
                    per_seed.setdefault(metric, []).append(float(np.mean(values)))
        results[str(n)] = {
            metric: float(np.mean(vals)) for metric, vals in per_seed.items()
        }
        results[str(n)]["n_samples"] = len(samples)
    return results