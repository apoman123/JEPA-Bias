"""Integration tests: cbias harness scaffold and protocol config loading."""

import pytest

from prever_bias.eval.cbias_harness import ProtocolConfig, Sample, run_protocol


def _samples():
    return [
        Sample(
            audio_id="s1", audio=None,
            reference=["alpha", "katoromi", "beta"],
            occurrences=[("katoromi", 1, 2)],
            is_anti_context=False,
        ),
        Sample(
            audio_id="s2", audio=None,
            reference=["alpha", "beta"],
            occurrences=[],
            is_anti_context=True,
        ),
    ]


def test_run_protocol_structure():
    def runner(audio, bias_words, seed):
        return ["alpha", "beta"]  # drops the hotword

    config = ProtocolConfig(
        metrics=["wer", "b_wer", "u_wer", "occurrence_ker"],
        distractor_sweep_n=[0, 3],
        seeds=[0, 1],
    )
    results = run_protocol(runner, _samples(), ["katoromi"], ["d0", "d1", "d2", "d3"], config)
    assert set(results.keys()) == {"0", "3"}
    assert results["0"]["n_samples"] == 2
    assert "wer" in results["3"]
    # s1 loses its occurrence (KER 0), s2 has none (KER 1) -> mean 0.5
    assert results["0"]["occurrence_ker"] == 0.5
    assert results["0"]["wer"] > 0


def test_run_protocol_determinism():
    def runner(audio, bias_words, seed):
        return ["alpha", "katoromi", "beta"]

    config = ProtocolConfig(distractor_sweep_n=[2], seeds=[0])
    r1 = run_protocol(runner, _samples(), ["katoromi"], ["d0", "d1"], config)
    r2 = run_protocol(runner, _samples(), ["katoromi"], ["d0", "d1"], config)
    assert r1 == r2


def test_run_protocol_hotword_f1_reports_f1_not_precision():
    """Regression: the harness used to store precision under 'hotword_f1'.

    Hypothesis repeats the hotword twice against one reference occurrence:
    recall = 1.0, precision = 0.5, F1 = 2/3. The old wiring reported 0.5.
    """

    def runner(audio, bias_words, seed):
        return ["cuda", "cuda", "alpha"]

    samples = [
        Sample(
            audio_id="s1", audio=None,
            reference=["cuda", "alpha"],
            occurrences=[("cuda", 0, 1)],
            is_anti_context=False,
        ),
    ]
    config = ProtocolConfig(
        metrics=["wer", "hotword_recall", "hotword_f1"],
        distractor_sweep_n=[1],
        seeds=[0],
    )
    results = run_protocol(runner, samples, ["cuda"], ["d0"], config)
    assert results["1"]["hotword_f1"] == pytest.approx(2.0 / 3.0)
    assert results["1"]["hotword_recall"] == pytest.approx(1.0)


def test_protocol_config_from_yaml(repo_root):
    cfg = ProtocolConfig.from_yaml(repo_root / "configs" / "eval_protocol.yaml")
    assert "wer" in cfg.metrics
    assert cfg.distractor_sweep_n == [0, 500, 1000, 2000, 5000]
    assert cfg.seeds == [0, 1, 2]


def test_run_protocol_per_item_bias_mode():
    """Per-item bias_words override the global construction (v2 protocol)."""
    seen: list[list[str]] = []

    def runner(audio, bias_words, seed):
        seen.append(list(bias_words))
        return ["alpha", "beta"]

    samples = [
        Sample(audio_id="s1", audio=None, reference=["alpha", "beta"],
               occurrences=[], bias_words=["katoromi", "d0"]),
        Sample(audio_id="s2", audio=None, reference=["alpha", "beta"],
               occurrences=[], is_anti_context=True, bias_words=["d9"]),
    ]
    config = ProtocolConfig(distractor_sweep_n=[7], seeds=[0])
    results = run_protocol(runner, samples, ["katoromi"], ["d0", "d1"], config)
    # the runner must see each item's OWN list, not the global construction
    assert seen == [["katoromi", "d0"], ["d9"]]
    assert results["7"]["n_samples"] == 2


def test_run_protocol_per_item_anti_context_uses_own_bias_set():
    """Anti-context FA in per-item mode is measured against each item's list."""
    samples = [
        # hyp contains "d9" which IS in this item's bias list -> FA hit
        Sample(audio_id="a1", audio=None, reference=["alpha"],
               is_anti_context=True, bias_words=["d9"]),
        # hyp contains "katoromi" which is NOT in this item's list -> no FA
        Sample(audio_id="a2", audio=None, reference=["alpha"],
               is_anti_context=True, bias_words=["d8"]),
    ]
    hyps = {"a1": ["alpha", "d9"], "a2": ["alpha", "katoromi"]}

    def sample_runner(sample, bias_words, seed):
        return hyps[sample.audio_id]

    config = ProtocolConfig(distractor_sweep_n=[3], seeds=[0])
    results = run_protocol(None, samples, ["x"], ["d8", "d9"], config,
                           sample_runner=sample_runner)
    assert results["3"]["anti_context"] == 0.5


def test_run_protocol_global_mode_unchanged():
    """Without per-item bias_words, the global construction still applies."""
    seen: list[list[str]] = []

    def runner(audio, bias_words, seed):
        seen.append(list(bias_words))
        return ["alpha", "beta"]

    config = ProtocolConfig(distractor_sweep_n=[2], seeds=[0])
    run_protocol(runner, _samples(), ["katoromi"], ["d0", "d1"], config)
    # both samples share ONE global list (hotword + 1 distractor)
    assert len(seen) == 2
    assert seen[0] == seen[1]
    assert seen[0][0] == "katoromi" and len(seen[0]) == 2