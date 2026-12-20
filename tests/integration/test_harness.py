"""Integration tests: cbias harness scaffold and protocol config loading."""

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


def test_protocol_config_from_yaml(repo_root):
    cfg = ProtocolConfig.from_yaml(repo_root / "configs" / "eval_protocol.yaml")
    assert "wer" in cfg.metrics
    assert cfg.distractor_sweep_n == [0, 500, 1000, 2000, 5000]
    assert cfg.seeds == [0, 1, 2]