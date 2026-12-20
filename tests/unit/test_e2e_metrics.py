"""Unit tests: end-to-end biasing metrics (WER family, anti-context, KER)."""

from prever_bias.eval.e2e_eval import (
    anti_context_score,
    b_wer,
    edit_distance,
    hotword_recall_f1,
    occurrence_ker,
    split_errors,
    u_wer,
    wer,
)


def test_edit_distance_known():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("abc", "abc") == 0
    assert edit_distance("", "ab") == 2
    assert edit_distance(["a", "b"], ["a", "x"]) == 1


def test_wer_known():
    assert abs(wer(["a", "b", "c"], ["a", "x", "c"]) - 1 / 3) < 1e-9


def test_wer_empty_both():
    assert wer([], []) == 0.0


def test_wer_empty_ref():
    assert wer([], ["a"]) == 1.0


def test_split_errors_substitution():
    b_err, u_err, b_tok, u_tok = split_errors(["a", "b", "c"], ["a", "x", "c"], {"b"})
    assert (b_err, u_err, b_tok, u_tok) == (1, 0, 1, 2)


def test_b_u_wer():
    assert abs(b_wer(["a", "b", "c"], ["a", "x", "c"], {"b"}) - 1.0) < 1e-9
    assert abs(u_wer(["a", "b", "c"], ["a", "x", "c"], {"b"}) - 0.0) < 1e-9


def test_insertion_attributed_to_preceding_token():
    # insertion of "big" after "the" attributes to "the" when it is biased
    b_err, u_err, b_tok, u_tok = split_errors(["the", "cat"], ["the", "big", "cat"], {"the"})
    assert (b_err, u_err) == (1, 0)
    assert (b_tok, u_tok) == (1, 1)


def test_anti_context_score():
    refs = [["hello", "world"], ["hello", "world"]]
    hyps = [["hello", "cuda", "world"], ["hello", "world"]]
    assert anti_context_score(refs, hyps, {"cuda"}) == 0.5
    assert anti_context_score(refs, hyps, {"zzz"}) == 0.0
    assert anti_context_score([], [], {"cuda"}) == 0.0


def test_occurrence_ker_count_aware():
    occ = [("cuda", 0, 1), ("cuda", 5, 6)]
    assert occurrence_ker(occ, ["the", "cuda", "sky"]) == 0.5
    assert occurrence_ker(occ, ["cuda", "cuda"]) == 1.0
    assert occurrence_ker([], ["x"]) == 1.0
    assert occurrence_ker(occ, []) == 0.0


def test_hotword_recall_f1():
    occ = [("cuda", 0, 1)]
    ref = ["cuda", "sky"]
    hyp_good = ["cuda", "sky"]
    hyp_bad = ["cloud", "sky"]  # miss + false insertion of another bias word
    r1, p1, f1 = hotword_recall_f1(occ, ref, hyp_good, {"cuda"})
    assert (r1, p1, f1) == (1.0, 1.0, 1.0)
    r2, p2, _f2 = hotword_recall_f1(occ, ref, hyp_bad, {"cuda", "cloud"})
    assert r2 == 0.0
    assert p2 == 0.0  # preserved=0, false_ins=1 -> precision 0
    r3, p3, f3 = hotword_recall_f1([], ref, hyp_good, {"cuda"})
    assert (r3, p3, f3) == (0.0, 0.0, 0.0)