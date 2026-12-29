import pathlib, sys
p = pathlib.Path.home() / "JEPA-Bias" / "experiments" / "run_zh_policy_sweep.py"
s = p.read_text()
def rep(old, new):
    global s
    assert s.count(old) == 1, f"count={s.count(old)} for {old[:80]!r}"
    s = s.replace(old, new)

rep('''Grid (N=100, 3 protocol seeds, batch 8, rep_penalty 3.0 -- all pinned by the
WS-B glue runner, ``experiments/run_wsb_zh_firered.py``):

  * full-list: deploy-FPR {0.01, 0.02, 0.05} x alpha {2.0, 4.0}   (6 points)
  * disc top-K: K {10, 30} x deploy-FPR {0.01, 0.02} at alpha=4.0 (4 points)''',
'''Grid (N=100, 3 protocol seeds, batch 8, rep_penalty 3.0 -- all pinned by the
WS-B glue runner, ``experiments/run_wsb_zh_firered.py``):

  * full-list: alpha {1.0, 1.5, 2.0, 2.5, 3.0, 4.0} at FPR 0.01 (6 points;
    alpha 1.0 = sanity / glue-cache hit, alpha 4.0 = prior-run glue hit)
  * disc top-K: K {10, 30} x alpha {2.0, 4.0} at FPR 0.01 (4 points)
  * FPR-collapse confirmation: full-list alpha 4.0 at FPR 0.02 (1 point;
    must match the FPR 0.01 alpha-4.0 point exactly -- all FPRs resolve
    to utt threshold 1.0, so FPR is not an effective axis)''')

rep('''SANITY FIRST: alpha=4.0 / FPR=0.01 / full-list is evaluated before any
other point. It must (a) hit the decode cache (all 6 seed x set files
pre-existing) and (b) reproduce F.1b jepa_utt (recall 0.1567+-0.0024,
CER 0.2635+-0.0018) with seed-means within 0.001 of the central values.
Otherwise the sweep STOPS (exit 2), writing a sanity-only artifact.''',
'''SANITY FIRST: alpha=1.0 / FPR=0.01 / full-list (the actual F.1b
jepa_utt_gate decode; ``run_wsb_zh_firered.ALPHA_DEFAULT`` = 1.0) is
evaluated before any other point, reusing the glue decode cache via
``W.cache_path_for('jepa_utt_gate', 1.0, seed, 100, set, batch, n_rows)``.
It must (a) hit the decode cache (all 6 seed x set files pre-existing)
and (b) reproduce F.1b jepa_utt (recall 0.1567+-0.0024, CER
0.2635+-0.0018) with seed-means within 0.001 of the central values.
Otherwise the sweep STOPS (exit 2), writing a sanity-only artifact.''')

rep('SANITY = {"policy": "full_list", "fpr": 0.01, "alpha": 4.0, "K": None}',
    'SANITY = {"policy": "full_list", "fpr": 0.01, "alpha": 1.0, "K": None}')

rep('''def grid() -> list[dict]:
    pts = [{"policy": "full_list", "fpr": f, "alpha": a, "K": None}
           for f in (0.01, 0.02, 0.05) for a in (2.0, 4.0)]
    pts += [{"policy": "topk", "fpr": f, "alpha": 4.0, "K": k}
            for k in (10, 30) for f in (0.01, 0.02)]
    return pts''',
'''def grid() -> list[dict]:
    pts = [{"policy": "full_list", "fpr": 0.01, "alpha": a, "K": None}
           for a in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0)]
    pts += [{"policy": "topk", "fpr": 0.01, "alpha": a, "K": k}
            for k in (10, 30) for a in (2.0, 4.0)]
    pts += [{"policy": "full_list", "fpr": 0.02, "alpha": 4.0, "K": None}]
    return pts''')

rep('''def decode_set(bb, waves, p, seed, set_name, inj) -> tuple[list[str], bool]:
    # SANITY point reuses the glue runner's decode cache exactly
    # (W.cache_path_for('jepa_utt_gate', 4.0, seed, 100, set, batch, n_rows));
    # note only alpha=1.0 jepa_utt_gate decodes exist on disk, so a4
    # misses and are decoded + written in glue provenance format.
    glue = is_sanity(p)''',
'''def decode_set(bb, waves, p, seed, set_name, inj) -> tuple[list[str], bool]:
    # full_list at FPR 0.01 reuses the glue runner's decode cache exactly
    # (W.cache_path_for('jepa_utt_gate', alpha, seed, 100, set, batch,
    # n_rows)): FPR 0.01 == glue DEPLOY_FPR and injections come from the
    # same resolver (ns=(0, 100)), so alpha 1.0 (sanity) and alpha 4.0
    # (prior run) are cache hits -- no re-decode. Other points use the
    # policy cache.
    glue = p["policy"] == "full_list" and p["fpr"] == 0.01''')

rep('''    all_hit = all(c["pos"] and c["anti"] for c in sanity_res["cache_hits"])
    # all_hit dropped: no alpha=4.0 jepa_utt_gate decodes exist (only a1.0),
    # so the sanity point is decoded fresh into W.CACHE_DIR via
    # W.cache_path_for. Reproduction check is kept as the sole gate.
    ok = (abs(agg["hotword_recall"]["mean"] - F1B["recall"]) <= F1B["tolerance"]
          and abs(agg["cer"]["mean"] - F1B["cer"]) <= F1B["tolerance"])''',
'''    all_hit = all(c["pos"] and c["anti"] for c in sanity_res["cache_hits"])
    ok = (all_hit
          and abs(agg["hotword_recall"]["mean"] - F1B["recall"]) <= F1B["tolerance"]
          and abs(agg["cer"]["mean"] - F1B["cer"]) <= F1B["tolerance"])''')

rep('''               "note": "sanity point decoded but not reproduced "
                       "(cache-hit requirement dropped: no a4.0 "
                       "jepa_utt_gate decodes pre-existed); full grid "
                       "withheld per STOP rule"}''',
'''               "note": "sanity point (alpha 1.0, glue cache) not "
                       "reproduced / not all cache-hit; full grid "
                       "withheld per STOP rule"}''')
p.write_text(s)
print("patched OK")
