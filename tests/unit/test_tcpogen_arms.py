"""CPU-only unit tests for the TCPGen arm (experiments/tcpogen_arms.py).

Pure torch/numpy -- no transformers, no GPU, no model downloads (mirrors
tests/unit/test_afgbias_whisper.py style: brute-force references +
hand-computed checks). The port targets the official WhisperBiasing repo
(Sun et al., arXiv:2306.01942; whisper/model.py WhisperBiasing,
dataloader.py make_lexical_tree/BiasingProcessor, whisper/decoding.py
_main_loop), so the references below re-derive the repo formulas
independently (explicit python loops) rather than reusing port code.

Server-only parity checks (real HF tokenizer) are guarded with skipif.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))

import tcpogen_arms as tg

EOS = tg.EOS_ID  # 50257


# ---------------------------------------------------------------------------
# Fixtures: fake tokenizer + small module/trie builders
# ---------------------------------------------------------------------------

class FakeTok:
    """Tiny deterministic tokenizer.

    ids 1..6  -> ' a'..' f'   (word-initial: decode starts with a space)
    ids 11..16 -> 'aa'..'ff'  (continuations: no leading space)
    """

    WORD_START = {1: " a", 2: " b", 3: " c", 4: " d", 5: " e", 6: " f"}
    CONT = {11: "aa", 12: "bb", 13: "cc", 14: "dd", 15: "ee", 16: "ff"}

    def __init__(self):
        self.eos = EOS

    def decode(self, ids):
        out = []
        for i in ids:
            if i in self.WORD_START:
                out.append(self.WORD_START[i])
            elif i in self.CONT:
                out.append(self.CONT[i])
            elif i == EOS:
                out.append("<|endoftext|>")
            elif i == -100:
                out.append("<pad>")
            else:
                out.append(f"<{i}>")
        return "".join(out)

    def word_start(self, i: int) -> bool:
        return i in self.WORD_START


def make_mod(nvocab: int = 20, hiddim: int = 8, attndim: int = 4,
             Bdrop: float = 0.0, seed: int = 0) -> tg.TCPGenModule:
    torch.manual_seed(seed)
    tok = FakeTok()
    return tg.TCPGenModule(hiddim=hiddim, attndim=attndim, nvocab=nvocab,
                           Bdrop=Bdrop, word_start_fn=tok.word_start,
                           eos_id=EOS)


def trie_from(words: list, vocab: int = 30):
    wd = {w: i + 1 for i, w in enumerate(words)}
    return tg.make_lexical_tree(wd, {i: i for i in range(vocab)}, -1)


def step(mod, yseq, trees, orig):
    return mod.step_prefix(torch.tensor(yseq, dtype=torch.long), trees, orig)


# ---------------------------------------------------------------------------
# make_lexical_tree (dataloader.py verbatim port)
# ---------------------------------------------------------------------------

def test_make_lexical_tree_structure():
    root = trie_from([(1, 2), (1, 3), (4,)])
    assert root[1] == -1 and root[2] is None
    assert set(root[0].keys()) == {1, 4}
    n1 = root[0][1]
    assert n1[1] == -1                      # not a word end
    assert set(n1[0].keys()) == {2, 3}      # prefix sharing under token 1
    assert n1[0][2][1] == 1 and n1[0][3][1] == 2
    assert root[0][4][1] == 3
    # merged span over wids 1,2: (min(0, 1), max(1, 2)) = (0, 2)
    assert n1[2] == (0, 2)
    # unknown-subword filter: token 99 not in chardict -> word skipped
    root2 = trie_from([(99,)], vocab=30)
    assert root2[0] == {}


# ---------------------------------------------------------------------------
# step_prefix (whisper/model.py get_step_biasing_embs_prefix)
# ---------------------------------------------------------------------------

def test_step_word_start_in_root_descends():
    root = trie_from([(1, 2), (1, 3), (4,)])
    mod = make_mod()
    sm, trees, pgm, bt, idx = step(mod, [1], [root], [root])
    assert trees[0] is root[0][1]           # descended into node for token 1
    assert idx[0].tolist() == [2, 3, mod.nvocab]   # children + ooKB pad
    assert pgm == [0]
    assert sm.tolist() == [[0, 0, 0]]       # 2 real + last-slot-unmasked quirk
    assert bt[0, 0, 2] == 1 and bt[0, 1, 3] == 1 and bt[0, 2, mod.nvocab] == 1
    assert bt.sum() == 3


def test_step_word_start_not_in_root_resets():
    root = trie_from([(1, 2), (4,)])
    mod = make_mod()
    sm, trees, pgm, bt, idx = step(mod, [5], [root], [root])
    # repo resets via origTries[i].copy() -- shallow list copy, shared dict
    assert trees[0] is not root and trees[0][0] is root[0]
    assert idx[0].tolist() == [1, 4, mod.nvocab]
    assert pgm == [0]


def test_step_midword_continue_and_word_end_extension():
    root = trie_from([(1, 11), (1, 12), (4,)])
    mod = make_mod()
    _, trees, _, _, _ = step(mod, [1], [root], [root])
    n1 = trees[0]
    assert set(n1[0].keys()) == {11, 12}
    # continuation token 11 -> word-end node; children [] extended with root
    # keys [1, 4] (repo: index_list[-1].extend(root keys) when word_id != -1)
    sm, trees2, pgm, bt, idx = step(mod, [11], [n1], [root])
    assert idx[0].tolist() == [1, 4, mod.nvocab]
    assert pgm == [0]
    # non-word-end continuation: child exists, word_id == -1 -> NO extension
    root_b = trie_from([(1, 11, 12)])
    _, t_b, _, _, _ = step(mod, [1], [root_b], [root_b])
    # t_b is already the new_trees LIST -> pass it through un-nested
    _, _, _, _, idx_b = step(mod, [11], t_b, [root_b])
    assert idx_b[0].tolist() == [12, mod.nvocab]


def test_step_unknown_eos_padding_branches():
    root = trie_from([(1, 2)])
    mod = make_mod()
    # unknown continuation token -> reset to root
    _, trees, pgm, _, idx = step(mod, [99], [root], [root])
    assert trees[0][0] is root[0] and idx[0][0].item() == 1 and pgm == [0]
    # eos -> reset to root (repo char_idx == self.eos branch)
    _, trees, pgm, _, idx = step(mod, [EOS], [root], [root])
    assert trees[0][0] is root[0] and idx[0][0].item() == 1 and pgm == [0]
    # padding (-100): else-branch reset AND p_gen_mask == 1
    _, trees, pgm, _, idx = step(mod, [-100], [root], [root])
    assert trees[0][0] is root[0] and pgm == [1]


def test_step_mask_pattern_and_ooKB_padding_multirow():
    # row 0 root has 3 children, row 1 root has 1 -> maxlen = 3 + 1 = 4
    root0 = trie_from([(1,), (2,), (3,)])
    root1 = trie_from([(4,)])
    mod = make_mod()
    sm, trees, pgm, bt, idx = step(mod, [99, 99], [root0, root1],
                                   [root0, root1])
    assert sm.tolist() == [[0, 0, 0, 0], [0, 1, 1, 0]]
    assert idx[0].tolist() == [1, 2, 3, mod.nvocab]
    assert idx[1].tolist() == [4, mod.nvocab, mod.nvocab, mod.nvocab]
    # last slot is ALWAYS unmasked (repo quirk): it carries the ooKB gap mass
    assert sm[:, -1].tolist() == [0, 0]


def test_back_transform_duplicate_indices():
    # word (1,) makes node(1) a word end; word (1,1) adds child 1 under it
    # -> the word-end extension re-adds root key 1 -> duplicate index in row.
    root = trie_from([(1,), (1, 1)])
    mod = make_mod()
    _, trees, _, bt, idx = step(mod, [1], [root], [root])
    # node(1): children {1}, word_id == 1 -> idx = [1] + root keys [1]
    assert idx[0].tolist() == [1, 1, mod.nvocab]
    assert bt[0, 0, 1] == 1 and bt[0, 1, 1] == 1   # both positions scatter
    assert bt[0, 2, mod.nvocab] == 1
    assert bt[0].sum() == 3


# ---------------------------------------------------------------------------
# kb_map (get_meetingKB_emb_map) vs independent brute-force loops
# ---------------------------------------------------------------------------

def test_kb_map_bruteforce():
    torch.manual_seed(7)
    B, m, d, nv = 3, 5, 6, 12
    mod = make_mod(nvocab=nv, hiddim=d, attndim=4)
    mod.eval()
    emb = torch.randn(nv + 1, d)
    idx = torch.randint(0, nv + 1, (B, m))
    # ensure the last slot of each row is the ooKB id (repo padding layout)
    idx[:, -1] = nv
    mask = torch.zeros(B, m, dtype=torch.uint8)
    mask[:, 1:3] = 1                       # mask some middle slots
    bt = torch.zeros(B, m, nv + 1)
    for b in range(B):
        for j in range(m):
            bt[b, j, idx[b, j]] = 1
    q = torch.randn(B, 4)
    hptr, tcpgen = mod.kb_map(q, mask, bt, idx, emb)

    with torch.no_grad():
        KB = mod.Kproj(emb[idx])            # (B, m, attndim=4); Bdrop=0
        h_ref = torch.zeros(B, 4)           # h_ptr lives in ATTNDIM space
        t_ref = torch.zeros(B, nv + 1)
        for b in range(B):
            scores = []
            for j in range(m):
                s = float((KB[b, j] * q[b]).sum() / math.sqrt(4))
                scores.append(-1e9 if mask[b, j] else s)
            w = F.softmax(torch.tensor(scores), dim=-1)
            for j in range(m - 1):          # hptr EXCLUDES the last slot
                h_ref[b] += w[j] * KB[b, j]
            for j in range(m):
                t_ref[b, idx[b, j]] += w[j]
    assert torch.allclose(hptr, h_ref, atol=1e-5)
    assert torch.allclose(tcpgen, t_ref, atol=1e-5)
    assert torch.allclose(tcpgen.sum(-1), torch.ones(B), atol=1e-5)
    # masked slots carry ~0 weight
    assert float(tcpgen.abs().max()) <= 1.0 + 1e-6


def test_kb_map_single_slot_zeros_hptr():
    mod = make_mod(nvocab=8, hiddim=6, attndim=4)
    mod.eval()
    emb = torch.randn(9, 6)
    idx = torch.tensor([[8]])              # only the ooKB slot
    mask = torch.zeros(1, 1, dtype=torch.uint8)
    bt = torch.zeros(1, 1, 9)
    bt[0, 0, 8] = 1
    q = torch.randn(1, 4)
    hptr, tcpgen = mod.kb_map(q, mask, bt, idx, emb)
    assert torch.all(hptr == 0)            # repo: size(1) == 1 -> zeros
    assert torch.allclose(tcpgen, torch.tensor([[0.] * 8 + [1.]]))


# ---------------------------------------------------------------------------
# Eq.(3) interpolation + N=0 empty-trie reduction
# ---------------------------------------------------------------------------

def test_interpolation_identities():
    torch.manual_seed(3)
    B, V = 4, 10
    ptr = torch.rand(B, V + 1)
    ptr = ptr / ptr.sum(-1, keepdim=True)
    mdl = F.softmax(torch.randn(B, V), dim=-1)
    interp = tg.TCPGenModule.interpolate

    # general formula (decoding.py: ptr*pg + mdl*(1 - pg + gap*pg))
    pg = torch.rand(B, 1)
    gap = ptr[:, -1:] * pg
    ref = ptr[:, :-1] * pg + mdl * (1 - pg + gap)
    assert torch.allclose(interp(ptr, mdl, pg), ref, atol=1e-6)
    # simplex: sums to 1 for any pg
    assert torch.allclose(interp(ptr, mdl, pg).sum(-1), torch.ones(B),
                          atol=1e-5)
    # pg = 0 -> pure model distribution
    assert torch.allclose(interp(ptr, mdl, torch.zeros(B, 1)), mdl,
                          atol=1e-6)
    # all gap mass (empty trie / N=0) -> pure model distribution, any pg
    ptr_gap = torch.zeros(B, V + 1)
    ptr_gap[:, -1] = 1.0
    assert torch.allclose(interp(ptr_gap, mdl, torch.rand(B, 1)), mdl,
                          atol=1e-6)
    # pg = 1, gap = 0 -> pure pointer distribution
    ptr_nogap = ptr.clone()
    ptr_nogap[:, -1] = 0.0
    ptr_nogap[:, :-1] = ptr_nogap[:, :-1] / ptr_nogap[:, :-1].sum(
        -1, keepdim=True)
    assert torch.allclose(interp(ptr_nogap, mdl, torch.ones(B, 1)),
                          ptr_nogap[:, :-1], atol=1e-6)


def test_empty_trie_decode_step_equals_unbiased():
    """N=0/empty-list rows decode EXACTLY to the unbiased distribution."""
    torch.manual_seed(11)
    mod = make_mod(nvocab=20, hiddim=8, attndim=4)
    mod.eval()
    empty = trie_from([])
    B = 2
    trees = [empty.copy() for _ in range(B)]
    orig = [empty.copy() for _ in range(B)]
    h = torch.randn(B, 8)
    scores = torch.randn(B, 20)
    yseq = torch.tensor([1, 4])            # word-start ids, not in empty root
    emb = torch.randn(21, 8)
    # monkeypatch emb_table gathering: use the module's own table layout
    emb_full = mod.emb_table(emb[:20])
    _, log_probs = mod.decode_step(h, yseq, trees, orig, scores, emb_full)
    ref = F.log_softmax(scores.float(), dim=-1)
    assert log_probs.shape == scores.shape
    assert torch.allclose(log_probs, ref, atol=1e-4)


# ---------------------------------------------------------------------------
# calc_ptr_loss (whisper/model.py verbatim) vs manual NLL
# ---------------------------------------------------------------------------

def test_calc_ptr_loss_manual():
    torch.manual_seed(5)
    B, T, V = 2, 5, 12
    mod = make_mod(nvocab=V, hiddim=8, attndim=4)
    ptr = torch.rand(B, T, V + 1)
    ptr = ptr / ptr.sum(-1, keepdim=True)
    mdl = F.softmax(torch.randn(B * T, V), dim=-1)
    pg = torch.rand(B, T, 1)
    mask = torch.zeros(B, T)
    mask[:, -1] = 1                        # padding position masked
    targets = torch.randint(0, V, (B, T))
    targets[:, -1] = -100
    loss, pf = mod.calc_ptr_loss(ptr, mdl, pg, mask, targets.reshape(-1))

    pgm = pg.squeeze(-1).masked_fill(mask.bool(), 0).reshape(-1, 1)
    comp = ptr[:, :, -1].reshape(B * T, -1) * pgm
    pf_ref = (ptr[:, :, :-1].reshape(B * T, -1) * pgm
              + mdl * (1 - pgm + comp))
    nll = F.nll_loss(torch.log(pf_ref + 1e-9), targets.reshape(-1),
                     ignore_index=-100, reduction='none')
    ref_loss = nll.sum() / (nll != 0).sum()   # repo nonzero-count quirk
    assert torch.allclose(pf, pf_ref, atol=1e-6)
    assert torch.allclose(loss, ref_loss)
    assert float(loss) > 0 and torch.isfinite(loss)


# ---------------------------------------------------------------------------
# train_forward: slice/ordering alignment + gradients + determinism
# ---------------------------------------------------------------------------

def _tiny_setup(B=2, T=6, sotlen=4, V=20, seed=1):
    torch.manual_seed(seed)
    mod = make_mod(nvocab=V, hiddim=8, attndim=4)
    hidden = torch.randn(B, T, 8)
    logits = torch.randn(B, T, V)
    targets = torch.full((B, T), -100, dtype=torch.long)
    targets[:, :sotlen] = torch.tensor([1, 2, 3, 4])
    targets[:, sotlen] = torch.randint(11, 17, (B,))   # supervised content
    # positions sotlen+1.. stay -100 (padding -> ignored by the loss)
    mask = targets != -100
    root = trie_from([(11,), (12,), (13,)])
    emb = mod.emb_table(torch.randn(V, 8))
    return mod, hidden, logits, targets, mask, root, emb, sotlen


def test_train_forward_slice_alignment_pg_zero():
    """With P_gen ~ 0 the loss input reduces to the model distribution, so
    p_final rows must equal softmax(logits[:, sotlen-1:-1]) in row-major
    (batch, position) order -- pins the slice + reshape alignment."""
    mod, hidden, logits, targets, mask, root, emb, sotlen = _tiny_setup()
    mod.eval()
    with torch.no_grad():
        mod.pointer_gate.weight.zero_()
        mod.pointer_gate.bias.fill_(-50.0)     # sigmoid(-50) ~ 0
        loss, pf = mod.train_forward(hidden, logits, targets, mask, root,
                                     sotlen, emb)
    T = logits.shape[1]
    mdl = F.softmax(logits[:, sotlen - 1:-1], dim=-1)   # (B, T-sotlen, V)
    assert pf.shape == (2 * (T - sotlen), logits.shape[-1])
    for b in range(2):
        for p in range(T - sotlen):
            row = b * (T - sotlen) + p
            assert torch.allclose(pf[row], mdl[b, p], atol=1e-4)
    assert torch.isfinite(loss)


def test_train_forward_gradients_and_determinism():
    mod, hidden, logits, targets, mask, root, emb, sotlen = _tiny_setup()
    mod.train()                               # Bdrop = 0 -> deterministic
    loss1, _ = mod.train_forward(hidden, logits, targets, mask, root,
                                 sotlen, emb)
    loss1.backward()
    grads = {name: p.grad for name, p in mod.named_parameters()
             if p.grad is not None}
    assert set(grads) >= {"Qproj.weight", "Kproj.weight",
                          "pointer_gate.weight", "ooKBemb.weight"}
    for g in grads.values():
        assert torch.isfinite(g).all()
    assert float(loss1) > 0
    # frozen-backbone inputs must NOT accumulate grads through the head
    assert hidden.requires_grad is False and logits.requires_grad is False
    # determinism (Bdrop=0, same inputs)
    mod2, *_ = _tiny_setup()
    mod2.load_state_dict(mod.state_dict())
    mod2.train()
    loss2, _ = mod2.train_forward(hidden, logits, targets, mask, root,
                                  sotlen, emb)
    assert torch.allclose(loss1, loss2)


def test_train_forward_padding_ignored():
    """-100 padded positions must not contribute (ignore_index + mask)."""
    mod, hidden, logits, targets, mask, root, emb, sotlen = _tiny_setup()
    mod.eval()
    loss_a, _ = mod.train_forward(hidden, logits, targets, mask, root,
                                  sotlen, emb)
    # promoting a padded position to a real token ADDS a supervised term ->
    # the loss must change (padding vs content asymmetry)
    t3 = targets.clone()
    t3[:, sotlen + 1] = 11
    m3 = t3 != -100
    loss_b, _ = mod.train_forward(hidden, logits, t3, m3, root, sotlen, emb)
    assert not torch.allclose(loss_a, loss_b)
    assert torch.isfinite(loss_a) and torch.isfinite(loss_b)


# ---------------------------------------------------------------------------
# decode_step: state advance, row independence, dtype
# ---------------------------------------------------------------------------

def test_decode_step_state_advance_and_row_independence():
    torch.manual_seed(13)
    mod = make_mod(nvocab=20, hiddim=8, attndim=4)
    mod.eval()
    root_a = trie_from([(1, 11)])
    root_b = trie_from([(2, 12)])
    trees = [root_a.copy(), root_b.copy()]
    orig = [root_a.copy(), root_b.copy()]
    h = torch.randn(2, 8)
    scores = torch.zeros(2, 20)              # identical model dist both rows
    emb = mod.emb_table(torch.randn(20, 8))
    trees, lp1 = mod.decode_step(h, torch.tensor([1, 2]), trees, orig,
                                 scores, emb)
    assert trees[0] is root_a[0][1] and trees[1] is root_b[0][2]
    # identical scores but different tries -> different outputs per row
    assert not torch.allclose(lp1[0], lp1[1])
    # fp16 scores -> fp16 output, finite
    lp2 = mod.decode_step(h, torch.tensor([11, 12]), trees, orig,
                          scores.half(), emb)[1]
    assert lp2.dtype == torch.float16
    assert torch.isfinite(lp2.float()).all()


class FakeCapture:
    def __init__(self, latest=None):
        self.latest = latest
        self.n_calls = 0


def test_logits_processor_paths():
    torch.manual_seed(17)
    mod = make_mod(nvocab=20, hiddim=8, attndim=4)
    mod.eval()
    root = trie_from([(1, 11), (2, 12)])
    embed = torch.randn(20, 8)
    device = torch.device("cpu")
    cap = FakeCapture(torch.randn(2, 8))
    proc = tg.TcpGenLogitsProcessor(mod, cap, [root.copy(), root.copy()],
                                    embed, device)
    input_ids = torch.tensor([[50258, 50364], [50258, 50364]])
    scores = torch.randn(2, 20)
    out = proc(input_ids, scores)
    assert out.shape == scores.shape and out.dtype == scores.dtype
    assert torch.isfinite(out).all()
    # capture missing -> pass-through + mismatch counter
    cap2 = FakeCapture(None)
    proc2 = tg.TcpGenLogitsProcessor(mod, cap2, [root.copy()], embed, device)
    out2 = proc2(input_ids[:1], scores[:1])
    assert torch.equal(out2, scores[:1]) and proc2.mismatch == 1
    # batch mismatch -> pass-through + counter
    cap3 = FakeCapture(torch.randn(3, 8))
    proc3 = tg.TcpGenLogitsProcessor(mod, cap3, [root.copy()], embed, device)
    out3 = proc3(input_ids[:1], scores[:1])
    assert torch.equal(out3, scores[:1]) and proc3.mismatch == 1


# ---------------------------------------------------------------------------
# Data plumbing: case doubling, distractors, fake capitalisation, targets
# ---------------------------------------------------------------------------

def test_build_bias_word_tuples_case_doubling_and_dedup():
    enc_map = {" alpha": (1, 2), " Alpha": (3, 4), " beta": (5, 6),
               " Beta": (5, 6), " gamma": (7,)}
    encode_fn = lambda t: enc_map.get(t, (99,))  # noqa: E731
    out = tg.build_bias_word_tuples(encode_fn, ["alpha", "BETA", "gamma"])
    assert (1, 2) in out and (3, 4) in out        # lower + capitalized
    assert out.count((5, 6)) == 1                 # beta lower == cap -> dedup
    assert out.count((99,)) == 1                  # gamma fallback dedup
    assert out.index((1, 2)) < out.index((5, 6))  # order preserved
    assert tg.build_bias_word_tuples(encode_fn, []) == []


def test_insert_distractors_semantics():
    utt = [(i,) for i in range(1, 11)]
    pool = [(100 + i,) for i in range(50)]
    # no drop, truncate -> first nd of utt (utt entries come first)
    out = tg.insert_distractors(utt, pool, 3, 0.0, random.Random(0))
    assert out == [(1,), (2,), (3,)]
    # drop 30% + fill to 12, no duplicates, deterministic per seed
    a = tg.insert_distractors(utt, pool, 12, 0.3, random.Random(42))
    b = tg.insert_distractors(utt, pool, 12, 0.3, random.Random(42))
    assert a == b and len(a) == 12 and len(set(a)) == 12
    kept = sum(1 for x in a if x in utt)
    assert 4 <= kept <= 9                    # ~70% of 10 survive the drop
    # pool smaller than nd -> full pool appended, still truncated
    out2 = tg.insert_distractors(utt, pool[:5], 12, 0.0, random.Random(1))
    assert len(out2) == 12 and len(set(out2)) == 12


def test_fake_capitalize():
    rng = random.Random(0)
    cases0, cases1 = set(), set()
    for _ in range(300):
        out = tg.fake_capitalize("Forwards AHA other things",
                                 ["forwards", "aha"], rng).split()
        cases0.add(out[0])
        cases1.add(out[1])
        assert out[2] == "other" and out[3] == "things"   # untouched
    assert cases0 == {"forwards", "Forwards"}     # p=0.5 both cases seen
    assert cases1 == {"aha", "Aha"}


def test_build_target_ids_and_pad():
    enc = lambda t: [1, 2] if t == " hello" else [3]  # noqa: E731
    sot = [50258, 50259, 50360, 50364]
    ids = tg.build_target_ids(enc, "hello", sot)
    assert ids == sot + [1, 2] + [EOS]
    target, mask = tg.pad_targets([ids, sot + [3, EOS]], torch.device("cpu"))
    assert target.shape == (2, 7)
    # row 1 has 6 tokens -> one -100 pad at the end
    assert target[1, 6].item() == -100
    assert mask[1].tolist() == [True] * 6 + [False]
    assert mask[0].tolist() == [True] * 7


# ---------------------------------------------------------------------------
# Constants + prompt-id parity (fake tokenizer here; real one server-side)
# ---------------------------------------------------------------------------

def test_constants():
    assert tg.EOS_ID == 50257
    assert tg.SOT_LEN == 4
    assert tg.EXPECTED_PROMPT_IDS == (50258, 50259, 50360, 50364)
    assert tg.ATTN_DIM == 256 and tg.B_DROP == 0.1


def test_decoder_prompt_ids_parity_and_failure():
    class Tok:
        decoder_start_token_id = 50258

        def get_decoder_prompt_ids(self, language, task, no_timestamps):
            return [(1, 50259), (2, 50360), (3, 50364)]

    assert tg.decoder_prompt_ids(Tok()) == [50258, 50259, 50360, 50364]

    class BadTok(Tok):
        def get_decoder_prompt_ids(self, language, task, no_timestamps):
            return [(1, 50259), (2, 50360)]      # missing notimestamps

    with pytest.raises(RuntimeError):
        tg.decoder_prompt_ids(BadTok())


def test_lecun_init():
    torch.manual_seed(0)
    mod = tg.TCPGenModule(hiddim=64, attndim=32, nvocab=100,
                          word_start_fn=lambda i: False)
    for p in (mod.Qproj.bias, mod.Kproj.bias, mod.pointer_gate.bias):
        assert torch.all(p == 0)
    std = mod.Qproj.weight.std().item()          # fan_in = hiddim = 64
    assert 0.09 < std < 0.18                     # ~ 1/sqrt(64) = 0.125
    assert mod.ooKBemb.weight.shape == (1, 64)


# ---------------------------------------------------------------------------
# Server-only: real HF tokenizer parity (skipped locally)
# ---------------------------------------------------------------------------

_MODELS_DIR = Path(__file__).resolve().parents[2] / "models" / \
    "whisper-large-v3"


def _hf_tokenizer_available() -> bool:
    try:
        import transformers  # noqa: F401
    except ImportError:
        return False
    return (_MODELS_DIR / "config.json").exists()


@pytest.mark.skipif(not _hf_tokenizer_available(),
                    reason="needs transformers + local whisper-large-v3")
def test_hf_tokenizer_parity():
    from transformers import WhisperTokenizer
    tok = WhisperTokenizer.from_pretrained(str(_MODELS_DIR),
                                           local_files_only=True)
    assert tok.eos_token_id == EOS
    assert tg.decoder_prompt_ids(tok) == list(tg.EXPECTED_PROMPT_IDS)
    encode_fn = lambda t: tok(t, add_special_tokens=False)["input_ids"]  # noqa: E731
    for word in ("cloud", "franklin", "wavering", "sophia"):
        ids = encode_fn(" " + word)
        assert tok.decode(ids) == " " + word        # round-trip, word-start
        assert tok.decode(ids).startswith(" ")      # repo word-start predicate
        # case doubling yields >= 1 tuple per word (lower and/or cap form)
        assert len(tg.build_bias_word_tuples(encode_fn, [word])) >= 1