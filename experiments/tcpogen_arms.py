"""TCPGen tree-constrained biasing arm -- faithful port for the JEPA-Bias
unified harness (EN track only; the ZH track is unaffected, single-track
method per the track-grouping decision).

Source method
-------------
TCPGen ("tree-constrained pointer generator") as adapted to Whisper in
    Sun, Zheng, Zhang & Woodland, "Can Contextual Biasing Remain Effective
    with Whisper and GPT-2?", arXiv:2306.01942 (2023), University of
    Cambridge. Official code: github.com/BriansIDP/WhisperBiasing (the
    repo vendored openai-whisper fork; MIT). TCPGen itself originates from
    the same authors' ASRU 2021 / Interspeech 2022 papers (repo refs
    [14]/[21]); the GNN variant (repo ref [21]) is NOT used -- the repo's
    LibriSpeech recipe (train_large.sh / decoding.sh) runs GNNtype="none".

Mechanism (paper sections -> code in this file)
-----------------------------------------------
* §3.1 Eq.(1)-(2): scaled dot-product attention of the decoder query
  q = W_q h_dec over the embedding-table rows of the valid trie-node
  wordpieces (plus one out-of-KB slot), masked to invalid slots ->
  P_ptr; h_ptr = sum_j P_ptr_j v_j.          -> TCPGenModule.kb_map
* §3.2 Eq.(3): P(y) = P_ptr(y) P_gen + P_mdl(y) (1 - P_gen + P_ptr_gap
  P_gen), where P_ptr_gap is the out-of-KB slot mass ("the gap to 1 ...
  indicates not in the KB", whisper/model.py calc_ptr_loss comment).
  Decoding applies exactly this interpolation to the (logit-filtered)
  model distribution (whisper/decoding.py _main_loop).
* §3.2 Eq.(4)-(5): P_gen = sigmoid(W_g [h_ptr ; h_dec]) (no-GPT branch;
  GPT-2 rescoring Eq.(6) is an OPTIONAL add-on -- decoding.sh leaves
  --use_gpt2 commented out and Table 1's "Whisper large + TCPGen" rows
  do not use it; this arm implements the base method only).
  NOTE: paper Eq.(4) shows ReLU(W h_dec) but the official code applies
  NO activation (whisper/model.py: query = Bdrop(Qproj(hidden)); grep
  confirms zero ReLU in the repo). We follow the code -- the artifact
  that produced the reported numbers. Documented deviation D6.
* §3.2 Eq.(4)/(training): query = Bdrop(Qproj(h_dec)) during training
  (Bdrop=0.1, train.py), identity at decoding (module.eval()).
* Whisper stays FROZEN; only TCPGen parameters are updated (§3.2: "the
  entire Whisper model is frozen and only parameters in TCPGen are
  updated"; train.py runs the backbone under torch.no_grad()).
* Training objective (whisper/model.py calc_ptr_loss): NLL of the
  interpolated p_final against teacher-forced targets, ignore_index=-100,
  normalized by the nonzero count (repo quirk, ported verbatim).
* Trie (§2.2, dataloader.py make_lexical_tree): node = [children dict,
  word_id, word_span]; word-end nodes carry word_id; make_lexical_tree
  is ported verbatim.
* Case doubling (§4.1 note + dataloader.py): every bias word contributes
  BOTH ' word' and ' Word' token sequences (Whisper BPE is case
  sensitive). Ported in build_bias_word_tuples.
* Training distractors (dataloader.py BiasingProcessor.insert_distractors
  + train_large.sh): per batch, merged blist -> drop 30% (dropentry) ->
  append non-duplicate samples from the error-word pool (rareword_error
  .txt) -> truncate to maxKBlen=100 entries; ONE tree per batch shared
  across rows (train.py lextrees = [lextree]*B; advance is read-only so
  sharing is safe).
* Decoding fusion order (whisper/decoding.py _main_loop): logit filters
  -> modeldist = softmax(logits) -> interpolate Eq.(3) -> log -> beam/
  greedy update. HF generate applies its own internal suppression in the
  same processor slot; suppressed special ids are never trie keys for
  plain-word bias lists, so the interaction matches the repo's
  suppress-then-bias order.

HF-backbone adaptation (harness hard clauses; deviations documented)
--------------------------------------------------------------------
D1  Backbone = HF whisper-large-v3 (frozen, fp16) via whisper_asr.
    WhisperASR -- the same frozen backbone as every other arm. The repo
    used its vendored openai-whisper "large"; TCPGen consumes only final
    decoder hidden states + the (tied) embedding table + model logits,
    all of which exist with identical semantics on HF:
      - HF decoder last_hidden_state is POST-LayerNorm (verified in
        modeling source; repo get_states returns x = ln(x)) ;
      - HF proj_out has NO bias and is tied to decoder.embed_tokens
        (verified on server) -> logits = h @ emb.T exactly like the repo's
        TextDecoder.get_states tied computation;
      - sot prompt ids identical on both sides: [50258 startoftranscript,
        50259 en, 50360 transcribe, 50364 notimestamps], sotlen=4;
        eos=50257 (verified on server).
D2  Features: HF WhisperProcessor mel (128 bins, 3000 frames, zero-pad
    to 30 s) instead of the repo's openai-whisper 80-bin log-mel dumps.
    Forced by the backbone; TCPGen never touches features (the repo's
    dump_feature.py pipeline is not used).
D3  Vocab: nvocab = HF config.vocab_size = 51866 (repo openai-whisper
    multilingual large: 51865). The +1 is HF embedding padding; the
    out-of-KB slot sits at index nvocab either way -> mechanism identical.
    chardict = identity over the full HF vocab (repo: identity over the
    tokenizer vocab); EN bias-word ids are < 50257 on both sides, so
    make_lexical_tree's unknown-subword filter behaves identically.
D4  Decoding: greedy (num_beams=1, batch 8, max_new_tokens=128) = the
    unified-harness convention shared by ALL arms (repo decoding.sh used
    beamsize 50 for its n-best/GPT-2-rescoring path; Table-1 TCPGen rows
    are single-hypothesis). The Eq.(3) math is search-agnostic; the
    returned interpolated log-probs preserve the argmax of p_final.
D5  Eval bias lists = the harness protocol (run_v2_core.bias_lists_for:
    true hotword first + seeded distractors, N in {0,100,500,1000,2000},
    identical lists across arms) instead of the repo's test-time
    reference-rare-word + 1000-distractor lists. Case doubling (§4.1 note
    above) is applied per word, so a trie holds <= 2N entries. N=0 with
    an empty list degrades EXACTLY to the unbiased model distribution
    (all pointer mass on the ooKB slot; Eq.(3) reduces to P_mdl) --
    unit-tested; the runner mirrors ws2's empty-list -> first-pass
    shortcut (mathematically identical, verified by test).
D6  No ReLU on the query (paper Eq.(4) vs official code -- see above).
D7  Training data = the paper's own corpus: arrow train.100 split
    (28,539 utterances = LibriSpeech train-clean-100; ids join 1:1 with
    the repo's train_clean_100_error.json after stripping the
    "librispeech_rare5k:" prefix -- verified on server, 0/500 text
    mismatches) + the repo's error-based per-utterance blists +
    rareword_error.txt distractor pool (both vendored under
    experiments/data/tcpogen/, gitignored). Hyperparameters =
    train_large.sh verbatim (lr 5e-4, batch 8, accumgrad 10, 30 epochs,
    decay_pct 0.2, warmup_pct 0.0, Adam, attndim 256, Bdrop 0.1,
    maxKBlen 100, dropentry 0.3, seed 123).
    Deviations: (a) the repo's random.seed(1) hardcode -> both RNG
    streams seeded from the run seed (reproducibility; distribution
    identical); (b) no dev_error.json is shipped by the repo -> no
    dev-accuracy best-checkpoint selection; per-epoch snapshots + final
    are saved (the lr schedule anneals to ~0 by epoch 30, so the final
    snapshot is the intended endpoint); (c) the repo's train.py zeroes
    grads EVERY iteration while stepping every accumgrad iterations --
    gradient accumulation is effectively step-skipping in the released
    code; ported VERBATIM (this is the artifact that produced the
    paper's numbers).
D8  GPT-2 rescoring (Eq.(6), repo --use_gpt2/--lm_weight/--ilm_weight)
    excluded: optional add-on, commented out in the repo's own decode
    recipe, and the harness is single-pass (no n-best infrastructure for
    any arm). GPT-2 is off-the-shelf (never trained) -- its exclusion
    does not touch the trained-component scope.
D9  Training backbone precision: fp16 backbone (harness convention +
    afgbias precedent of fp16 cached hidden states) with h_dec/logits
    cast to fp32 for all TCPGen math; the repo trained with an fp32
    backbone. Eval is fp16 for every arm (condition-matched).
D10 ZH track: n/a. TCPGen is Whisper-specific (GPT-2-BPE wordpiece trie
    over the decoder embedding table); FireRedASR-LLM-L has a different
    tokenizer/embedding space. Marked N/A on the ZH side of the main
    table per the track-grouping decision.

GPU policy: this module is CPU-safe at import time (stdlib/numpy/torch
only; transformers is imported lazily inside functions) so the unit
tests run without a GPU or model download.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Constants (verified against BOTH tokenizers on the server, 2026-12-26)
# ---------------------------------------------------------------------------
ARM = "tcpogen_en"
TAG = "tcpogen"

EOS_ID = 50257            # <|endoftext|> -- openai-whisper AND HF whisper
SOT_LEN = 4               # [startoftranscript, en, transcribe, notimestamps]
EXPECTED_PROMPT_IDS = (50258, 50259, 50360, 50364)
EXPECTED_HF_VOCAB = 51866  # HF whisper-large-v3 config.vocab_size
D_DEC = 1280              # decoder hidden dim (repo hiddim = n_text_state)
ATTN_DIM = 256            # repo attndim default (train.py / decoding.sh)
B_DROP = 0.1              # repo train.py hardcode


def decoder_prompt_ids(tokenizer, lang: str = "en",
                       start_id: int | None = None) -> list[int]:
    """HF generate's decoder prompt: [decoder_start] + forced prompt ids.

    Mirrors the repo's sot_sequence_including_notimestamps for en/transcribe
    (verified id-by-id: 50258/50259/50360/50364). Asserts the ids equal the
    verified parity constants -- fail loudly rather than silently mis-train.
    """
    start = int(start_id if start_id is not None
                else getattr(tokenizer, "decoder_start_token_id", None)
                or 50258)
    prompt = tokenizer.get_decoder_prompt_ids(
        language=lang, task="transcribe", no_timestamps=True)
    ids = [start] + [int(i) for _, i in sorted(prompt)]
    if tuple(ids) != EXPECTED_PROMPT_IDS:
        raise RuntimeError(
            f"decoder prompt {ids} != verified parity ids "
            f"{list(EXPECTED_PROMPT_IDS)} (openai-whisper sot_sequence == "
            "HF generate prompt; see module docstring D1)")
    return ids


# ---------------------------------------------------------------------------
# Verbatim ports from the official repo
# ---------------------------------------------------------------------------

def lecun_normal_init_parameters(module: nn.Module) -> None:
    """LeCun-normal init (whisper/model.py, verbatim)."""
    for p in module.parameters():
        data = p.data
        if data.dim() == 1:
            data.zero_()
        elif data.dim() == 2:
            n = data.size(1)
            stdv = 1.0 / math.sqrt(n)
            data.normal_(0, stdv)
        elif data.dim() in (3, 4):
            n = data.size(1)
            for k in data.size()[2:]:
                n *= k
            stdv = 1.0 / math.sqrt(n)
            data.normal_(0, stdv)
        else:
            raise NotImplementedError


def make_lexical_tree(word_dict: dict, subword_dict: dict, word_unk: int):
    """Build the trie (dataloader.py make_lexical_tree, verbatim).

    Node layout: [children dict (token id -> node), word_id, word_span].
    """
    root = [{}, -1, None]
    for w, wid in word_dict.items():
        if wid > 0 and wid != word_unk:
            if True in [c not in subword_dict for c in w]:
                continue
            succ = root[0]
            for i, c in enumerate(w):
                cid = subword_dict[c]
                if cid not in succ:
                    succ[cid] = [{}, -1, (wid - 1, wid)]
                else:
                    prev = succ[cid][2]
                    succ[cid][2] = (min(prev[0], wid - 1), max(prev[1], wid))
                if i == len(w) - 1:
                    succ[cid][1] = wid
                succ = succ[cid][0]
    return root


def insert_distractors(uttblist: list, pool: list, ndistractors: int,
                       drop: float, rng: random.Random) -> list:
    """Training-time distractor insertion (dataloader.py, verbatim logic).

    Drop `drop` fraction of the utterance batch list, append non-duplicate
    samples from the (case-doubled) pool, truncate to ndistractors.
    """
    if drop > 0:
        uttblist = rng.sample(uttblist, int(len(uttblist) * (1 - drop)))
    uttblist = [tuple(b) for b in uttblist]
    if ndistractors < len(pool):
        sample = rng.sample(pool, ndistractors)
    else:
        sample = pool
    for word in sample:
        if word not in uttblist:
            uttblist.append(word)
    return uttblist[:ndistractors]


def build_bias_word_tuples(encode_fn: Callable[[str], list[int]],
                           words: Sequence[str]) -> list[tuple]:
    """Case-doubled bias-word token tuples (repo convention).

    Each word contributes (' '+word) and (' '+Word) encodings, deduped and
    order-preserving (dataloader.py LibriDataset + BiasingProcessor).
    """
    out: list[tuple] = []
    seen = set()
    for w in words:
        w = w.lower().strip()
        if not w:
            continue
        wcap = w[0:1].upper() + w[1:]
        for text in (" " + w, " " + wcap):
            t = tuple(encode_fn(text))
            if t and t not in seen:
                seen.add(t)
                out.append(t)
    return out


# ---------------------------------------------------------------------------
# TCPGen module (faithful port; GNN/GPT-2 branches out of faithful scope)
# ---------------------------------------------------------------------------

class TCPGenModule(nn.Module):
    """Trainable TCPGen head on a frozen Whisper (no GNN, no GPT-2).

    Args:
        hiddim: decoder hidden dim (repo embdim = hiddim = n_text_state).
        attndim: attention dim (repo default 256).
        nvocab: backbone vocab size; the out-of-KB slot id is nvocab.
        Bdrop: dropout on query/KB during training (repo 0.1).
        word_start_fn: token id -> True when its decode starts with ' '
            (repo: tokenizer.decode([id]).startswith(' ')).
        eos_id: end-of-text token id (repo: tokenizer eos = 50257).
    """

    def __init__(self, hiddim: int = D_DEC, attndim: int = ATTN_DIM,
                 nvocab: int = EXPECTED_HF_VOCAB, Bdrop: float = B_DROP,
                 word_start_fn: Callable[[int], bool] | None = None,
                 eos_id: int = EOS_ID):
        super().__init__()
        self.hiddim = hiddim
        self.attndim = attndim
        self.nvocab = nvocab
        self.treehid = hiddim          # GNNdim == 0 in the faithful recipe
        self.eos = eos_id
        self._word_start_fn = word_start_fn
        # Repo: pointer_gate = Linear(attndim + hiddim, 1) when not useGPT.
        self.pointer_gate = nn.Linear(self.attndim + self.hiddim, 1)
        self.Qproj = nn.Linear(self.hiddim, self.attndim)
        self.Kproj = nn.Linear(self.treehid, self.attndim)
        self.ooKBemb = nn.Embedding(1, self.treehid)
        self.Bdrop = nn.Dropout(Bdrop)
        lecun_normal_init_parameters(self.Qproj)
        lecun_normal_init_parameters(self.Kproj)
        lecun_normal_init_parameters(self.pointer_gate)
        lecun_normal_init_parameters(self.ooKBemb)

    # -- word-start detection (cached; repo decodes per call) --------------
    def word_start(self, char_idx: int) -> bool:
        if self._word_start_fn is None:
            raise RuntimeError("word_start_fn not provided")
        return self._word_start_fn(char_idx)

    # -- trie advance (whisper/model.py get_step_biasing_embs_prefix) ------
    def step_prefix(self, yseq: torch.Tensor, trees: list, orig_tries: list):
        """Advance per-row tries by the last token of each row.

        Args:
            yseq: (B,) long tensor -- token consumed at this step per row.
            trees: per-row current trie nodes (lists).
            orig_tries: per-row root nodes.

        Returns:
            (step_mask (B, maxlen) uint8 byte, new_trees, p_gen_mask list,
             back_transform (B, maxlen, nvocab+1), index_list (B, maxlen)).
        """
        ooKB_id = self.nvocab
        p_gen_mask: list = []
        maxlen = 0
        index_list: list = []
        new_trees: list = []
        for i in range(yseq.shape[0]):
            new_tree = trees[i][0]
            char_idx = int(yseq[i].item())
            if char_idx == self.eos:
                new_tree = orig_tries[i].copy()
                index_list.append(list(new_tree[0].keys()))
            elif char_idx > 0 and self.word_start(char_idx):
                new_tree = orig_tries[i].copy()
                if char_idx not in new_tree[0]:
                    index_list.append(list(new_tree[0].keys()))
                else:
                    new_tree = new_tree[0][char_idx]
                    index_list.append(list(new_tree[0].keys()))
                    if new_tree[1] != -1:
                        index_list[-1].extend(list(orig_tries[i][0].keys()))
            else:
                if char_idx not in new_tree:
                    new_tree = orig_tries[i].copy()
                    index_list.append(list(new_tree[0].keys()))
                else:
                    new_tree = new_tree[char_idx]
                    index_list.append(list(new_tree[0].keys()))
                    if new_tree[1] != -1:
                        index_list[-1].extend(list(orig_tries[i][0].keys()))
            p_gen_mask.append(0 if char_idx > 0 else 1)
            new_trees.append(new_tree)
            if len(index_list[-1]) > maxlen:
                maxlen = len(index_list[-1])

        maxlen += 1
        step_mask: list = []
        back_transform = torch.zeros(len(new_trees), maxlen, ooKB_id + 1,
                                     device=yseq.device)
        ones_mat = torch.ones(back_transform.size(), device=yseq.device)
        padded: list = []
        for i, indices in enumerate(index_list):
            step_mask.append(len(indices) * [0]
                             + (maxlen - len(indices) - 1) * [1] + [0])
            indices = indices + [ooKB_id] * (maxlen - len(indices))
            padded.append(indices)
        step_mask = torch.tensor(step_mask).byte().to(yseq.device)
        index_list_t = torch.LongTensor(padded).to(yseq.device)
        back_transform.scatter_(dim=-1, index=index_list_t.unsqueeze(-1),
                                src=ones_mat)
        return (step_mask, new_trees, p_gen_mask, back_transform, index_list_t)

    # -- KB attention + pointer distribution (get_meetingKB_emb_map) -------
    def kb_map(self, query: torch.Tensor, meeting_mask: torch.Tensor,
               back_transform: torch.Tensor, index_list: torch.Tensor,
               emb_table: torch.Tensor):
        """Attention over valid trie-node embeddings + scatter to vocab.

        Args:
            query: (B, attndim).
            meeting_mask: (B, maxlen) byte mask (1 = invalid slot).
            back_transform: (B, maxlen, nvocab+1) one-hot scatter.
            index_list: (B, maxlen) gathered row indices (ooKB_id = nvocab
                for pad slots).
            emb_table: (nvocab+1, treehid) = cat(embed_tokens.weight,
                ooKBemb.weight) -- the repo gathers token_embedding.weight
                .data + ooKBemb; HF embed is tied, no bias (verified).

        Returns:
            (h_ptr (B, treehid), tcpgen_dist (B, nvocab+1)).
        """
        meeting_KB = emb_table[index_list]
        meeting_KB = self.Bdrop(self.Kproj(meeting_KB))
        KBweight = torch.einsum('ijk,ik->ij', meeting_KB, query)
        KBweight = KBweight / math.sqrt(query.size(-1))
        KBweight = KBweight.masked_fill(meeting_mask.bool(), -1e9)
        KBweight = F.softmax(KBweight, dim=-1)
        if meeting_KB.size(1) > 1:
            KBembedding = torch.einsum('ijk,ij->ik',
                                       meeting_KB[:, :-1, :], KBweight[:, :-1])
        else:
            KBembedding = KBweight.new_zeros(meeting_KB.size(0),
                                             meeting_KB.size(-1))
        KBweight = torch.einsum('ijk,ij->ik', back_transform, KBweight)
        return KBembedding, KBweight

    def emb_table(self, embed_weight: torch.Tensor) -> torch.Tensor:
        """cat(backbone embed table, ooKB slot) -- repo gathering order.

        Embed side detached + fp32 (repo uses token_embedding.weight.data;
        the HF backbone is frozen fp16); ooKBemb stays ATTACHED so its
        gradient flows during training, exactly like the repo's cat.
        """
        return torch.cat([embed_weight.detach().float(),
                          self.ooKBemb.weight], dim=0)

    # -- pointer interpolation (calc_ptr_loss + decoding Eq.(3)) -----------
    @staticmethod
    def interpolate(ptr_dist: torch.Tensor, model_dist: torch.Tensor,
                    ptr_gen: torch.Tensor) -> torch.Tensor:
        """Eq.(3): P(y) = P_ptr(y)P_gen + P_mdl(y)(1 - P_gen + gap*P_gen).

        ptr_dist has nvocab+1 columns; the last (gap) column's mass is fed
        back to the model term (decoding.py ptr_gen_complement).
        """
        complement = ptr_dist[:, -1:] * ptr_gen
        return ptr_dist[:, :-1] * ptr_gen + model_dist * (
            1 - ptr_gen + complement)

    def calc_ptr_loss(self, ptr_dist, model_dist, ptr_gen, ptr_gen_mask,
                      targets, ignore_idx: int = -100):
        """Training loss (whisper/model.py calc_ptr_loss, verbatim)."""
        mask_t = ptr_gen_mask if torch.is_tensor(ptr_gen_mask) \
            else torch.tensor(ptr_gen_mask)
        ptr_gen = ptr_gen.squeeze(-1).masked_fill(
            mask_t.bool().to(ptr_gen.device), 0).reshape(-1, 1)
        ptr_gen_complement = (ptr_dist[:, :, -1].reshape(targets.size(0), -1)
                              ) * ptr_gen
        p_final = (ptr_dist[:, :, :-1].reshape(targets.size(0), -1) * ptr_gen
                   + model_dist * (1 - ptr_gen + ptr_gen_complement))
        p_loss = F.nll_loss(torch.log(p_final + 1e-9), targets,
                            ignore_index=ignore_idx, reduction='none')
        p_loss = p_loss.sum() / (p_loss != 0).sum()
        return p_loss, p_final

    # -- one decoding step (whisper/decoding.py _main_loop, no-GPT branch) --
    def decode_step(self, h_dec: torch.Tensor, yseq: torch.Tensor,
                    trees: list, orig_tries: list, scores: torch.Tensor,
                    emb_table: torch.Tensor):
        """One greedy-decoding biasing step -> interpolated log-probs.

        Args:
            h_dec: (B, hiddim) fp32 final decoder hidden states.
            yseq: (B,) last token per row (advances the tries).
            trees / orig_tries: per-row trie state / roots.
            scores: (B, nvocab) raw model logits for this step.
            emb_table: (nvocab+1, treehid).

        Returns:
            (new_trees, log_probs (B, nvocab) same dtype as scores).
        """
        with torch.no_grad():
            step_mask, trees, _, back_transform, index_list = self.step_prefix(
                yseq, trees, orig_tries)
            query = self.Qproj(h_dec)          # decoding.py: no Bdrop/ReLU
            hptr, tcpgen_dist = self.kb_map(query, step_mask, back_transform,
                                            index_list, emb_table)
            gen_prob = torch.sigmoid(self.pointer_gate(
                torch.cat([hptr, h_dec], dim=-1)))
            modeldist = F.softmax(scores.float(), dim=-1)
            p_final = self.interpolate(tcpgen_dist, modeldist, gen_prob)
            log_probs = torch.log(p_final.clamp_min(1e-12))
        return trees, log_probs.to(scores.dtype)

    # -- training forward (whisper/model.py WhisperBiasing.forward) ---------
    def train_forward(self, hidden: torch.Tensor, logits: torch.Tensor,
                      targets: torch.Tensor, targetmask: torch.Tensor,
                      lextree, sotlen: int, emb_table: torch.Tensor,
                      trees=None):
        """Teacher-forced TCPGen loss.

        hidden/logits come from the FROZEN backbone under no_grad (the repo
        runs whisper.getstates inside torch.no_grad()); this port receives
        them precomputed (see run_tcpogen_en.stage_train).

        Args:
            hidden: (B, T, hiddim) fp32 post-LN decoder hidden states.
            logits: (B, T, nvocab) fp32 tied-embedding logits.
            targets: (B, T) long, -100 padded; targets*sot prefix included.
            targetmask: (B, T) bool (target != -100).
            lextree: shared per-batch trie root (repo: one tree per batch).
            sotlen: prompt length (4).
            emb_table: (nvocab+1, treehid).
            trees: optional initial per-row trie state.

        Returns:
            (loss, p_final) exactly as the repo's forward.
        """
        B = targets.size(0)
        lextrees = [lextree for _ in range(B)]
        trees = lextrees if trees is None else trees
        hptrs, tcpgen_dists, p_gen_masks = [], [], []
        query = self.Bdrop(self.Qproj(hidden))
        for i in range(query.size(1)):
            step_mask, trees, p_gen_mask, back_transform, index_list = (
                self.step_prefix(targets[:, i], trees, lextrees))
            hptr, tcpgen_dist = self.kb_map(query[:, i], step_mask,
                                            back_transform, index_list,
                                            emb_table)
            hptrs.append(hptr)
            tcpgen_dists.append(tcpgen_dist)
            p_gen_masks.append(p_gen_mask)
        Hptr = torch.stack(hptrs, dim=1)
        tcpgen_dist = torch.stack(tcpgen_dists, dim=1)
        gen_prob = torch.sigmoid(self.pointer_gate(
            torch.cat([Hptr, hidden], dim=-1)))
        p_gen_masks = torch.tensor(p_gen_masks).to(query.device).byte().t()

        model_dist = F.softmax(logits[:, sotlen - 1:-1], dim=-1)
        model_dist = model_dist.view(-1, model_dist.size(-1))
        loss, output = self.calc_ptr_loss(
            tcpgen_dist[:, sotlen - 1:-1],
            model_dist,
            gen_prob[:, sotlen - 1:-1],
            p_gen_masks[:, sotlen - 1:-1],
            targets[:, sotlen:].reshape(-1),
        )
        return loss, output


# ---------------------------------------------------------------------------
# Inference: hidden-state capture + TCPGen logits processor (HF generate)
# ---------------------------------------------------------------------------

class DecoderHiddenCapture:
    """Decoder last-hidden capture via forward hook (1 step = 1 call).

    Same verified pattern as afgbias_whisper.DecoderHiddenCapture (server,
    transformers 5.27.1): hook captures align 1:1 with logits-processor
    calls; first capture is the prompt prefill (B, PROMPT_LEN, 1280),
    subsequent captures (B, 1, 1280). Stored as hs[:, -1, :].
    """

    def __init__(self, decoder: nn.Module):
        self.decoder = decoder
        self.latest: torch.Tensor | None = None
        self.n_calls = 0
        self._handle = decoder.register_forward_hook(self._hook)

    def _hook(self, module, args, output):
        hs = output.last_hidden_state if hasattr(output, "last_hidden_state") \
            else output[0]
        self.latest = hs[:, -1, :]
        self.n_calls += 1

    def remove(self):
        self._handle.remove()


class TcpGenLogitsProcessor:
    """Per-step TCPGen biasing inside HF generate (greedy; D4).

    Trie state is carried incrementally per row exactly like the repo's
    treetracks (advanced by input_ids[:, -1] each step). Greedy rows never
    reorder, so state stays aligned; beam search would need the repo's
    source_indices reorder (not exposed to HF processors) -> greedy-only,
    matching the harness convention for every arm.
    """

    def __init__(self, module: TCPGenModule, capture: DecoderHiddenCapture,
                 orig_tries: list, embed_weight: torch.Tensor,
                 device: torch.device):
        self.module = module
        self.capture = capture
        self.orig_tries = list(orig_tries)
        self.trees = [r.copy() for r in self.orig_tries]
        self.emb_table = module.emb_table(embed_weight).to(device)
        self.device = device
        self.n_calls = 0
        self.mismatch = 0

    def __call__(self, input_ids: torch.Tensor,
                 scores: torch.Tensor) -> torch.Tensor:
        self.n_calls += 1
        h = self.capture.latest
        if h is None or h.shape[0] != scores.shape[0]:
            self.mismatch += 1
            return scores
        h = h.float()
        yseq = input_ids[:, -1].to(self.device)
        new_trees, log_probs = self.module.decode_step(
            h, yseq, self.trees, self.orig_tries, scores, self.emb_table)
        self.trees = new_trees  # advance row state (repo treetracks)
        return log_probs


def transcribe_tcpogen(model, processor, tokenizer, waves: list[np.ndarray],
                       bias_lists: list[list[str]], module: TCPGenModule,
                       device: torch.device, batch_size: int = 8,
                       max_new_tokens: int = 128, lang: str = "en",
                       tokenize_fn: Callable[[str], list[str]] | None = None
                       ) -> tuple[list[list[str]], float, dict]:
    """Frozen-Whisper greedy decode with per-step TCPGen trie biasing.

    Mirrors afgbias_whisper.transcribe_afgbias / whisper_asr.WhisperASR.
    transcribe (same processor call, generate kwargs, batching) but injects
    TCPGen via DecoderHiddenCapture + TcpGenLogitsProcessor with per-row
    tries built from the harness bias lists (case-doubled per §4.1). An
    empty per-item list yields an empty trie -> that row degrades exactly
    to the unbiased model distribution (unit-tested; Eq.(3) reduction).

    Args:
        model: Frozen Whisper model (eval, fp16 on CUDA).
        processor: WhisperProcessor.
        tokenizer: Processor tokenizer (bias-word encodings).
        waves: 1-D float32 waveforms.
        bias_lists: Per-item bias word lists (aligned with waves).
        module: Trained TCPGenModule (eval).
        device: Compute device.
        batch_size: Decode batch size (harness default 8).
        max_new_tokens: Generation cap (harness default 128).
        lang: "en".
        tokenize_fn: Hypothesis tokenizer (default whisper_asr.tokenize_words).

    Returns:
        (hypothesis word lists, wall seconds, diagnostics dict with
        hook/processor alignment counts).
    """
    if tokenize_fn is None:
        from whisper_asr import tokenize_words
        tokenize_fn = tokenize_words
    device = torch.device(device) if not isinstance(device, torch.device) \
        else device
    encode_fn = lambda t: tokenizer(t, add_special_tokens=False)["input_ids"]  # noqa: E731
    vocab_size = int(model.config.vocab_size)
    chardict = {i: i for i in range(vocab_size)}
    embed = model.model.decoder.embed_tokens.weight
    t0 = time.time()
    hyps: list[list[str]] = []
    diag = {"hook_calls": 0, "proc_calls": 0, "mismatch_batches": 0}
    for b0 in range(0, len(waves), batch_size):
        chunk = waves[b0:b0 + batch_size]
        lists = bias_lists[b0:b0 + len(chunk)]
        orig_tries = []
        for bl in lists:
            tuples = build_bias_word_tuples(encode_fn, bl)
            worddict = {w: i + 1 for i, w in enumerate(tuples)}
            orig_tries.append(make_lexical_tree(worddict, chardict, -1))
        try:
            inputs = processor(
                audio=[np.asarray(w, dtype=np.float32) for w in chunk],
                sampling_rate=16000, padding=True,
                return_tensors="pt").to(device)
        except (TypeError, ValueError):
            inputs = processor(
                raw_speech=[np.asarray(w, dtype=np.float32) for w in chunk],
                sampling_rate=16000, padding=True,
                return_tensors="pt").to(device)
        if "input_features" in inputs:
            inputs["input_features"] = inputs["input_features"].to(model.dtype)
        capture = DecoderHiddenCapture(model.model.decoder)
        proc = TcpGenLogitsProcessor(module, capture, orig_tries, embed,
                                     device)
        try:
            generated = model.generate(
                input_features=inputs["input_features"],
                attention_mask=inputs.get("attention_mask"),
                max_new_tokens=max_new_tokens,
                num_beams=1,
                do_sample=False,
                language=lang,
                task="transcribe",
                logits_processor=[proc],
                return_timestamps=False,
            )
        except TypeError:
            # Older transformers: no language/task kwargs on generate.
            generated = model.generate(
                input_features=inputs["input_features"],
                attention_mask=inputs.get("attention_mask"),
                max_new_tokens=max_new_tokens,
                num_beams=1,
                do_sample=False,
                logits_processor=[proc],
                return_timestamps=False,
            )
        finally:
            capture.remove()
        diag["hook_calls"] += capture.n_calls
        diag["proc_calls"] += proc.n_calls
        if capture.n_calls != proc.n_calls or proc.mismatch:
            diag["mismatch_batches"] += 1
        texts = processor.tokenizer.batch_decode(generated,
                                                 skip_special_tokens=True)
        hyps.extend(tokenize_fn(t) for t in texts)
    diag["wall_s"] = round(time.time() - t0, 1)
    return hyps, diag["wall_s"], diag


# ---------------------------------------------------------------------------
# Checkpointing (repo-style .pt blob; afgbias save_checkpoint precedent)
# ---------------------------------------------------------------------------

def save_checkpoint(path: Path, module: TCPGenModule, cfg: "TCPGenConfig",
                    meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": asdict(cfg), "module": module.state_dict(),
                "meta": meta}, path)


def load_checkpoint(path: Path, device: torch.device,
                    nvocab: int = EXPECTED_HF_VOCAB,
                    word_start_fn: Callable[[int], bool] | None = None,
                    ) -> tuple["TCPGenConfig", TCPGenModule, dict]:
    blob = torch.load(path, map_location=device, weights_only=False)
    cfg = TCPGenConfig(**blob["cfg"])
    module = TCPGenModule(hiddim=cfg.hiddim, attndim=cfg.attndim,
                          nvocab=nvocab, word_start_fn=word_start_fn
                          ).to(device)
    module.load_state_dict(blob["module"])
    module.eval()
    return cfg, module, blob.get("meta", {})


# ---------------------------------------------------------------------------
# Training config + data plumbing (train_large.sh recipe; D7)
# ---------------------------------------------------------------------------

@dataclass
class TCPGenConfig:
    attndim: int = ATTN_DIM
    Bdrop: float = B_DROP
    lr: float = 5e-4            # train_large.sh
    batch_size: int = 8         # train_large.sh
    accumgrad: int = 10         # train_large.sh
    nepochs: int = 30           # train_large.sh / paper §4.2
    decay_pct: float = 0.2      # train_large.sh
    warmup_pct: float = 0.0     # train_large.sh
    log_interval: int = 200     # train.py default
    seed: int = 123             # train.py default
    maxKBlen: int = 100         # train_large.sh
    dropentry: float = 0.3      # train_large.sh
    hiddim: int = D_DEC
    max_new_tokens: int = 128   # harness convention
    decode_batch: int = 8       # harness convention
    arrow_dir: str = "data/hf/librispeech_rare5k"
    error_json: str = "experiments/data/tcpogen/train_clean_100_error.json"
    pool_txt: str = "experiments/data/tcpogen/rareword_error.txt"
    limit_train: int = 0
    extra: dict = field(default_factory=dict)


def load_pool_words(pool_txt: Path) -> list[str]:
    """Distractor pool (rareword_error.txt: one word per line)."""
    words = []
    with open(pool_txt) as f:
        for line in f:
            w = line.lower().strip()
            if w:
                words.append(w)
    return words


def load_train_records(arrow_dir: Path, error_json: Path,
                       limit: int = 0, decode_waves: bool = True
                       ) -> list[dict]:
    """Join arrow train.100 audio/text with the repo's error-based blists.

    The repo ships train_clean_100_error.json keyed by LibriSpeech utterance
    id ('words' = uppercase transcript, 'blist' = above-average-error words);
    the harness arrow split train.100 is the same corpus (28,539 utts) with
    ids prefixed 'librispeech_rare5k:' (join verified on server, 0/500 text
    mismatches 2026-12-26).

    Args:
        arrow_dir: Harness arrow dataset dir (load_from_disk).
        error_json: Vendored train_clean_100_error.json.
        limit: Max records (0 = all).
        decode_waves: Pre-decode audio bytes to 16 kHz float32 waveforms
            once (~27 GB RAM for the full split; the server has headroom)
            so training epochs never re-decode.

    Returns:
        List of {"utt", "text", "blist", "wave"} records (or "audio" bytes
        when decode_waves=False).
    """
    from datasets import load_from_disk  # lazy: server-only dependency

    ds = load_from_disk(str(arrow_dir))
    tr = ds.filter(lambda x: x["split"] == "train.100",
                   num_proc=min(8, max(1, len(ds) // 1000)))
    with open(error_json) as f:
        repo = json.load(f)
    records = []
    missing = 0
    n = len(tr) if not limit else min(limit, len(tr))
    for i in range(n):
        row = tr[i]
        kid = row["audio_id"].split(":", 1)[1]
        rec = repo.get(kid)
        if rec is None:
            missing += 1
            continue
        r = {"utt": kid, "text": row["text"], "blist": rec["blist"]}
        if decode_waves:
            r["wave"] = decode_wave(row["audio_bytes"])
        else:
            r["audio"] = row["audio_bytes"]
        records.append(r)
    if missing:
        raise RuntimeError(f"{missing}/{n} arrow ids missing from the repo "
                           "error json -- corpus mismatch")
    return records


def decode_wave(audio_bytes: bytes) -> np.ndarray:
    """16 kHz float32 waveform from arrow audio bytes (server-verified)."""
    import io

    import soundfile as sf
    wav, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if sr != 16000:
        raise RuntimeError(f"unexpected sample rate {sr}")
    return wav


def fake_capitalize(text: str, blist: list[str],
                    rng: random.Random) -> str:
    """Repo dataloader fake-capitalisation augmentation (verbatim logic).

    Lowercased transcript; each word whose UPPER form is in blist is
    capitalized with p=0.5 so the model sees both cases of bias words.
    """
    blist_up = {w.upper() for w in blist}
    out = []
    for word in text.lower().split():
        if word.upper() in blist_up and rng.random() > 0.5:
            out.append(word.upper()[0:1] + word[1:])
        else:
            out.append(word)
    return " ".join(out)


def build_target_ids(encode_fn: Callable[[str], list[int]], text: str,
                     sot_ids: list[int], eos_id: int = EOS_ID) -> list[int]:
    """Repo target construction: sot_sequence + encode(' '+text) + [eos].

    add_special_tokens=False everywhere (the repo's GPT2TokenizerFast adds
    no specials on encode -- verified via the non_speech_tokens/encode("[0]")
    usage; HF WhisperTokenizer DOES add specials by default, so this must
    be explicit; server parity test asserts id equality).
    """
    return list(sot_ids) + encode_fn(" " + text) + [eos_id]


def pad_targets(id_lists: list[list[int]], device: torch.device
                ) -> tuple[torch.Tensor, torch.Tensor]:
    """pad_sequence(padding_value=-100) + targetmask (train.py verbatim)."""
    from torch.nn.utils.rnn import pad_sequence
    target = pad_sequence([torch.tensor(y, dtype=torch.long) for y in id_lists],
                          batch_first=True, padding_value=-100).to(device)
    return target, target != -100


def batch_mel(processor, waves: list[np.ndarray], device: torch.device,
              dtype: torch.dtype):
    """HF mel features for a batch, zero-padded to 3000 frames.

    Mirrors run_afgbias_en._encode_chunk's feature path (padding +
    3000-frame zero pad, verified bit-identical to generate's internal
    behavior on the server).
    """
    try:
        inputs = processor(audio=[np.asarray(w, dtype=np.float32) for w in waves],
                           sampling_rate=16000, padding=True,
                           return_tensors="pt")
    except (TypeError, ValueError):
        inputs = processor(raw_speech=[np.asarray(w, dtype=np.float32)
                                       for w in waves],
                           sampling_rate=16000, padding=True,
                           return_tensors="pt")
    feat = inputs["input_features"]
    if feat.shape[-1] < 3000:
        feat = F.pad(feat, (0, 3000 - feat.shape[-1]))
    return feat.to(device=device, dtype=dtype)


def backbone_states(model, mel: torch.Tensor, input_ids: torch.Tensor
                    ) -> tuple[torch.Tensor, torch.Tensor]:
    """Frozen-backbone teacher-forced states (repo getstates equivalent).

    Returns (hidden, logits) fp32:
      hidden = decoder last_hidden_state (POST-LayerNorm -- matches the
      repo's get_states x = ln(x));
      logits = proj_out(hidden) -- HF proj_out has no bias and is tied to
      embed_tokens, i.e. exactly the repo's x @ emb.T (verified on server).
    Causal-only attention (no padding mask) matches the repo's mask buffer;
    right-padding never influences real positions under a causal mask.
    """
    with torch.no_grad():
        enc = model.model.encoder(input_features=mel).last_hidden_state
        dec = model.model.decoder(input_ids=input_ids,
                                  encoder_hidden_states=enc,
                                  use_cache=False)
        hidden = dec.last_hidden_state.float()
        proj = model.proj_out if hasattr(model, "proj_out") \
            else model.model.proj_out
        logits = proj(dec.last_hidden_state).float()
    return hidden, logits


def train_tcpogen(model, processor, tokenizer, records: list[dict],
                  cfg: TCPGenConfig, device: torch.device,
                  log: Callable[[str], None] = print,
                  snapshot_dir: Path | None = None) -> dict:
    """Train the TCPGen head on the frozen backbone (train_large.sh recipe).

    RNG: torch.manual_seed(cfg.seed) + random.seed(cfg.seed); the per-item
    augmentation/distractor streams use a dedicated random.Random(cfg.seed)
    (repo hardcoded random.seed(1) in dataloader.py -- deviation D7a).
    Optimizer: Adam over TCPGen parameters only (the repo handed Adam the
    frozen backbone too, but its grads are None under no_grad -> Adam
    skipped them; identical updates, cleaner). The frozen HF backbone has
    no dropout, so eval() == the repo's train() for it.

    The repo's accumgrad quirk is ported VERBATIM (D7c): zero_grad() every
    iteration, loss/accumgrad, optimizer step + LR-schedule update only
    when ``idx != 0 and idx % accumgrad == 0`` (idx = 0-based batch index
    within the epoch; currentstep = epoch*n_batches + idx + 1). No dev set
    is shipped by the repo -> no dev-accuracy best selection (D7b);
    per-epoch snapshots + the final module are saved.

    Returns {"history": [...], "elapsed_s": float, "module": TCPGenModule}.
    """
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    rng = random.Random(cfg.seed)

    sot_ids = decoder_prompt_ids(tokenizer)
    sotlen = len(sot_ids)
    encode_fn = lambda t: tokenizer(t, add_special_tokens=False)["input_ids"]  # noqa: E731
    vocab_size = int(model.config.vocab_size)
    module = TCPGenModule(hiddim=cfg.hiddim, attndim=cfg.attndim,
                          nvocab=vocab_size, Bdrop=cfg.Bdrop,
                          word_start_fn=_make_word_start_fn(tokenizer),
                          eos_id=EOS_ID).to(device)
    module.train()
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    optimiser = torch.optim.Adam(module.parameters(), lr=cfg.lr)
    pool_tuples = build_bias_word_tuples(encode_fn,
                                         load_pool_words(Path(cfg.pool_txt)))
    chardict = {i: i for i in range(vocab_size)}
    n_batches = math.ceil(len(records) / cfg.batch_size)
    totalstep = cfg.nepochs * n_batches
    history: list[dict] = []
    t0 = time.time()
    for epoch in range(cfg.nepochs):
        order = list(range(len(records)))
        rng.shuffle(order)
        totalloss = 0.0
        epoch_loss_sum = 0.0
        epoch_n = 0
        for idx, b0 in enumerate(range(0, len(order), cfg.batch_size)):
            chunk = [records[i] for i in order[b0:b0 + cfg.batch_size]]
            waves = [r["wave"] for r in chunk]
            texts = [fake_capitalize(r["text"], r["blist"], rng)
                     for r in chunk]
            id_lists = [build_target_ids(encode_fn, t, sot_ids)
                        for t in texts]
            target, targetmask = pad_targets(id_lists, device)
            # Merged-batch blist (repo collate_wrapper: order-preserving
            # union of case-doubled tuples) -> ONE tree per batch (train.py).
            merged: list[tuple] = []
            seen: set = set()
            for r in chunk:
                for t in build_bias_word_tuples(encode_fn, r["blist"]):
                    if t not in seen:
                        seen.add(t)
                        merged.append(t)
            uttblist = insert_distractors(merged, pool_tuples, cfg.maxKBlen,
                                          cfg.dropentry, rng)
            worddict = {w: i + 1 for i, w in enumerate(uttblist)}
            lextree = make_lexical_tree(worddict, chardict, -1)

            mel = batch_mel(processor, waves, device, model.dtype)
            hidden, logits = backbone_states(model, mel,
                                             target * targetmask)
            emb_table = module.emb_table(
                model.model.decoder.embed_tokens.weight)
            optimiser.zero_grad()
            loss, _ = module.train_forward(hidden, logits, target,
                                           targetmask, lextree, sotlen,
                                           emb_table)
            loss = loss / cfg.accumgrad
            loss.backward()
            totalloss += loss.item()
            epoch_loss_sum += loss.item() * cfg.accumgrad
            epoch_n += 1
            if idx != 0 and idx % cfg.accumgrad == 0:
                currentstep = epoch * n_batches + idx + 1
                if currentstep > int(cfg.decay_pct * totalstep):
                    factor = ((totalstep - currentstep)
                              / (totalstep - int(cfg.decay_pct * totalstep)))
                    optimiser.param_groups[0]['lr'] = cfg.lr * max(0, factor)
                elif (cfg.warmup_pct > 0
                      and currentstep < int(cfg.warmup_pct * totalstep)):
                    factor = currentstep / int(cfg.warmup_pct * totalstep)
                    optimiser.param_groups[0]['lr'] = cfg.lr * factor
                optimiser.step()
            if idx != 0 and idx % cfg.log_interval == 0:
                log(f"[tcpogen] ep{epoch + 1} {idx}/{n_batches} steps "
                    f"({time.time() - t0:.0f}s) | Loss: "
                    f"{totalloss / cfg.log_interval:.4f} | lr: "
                    f"{optimiser.param_groups[0]['lr']:.2e}")
                totalloss = 0.0
        history.append({
            "epoch": epoch + 1,
            "train_loss": epoch_loss_sum / max(epoch_n, 1),
            "lr": optimiser.param_groups[0]['lr'],
            "elapsed_s": round(time.time() - t0, 1)})
        log(f"[tcpogen] epoch {epoch + 1}/{cfg.nepochs} done "
            f"(loss {history[-1]['train_loss']:.4f}, "
            f"{history[-1]['elapsed_s']}s)")
        if snapshot_dir is not None:
            snapshot_dir.mkdir(parents=True, exist_ok=True)
            save_checkpoint(snapshot_dir / f"snapshot.ep.{epoch + 1}.pt",
                            module, cfg,
                            {"epoch": epoch + 1, "seed": cfg.seed})
    return {"history": history, "elapsed_s": round(time.time() - t0, 1),
            "module": module}


def _make_word_start_fn(tokenizer) -> Callable[[int], bool]:
    """Cached tokenizer.decode([id]).startswith(' ') (repo predicate)."""
    cache: dict[int, bool] = {}

    def fn(char_idx: int) -> bool:
        v = cache.get(char_idx)
        if v is None:
            v = tokenizer.decode([char_idx]).startswith(" ")
            cache[char_idx] = v
        return v

    return fn