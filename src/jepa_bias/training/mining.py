"""Iterative hard-negative mining (H-PRM arXiv 2508.18295, Phase 2 improvement 2).

Instead of a fixed near-miss pool, rank candidate negatives by how well the
*current* model already explains them and keep the hardest, so training keeps
pushing the decision boundary on ed-1 confusables the model has not yet
learned to separate.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence


class HardNegativeMiner:
    """Ranks near-miss candidates by current-model difficulty.

    Args:
        candidates: word -> list of candidate near-miss words (ed-1/2 pool).
        n_hardest: how many hardest negatives to keep per positive word.
    """

    def __init__(self, candidates: dict[str, Sequence[str]], n_hardest: int = 1) -> None:
        self.candidates: dict[str, list[str]] = {w: list(c) for w, c in candidates.items()}
        self.n_hardest = max(1, n_hardest)

    def hardest(self, word: str, difficulty_fn: Callable[[str], float]) -> list[str]:
        """Return the n_hardest candidates for ``word``.

        Args:
            word: positive hotword.
            difficulty_fn: candidate -> difficulty score; HIGHER = harder
                negative (e.g. the model's residual when conditioned on the
                candidate is close to the residual for the true word, meaning
                it has not yet learned to tell them apart).

        Returns:
            Up to n_hardest candidate words, hardest first (empty if no pool).
        """
        cands = self.candidates.get(word, [])
        if not cands:
            return []
        ranked = sorted(cands, key=difficulty_fn, reverse=True)
        return ranked[: self.n_hardest]

    def stage_pool(self, word: str, stage: int) -> list[str]:
        """Curriculum pool by stage (H-PRM multi-stage idea).

        Stage 0 = easy (first half of pool), later stages = the full (harder)
        pool, so early training sees learnable negatives before hard ones.

        Args:
            word: positive hotword.
            stage: integer training stage (0-based).

        Returns:
            Candidate slice for this stage.
        """
        cands = self.candidates.get(word, [])
        if not cands:
            return []
        if stage <= 0:
            half = max(1, len(cands) // 2)
            return cands[:half]
        return cands