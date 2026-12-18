"""E4c's greedy forward selection of feature groups
(``experiments/e4/e4-no-a-correction/PROTOCOL.md``).

From ball-only, each iteration adds every remaining eligible group to the current selection
in turn, and keeps the one that raises the macro-averaged Brier skill most, if that gain
qualifies: at least ``MIN_IMPROVEMENT``, with a match-level 95% interval above zero.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .ablation_scoring import ConfigScores, selection_score, selection_score_difference
from .feature_taxonomy import BALL_ONLY, ordered
from .scoring import DEFAULT_BOOTSTRAP_RESAMPLES, BootstrapInterval

# A gain in macro Brier skill below a tenth of a skill point is too small to keep a group for.
MIN_IMPROVEMENT = 0.001

NO_QUALIFYING_GAIN = "no qualifying improvement"
ALL_SELECTED = "every eligible group selected"


@dataclass(frozen=True)
class Candidate:
    """One remaining group added to the current selection, and the score it reached."""

    group: str
    groups: tuple[str, ...]
    score: float


@dataclass(frozen=True)
class Iteration:
    """One round: the selection before it, every candidate (best first), the best one, its
    gain with a match-level interval, and whether it was kept."""

    number: int
    selected_before: tuple[str, ...]
    score_before: float
    candidates: tuple[Candidate, ...]
    winner: Candidate
    improvement: BootstrapInterval
    accepted: bool

    @property
    def selected_after(self) -> tuple[str, ...]:
        return self.winner.groups if self.accepted else self.selected_before


@dataclass(frozen=True)
class SelectionHistory:
    """A whole selection: its iterations, the groups it ended with and why it stopped."""

    configuration: str
    iterations: tuple[Iteration, ...]
    selected: tuple[str, ...]
    score: float
    stopping_reason: str


def ranked(candidates: Sequence[Candidate]) -> list[Candidate]:
    """Best first: the highest score, ties broken by the group's name."""

    return sorted(candidates, key=lambda candidate: (-candidate.score, candidate.group))


def qualifies(improvement: BootstrapInterval, min_improvement: float = MIN_IMPROVEMENT) -> bool:
    """Whether a gain is kept: at least ``min_improvement``, and its interval above zero."""

    return improvement.mean >= min_improvement and improvement.low > 0


def forward_selection(
    configuration: str,
    eligible: Sequence[str],
    evaluate: Callable[[tuple[str, ...]], ConfigScores],
    *,
    min_improvement: float = MIN_IMPROVEMENT,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = 0,
) -> SelectionHistory:
    """Select groups from ``eligible`` greedily, starting from ball-only. ``evaluate`` scores
    a composition (it may return a cached result for one it has seen)."""

    selected = ordered(BALL_ONLY)
    current = evaluate(selected)
    remaining = [group for group in ordered(eligible) if group not in selected]

    iterations: list[Iteration] = []
    while remaining:
        scored = {group: evaluate(ordered([*selected, group])) for group in remaining}
        candidates = ranked(
            [
                Candidate(group, ordered([*selected, group]), selection_score(scores))
                for group, scores in scored.items()
            ]
        )

        winner = candidates[0]
        improvement = selection_score_difference(
            scored[winner.group], current, n_resamples=n_resamples, seed=seed
        )
        accepted = qualifies(improvement, min_improvement)

        iterations.append(
            Iteration(
                len(iterations) + 1,
                selected,
                selection_score(current),
                tuple(candidates),
                winner,
                improvement,
                accepted,
            )
        )
        if not accepted:
            return SelectionHistory(
                configuration,
                tuple(iterations),
                selected,
                selection_score(current),
                NO_QUALIFYING_GAIN,
            )

        selected, current = winner.groups, scored[winner.group]
        remaining.remove(winner.group)

    return SelectionHistory(
        configuration, tuple(iterations), selected, selection_score(current), ALL_SELECTED
    )
