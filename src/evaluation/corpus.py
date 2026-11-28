"""The evaluation corpus: every situation that can be evaluated, with its labels.

From each match: segment possessions, cut the 5 s situations, orient each one so the
team in possession attacks +x, and label what happened next (docs/decisions.md, D6).
A situation is left out, and counted with a reason, when:

- extraction rejects it (for example a missing ball frame);
- its possession ended inside the 5 s window, so it gets no labels;
- its tracking is too incomplete for the multi-agent distances. It is then left out
  for *every* method, so all methods are scored on the same situations.

``load_corpus`` builds it from the prepared corpus written by ``stratalign prepare``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from dataset_loaders.prepared import list_prepared
from distance_similarity_functions.interaction import InteractionAwareDistance
from pitch_orientation.attacking_direction import infer_attacking_directions, normalize_window
from segmentation.outcomes import label_window
from segmentation.possessions import segment_possessions
from segmentation.situations import SituationWindow, extract_situations
from soccer_situation_domain.events import SituationOutcome
from soccer_situation_domain.match import Match
from soccer_situation_domain.situation import Situation, SituationKey, situation_key

ENDED_INSIDE_WINDOW = "possession ended inside the 5 s window"


@dataclass(frozen=True)
class EvaluationCorpus:
    """Oriented, labelled situations, plus why the others were left out.

    ``situations`` keeps the order the matches were given in, then each match's own
    order; rankings, forecasts and bootstrap resamples all follow it.
    """

    situations: tuple[Situation, ...]
    outcomes: dict[SituationKey, SituationOutcome]
    teams: dict[SituationKey, str]  # the team in possession, for the multi-agent distances
    datasets: dict[str, str]  # match_id -> dataset
    excluded_by_match: dict[str, Counter[str]]
    # Each situation's first frame as a row index within its period (0 = the period's
    # first frame), to find it again in the match (the live browser, ``stratalign
    # search``). Not used by the evaluation itself.
    start_rows: dict[SituationKey, int] = field(default_factory=dict)

    @property
    def matches(self) -> list[str]:
        return list(dict.fromkeys(s.match_id for s in self.situations))

    @property
    def excluded(self) -> Counter[str]:
        total: Counter[str] = Counter()
        for reasons in self.excluded_by_match.values():
            total.update(reasons)
        return total

    def without_dataset(self, dataset: str) -> EvaluationCorpus:
        """The same corpus with every match of ``dataset`` removed."""

        keep = {m for m, d in self.datasets.items() if d != dataset}
        situations = tuple(s for s in self.situations if s.match_id in keep)
        keys = {situation_key(s) for s in situations}
        return EvaluationCorpus(
            situations=situations,
            outcomes={k: v for k, v in self.outcomes.items() if k in keys},
            teams={k: v for k, v in self.teams.items() if k in keys},
            datasets={m: d for m, d in self.datasets.items() if m in keep},
            excluded_by_match={m: c for m, c in self.excluded_by_match.items() if m in keep},
            start_rows={k: v for k, v in self.start_rows.items() if k in keys},
        )


def _windows(match: Match, excluded: Counter[str]) -> list[SituationWindow]:
    directions = infer_attacking_directions(match.tracking)
    extraction = extract_situations(segment_possessions(match))
    excluded.update(f"rejected by extraction: {r}" for r in extraction.rejections.elements())
    return [normalize_window(w, directions) for w in extraction.windows]


def start_row(match: Match, window: SituationWindow) -> int:
    """The row, within its period, of a window's first frame."""

    return window.prefix_start_frame - int(match.frames[window.situation.period][0])


def build_corpus(
    matches: Iterable[tuple[str, Match]],
    on_match: Callable[[str, str], None] | None = None,
) -> EvaluationCorpus:
    """The evaluation corpus of ``(dataset, match)`` pairs. ``on_match`` reports progress."""

    windows: list[SituationWindow] = []
    rows: dict[SituationKey, int] = {}
    datasets: dict[str, str] = {}
    excluded_by_match: dict[str, Counter[str]] = {}
    for dataset, match in matches:
        if match.match_id in datasets:
            raise ValueError(f"match id {match.match_id!r} appears twice")
        if on_match is not None:
            on_match(dataset, match.match_id)
        datasets[match.match_id] = dataset
        excluded_by_match[match.match_id] = Counter()
        found = _windows(match, excluded_by_match[match.match_id])
        rows.update((situation_key(w.situation), start_row(match, w)) for w in found)
        windows += found

    teams = {situation_key(w.situation): w.segment.possession.team_id for w in windows}
    interaction = InteractionAwareDistance(teams)  # also computes the multi-agent features
    kept: list[Situation] = []
    outcomes: dict[SituationKey, SituationOutcome] = {}
    for w in windows:
        excluded = excluded_by_match[w.situation.match_id]
        outcome = label_window(w)
        if outcome is None:
            excluded[ENDED_INSIDE_WINDOW] += 1
            continue
        try:
            interaction.features(w.situation)
        except ValueError as error:  # incomplete tracking: every method must see the same set
            excluded[f"incomplete tracking: {type(error).__name__}"] += 1
            continue
        kept.append(w.situation)
        outcomes[situation_key(w.situation)] = outcome
    kept_keys = set(outcomes)
    return EvaluationCorpus(
        situations=tuple(kept),
        outcomes=outcomes,
        teams={k: v for k, v in teams.items() if k in kept_keys},
        datasets=datasets,
        excluded_by_match=excluded_by_match,
        start_rows={k: v for k, v in rows.items() if k in kept_keys},
    )


def load_corpus(
    corpus_dir: Path,
    datasets: Sequence[str],
    on_match: Callable[[str, str], None] | None = None,
) -> EvaluationCorpus:
    """The evaluation corpus of the prepared matches of ``datasets``, in that order."""

    prepared = {d: list_prepared(corpus_dir, [d]) for d in datasets}
    missing = [d for d, found in prepared.items() if not found]
    if missing:
        raise FileNotFoundError(
            f"no prepared matches for {', '.join(missing)} in {corpus_dir}; "
            f"run `stratalign prepare --datasets {' '.join(missing)}` first"
        )
    return build_corpus(
        ((d, m.load()) for d in datasets for m in prepared[d]),
        on_match=on_match,
    )
