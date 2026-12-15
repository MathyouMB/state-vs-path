"""The evaluation corpus: every situation that can be evaluated, with its labels.

From each match: segment possessions, cut the situations (its first 5 s by default,
``situation_seconds``), orient each one so the team in possession attacks +x, and label
what happened next (docs/decisions.md, D6).
A situation is left out, and counted with a reason, when:

- extraction rejects it (for example a missing ball frame);
- its possession ended inside the window, so it gets no labels;
- its tracking is too incomplete for the multi-agent distances. It is then left out
  for *every* method, so all methods are scored on the same situations.

``load_corpus`` builds it from the prepared corpus written by ``stratalign prepare``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from distance_similarity_functions import named_distance
from match_ports import MatchStore
from pitch_orientation import infer_attacking_directions, normalize_window
from segmentation import extract_situations, label_window, segment_possessions
from soccer_situation_domain import (
    PREFIX_SECONDS,
    Match,
    Situation,
    SituationKey,
    SituationOutcome,
    SituationWindow,
    situation_key,
)

CORPUS_DATASETS = ("metrica", "idsse", "pff", "soccertrack")  # closed (D9), in corpus order
ENDED_INSIDE_WINDOW = "possession ended inside the window"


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
        return list(dict.fromkeys(situation.match_id for situation in self.situations))

    @property
    def excluded(self) -> Counter[str]:
        total: Counter[str] = Counter()
        for reasons in self.excluded_by_match.values():
            total.update(reasons)
        return total

    def without_dataset(self, dataset: str) -> EvaluationCorpus:
        """The same corpus with every match of ``dataset`` removed."""

        return self.only_matches(
            match for match, source in self.datasets.items() if source != dataset
        )

    def only_matches(self, matches: Iterable[str]) -> EvaluationCorpus:
        """The same corpus with only the situations of ``matches``, in the same order."""

        keep = set(matches)
        situations = tuple(situation for situation in self.situations if situation.match_id in keep)
        keys = {situation_key(situation) for situation in situations}

        return EvaluationCorpus(
            situations=situations,
            outcomes={key: outcome for key, outcome in self.outcomes.items() if key in keys},
            teams={key: team for key, team in self.teams.items() if key in keys},
            datasets={match: source for match, source in self.datasets.items() if match in keep},
            excluded_by_match={
                match: reasons for match, reasons in self.excluded_by_match.items() if match in keep
            },
            start_rows={key: row for key, row in self.start_rows.items() if key in keys},
        )


def _windows(
    match: Match, situation_seconds: float, excluded: Counter[str]
) -> list[SituationWindow]:
    directions = infer_attacking_directions(match.tracking)
    extraction = extract_situations(segment_possessions(match), prefix_seconds=situation_seconds)
    excluded.update(
        f"rejected by extraction: {reason}" for reason in extraction.rejections.elements()
    )
    return [normalize_window(window, directions) for window in extraction.windows]


def start_row(match: Match, window: SituationWindow) -> int:
    """The row, within its period, of a window's first frame."""

    return window.prefix_start_frame - int(match.frames[window.situation.period][0])


def build_corpus(
    matches: Iterable[tuple[str, Match]],
    situation_seconds: float = PREFIX_SECONDS,
    on_match: Callable[[str, str], None] | None = None,
) -> EvaluationCorpus:
    """The evaluation corpus of ``(dataset, match)`` pairs. ``on_match`` reports progress.

    Each situation is the first ``situation_seconds`` of its possession.
    """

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
        found = _windows(match, situation_seconds, excluded_by_match[match.match_id])
        rows.update((situation_key(window.situation), start_row(match, window)) for window in found)
        windows += found

    teams = {
        situation_key(window.situation): window.segment.possession.team_id for window in windows
    }

    kept, outcomes = _evaluable_situations(windows, teams, excluded_by_match)
    kept_keys = set(outcomes)

    return EvaluationCorpus(
        situations=tuple(kept),
        outcomes=outcomes,
        teams={key: team for key, team in teams.items() if key in kept_keys},
        datasets=datasets,
        excluded_by_match=excluded_by_match,
        start_rows={key: row for key, row in rows.items() if key in kept_keys},
    )


def _evaluable_situations(
    windows: list[SituationWindow],
    teams: dict[SituationKey, str],
    excluded_by_match: dict[str, Counter[str]],
) -> tuple[list[Situation], dict[SituationKey, SituationOutcome]]:
    """The windows' situations that can be evaluated, in order, and their outcomes. Every
    other window is counted in ``excluded_by_match`` with why it was left out."""

    interaction = named_distance("interaction", teams)  # also computes the multi-agent features
    kept: list[Situation] = []
    outcomes: dict[SituationKey, SituationOutcome] = {}
    for window in windows:
        excluded = excluded_by_match[window.situation.match_id]
        outcome = label_window(window)
        if outcome is None:
            excluded[ENDED_INSIDE_WINDOW] += 1
            continue

        try:
            interaction.frame_features(window.situation)
        except ValueError as error:  # incomplete tracking: every method must see the same set
            excluded[f"incomplete tracking: {type(error).__name__}"] += 1
            continue

        kept.append(window.situation)
        outcomes[situation_key(window.situation)] = outcome

    return kept, outcomes


def load_corpus(
    store: MatchStore,
    datasets: Sequence[str],
    situation_seconds: float = PREFIX_SECONDS,
    on_match: Callable[[str, str], None] | None = None,
) -> EvaluationCorpus:
    """The evaluation corpus of the prepared matches of ``datasets``, in that order."""

    prepared = {dataset: store.matches([dataset]) for dataset in datasets}
    missing = [dataset for dataset, found in prepared.items() if not found]
    if missing:
        raise FileNotFoundError(
            f"no prepared matches for {', '.join(missing)} in {store}; "
            f"run `stratalign prepare --datasets {' '.join(missing)}` first"
        )

    return build_corpus(
        ((dataset, match.load()) for dataset in datasets for match in prepared[dataset]),
        situation_seconds,
        on_match=on_match,
    )
