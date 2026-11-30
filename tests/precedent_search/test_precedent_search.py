import numpy as np
import pytest
from numpy.typing import NDArray

from distance_similarity_functions.ball_dtw import BallDTWDistance
from distance_similarity_functions.base import DistanceFunction
from distance_similarity_functions.end_state import EndStateDistance
from distance_similarity_functions.interaction import InteractionAwareDistance
from distance_similarity_functions.multi_agent import MultiAgentDistance
from evaluation.corpus import EvaluationCorpus, build_corpus
from evaluation.forecasting.prediction import base_rate, precedent_distribution
from evaluation.targets import targets
from nearest_neighbor_retrieval_algorithms.brute_force import BruteForceRetriever
from precedent_search.live_match import (
    MIN_PREFIX_FRAMES,
    PREFIX_FRAMES,
    LiveMatch,
    LiveQuery,
    NoQuery,
)
from precedent_search.search import SEARCH_METHODS, PrecedentSearch
from soccer_situation_domain.match import AWAY, HOME, EventType, Match, MatchEvent
from soccer_situation_domain.situation import Situation, situation_key
from soccer_situation_domain.tracking import FRAME_SECONDS, TrackingSequence

POSSESSION = 220  # frames per possession in the synthetic matches
PERIOD = 12 * POSSESSION


def team(rng: np.random.Generator, keeper_x: float) -> NDArray[np.float64]:
    outfield = rng.uniform(-30, 30, (10, 2)) + np.cumsum(
        rng.normal(0, 0.2, (PERIOD, 10, 2)), axis=0
    )
    keeper = np.tile([keeper_x, 0.0], (PERIOD, 1, 1))
    return np.concatenate([keeper, outfield], axis=1)


def synthetic_match(match_id: str, seed: int) -> Match:
    """One period of alternating possessions, each ended by a loss, a shot or a ball out,
    with the ball near one of the possessing team's players."""

    rng = np.random.default_rng(seed)
    home, away = team(rng, -50.0), team(rng, 50.0)
    ball = np.empty((PERIOD, 2))
    events = []
    first = 1001  # provider frame numbers start here, not at 0
    endings = [EventType.BALL_LOST, EventType.SHOT, EventType.BALL_OUT]
    for i in range(PERIOD // POSSESSION):
        side = HOME if i % 2 == 0 else AWAY
        players = home if side == HOME else away
        start = i * POSSESSION
        carrier = int(rng.integers(1, 11))
        ball[start : start + POSSESSION] = players[start : start + POSSESSION, carrier] + 0.5
        opening = EventType.SET_PIECE if i == 0 else EventType.RECOVERY
        events.append(MatchEvent(side, opening, 1, first + start, None))
        events += [
            MatchEvent(side, EventType.PASS, 1, first + p, first + p + 20)
            for p in range(start + 40, start + POSSESSION - 40, 50)
        ]
        ending = endings[int(rng.integers(0, 3))]
        end = first + start + POSSESSION - 10
        events.append(MatchEvent(side, ending, 1, end, end + 5))
    tracking = TrackingSequence(
        timestamps=np.arange(PERIOD, dtype=np.float64) * FRAME_SECONDS,
        ball=ball,
        home_players=home,
        away_players=away,
    )
    frames = np.arange(first, first + PERIOD, dtype=np.int64)
    return Match(match_id, {1: tracking}, {1: frames}, tuple(events))


@pytest.fixture(scope="module")
def matches() -> list[Match]:
    return [synthetic_match(f"m{i}", seed=i) for i in range(4)]


@pytest.fixture(scope="module")
def corpus(matches: list[Match]) -> EvaluationCorpus:
    built = build_corpus(("metrica", m) for m in matches)
    assert len(built.situations) >= 20
    return built


@pytest.fixture(scope="module")
def search(corpus: EvaluationCorpus) -> PrecedentSearch:
    return PrecedentSearch(corpus)


def first_possession(live: LiveMatch) -> tuple[int, int]:
    start, end, _ = live.possessions(1)[1]
    return start, end


def test_the_query_grows_with_the_possession_then_stops_at_5_s(matches: list[Match]) -> None:
    live = LiveMatch(matches[0])
    start, end = first_possession(live)

    early = live.query_at(1, start + MIN_PREFIX_FRAMES - 2)
    growing = live.query_at(1, start + 59)
    later = live.query_at(1, end)

    assert isinstance(early, NoQuery) and "waiting for 1 s" in early.reason
    assert early.start_row == start and early.frames == MIN_PREFIX_FRAMES - 1
    assert isinstance(growing, LiveQuery)
    assert (growing.frames, growing.complete, growing.start_row) == (60, False, start)
    assert len(growing.situation.tracking.timestamps) == 60
    assert isinstance(later, LiveQuery) and later.frames == PREFIX_FRAMES and later.complete


def test_between_possessions_there_is_no_query(matches: list[Match]) -> None:
    live = LiveMatch(matches[0])
    _, end = first_possession(live)

    gap = live.query_at(1, end + 1)  # the ball is out before the next possession

    assert isinstance(gap, NoQuery) and gap.reason.startswith("no possession")
    assert gap.possession_id is None


def test_an_unknown_period_is_an_error(matches: list[Match]) -> None:
    live = LiveMatch(matches[0])

    with pytest.raises(KeyError):
        live.query_at(2, 0)


def test_a_complete_query_is_the_corpus_situation_itself(
    matches: list[Match], search: PrecedentSearch
) -> None:
    # Cut, oriented and keyed exactly as the evaluation corpus cut it.
    live = LiveMatch(matches[1])

    for start, _, _ in live.possessions(1)[:6]:
        query = live.query_at(1, start + PREFIX_FRAMES + 30)
        assert isinstance(query, LiveQuery)
        if search.outcome(query.corpus_key) is None:
            continue
        stored = search.situation(query.corpus_key).tracking
        mine = query.situation.tracking

        for a, b in [(mine.ball, stored.ball), (mine.home_players, stored.home_players)]:
            np.testing.assert_array_equal(a, b)
        assert search.corpus.start_rows[query.corpus_key] == start


def test_a_window_is_the_query_then_the_rest_of_its_possession(matches: list[Match]) -> None:
    live = LiveMatch(matches[0])
    start, _ = first_possession(live)
    query = live.query_at(1, start + 59)
    assert isinstance(query, LiveQuery)

    window = live.window(1, start, query.frames)

    np.testing.assert_array_equal(window.situation.tracking.ball, query.situation.tracking.ball)
    assert window.situation.id == query.corpus_key[1]
    observed, after = len(window.situation.tracking.timestamps), len(window.continuation.ball)
    assert observed + after == len(window.segment.possession.tracking.timestamps)
    np.testing.assert_array_equal(window.continuation.ball[0], query_continues(live, start, 60))


def query_continues(live: LiveMatch, start: int, frames: int) -> np.ndarray:
    """The oriented ball position ``frames`` frames into the possession that starts at ``start``."""

    query = live.query_at(1, start + frames)
    assert isinstance(query, LiveQuery)
    position: np.ndarray = query.situation.tracking.ball[-1]
    return position


def test_a_window_must_start_a_possession(matches: list[Match]) -> None:
    live = LiveMatch(matches[0])
    start, _ = first_possession(live)

    with pytest.raises(KeyError, match="no possession starts"):
        live.window(1, start + 1, PREFIX_FRAMES)


def cut(situation: Situation, frames: int) -> Situation:
    t = situation.tracking
    return Situation(
        id=situation.id,
        match_id=situation.match_id,
        period=situation.period,
        tracking=TrackingSequence(
            t.timestamps[:frames], t.ball[:frames], t.home_players[:frames], t.away_players[:frames]
        ),
    )


@pytest.mark.parametrize("offset", [30, 80, 400])
def test_search_equals_brute_force_over_other_matches(
    matches: list[Match], corpus: EvaluationCorpus, search: PrecedentSearch, offset: int
) -> None:
    live = LiveMatch(matches[2])
    start, _, _ = live.possessions(1)[3]
    query = live.query_at(1, start + offset)
    assert isinstance(query, LiveQuery)
    k = 5
    others = [cut(s, query.frames) for s in corpus.situations if s.match_id != "m2"]
    teams = {**corpus.teams, situation_key(query.situation): query.team}
    distances: dict[str, DistanceFunction] = {
        "ball": BallDTWDistance(),
        "multi_agent": MultiAgentDistance(teams),
        "interaction": InteractionAwareDistance(teams),
        "end_state": EndStateDistance(teams),
    }

    results = search.search(query, k=k)

    assert [r.method for r in results] == list(SEARCH_METHODS)
    for result in results:
        assert result.error is None and result.frames == query.frames
        distance = distances[result.method]
        expected = BruteForceRetriever().search(query.situation, others, distance, k)
        assert [p.key for p in result.precedents] == [situation_key(e.situation) for e in expected]
        assert [p.distance for p in result.precedents] == [e.distance for e in expected]
        assert all(p.dataset == "metrica" and p.period == 1 for p in result.precedents)
        assert result.candidates == len(others)

        for forecast, target in zip(result.forecasts, targets(corpus.outcomes), strict=True):
            known = [target.labels[p.key] for p in result.precedents]
            train = [v for key, v in target.labels.items() if v is not None and key[0] != "m2"]
            prior = base_rate(np.array(train, dtype=np.int64), len(target.classes))
            labels = np.array([v for v in known if v is not None], dtype=np.int64)
            assert forecast.target == target.name and forecast.classes == target.classes
            assert forecast.probabilities == pytest.approx(precedent_distribution(labels, prior))
            assert forecast.base_rate == pytest.approx(prior)
            assert forecast.labelled == len(labels)


def test_the_own_match_can_be_included(matches: list[Match], search: PrecedentSearch) -> None:
    live = LiveMatch(matches[0])
    start, _, _ = live.possessions(1)[2]
    query = live.query_at(1, start + PREFIX_FRAMES)
    assert isinstance(query, LiveQuery)

    found = search.search(query, k=3, methods=["ball"], exclude_own_match=False)[0]

    # the possession's own corpus situation is identical to the query: distance 0
    if search.outcome(query.corpus_key) is not None:
        assert found.precedents[0].key == query.corpus_key
        assert found.precedents[0].distance == 0.0


def test_bad_methods_are_rejected(corpus: EvaluationCorpus) -> None:
    with pytest.raises(ValueError, match="unknown methods"):
        PrecedentSearch(corpus, ["play2vec"])

    with pytest.raises(ValueError, match="at least one"):
        PrecedentSearch(corpus, [])


def test_a_method_that_was_not_indexed_cannot_be_searched(corpus: EvaluationCorpus) -> None:
    only_ball = PrecedentSearch(corpus, ["ball"])
    live = LiveMatch(synthetic_match("m9", seed=9))
    query = live.query_at(1, live.possessions(1)[1][0] + 50)
    assert isinstance(query, LiveQuery)

    with pytest.raises(ValueError, match="not indexed"):
        only_ball.search(query, methods=["interaction"])


def test_the_search_indexes_every_corpus_situation(
    corpus: EvaluationCorpus, search: PrecedentSearch
) -> None:
    size = len(search)

    assert size == len(corpus.situations)
