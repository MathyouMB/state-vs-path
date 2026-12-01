import numpy as np
import pytest

from distance_similarity_functions.ball_dtw import BallDTWDistance
from distance_similarity_functions.dtw.growing import empty_edges
from distance_similarity_functions.interaction import InteractionAwareDistance
from distance_similarity_functions.mirror import mirrored_situation
from distance_similarity_functions.multi_agent import MultiAgentDistance
from nearest_neighbor_retrieval_algorithms import growing_search
from nearest_neighbor_retrieval_algorithms.feature_index import FeatureIndex, IndexHit
from nearest_neighbor_retrieval_algorithms.growing_search import GrowingSearch, SetAsideTables
from soccer_situation_domain.situation import Situation

from .test_feature_index import ball_corpus, ball_situation, carrier_corpus, cut, team_corpus

FRAMES = 20  # every test situation's length


def indexed(method: str, window: int, size: int = 60, threads: int = 1) -> FeatureIndex:
    corpus = {"ball": ball_corpus, "multi_agent": team_corpus, "interaction": carrier_corpus}[
        method
    ](size)
    teams = {(s.match_id, s.id): "Home" for s in corpus}
    distance: BallDTWDistance | MultiAgentDistance | InteractionAwareDistance = (
        BallDTWDistance(window=window)
        if method == "ball"
        else MultiAgentDistance(teams, window=window)
        if method == "multi_agent"
        else InteractionAwareDistance(teams, window=window)
    )
    return FeatureIndex.build(distance, corpus, batch=8, threads=threads)


def corpus_of(method: str, size: int = 60) -> list[Situation]:
    return {"ball": ball_corpus, "multi_agent": team_corpus, "interaction": carrier_corpus}[method](
        size
    )


def fresh(index: FeatureIndex, query: Situation, frames: int, k: int, match: str | None) -> list:
    return index.prefix(frames).search(cut(query, frames), k, match)


@pytest.mark.parametrize("method", ["ball", "multi_agent", "interaction"])
@pytest.mark.parametrize("window", [0, 2, 30])
def test_growing_a_frame_at_a_time_finds_what_a_fresh_search_finds_at_every_length(
    method: str, window: int
) -> None:
    index = indexed(method, window)
    queries = corpus_of(method)[:4]

    for query in queries:
        search = GrowingSearch(index, 10, query.match_id)
        grown = [search.search(cut(query, frames)) for frames in range(1, FRAMES + 1)]

        assert grown == [fresh(index, query, f, 10, query.match_id) for f in range(1, FRAMES + 1)]


@pytest.mark.parametrize("method", ["ball", "multi_agent", "interaction"])
def test_growing_by_several_frames_and_from_a_later_start_finds_the_same(method: str) -> None:
    index = indexed(method, 3)
    query = corpus_of(method)[7]
    search = GrowingSearch(index, 6, query.match_id)

    found = [search.search(cut(query, frames)) for frames in (9, 10, 14, FRAMES)]

    assert found == [fresh(index, query, f, 6, query.match_id) for f in (9, 10, 14, FRAMES)]
    assert search.frames == FRAMES


def test_without_excluding_its_match_a_stored_query_never_finds_itself() -> None:
    index = indexed("ball", 2)
    query = corpus_of("ball")[3]
    search = GrowingSearch(index, 5)

    found = [search.search(cut(query, frames)) for frames in range(4, FRAMES + 1)]

    assert found == [fresh(index, query, f, 5, None) for f in range(4, FRAMES + 1)]
    assert all((query.match_id, query.id) not in [hit.key for hit in hits] for hits in found)


def test_a_mirrored_copy_is_found_at_distance_zero_at_every_length() -> None:
    corpus = corpus_of("ball", 30)
    query = mirrored_situation(corpus[4])
    query = Situation(id="mirrored", match_id="elsewhere", period=1, tracking=query.tracking)
    index = FeatureIndex.build(BallDTWDistance(window=2), corpus)
    search = GrowingSearch(index, 1)

    nearest = [search.search(cut(query, frames))[0] for frames in range(1, FRAMES + 1)]

    assert {hit.distance for hit in nearest} == {0.0}


def test_a_query_that_does_not_continue_the_last_one_starts_again() -> None:
    index = indexed("multi_agent", 2)
    first, second = corpus_of("multi_agent")[1], corpus_of("multi_agent")[2]
    search = GrowingSearch(index, 5)
    search.search(cut(first, 10))

    other, other_stats = search.search_with_stats(cut(second, 12))
    shorter, shorter_stats = search.search_with_stats(cut(second, 6))

    assert other == fresh(index, second, 12, 5, None)
    assert shorter == fresh(index, second, 6, 5, None)
    assert other_stats.grown == shorter_stats.grown == 0
    assert other_stats.started > 0 and shorter_stats.started > 0


def test_the_same_query_again_is_answered_without_scoring() -> None:
    index = indexed("ball", 2)
    query = corpus_of("ball")[5]
    search = GrowingSearch(index, 5, query.match_id)
    first = search.search(cut(query, 10))

    again, stats = search.search_with_stats(cut(query, 10))

    assert again == first
    assert stats.scored == 0


def test_an_update_grows_every_table_in_use_and_reports_it() -> None:
    index = indexed("interaction", 2)
    query = corpus_of("interaction")[0]
    search = GrowingSearch(index, 5, query.match_id)
    search.search(cut(query, 8))
    tables, in_use = search.tables, search.tables - search.set_aside

    _, stats = search.search_with_stats(cut(query, 9))

    assert stats.grown == in_use + stats.resumed
    assert stats.scored == stats.grown + stats.started
    assert search.tables == tables + stats.started
    assert stats.candidates == sum(1 for key in index.keys if key[0] != query.match_id)


def test_updates_score_only_part_of_a_larger_corpus() -> None:
    corpus = ball_corpus(400)
    index = FeatureIndex.build(BallDTWDistance(window=2), corpus)
    query = corpus[1]
    search = GrowingSearch(index, 5, query.match_id)

    updates = [search.search_with_stats(cut(query, frames))[1] for frames in range(6, FRAMES + 1)]

    assert all(0 < update.scored < update.candidates for update in updates)
    assert search.tables < updates[-1].candidates


@pytest.mark.parametrize("method", ["ball", "multi_agent", "interaction"])
def test_tables_out_of_reach_are_set_aside_and_brought_back_without_changing_the_answer(
    method: str,
) -> None:
    index = indexed(method, 2, size=300)
    queries = corpus_of(method, 300)[:6]
    set_aside, resumed = 0, 0

    for query in queries:
        search = GrowingSearch(index, 4, query.match_id)
        started = 0
        for frames in range(1, FRAMES + 1):
            hits, stats = search.search_with_stats(cut(query, frames))
            started += stats.started
            set_aside, resumed = max(set_aside, search.set_aside), resumed + stats.resumed

            assert hits == fresh(index, query, frames, 4, query.match_id)
            assert search.tables == started  # set aside, never thrown away

    assert set_aside > 0 and resumed > 0


def test_set_aside_tables_come_back_by_the_length_they_stopped_at() -> None:
    edges = [empty_edges(3, 1), empty_edges(3, 1)]
    for version in edges:
        version.cells[:] = np.arange(9.0).reshape(3, 3)
    later = [version.take(np.array([0, 2])) for version in edges]
    for version in later:
        version.frames = 7
    aside = SetAsideTables(versions=2, window=1)
    aside.add(
        np.array([10, 11, 12]), [version.take(np.arange(3)) for version in edges], np.zeros(3)
    )
    aside.add(np.array([20, 22]), later, np.ones(2))

    back = aside.take_back(np.array([False, True, False, True, True]))

    assert [(rows.tolist(), tables[0].frames) for rows, tables in back] == [
        ([11], 0),
        ([20, 22], 7),
    ]
    np.testing.assert_array_equal(back[1][1][1].cells, later[1].cells)
    assert aside.rows.tolist() == [10, 12] and aside.lengths.tolist() == [0, 0]
    assert len(aside) == 2 and aside.floors.tolist() == [0.0, 0.0]


@pytest.mark.parametrize("share", [0.0, 1.0])
def test_bounding_gathered_or_in_place_finds_the_same(
    share: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(growing_search, "GATHERED_AT_MOST", share)
    index = indexed("multi_agent", 2)
    query = corpus_of("multi_agent")[9]
    search = GrowingSearch(index, 8, query.match_id)

    found = [search.search(cut(query, frames)) for frames in range(1, FRAMES + 1)]

    assert found == [fresh(index, query, f, 8, query.match_id) for f in range(1, FRAMES + 1)]


def test_threads_give_identical_results() -> None:
    one, many = indexed("interaction", 2), indexed("interaction", 2, threads=2)
    query = corpus_of("interaction")[3]
    searches = GrowingSearch(one, 7, query.match_id), GrowingSearch(many, 7, query.match_id)

    found = [
        [search.search(cut(query, frames)) for frames in range(1, FRAMES + 1)]
        for search in searches
    ]

    assert found[0] == found[1]


def test_more_neighbours_than_candidates_returns_them_all_and_excluding_all_returns_none() -> None:
    corpus = corpus_of("ball", 10)
    index = FeatureIndex.build(BallDTWDistance(window=2), corpus)
    query = corpus[0]

    everything = GrowingSearch(index, 50).search(cut(query, 6))
    alone = FeatureIndex.build(BallDTWDistance(window=2), [query])
    nothing = GrowingSearch(alone, 3, query.match_id).search(cut(query, 6))

    assert len(everything) == 9  # all but the query itself
    assert everything == fresh(index, query, 6, 50, None)
    assert nothing == []


def test_a_bad_k_or_length_is_rejected() -> None:
    index = indexed("ball", 2, size=10)
    too_long = ball_situation("long", np.zeros((FRAMES + 1, 2)), "elsewhere")

    with pytest.raises(ValueError, match="k"):
        GrowingSearch(index, 0)
    with pytest.raises(ValueError, match="frames must be"):
        GrowingSearch(index, 3).search(too_long)


def test_hits_are_index_hits_with_finite_distances() -> None:
    index = indexed("ball", 2)
    query = corpus_of("ball")[11]

    hits = GrowingSearch(index, 4, query.match_id).search(cut(query, 7))

    assert all(isinstance(hit, IndexHit) and np.isfinite(hit.distance) for hit in hits)
