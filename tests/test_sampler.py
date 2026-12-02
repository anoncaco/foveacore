"""EpisodeSampler 불변식 테스트 (TC-U-12)."""

import pytest

from foveacore.data.sampler import EpisodeSampler


@pytest.fixture
def episode_candidates():
    concepts = ("A", "B", "C")
    support_candidates = {
        concept: [{"sample_id": f"{concept}-support"}] for concept in concepts
    }
    query_candidates = [
        {"sample_id": f"{concept}-query"} for concept in concepts
    ]
    return concepts, support_candidates, query_candidates


def test_sample_has_one_support_per_concept_and_disjoint_query(episode_candidates):
    concepts, support_candidates, query_candidates = episode_candidates

    episode = EpisodeSampler(seed=7).sample(
        concepts, support_candidates, query_candidates
    )

    assert set(episode.support) == set(concepts)
    assert len(episode.support) == len(concepts)
    assert all(
        episode.support[concept]["sample_id"]
        == support_candidates[concept][0]["sample_id"]
        for concept in concepts
    )
    support_ids = {sample["sample_id"] for sample in episode.support.values()}
    query_ids = {sample["sample_id"] for sample in episode.query}
    assert support_ids.isdisjoint(query_ids)


def test_sample_rejects_support_query_sample_id_overlap(episode_candidates):
    concepts, support_candidates, _ = episode_candidates
    query_candidates = [
        {"sample_id": "A-support"},
        {"sample_id": "query-B"},
        {"sample_id": "query-C"},
    ]

    with pytest.raises(ValueError):
        EpisodeSampler(seed=7).sample(
            concepts, support_candidates, query_candidates
        )


def test_sample_rejects_duplicate_concept_in_three_way_configuration():
    concepts = ("A", "A", "B")
    support_candidates = {
        "A": [{"sample_id": "A-support"}],
        "B": [{"sample_id": "B-support"}],
    }

    with pytest.raises(ValueError):
        EpisodeSampler(seed=7).sample(
            concepts, support_candidates, [{"sample_id": "query"}]
        )


def test_sample_rejects_10000_candidate_pool():
    concepts = ("A", "B", "C")
    support_candidates = {
        concept: [{"sample_id": f"{concept}-support"}] for concept in concepts
    }
    query_candidates = [
        {"sample_id": f"query-{index}"} for index in range(9_997)
    ]

    with pytest.raises(ValueError):
        EpisodeSampler(seed=7).sample(
            concepts, support_candidates, query_candidates
        )
