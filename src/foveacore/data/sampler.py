"""개념별 1-shot 에피소드 샘플러."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import random
from types import MappingProxyType
from typing import Any, Hashable


_MAX_CANDIDATES = 10_000


@dataclass(frozen=True)
class Episode:
    """에피소드 support를 개념별로, query를 순서 있는 샘플로 보관한다."""

    support: Mapping[Hashable, Any]
    query: tuple[Any, ...]


def _sample_id(sample: Any) -> str:
    if isinstance(sample, str):
        sample_id = sample
    elif isinstance(sample, Mapping):
        sample_id = sample.get("sample_id")
    else:
        sample_id = getattr(sample, "sample_id", None)
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("각 샘플은 비공백 문자열 sample_id를 가져야 합니다.")
    return sample_id


class EpisodeSampler:
    """선언 개념마다 support 한 장을 선택하고 query와 ID 겹침을 막는다."""

    def __init__(self, seed: int | None = None) -> None:
        self._random = random.Random(seed)

    def sample(
        self,
        concepts: Sequence[Hashable],
        support_candidates: Mapping[Hashable, Iterable[Any]],
        query_candidates: Iterable[Any],
        *,
        query_size: int | None = None,
    ) -> Episode:
        """후보에서 에피소드를 만든다.

        ``support_candidates``는 선언 개념을 키로, 해당 개념의 샘플 후보를
        값으로 갖는다. query 후보는 모두 사용하며, ``query_size``가 주어지면
        그 수만큼 무작위 선택한다.
        """
        declared = tuple(concepts)
        if not declared:
            raise ValueError("에피소드에는 선언 개념이 하나 이상 필요합니다.")
        try:
            declared_set = set(declared)
        except TypeError as exc:
            raise ValueError("선언 개념은 해시 가능해야 합니다.") from exc
        if len(declared_set) != len(declared):
            raise ValueError("선언 개념에 중복이 있습니다.")
        if not isinstance(support_candidates, Mapping):
            raise ValueError("support_candidates는 개념별 매핑이어야 합니다.")
        if set(support_candidates) != declared_set:
            raise ValueError("support 후보의 개념은 선언 개념과 정확히 일치해야 합니다.")

        candidates_by_concept: dict[Hashable, tuple[Any, ...]] = {}
        candidate_count = 0
        for concept in declared:
            candidates = tuple(support_candidates[concept])
            if not candidates:
                raise ValueError(f"개념 {concept!r}의 support 후보가 없습니다.")
            candidates_by_concept[concept] = candidates
            candidate_count += len(candidates)

        query_pool = tuple(query_candidates)
        candidate_count += len(query_pool)
        if candidate_count >= _MAX_CANDIDATES:
            raise ValueError("10,000장 전체 후보 풀은 에피소드 입력으로 허용되지 않습니다.")
        if query_size is not None and (
            not isinstance(query_size, int)
            or isinstance(query_size, bool)
            or query_size < 0
            or query_size > len(query_pool)
        ):
            raise ValueError("query_size는 query 후보 수 이내의 0 이상의 정수여야 합니다.")

        support_ids: set[str] = set()
        for concept, candidates in candidates_by_concept.items():
            local_ids: set[str] = set()
            for candidate in candidates:
                sample_id = _sample_id(candidate)
                if sample_id in local_ids or sample_id in support_ids:
                    raise ValueError(f"support 후보에 sample_id 중복이 있습니다: {sample_id}")
                local_ids.add(sample_id)
            support_ids.update(local_ids)

        query_ids = [_sample_id(sample) for sample in query_pool]
        if len(query_ids) != len(set(query_ids)):
            raise ValueError("query 후보에 sample_id 중복이 있습니다.")
        overlap = support_ids.intersection(query_ids)
        if overlap:
            raise ValueError(
                f"Support와 Query의 sample_id가 중복됩니다: {sorted(overlap)!r}"
            )

        selected_support = {
            concept: self._random.choice(candidates)
            for concept, candidates in candidates_by_concept.items()
        }
        selected_query = (
            tuple(self._random.sample(query_pool, query_size))
            if query_size is not None
            else query_pool
        )
        return Episode(
            support=MappingProxyType(selected_support),
            query=selected_query,
        )
