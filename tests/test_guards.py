import json

import pytest

from foveacore.core.exceptions import FutureDataAccessError, StateMutationError
from foveacore.core.guards import (
    BoundedStreamCursor,
    ConceptRegistrationGrant,
    ConceptWeightGuard,
    ReadOnlyInferenceGuard,
)


class DummyModel:
    def __init__(self):
        self.parameter = [1.0]
        self.buffer = [2.0]
        self.extra_state = [3.0]
        self.model_version = 1
        self.training = True

    def named_parameters(self):
        return [("weight", self.parameter)]

    def named_buffers(self):
        return [("running", self.buffer)]

    def state_dict(self):
        return {
            "weight": self.parameter.copy(),
            "running": self.buffer.copy(),
            "extra": self.extra_state.copy(),
        }

    def load_state_dict(self, state, strict=True):
        self.parameter[:] = state["weight"]
        self.buffer[:] = state["running"]
        self.extra_state[:] = state["extra"]

    def modules(self):
        return [self]

    def eval(self):
        self.training = False

    def train(self, mode=True):
        self.training = mode


@pytest.fixture
def model():
    return DummyModel()


@pytest.fixture
def memory_path(tmp_path):
    path = tmp_path / "memory.json"
    path.write_text(
        json.dumps({"version": 1, "weights": {"A": 0.5}}),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def concept_guard():
    return ConceptWeightGuard(episode_id="episode-1", C={"A", "B"}, mode="INITIAL_BUILD")


@pytest.fixture
def cursor():
    return BoundedStreamCursor(["t0", "t1", "t2", "t3"], t=1)


def _model_snapshot(model):
    return (
        model.parameter.copy(),
        model.buffer.copy(),
        model.state_dict(),
        model.model_version,
    )


@pytest.mark.parametrize(
    "component",
    ["parameter", "buffer", "state_dict", "memory", "version"],
)
def test_infer_blocks_mutations_and_restores_initial_snapshot(
    model, memory_path, component
):
    before_model = _model_snapshot(model)
    before_memory = memory_path.read_bytes()

    with pytest.raises(StateMutationError):
        with ReadOnlyInferenceGuard().infer(model, memory_path):
            if component == "parameter":
                model.parameter[0] += 1
            elif component == "buffer":
                model.buffer[0] += 1
            elif component == "state_dict":
                model.extra_state[0] += 1
            elif component == "memory":
                memory_path.write_text(
                    json.dumps({"version": 2, "weights": {"A": 0.75}}),
                    encoding="utf-8",
                )
            else:
                model.model_version += 1

    assert _model_snapshot(model) == before_model
    assert memory_path.read_bytes() == before_memory


def test_infer_restores_mutation_then_reraises_original_exception(model, memory_path):
    before_model = _model_snapshot(model)
    before_memory = memory_path.read_bytes()
    original_error = RuntimeError("injected failure")

    with pytest.raises(RuntimeError) as raised:
        with ReadOnlyInferenceGuard().infer(model, memory_path):
            model.parameter[0] += 1
            memory_path.write_text('{"version": 2}', encoding="utf-8")
            raise original_error

    assert raised.value is original_error
    assert _model_snapshot(model) == before_model
    assert memory_path.read_bytes() == before_memory


def test_infer_blocks_model_train_entry_and_restores_method(model, memory_path):
    with pytest.raises(StateMutationError):
        with ReadOnlyInferenceGuard().infer(model, memory_path):
            model.train()

    model.train()
    assert model.training is True


def test_cursor_allows_current_index(cursor):
    assert cursor.peek(cursor.t) == "t1"
    assert cursor[cursor.t] == "t1"


@pytest.mark.parametrize("access", ["peek", "getitem"])
def test_cursor_blocks_future_indices(cursor, access):
    with pytest.raises(FutureDataAccessError):
        if access == "peek":
            cursor.peek(cursor.t + 1)
        else:
            cursor[cursor.t + 1]


def test_initial_build_allows_episode_concept_write(concept_guard):
    concept_guard.write_wc("episode-1", "A", 0.25)

    assert concept_guard.read_wc("A") == 0.25


def test_adapt_allows_write_with_matching_grant():
    guard = ConceptWeightGuard("episode-1", {"A", "B"}, mode="ADAPT")
    grant = ConceptRegistrationGrant(episode_id="episode-1", concept_id="A")

    guard.write_wc("episode-1", "A", 0.75, grant=grant)

    assert guard.read_wc("A") == 0.75


@pytest.mark.parametrize(
    ("episode_id", "concept_id", "grant"),
    [
        ("episode-1", "A", None),
        ("episode-1", "A", ConceptRegistrationGrant("episode-1", "B")),
        ("episode-1", "A", ConceptRegistrationGrant("episode-2", "A")),
        ("episode-2", "A", ConceptRegistrationGrant("episode-1", "A")),
    ],
)
def test_adapt_blocks_missing_or_mismatched_grants(episode_id, concept_id, grant):
    guard = ConceptWeightGuard("episode-1", {"A", "B"}, mode="ADAPT")

    with pytest.raises(StateMutationError):
        guard.write_wc(episode_id, concept_id, 0.5, grant=grant)


def test_infer_mode_blocks_weight_write():
    guard = ConceptWeightGuard("episode-1", {"A", "B"}, mode="INFER")

    with pytest.raises(StateMutationError):
        guard.write_wc("episode-1", "A", 0.5)


def test_weight_read_succeeds_after_initial_build_write(concept_guard):
    concept_guard.write_wc("episode-1", "B", 0.5)

    assert concept_guard.read_wc("B") == 0.5


@pytest.mark.parametrize("operation", ["read", "write"])
def test_concept_outside_candidate_set_raises_value_error(concept_guard, operation):
    with pytest.raises(ValueError):
        if operation == "read":
            concept_guard.read_wc("C")
        else:
            concept_guard.write_wc("episode-1", "C", 0.5)
