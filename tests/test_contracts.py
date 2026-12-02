"""core/contracts.py 공통 인터페이스 + 불변성 계약 테스트 (T2)."""

from dataclasses import FrozenInstanceError
import json
from types import MappingProxyType

import numpy as np
import pytest
import torch

from foveacore.core.contracts import (
    SCHEMA_VERSION,
    SENSOR_PROFILE_CONTRACTS,
    Action,
    BlindSample,
    Hypothesis,
    ImmutableTensor,
    Memory,
    Observation,
    Prediction,
    Structure,
    _freeze,
    _immutable_ndarray,
    make_image_provenance,
    validate_image_provenance,
    validate_unit_coordinates,
)
from foveacore.core.exceptions import (
    ImmutabilityViolationError,
    NumericalInstabilityError,
)


def _image_provenance(**overrides):
    values = {
        "original_hw": (28, 28),
        "processed_hw": (28, 28),
        "preprocess_profile_id": "mnist-f3-v1",
        "sensor_profile": "F3",
        "max_side": 1024,
        "resize_method": "adaptive_average",
    }
    values.update(overrides)
    return make_image_provenance(**values)


def test_blind_sample_accepts_float32_image_and_valid_provenance():
    image = np.array([[0.0, 0.25], [0.5, 1.0]], dtype=np.float32)
    sample = BlindSample(
        sample_id="sample-1",
        image=image,
        stroke_clue_available=True,
        provenance=_image_provenance(image_sha256="a" * 64),
    )

    assert sample.image.dtype == np.float32
    np.testing.assert_array_equal(sample.image, image)
    assert sample.stroke_clue_available is True
    assert sample.provenance["image_sha256"] == "a" * 64


def test_blind_sample_converts_mnist_uint8_image_to_float32():
    image = np.array([[0, 64], [128, 255]], dtype=np.uint8)
    sample = BlindSample(
        sample_id="mnist-1",
        image=image,
        stroke_clue_available=False,
        provenance=_image_provenance(image_sha256="b" * 64),
    )

    assert sample.image.dtype == np.float32
    np.testing.assert_array_equal(sample.image, image.astype(np.float32) / np.float32(255.0))


@pytest.mark.parametrize("sample_id", ["", " ", "\t\n"])
def test_blind_sample_rejects_blank_sample_id(sample_id):
    with pytest.raises(ValueError, match="sample_id"):
        BlindSample(
            sample_id=sample_id,
            image=np.zeros((1, 1), dtype=np.float32),
            stroke_clue_available=False,
            provenance=_image_provenance(image_sha256="c" * 64),
        )


@pytest.mark.parametrize("stroke_clue_available", [1, "true", None])
def test_blind_sample_rejects_non_bool_stroke_clue(stroke_clue_available):
    with pytest.raises(ValueError, match="stroke_clue_available"):
        BlindSample(
            sample_id="sample-1",
            image=np.zeros((1, 1), dtype=np.float32),
            stroke_clue_available=stroke_clue_available,
            provenance=_image_provenance(image_sha256="d" * 64),
        )


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((2,), dtype=np.float32),
        np.zeros((1, 1, 1), dtype=np.float32),
        np.empty((0, 2), dtype=np.float32),
        np.zeros((2, 0), dtype=np.float32),
        np.zeros((1, 1), dtype=np.int16),
        np.zeros((1, 1), dtype=np.float64),
        np.array([[np.nan]], dtype=np.float32),
        np.array([[np.inf]], dtype=np.float32),
        np.array([[-0.01]], dtype=np.float32),
        np.array([[1.01]], dtype=np.float32),
    ],
)
def test_blind_sample_rejects_invalid_image_contract(image):
    with pytest.raises(ValueError):
        BlindSample(
            sample_id="sample-1",
            image=image,
            stroke_clue_available=False,
            provenance=_image_provenance(image_sha256="e" * 64),
        )


def test_blind_sample_accepts_float32_unit_interval_boundaries():
    sample = BlindSample(
        sample_id="boundary-1",
        image=np.array([[0.0, 1.0]], dtype=np.float32),
        stroke_clue_available=False,
        provenance=_image_provenance(image_sha256="f" * 64),
    )

    np.testing.assert_array_equal(sample.image, np.array([[0.0, 1.0]], dtype=np.float32))


def test_blind_sample_rejects_missing_image_sha256():
    provenance = dict(_image_provenance(image_sha256="0" * 64))
    del provenance["image_sha256"]

    with pytest.raises(ValueError, match="image_sha256"):
        BlindSample(
            sample_id="sample-1",
            image=np.zeros((1, 1), dtype=np.float32),
            stroke_clue_available=False,
            provenance=provenance,
        )


@pytest.mark.parametrize(
    "image_sha256",
    ["", "a" * 63, "a" * 65, "A" * 64, "g" * 64],
)
def test_blind_sample_rejects_malformed_image_sha256(image_sha256):
    with pytest.raises(ValueError, match="image_sha256"):
        BlindSample(
            sample_id="sample-1",
            image=np.zeros((1, 1), dtype=np.float32),
            stroke_clue_available=False,
            provenance=_image_provenance(image_sha256=image_sha256),
        )


@pytest.mark.parametrize(
    "forbidden_field",
    [
        "label",
        "class",
        "class_id",
        "writer",
        "writer_id",
        "alphabet",
        "alphabet_id",
        "source",
        "source_id",
    ],
)
def test_blind_sample_rejects_forbidden_provenance_fields(forbidden_field):
    provenance = dict(_image_provenance(image_sha256="1" * 64))
    provenance[forbidden_field] = "forbidden"

    with pytest.raises(ValueError, match="금지 필드"):
        BlindSample(
            sample_id="sample-1",
            image=np.zeros((1, 1), dtype=np.float32),
            stroke_clue_available=False,
            provenance=provenance,
        )


def test_blind_sample_freezes_image_and_provenance_defensively():
    image = np.array([[0.25, 0.75]], dtype=np.float32)
    provenance = dict(_image_provenance(image_sha256="2" * 64))
    provenance["metadata"] = {"tags": ["original"]}
    sample = BlindSample(
        sample_id="sample-1",
        image=image,
        stroke_clue_available=False,
        provenance=provenance,
    )

    image[0, 0] = 0.9
    provenance["metadata"]["tags"].append("changed")

    np.testing.assert_array_equal(sample.image, np.array([[0.25, 0.75]], dtype=np.float32))
    assert not sample.image.flags.writeable
    assert isinstance(sample.provenance, MappingProxyType)
    assert sample.provenance["metadata"]["tags"] == ("original",)
    with pytest.raises(ValueError):
        sample.image[0, 0] = 0.5
    with pytest.raises(TypeError):
        sample.provenance["metadata"]["new"] = "value"
    with pytest.raises(FrozenInstanceError):
        sample.sample_id = "changed"


def test_schema_version():
    assert SCHEMA_VERSION == "1.0"


def test_sensor_profiles_are_incompatible_contracts():
    basic = SENSOR_PROFILE_CONTRACTS["F3"]
    hires = SENSOR_PROFILE_CONTRACTS["F3_HIRES"]
    assert basic.contract_id != hires.contract_id
    assert basic.feature_shape == (4, 5, 5)
    assert hires.feature_shape == (4, 97, 97)


def test_freeze_dict_and_list_copies_mapping_proxy_input():
    source = {"items": [1, {"x": 2}]}
    frozen = _freeze(MappingProxyType(source))
    source["items"][1]["x"] = 99
    assert isinstance(frozen, MappingProxyType)
    assert isinstance(frozen["items"], tuple)
    assert frozen["items"][1]["x"] == 2


def test_freeze_ndarray_is_immutable_defensive_copy():
    source = np.array([1, 2, 3])
    frozen = _freeze(source)
    source[0] = 99
    assert frozen.tolist() == [1, 2, 3]

    base = frozen
    while isinstance(base, np.ndarray):
        assert not base.flags.writeable
        with pytest.raises(ValueError, match="WRITEABLE"):
            base.setflags(write=True)
        base = base.base
    assert isinstance(base, bytes)

    with pytest.raises(ValueError, match="read-only"):
        frozen[0] = 77
    assert frozen.tolist() == [1, 2, 3]


def test_immutable_ndarray_rejects_object_dtype():
    with pytest.raises(TypeError):
        _immutable_ndarray(np.array([1, "a"], dtype=object))


def test_freeze_rejects_object_ndarray_creation():
    with pytest.raises(TypeError):
        _freeze(np.array([1, "a"], dtype=object))


def test_structure_rejects_object_array_creation():
    with pytest.raises(TypeError):
        Structure(embedding=np.array([1, "a"], dtype=object))


def test_object_ndarray_deserialization_rejected():
    with pytest.raises(TypeError):
        _freeze({"__numpy__": [1, "a"], "dtype": "object"})


def test_observation_ndarray_cannot_be_reactivated_for_writing():
    obs = Observation(
        modality="visual",
        source_id="s1",
        features=np.arange(100, dtype=np.float32).reshape(1, 4, 5, 5),
        provenance=_image_provenance(),
    )
    before = obs.to_dict()
    with pytest.raises(ValueError, match="WRITEABLE"):
        obs.features.setflags(write=True)
    with pytest.raises(ValueError, match="read-only"):
        obs.features[0, 0, 0, 0] = -1
    assert obs.to_dict() == before


def test_image_observation_contract_and_strict_json_roundtrip():
    provenance = _image_provenance()
    features = np.zeros((1, 4, 5, 5), dtype=np.float32)
    obs = Observation(
        modality="visual",
        source_id="s1",
        location={"bbox": [[0.0, 0.0], [1.0, 1.0]]},
        features=features,
        observed_mask=np.array([True]),
        provenance=provenance,
    )
    assert isinstance(obs.features, np.ndarray)
    assert not obs.features.flags.writeable
    assert isinstance(obs.provenance, MappingProxyType)
    assert obs.provenance["original_hw"] == (28, 28)
    assert obs.provenance["sensor_profile"] == "F3"
    assert obs.provenance["grid_size"] == 5
    data = obs.to_dict()
    payload = json.dumps(data, allow_nan=False)
    assert Observation.from_dict(json.loads(payload)).to_dict() == data


def test_image_observation_accepts_chw_and_bchw_features():
    cases = [
        ("F3", 5, (4, 5, 5)),
        ("F3", 5, (1, 4, 5, 5)),
        ("F3_HIRES", 97, (4, 97, 97)),
        ("F3_HIRES", 97, (2, 4, 97, 97)),
    ]
    for sensor_profile, grid_size, shape in cases:
        obs = Observation(
            modality="visual",
            source_id="s1",
            features=np.zeros(shape, dtype=np.float32),
            provenance=_image_provenance(sensor_profile=sensor_profile, grid_size=grid_size),
        )
        assert obs.features.shape == shape


@pytest.mark.parametrize(
    ("sensor_profile", "grid_size", "shape"),
    [
        ("F3", 5, (1, 4, 97, 97)),
        ("F3_HIRES", 97, (1, 4, 5, 5)),
    ],
)
def test_image_observation_rejects_profile_feature_shape_mismatch(
    sensor_profile, grid_size, shape
):
    with pytest.raises(ValueError, match="features 형상"):
        Observation(
            modality="visual",
            source_id="s1",
            features=np.zeros(shape, dtype=np.float32),
            provenance=_image_provenance(sensor_profile=sensor_profile, grid_size=grid_size),
        )


def test_image_features_shape_is_validated_on_json_restore():
    obs = Observation(
        modality="visual",
        source_id="s1",
        features=np.zeros((1, 4, 5, 5), dtype=np.float32),
        provenance=_image_provenance(),
    )
    data = obs.to_dict()
    data["features"] = {
        "__numpy__": np.zeros((1, 4, 97, 97), dtype=np.float32).tolist(),
        "dtype": "float32",
    }
    with pytest.raises(ValueError, match="features 형상"):
        Observation.from_dict(data)


def test_image_observation_rejects_missing_provenance():
    with pytest.raises(ValueError, match="mapping"):
        Observation(modality="image", source_id="s1")


@pytest.mark.parametrize(
    "changes",
    [
        {"grid_size": 97},
        {"sensor_profile_version": "9.0"},
        {"profile_contract_id": "F3_HIRES@1.0"},
        {"coordinate_system": "pixels"},
        {"original_hw": (0, 28)},
        {"processed_hw": (28,)},
        {"preprocess_profile_id": ""},
        {"sensor_profile": "unknown"},
    ],
)
def test_image_provenance_rejects_invalid_contract(changes):
    provenance = _image_provenance()
    provenance.update(changes)
    with pytest.raises(ValueError):
        validate_image_provenance(provenance)


def test_high_resolution_image_provenance_is_separate():
    provenance = _image_provenance(sensor_profile="F3_HIRES", grid_size=97)
    assert provenance["profile_contract_id"] == "F3_HIRES@1.0"
    assert provenance["grid_size"] == 97


@pytest.mark.parametrize("location", [-0.1, 1.1, float("nan"), "center"])
def test_image_observation_rejects_non_unit_coordinates(location):
    with pytest.raises(ValueError, match="좌표"):
        Observation(
            modality="visual",
            source_id="s1",
            location=location,
            provenance=_image_provenance(),
        )


def test_unit_coordinate_validation_accepts_nested_unit_values():
    validate_unit_coordinates({"bbox": [[0, 0], [1, 1]], "gaze": [0.5, 0.25]})


def test_all_contracts_json_roundtrip():
    image_provenance = _image_provenance()
    cases = [
        Observation(
            modality="visual",
            source_id="s1",
            features=np.zeros((1, 4, 5, 5), dtype=np.float32),
            location=[[0, 0]],
            provenance=image_provenance,
        ),
        Action(
            modality="visual",
            target=[[0, 0]],
            resolution=[28, 28],
            window=[20, 20],
            cost=1.0,
        ),
        Structure(
            entity="E1",
            attribute="attr",
            relation="rel",
            embedding=[0.1, 0.2],
            uncertainty=0.05,
            source_evidence=["ev1"],
        ),
        Hypothesis(
            concept_id="c1",
            belief=0.7,
            supporting_evidence=["ev1"],
            contradicting_evidence=[],
        ),
        Prediction(
            modality_specific_distribution={"visual": [0.9, 0.1]},
            candidate_observation=Observation(
                modality="visual", source_id="s2", provenance=image_provenance
            ),
            expected_cost=0.5,
        ),
        Memory(
            concept_record={"id": "c1"},
            evidence_links=[],
            modality_views=[],
            versions=[],
            uncertainty=0.1,
        ),
    ]
    for obj in cases:
        data = obj.to_dict()
        payload = json.dumps(data, allow_nan=False)
        restored = type(obj).from_dict(json.loads(payload))
        assert restored.to_dict() == data


def test_prediction_restores_candidate_observation_type():
    obs = Observation(modality="visual", source_id="s1", provenance=_image_provenance())
    restored = Prediction.from_dict(Prediction(candidate_observation=obs).to_dict())
    assert isinstance(restored.candidate_observation, Observation)


def test_nested_contract_data_is_immutable():
    source = {"items": [1, 2]}
    obs = Observation(
        modality="visual",
        source_id="s1",
        provenance=_image_provenance(extra=source),
    )
    source["items"].append(3)
    assert obs.provenance["extra"]["items"] == (1, 2)
    with pytest.raises(TypeError):
        obs.provenance["grid_size"] = 97
    with pytest.raises(FrozenInstanceError):
        obs.cost = 1.0


def test_immutable_tensor_defensively_copies_input_and_output():
    source = torch.tensor([1.0, 2.0, 3.0])
    wrapped = ImmutableTensor(source)
    source[0] = 99.0
    returned = wrapped.tensor()
    returned[0] = 77.0
    assert wrapped.tensor().tolist() == [1.0, 2.0, 3.0]


def test_immutable_tensor_detects_internal_change_on_access():
    wrapped = ImmutableTensor(torch.tensor([1.0, 2.0, 3.0]))
    wrapped.assert_unchanged()
    wrapped._tensor[0] = 99.0
    with pytest.raises(ImmutabilityViolationError):
        wrapped.tensor()
    with pytest.raises(ImmutabilityViolationError):
        wrapped.to_dict()


def test_immutable_tensor_rejects_tampered_snapshot():
    data = ImmutableTensor(torch.tensor([1.0, 2.0])).to_dict()
    data["data"][0] = 99.0
    with pytest.raises(ImmutabilityViolationError, match="snapshot"):
        ImmutableTensor.from_dict(data)


def test_immutable_tensor_bfloat16_json_roundtrip():
    wrapped = ImmutableTensor(torch.tensor([1.5, 2.5], dtype=torch.bfloat16))
    data = wrapped.to_dict()
    restored = ImmutableTensor.from_dict(json.loads(json.dumps(data, allow_nan=False)))
    assert torch.equal(restored.tensor(), wrapped.tensor())
    restored.assert_unchanged()


def test_immutable_tensor_rejects_schema_mismatch():
    data = ImmutableTensor(torch.tensor([1.0])).to_dict()
    data["schema_version"] = "9.0"
    with pytest.raises(ValueError, match="schema_version"):
        ImmutableTensor.from_dict(data)


def test_contract_numeric_fields_reject_instability():
    with pytest.raises(NumericalInstabilityError):
        Observation(
            modality="visual",
            source_id="s1",
            confidence=float("nan"),
            provenance=_image_provenance(),
        )
    with pytest.raises(ValueError, match="belief"):
        Hypothesis(belief=1.1)
    with pytest.raises(ValueError, match="cost"):
        Action(modality="visual", cost=-1.0)


@pytest.mark.parametrize(
    "obj",
    [
        Observation(modality="visual", source_id="s1", provenance=_image_provenance()),
        Action(modality="visual"),
        Structure(),
        Hypothesis(),
        Prediction(),
        Memory(),
    ],
)
def test_all_contracts_reject_schema_mismatch(obj):
    data = obj.to_dict()
    data["schema_version"] = "9.0"
    with pytest.raises(ValueError, match="schema_version"):
        type(obj).from_dict(data)


def test_freeze_bytearray_and_memoryview_are_immutable_bytes():
    source = bytearray(b"abc")
    frozen = _freeze(source)
    source[0] = 90
    assert frozen == b"abc"
    assert isinstance(frozen, bytes)

    view = memoryview(b"xyz")
    frozen_view = _freeze(view)
    assert frozen_view == b"xyz"
    assert isinstance(frozen_view, bytes)


def test_freeze_set_and_frozenset_are_immutable_and_nested():
    source = {1, (2, 3)}
    frozen = _freeze(source)
    source.add(99)
    assert isinstance(frozen, frozenset)
    assert frozen == frozenset({1, (2, 3)})

    nested = frozenset({frozenset({1, 2}), 3})
    frozen_nested = _freeze(nested)
    assert frozen_nested == frozenset({frozenset({1, 2}), 3})


def test_bytes_and_set_json_roundtrip():
    import json

    from foveacore.core.contracts import Memory

    obj = Memory(
        concept_record=bytearray(b"abc"),
        evidence_links={1, 2},
    )
    data = obj.to_dict()
    payload = json.dumps(data, allow_nan=False)
    restored = Memory.from_dict(json.loads(payload))
    assert restored.to_dict() == data
    assert restored.concept_record == b"abc"
    assert restored.evidence_links == frozenset({1, 2})


def test_immutable_ndarray_blocks_shape_strides_dtype_data_setflags():
    arr = _immutable_ndarray(np.array([1, 2, 3, 4], dtype=np.float64).reshape(2, 2))
    shape_before = arr.shape

    for name, value in (
        ("shape", (4,)),
        ("strides", (8, 8)),
        ("dtype", np.float32),
        ("data", b"\x00"),
    ):
        with pytest.raises((AttributeError, ValueError)):
            setattr(arr, name, value)
    with pytest.raises(ValueError, match="WRITEABLE"):
        arr.setflags(write=True)
    with pytest.raises(AttributeError, match="resize"):
        arr.resize((4,))

    assert arr.shape == shape_before
    assert not arr.flags.writeable


def test_structure_embedding_shape_cannot_be_changed():
    arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64).reshape(2, 2)
    struct = Structure(embedding=arr)
    shape_before = struct.embedding.shape

    with pytest.raises((AttributeError, ValueError)):
        struct.embedding.shape = (4,)
    assert struct.embedding.shape == shape_before


def test_numpy_coordinate_roundtrip_preserves_value_and_immutability():
    import json
    import numpy as np

    from foveacore.core.contracts import Observation, make_image_provenance

    provenance = make_image_provenance(
        original_hw=(2, 2),
        processed_hw=(2, 2),
        preprocess_profile_id="x",
        sensor_profile="F3",
        grid_size=5,
    )
    obs = Observation(
        modality="visual",
        source_id="s1",
        location={"center": np.array([0.5, 0.25], dtype="float64")},
        provenance=provenance,
    )
    data = obs.to_dict()
    payload = json.dumps(data, allow_nan=False)
    restored = Observation.from_dict(json.loads(payload))
    assert restored.to_dict() == data
    assert restored.location["center"].tolist() == [0.5, 0.25]
    assert not restored.location["center"].flags.writeable


def test_top_level_numpy_coordinate_roundtrip():
    import json
    import numpy as np

    from foveacore.core.contracts import Observation, make_image_provenance

    provenance = make_image_provenance(
        original_hw=(2, 2),
        processed_hw=(2, 2),
        preprocess_profile_id="x",
        sensor_profile="F3",
        grid_size=5,
    )
    obs = Observation(
        modality="visual",
        source_id="s1",
        location=np.array([0.25, 0.75], dtype="float64"),
        provenance=provenance,
    )
    data = obs.to_dict()
    restored = Observation.from_dict(json.loads(json.dumps(data)))
    assert restored.to_dict() == data
    assert restored.location.tolist() == [0.25, 0.75]


def test_out_of_range_numpy_coordinate_rejected_on_restore():
    import json
    import numpy as np

    from foveacore.core.contracts import Observation, make_image_provenance

    provenance = make_image_provenance(
        original_hw=(2, 2),
        processed_hw=(2, 2),
        preprocess_profile_id="x",
        sensor_profile="F3",
        grid_size=5,
    )
    obs = Observation(
        modality="visual",
        source_id="s1",
        location={"center": np.array([0.5, 0.25], dtype="float64")},
        provenance=provenance,
    )
    data = obs.to_dict()
    data["location"] = {"center": {"__numpy__": [1.1, 0.25], "dtype": "float64"}}
    with pytest.raises(ValueError, match="좌표"):
        Observation.from_dict(json.loads(json.dumps(data)))


def test_sensor_profile_contracts_declare_stroke_clue_available():
    assert SENSOR_PROFILE_CONTRACTS["F3"].stroke_clue_available is True
    assert SENSOR_PROFILE_CONTRACTS["F3_HIRES"].stroke_clue_available is True


@pytest.mark.parametrize("sensor_profile,grid_size", [("F3", 5), ("F3_HIRES", 97)])
def test_observation_roundtrip_preserves_stroke_clue_declaration(sensor_profile, grid_size):
    provenance = _image_provenance(sensor_profile=sensor_profile, grid_size=grid_size)
    obs = Observation(
        modality="visual",
        source_id="s1",
        features=None,
        provenance=provenance,
    )
    restored = Observation.from_dict(json.loads(json.dumps(obs.to_dict())))
    assert (
        SENSOR_PROFILE_CONTRACTS[restored.provenance["sensor_profile"]].stroke_clue_available
        is True
    )
    assert "stroke_clue_available" not in restored.provenance


def test_make_image_provenance_rejects_stroke_clue_duplicate():
    with pytest.raises(ValueError):
        make_image_provenance(
            original_hw=(2, 2),
            processed_hw=(2, 2),
            preprocess_profile_id="x",
            sensor_profile="F3",
            stroke_clue_available=True,
        )


@pytest.mark.parametrize("sensor_profile,grid_size", [("F3", 5), ("F3_HIRES", 97)])
@pytest.mark.parametrize("value", [False, True])
def test_observation_rejects_provenance_stroke_clue_available(sensor_profile, grid_size, value):
    provenance = dict(_image_provenance(sensor_profile=sensor_profile, grid_size=grid_size))
    provenance["stroke_clue_available"] = value
    with pytest.raises(ValueError):
        Observation(modality="visual", source_id="s1", provenance=provenance)


@pytest.mark.parametrize("sensor_profile,grid_size", [("F3", 5), ("F3_HIRES", 97)])
@pytest.mark.parametrize("value", [False, True])
def test_observation_from_dict_rejects_provenance_stroke_clue_available(sensor_profile, grid_size, value):
    base = Observation(
        modality="visual",
        source_id="s1",
        provenance=_image_provenance(sensor_profile=sensor_profile, grid_size=grid_size),
    )
    data = base.to_dict()
    data["provenance"]["stroke_clue_available"] = value
    with pytest.raises(ValueError):
        Observation.from_dict(data)


def test_non_image_observation_unaffected_by_stroke_clue_provenance():
    obs = Observation(modality="text", source_id="s1", provenance={"stroke_clue_available": False})
    assert obs.provenance["stroke_clue_available"] is False


def test_memory_modality_views_resize_cannot_change_shape():
    arr = np.arange(6).reshape(2, 3)
    memory = Memory(modality_views=arr)
    assert isinstance(memory.modality_views, np.ndarray)
    with pytest.raises(AttributeError, match="resize"):
        memory.modality_views.resize((6,))
    assert memory.modality_views.shape == (2, 3)
    assert memory.modality_views.tolist() == [[0, 1, 2], [3, 4, 5]]
    assert not memory.modality_views.flags.writeable

    restored = Memory.from_dict(memory.to_dict())
    with pytest.raises(AttributeError, match="resize"):
        restored.modality_views.resize((6,))
    assert restored.modality_views.shape == (2, 3)
    assert restored.modality_views.tolist() == [[0, 1, 2], [3, 4, 5]]
    assert not restored.modality_views.flags.writeable
