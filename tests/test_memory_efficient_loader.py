import inspect

import pytest
import torch
from safetensors.torch import save_file
from unifiedefficientloader import (
    UnifiedSafetensorsLoader as UpstreamUnifiedSafetensorsLoader,
)

from convert_to_quant.utils.memory_efficient_loader import (
    MemoryEfficientSafeOpen,
    UnifiedSafetensorsLoader,
)


@pytest.fixture
def model_file(tmp_path):
    path = tmp_path / "model.safetensors"
    tensors = {
        "empty": torch.empty((0, 3), dtype=torch.float32),
        "float": torch.arange(6, dtype=torch.float32).reshape(2, 3),
        "integer": torch.tensor([1, 2, 3], dtype=torch.int16),
    }
    metadata = {"format": "pt", "contract": "preserved"}
    save_file(tensors, path, metadata=metadata)
    return path, tensors, metadata


def test_public_names_constructor_and_uel_delegation():
    assert MemoryEfficientSafeOpen is UnifiedSafetensorsLoader
    assert issubclass(UnifiedSafetensorsLoader, UpstreamUnifiedSafetensorsLoader)
    assert UnifiedSafetensorsLoader.__module__ == (
        "convert_to_quant.utils.memory_efficient_loader"
    )
    assert str(inspect.signature(UnifiedSafetensorsLoader)) == (
        "(filename: str, low_memory: bool = False)"
    )


@pytest.mark.parametrize("low_memory", [False, True])
def test_loader_preserves_tensor_and_header_contract(
    model_file, low_memory, capsys
):
    path, expected_tensors, expected_metadata = model_file

    loader = UnifiedSafetensorsLoader(str(path), low_memory=low_memory)
    output = capsys.readouterr().out
    expected_message = (
        "Low-memory mode: found 3 tensors (streaming)"
        if low_memory
        else "Loading 3 tensors from source file..."
    )
    assert expected_message in output
    if low_memory:
        assert loader._file is not None
    with loader as entered:
        assert entered is loader
        assert loader.keys() == list(expected_tensors)
        assert loader.metadata() == expected_metadata

        for key, expected in expected_tensors.items():
            assert loader.get_shape(key) == tuple(expected.shape)
            assert loader.get_ndim(key) == expected.ndim
            actual = loader.get_tensor(key)
            assert actual.dtype == expected.dtype
            assert torch.equal(actual, expected)

        loader.mark_processed("float")
        if low_memory:
            assert torch.equal(loader.get_tensor("float"), expected_tensors["float"])
        else:
            with pytest.raises(KeyError):
                loader.get_tensor("float")
        loader.mark_processed("missing")

    assert loader._file is None
    assert loader._tensors == {}
    expected_error = AttributeError if low_memory else KeyError
    with pytest.raises(expected_error):
        loader.get_tensor("integer")
    if low_memory:
        with pytest.raises(KeyError, match="Tensor 'missing' not found"):
            loader.get_tensor("missing")
    else:
        with pytest.raises(KeyError) as error:
            loader.get_tensor("missing")
        assert error.value.args == ("missing",)


@pytest.mark.parametrize("low_memory", [False, True])
def test_missing_keys_and_exception_exit_cleanup(model_file, low_memory):
    path, _, _ = model_file
    loader = UnifiedSafetensorsLoader(str(path), low_memory=low_memory)

    with pytest.raises(RuntimeError, match="sentinel"):
        with loader:
            with pytest.raises(KeyError):
                loader.get_shape("missing")
            with pytest.raises(KeyError):
                loader.get_ndim("missing")
            with pytest.raises(KeyError):
                loader.get_tensor("missing")
            raise RuntimeError("sentinel")

    assert loader._file is None
    assert loader._tensors == {}


def test_legacy_dtype_helpers_remain_available():
    assert UnifiedSafetensorsLoader._get_torch_dtype("F32") is torch.float32
    assert UnifiedSafetensorsLoader._get_torch_dtype("I8") is torch.int8
    with pytest.raises(ValueError, match="Unsupported dtype"):
        UnifiedSafetensorsLoader._get_torch_dtype("UNKNOWN")
    with pytest.raises(ValueError, match="Unsupported float8 type"):
        UnifiedSafetensorsLoader._convert_float8(
            torch.tensor([], dtype=torch.uint8), "UNKNOWN", [0]
        )
