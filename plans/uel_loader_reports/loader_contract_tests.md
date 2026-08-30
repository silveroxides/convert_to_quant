# UEL loader compatibility contract tests

## Minimum focused suite

Keep `tests/test_memory_efficient_loader.py` as the single contract-test module. The following four tests are the smallest set that covers the observable legacy API while also proving that the local class delegates to UEL.

```python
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
    assert str(inspect.signature(UnifiedSafetensorsLoader)) == (
        "(filename: str, low_memory: bool = False)"
    )


@pytest.mark.parametrize("low_memory", [False, True])
def test_loader_preserves_data_metadata_and_processing_contract(model_file, low_memory):
    path, expected_tensors, expected_metadata = model_file
    loader = UnifiedSafetensorsLoader(str(path), low_memory=low_memory)

    with loader as entered:
        assert entered is loader
        assert loader.keys() == list(expected_tensors)
        assert loader.metadata() == expected_metadata

        for key, expected in expected_tensors.items():
            assert loader.get_shape(key) == tuple(expected.shape)
            assert loader.get_ndim(key) == expected.ndim
            actual = loader.get_tensor(key)
            assert actual.dtype == expected.dtype
            assert actual.shape == expected.shape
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


@pytest.mark.parametrize("low_memory", [False, True])
def test_loader_preserves_missing_key_and_exception_exit_contract(model_file, low_memory):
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
```

## Gaps in the current untracked test module

| Gap | Exact assertion needed |
|---|---|
| UEL delegation is not proven | `assert issubclass(UnifiedSafetensorsLoader, UpstreamUnifiedSafetensorsLoader)` |
| `__enter__` identity is not checked | `assert entered is loader` |
| Missing-key behavior is not checked before processing | For each memory mode, assert `KeyError` from `get_shape("missing")`, `get_ndim("missing")`, and `get_tensor("missing")` |
| `__exit__` exception propagation and cleanup are not checked | Raise `RuntimeError("sentinel")` inside the context; assert it propagates and then assert `loader._file is None` and `loader._tensors == {}` |
| Unknown `mark_processed` key is not checked | `loader.mark_processed("missing")` must complete without raising |

No converter behavior is needed in this suite. The compatibility boundary is the loader module itself and its legacy public API; conversion tests would duplicate downstream coverage without proving an additional loader contract.
