import importlib

import pytest
import torch
from safetensors.torch import save_file
from unifiedefficientloader import UnifiedSafetensorsLoader

main = importlib.import_module("convert_to_quant.cli.main")


class RecordingLoader(UnifiedSafetensorsLoader):
    instances = []

    def __init__(self, filename, low_memory=False):
        self.constructor_args = (filename, low_memory)
        self.get_calls = []
        self.close_calls = 0
        super().__init__(filename, low_memory=low_memory)
        self.instances.append(self)

    def get_tensor(self, key):
        self.get_calls.append(key)
        return super().get_tensor(key)

    def metadata(self):
        raise AssertionError("metadata must not be read")

    def close(self):
        try:
            super().close()
        finally:
            self.close_calls += 1


@pytest.fixture(autouse=True)
def recording_loader(monkeypatch):
    RecordingLoader.instances.clear()
    monkeypatch.setattr(main, "UnifiedSafetensorsLoader", RecordingLoader)


def test_load_input_scales_targets_matching_tensors_and_closes(tmp_path):
    path = tmp_path / "scales.safetensors"
    save_file(
        {
            "block.float.input_scale": torch.tensor(0.25, dtype=torch.float32),
            "block.int.input_scale": torch.tensor([7], dtype=torch.int64),
            "block.bool.input_scale": torch.tensor(True),
            "unrelated.weight": torch.arange(8, dtype=torch.float32),
        },
        path,
        metadata={"block.fake.input_scale": "not a tensor"},
    )

    result = main.load_input_scales(str(path))

    assert result == {"block.bool": True, "block.float": 0.25, "block.int": 7}
    assert type(result["block.bool"]) is bool
    assert type(result["block.float"]) is float
    assert type(result["block.int"]) is int
    loader = RecordingLoader.instances[0]
    assert loader.constructor_args == (str(path), True)
    assert set(loader.get_calls) == {
        "block.bool.input_scale",
        "block.float.input_scale",
        "block.int.input_scale",
    }
    assert len(loader.get_calls) == 3
    assert loader.close_calls == 1
    assert loader._file is None
    path.unlink()


def test_load_input_scales_preserves_item_error_and_closes(tmp_path):
    path = tmp_path / "scales.safetensors"
    save_file(
        {
            "bad.input_scale": torch.tensor([1.0, 2.0]),
            "unrelated.weight": torch.ones(4),
        },
        path,
    )

    with pytest.raises(
        RuntimeError,
        match="a Tensor with 2 elements cannot be converted to Scalar",
    ):
        main.load_input_scales(str(path))

    loader = RecordingLoader.instances[0]
    assert loader.get_calls == ["bad.input_scale"]
    assert loader.close_calls == 1
    assert loader._file is None
    path.unlink()
