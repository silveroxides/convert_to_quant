"""Backward-compatible access to UnifiedEfficientLoader.

This project originally carried the loader implementation that later became
``unifiedefficientloader``. Keep the existing public names and constructor
contract while delegating loading to the maintained package.
"""

import torch
from safetensors import safe_open
from unifiedefficientloader import UnifiedSafetensorsLoader as _UnifiedSafetensorsLoader


class UnifiedSafetensorsLoader(_UnifiedSafetensorsLoader):
    """UEL-backed wrapper preserving the repository's core loader behavior."""

    def __init__(self, filename: str, low_memory: bool = False):
        if not low_memory:
            with safe_open(filename, framework="pt", device="cpu") as file:
                tensor_count = len(list(file.keys()))
            print(f"Loading {tensor_count} tensors from source file...")
        super().__init__(filename, low_memory=low_memory)
        self._closed = False
        if low_memory and self._file is None:
            # Preserve the original eager file lifetime. Existing callers may
            # rely on the source remaining open even if its path is replaced.
            self._file = open(filename, "rb")
            print(f"Low-memory mode: found {len(self._all_keys)} tensors (streaming)")

    def close(self):
        super().close()
        self._closed = True

    def get_tensor(self, key: str) -> torch.Tensor:
        if self._closed and self.low_memory:
            # Match the original terminal low-memory lifecycle instead of
            # allowing UEL to reopen the file after close().
            if key not in self._header:
                raise KeyError(f"Tensor '{key}' not found in file")
            raise AttributeError("'NoneType' object has no attribute 'seek'")
        return super().get_tensor(key)

    def _deserialize_tensor(self, tensor_bytes, metadata) -> torch.Tensor:
        """Preserve the original dtype set and conversion failures."""
        dtype_str = metadata["dtype"]
        shape = metadata["shape"]
        dtype = self._get_torch_dtype(dtype_str)

        if tensor_bytes is None:
            byte_tensor = torch.empty(0, dtype=torch.uint8)
        else:
            byte_tensor = torch.frombuffer(tensor_bytes, dtype=torch.uint8)

        if dtype_str in ["F8_E5M2", "F8_E4M3"]:
            return self._convert_float8(byte_tensor, dtype_str, shape)
        return byte_tensor.view(dtype).reshape(shape)

    @staticmethod
    def _get_torch_dtype(dtype_str: str) -> torch.dtype:
        """Map a safetensors dtype name to its torch dtype."""
        dtype_map = {
            "F64": torch.float64,
            "F32": torch.float32,
            "F16": torch.float16,
            "BF16": torch.bfloat16,
            "I64": torch.int64,
            "I32": torch.int32,
            "I16": torch.int16,
            "I8": torch.int8,
            "U8": torch.uint8,
            "BOOL": torch.bool,
        }
        if hasattr(torch, "float8_e5m2"):
            dtype_map["F8_E5M2"] = torch.float8_e5m2
        if hasattr(torch, "float8_e4m3fn"):
            dtype_map["F8_E4M3"] = torch.float8_e4m3fn

        dtype = dtype_map.get(dtype_str)
        if dtype is None:
            raise ValueError(f"Unsupported dtype: {dtype_str}")
        return dtype

    @staticmethod
    def _convert_float8(
        byte_tensor: torch.Tensor, dtype_str: str, shape: list
    ) -> torch.Tensor:
        """Convert raw bytes to the requested float8 tensor type."""
        if dtype_str == "F8_E5M2" and hasattr(torch, "float8_e5m2"):
            return byte_tensor.view(torch.float8_e5m2).reshape(shape)
        if dtype_str == "F8_E4M3" and hasattr(torch, "float8_e4m3fn"):
            return byte_tensor.view(torch.float8_e4m3fn).reshape(shape)
        raise ValueError(f"Unsupported float8 type: {dtype_str}")


MemoryEfficientSafeOpen = UnifiedSafetensorsLoader
