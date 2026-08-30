# Loader consumer compatibility smoke

Result: **compatible** with the current `convert_to_quant.utils.memory_efficient_loader` wrapper and installed `unifiedefficientloader` 0.5.2.

| Consumer | Current loader usage | Wrapper compatibility evidence | Result |
|---|---|---|---|
| `tests/evaluate_quantized_models.py` | Imports `UnifiedSafetensorsLoader`; constructs it as `(path, low_memory=True)`; calls `keys()`, `get_tensor()`, `mark_processed()`, and `close()`; also uses it as a context manager. | The wrapper exposes `(filename: str, low_memory: bool = False)` and inherits all six used operations. A synthetic safetensors check exercised direct/manual-close and context-managed low-memory instances, tensor reads, key enumeration, and `mark_processed()`. | Pass |
| `tests/measure_quantization_error.py` | Imports `MemoryEfficientSafeOpen`; constructs it as `(path, low_memory=self.low_memory)`; calls `metadata()`, `keys()`, `get_tensor()`, and `close()`. | `MemoryEfficientSafeOpen is UnifiedSafetensorsLoader` is true. A synthetic standard-mode alias instance returned file metadata and tensors and closed successfully; the same class's low-memory path was exercised by the evaluator pattern. | Pass |

The installed inherited method signatures are `keys(self)`, `get_tensor(self, key)`, `metadata(self)`, `mark_processed(self, key)`, `close(self)`, `__enter__(self)`, and `__exit__(self, exc_type, exc_val, exc_tb)`, matching every current call in the two consumers.

One boundary is intentional: upstream 0.5.2 also accepts `direct_gpu` and `use_mmap`, while the repository wrapper exposes only `filename` and `low_memory`. Neither inspected consumer supplies the extra arguments, so this does not affect their current compatibility.

Focused smoke output: `PASS: evaluate and measure consumer loader patterns`. No broad test suite was run.
