"""TensorRT engine building and execution, with an honest capability probe.

Why TensorRT and not something simpler: on this Jetson, ONNX Runtime's aarch64
wheels are CPU-only (``onnxruntime-gpu`` publishes no aarch64 build on PyPI) and
PyTorch 2.13's published CUDA builds list ``sm_80/90/100/110/120`` -- Orin's
``sm_87`` is excluded. TensorRT 10.16 is the one runtime here that reaches the
GPU reliably.

Engines are **always built from ONNX**, never loaded from a shipped ``.engine``.
Serialised engines are tied to the exact TensorRT version that produced them,
and the three ``.engine`` files already on this machine were built by different
versions -- deserialising one fails with a magic-tag mismatch. Building takes a
minute or two per model; the result is cached under
``~/.cache/blucap-studio/engines`` keyed by the source file's digest, so it is a
one-time cost that invalidates itself if the ONNX changes.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Final, Sequence

import numpy as np

__all__ = [
    "Backend",
    "probe_backend",
    "TensorRTEngine",
    "EngineError",
    "engine_cache_dir",
    "DEFAULT_CACHE",
]

#: Where built engines are cached.
DEFAULT_CACHE: Final[Path] = Path.home() / ".cache" / "blucap-studio" / "engines"


class EngineError(RuntimeError):
    """Raised when an engine cannot be built, loaded or executed."""


@dataclass(frozen=True, slots=True)
class Backend:
    """What inference this machine can actually do.

    Attributes:
        name: ``tensorrt``, ``onnxruntime`` or ``none``.
        device: Human-readable accelerator description.
        detail: Version string or the reason nothing is available.
        gpu: Whether inference runs on the GPU.
    """

    name: str
    device: str
    detail: str
    gpu: bool

    @property
    def available(self) -> bool:
        """Whether any inference is possible."""
        return self.name != "none"

    def describe(self) -> str:
        """One-line summary for the UI."""
        return f"{self.name} · {self.device}" if self.available else f"unavailable · {self.detail}"


def engine_cache_dir() -> Path:
    """Return the engine cache directory, creating it if needed."""
    DEFAULT_CACHE.mkdir(parents=True, exist_ok=True)
    return DEFAULT_CACHE


def probe_backend() -> Backend:
    """Determine what inference backend is usable, without loading a model.

    Returns:
        The best available backend. Never raises: a machine with no runtime is
        a supported state, and the UI disables the perception toggles rather
        than failing to start.
    """
    try:
        import tensorrt as trt  # noqa: F401
        from cuda.bindings import runtime as cudart

        err, count = cudart.cudaGetDeviceCount()
        if int(err) == 0 and count > 0:
            err, props = cudart.cudaGetDeviceProperties(0)
            name = props.name.decode() if int(err) == 0 else "CUDA device"
            capability = f"sm_{props.major}{props.minor}" if int(err) == 0 else "?"
            return Backend(
                "tensorrt",
                f"{name} ({capability})",
                f"TensorRT {trt.__version__}",
                gpu=True,
            )
    except Exception:  # noqa: BLE001 - probing must never propagate
        pass

    try:
        import onnxruntime as ort

        providers = ort.get_available_providers()
        gpu = any("CUDA" in p or "Tensorrt" in p for p in providers)
        return Backend(
            "onnxruntime",
            "GPU" if gpu else "CPU",
            f"onnxruntime {ort.__version__}",
            gpu=gpu,
        )
    except Exception:  # noqa: BLE001
        pass

    return Backend("none", "-", "no TensorRT or onnxruntime available", gpu=False)


def _digest(path: Path) -> str:
    """Short content digest of a file, used to key the engine cache."""
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()[:16]


@dataclass(slots=True)
class _Binding:
    """One engine input or output tensor."""

    name: str
    shape: tuple[int, ...]
    dtype: np.dtype
    is_input: bool
    device_ptr: int = 0
    host: np.ndarray | None = None

    @property
    def nbytes(self) -> int:
        """Byte size of this tensor."""
        return int(np.prod(self.shape)) * self.dtype.itemsize


class TensorRTEngine:
    """A built engine, ready to run on numpy arrays.

    Args:
        onnx_path: Source ONNX model.
        cache_dir: Where to cache the built engine.
        fp16: Build with FP16 kernels. Orin has fast FP16 and every model here
            tolerates it; the accuracy cost is far below the domain gap these
            models already carry on this footage.
        workspace_gb: Builder memory ceiling.
        input_shape: Optional explicit shape for a dynamic input axis.

    Raises:
        EngineError: If the engine cannot be built or loaded.
    """

    def __init__(
        self,
        onnx_path: Path,
        *,
        cache_dir: Path | None = None,
        fp16: bool = True,
        workspace_gb: float = 2.0,
        input_shape: tuple[int, ...] | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise EngineError(f"no such ONNX model: {onnx_path}")

        self._cache_dir = cache_dir or engine_cache_dir()
        self._fp16 = fp16
        self._workspace = int(workspace_gb * (1 << 30))
        self._input_shape = input_shape

        self._trt: Any = None
        self._runtime: Any = None
        self._engine: Any = None
        self._context: Any = None
        self._stream: Any = None
        self._bindings: list[_Binding] = []
        self._closed = False

        self._load()

    # ----------------------------------------------------------------- build
    def _engine_path(self) -> Path:
        """Cache path, keyed by model digest, TensorRT version and precision."""
        import tensorrt as trt

        suffix = "fp16" if self._fp16 else "fp32"
        shape = "x".join(str(v) for v in self._input_shape) if self._input_shape else "static"
        key = f"{self.onnx_path.stem}-{_digest(self.onnx_path)}-trt{trt.__version__}-{suffix}-{shape}"
        return self._cache_dir / f"{key}.engine"

    def _build(self, target: Path) -> bytes:
        """Parse the ONNX and serialise an engine."""
        import tensorrt as trt

        logger = trt.Logger(trt.Logger.ERROR)
        builder = trt.Builder(logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )
        parser = trt.OnnxParser(network, logger)

        data = self.onnx_path.read_bytes()
        if not parser.parse(data):
            errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise EngineError(f"cannot parse {self.onnx_path.name}: {errors}")

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, self._workspace)
        if self._fp16 and builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)

        # Pin any dynamic axis: an optimisation profile is required before a
        # network with a dynamic input can be built, and Studio always runs one
        # image at a time, so min == opt == max is the honest profile.
        if self._input_shape is not None:
            profile = builder.create_optimization_profile()
            for index in range(network.num_inputs):
                tensor = network.get_input(index)
                if any(dim < 0 for dim in tensor.shape):
                    profile.set_shape(
                        tensor.name, self._input_shape, self._input_shape, self._input_shape
                    )
            config.add_optimization_profile(profile)

        serialised = builder.build_serialized_network(network, config)
        if serialised is None:
            raise EngineError(f"TensorRT could not build an engine for {self.onnx_path.name}")

        blob = bytes(serialised)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Write via a temporary file: a half-written engine that survives a
        # crash would be cached and fail to deserialise on every later run.
        temporary = target.with_suffix(".partial")
        temporary.write_bytes(blob)
        os.replace(temporary, target)
        return blob

    def _load(self) -> None:
        """Build if needed, then deserialise and allocate device memory."""
        import tensorrt as trt
        from cuda.bindings import runtime as cudart

        self._trt = trt
        path = self._engine_path()
        blob: bytes | None = None
        if path.is_file():
            blob = path.read_bytes()

        logger = trt.Logger(trt.Logger.ERROR)
        self._runtime = trt.Runtime(logger)

        if blob is not None:
            self._engine = self._runtime.deserialize_cuda_engine(blob)
            if self._engine is None:
                # A cached engine from a different TensorRT build; discard and
                # rebuild rather than failing.
                path.unlink(missing_ok=True)
                blob = None

        if blob is None:
            blob = self._build(path)
            self._engine = self._runtime.deserialize_cuda_engine(blob)

        if self._engine is None:
            raise EngineError(f"could not deserialise an engine for {self.onnx_path.name}")

        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise EngineError("could not create a TensorRT execution context")

        err, self._stream = cudart.cudaStreamCreate()
        self._check(err, "cudaStreamCreate")
        self._allocate()

    def _check(self, err: Any, what: str) -> None:
        """Raise if a CUDA call failed."""
        if int(err) != 0:
            raise EngineError(f"{what} failed: CUDA error {int(err)}")

    def _allocate(self) -> None:
        """Resolve every tensor's shape and allocate host and device buffers."""
        import tensorrt as trt
        from cuda.bindings import runtime as cudart

        self._bindings = []
        for index in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(index)
            is_input = self._engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT

            if is_input and self._input_shape is not None:
                self._context.set_input_shape(name, self._input_shape)

            shape = tuple(self._context.get_tensor_shape(name))
            if any(dim < 0 for dim in shape):
                raise EngineError(
                    f"{self.onnx_path.name}: tensor {name} still has a dynamic shape {shape}; "
                    "pass input_shape to pin it"
                )
            dtype = np.dtype(trt.nptype(self._engine.get_tensor_dtype(name)))

            binding = _Binding(name=name, shape=shape, dtype=dtype, is_input=is_input)
            err, pointer = cudart.cudaMalloc(binding.nbytes)
            self._check(err, f"cudaMalloc({binding.nbytes})")
            binding.device_ptr = int(pointer)
            binding.host = np.empty(shape, dtype=dtype)
            self._context.set_tensor_address(name, binding.device_ptr)
            self._bindings.append(binding)

        if not any(b.is_input for b in self._bindings):
            raise EngineError(f"{self.onnx_path.name}: engine declares no input tensor")

    # ------------------------------------------------------------------- run
    @property
    def input_shape(self) -> tuple[int, ...]:
        """Shape of the first input tensor."""
        return next(b.shape for b in self._bindings if b.is_input)

    @property
    def output_shapes(self) -> list[tuple[int, ...]]:
        """Shapes of every output tensor, in engine order."""
        return [b.shape for b in self._bindings if not b.is_input]

    def infer(self, array: np.ndarray) -> list[np.ndarray]:
        """Run one forward pass.

        Args:
            array: Input, matching :attr:`input_shape`. Cast to the engine's
                dtype if needed.

        Returns:
            Output arrays in engine order. The buffers are reused between calls,
            so copy anything that must outlive the next :meth:`infer`.

        Raises:
            EngineError: If the engine is closed, the shape is wrong, or a CUDA
                operation fails.
        """
        from cuda.bindings import runtime as cudart

        if self._closed:
            raise EngineError("engine is closed")

        inputs = [b for b in self._bindings if b.is_input]
        target = inputs[0]
        if tuple(array.shape) != target.shape:
            raise EngineError(
                f"input shape {tuple(array.shape)} does not match engine {target.shape}"
            )
        payload = np.ascontiguousarray(array, dtype=target.dtype)

        err = cudart.cudaMemcpyAsync(
            target.device_ptr,
            payload.ctypes.data,
            payload.nbytes,
            cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
            self._stream,
        )[0]
        self._check(err, "cudaMemcpyAsync H2D")

        if not self._context.execute_async_v3(stream_handle=int(self._stream)):
            raise EngineError("TensorRT execution failed")

        outputs: list[np.ndarray] = []
        for binding in self._bindings:
            if binding.is_input or binding.host is None:
                continue
            err = cudart.cudaMemcpyAsync(
                binding.host.ctypes.data,
                binding.device_ptr,
                binding.nbytes,
                cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                self._stream,
            )[0]
            self._check(err, "cudaMemcpyAsync D2H")
            outputs.append(binding.host)

        self._check(cudart.cudaStreamSynchronize(self._stream)[0], "cudaStreamSynchronize")
        return outputs

    def close(self) -> None:
        """Free device memory. Idempotent."""
        if self._closed:
            return
        try:
            from cuda.bindings import runtime as cudart

            for binding in self._bindings:
                if binding.device_ptr:
                    cudart.cudaFree(binding.device_ptr)
                    binding.device_ptr = 0
            if self._stream is not None:
                cudart.cudaStreamDestroy(self._stream)
        except Exception:  # noqa: BLE001 - teardown must not mask a real error
            pass
        self._bindings = []
        self._context = None
        self._engine = None
        self._closed = True

    def __enter__(self) -> TensorRTEngine:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
