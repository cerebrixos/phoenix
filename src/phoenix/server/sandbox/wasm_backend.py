"""
WASM sandbox backend.

Executes Python code locally via a CPython 3.12 WebAssembly binary using the
``wasmtime`` runtime. Stateless — inherits BaseNoSessionBackend.

The WASM binary is downloaded on first use via _download.ensure_wasm_binary().
Execution runs in a thread pool to avoid blocking the event loop. A single
execution's host-memory footprint is bounded on two fronts: the guest's
WebAssembly linear memory is capped (_MAX_WASM_MEMORY_BYTES), and captured
stdout/stderr is capped (_MAX_OUTPUT_BYTES) so a guest that prints in a loop
cannot grow host RAM through output alone.

Requires the ``wasmtime`` package (optional extra). Runtime imports are lazy
inside ``_run_wasm`` and ``_get_engine_and_module`` so the module remains
importable when the extra is absent (test environments mock or skip). Adapter
availability is gated by ``WASMAdapter.probe_dependencies`` at registration
time, which surfaces a missing extra as ``status=NOT_INSTALLED`` instead of a
runtime error during evaluation.
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Optional

if TYPE_CHECKING:
    import wasmtime

from .types import (
    BaseNoSessionBackend,
    ExecutionResult,
    NoCredentials,
    SandboxAdapter,
    SandboxBackend,
    WASMConfig,
    WASMDeployment,
)

logger = logging.getLogger(__name__)

_WASM_BINARY_PATH_ENV = "PHOENIX_WASM_BINARY_PATH"

_DEFAULT_TIMEOUT_SECONDS = 30
_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="wasm-sandbox")

# Upper bound on a single guest's WebAssembly linear memory. memory.grow past
# this fails inside the guest (a MemoryError in CPython-WASM) instead of
# OOM-killing the Phoenix process. With _EXECUTOR's 4 workers the worst-case
# host footprint is bounded at 4 × this. Generous enough for normal evaluator
# code; bump this constant if a legitimate workload needs more.
_MAX_WASM_MEMORY_BYTES = 256 * 1024 * 1024

# Per-stream cap on guest stdout/stderr held in host memory. The WASI output
# callbacks append every guest write to a host buffer, so without a cap a guest
# that prints in a loop grows host RAM for the whole execution window — a vector
# that _MAX_WASM_MEMORY_BYTES (which bounds only the guest's own memory) does
# not address. Bytes past the cap are dropped (see _BoundedOutputSink).
_MAX_OUTPUT_BYTES = 1024 * 1024


# Module-level cache: path → (engine, compiled module).
# Engine and module must be paired — a module compiled with one engine
# cannot be used with a store from a different engine.
_MODULE_CACHE: dict[str, tuple[wasmtime.Engine, wasmtime.Module]] = {}


def _get_engine_and_module(binary_path: Path) -> tuple[wasmtime.Engine, wasmtime.Module]:
    """Return a cached (engine, module) pair, compiling on first use."""
    import wasmtime as _wasm

    cache_key = str(binary_path)
    if cache_key not in _MODULE_CACHE:
        engine_cfg = _wasm.Config()
        engine_cfg.epoch_interruption = True
        engine = _wasm.Engine(engine_cfg)
        module = _wasm.Module.from_file(engine, str(binary_path))
        _MODULE_CACHE[cache_key] = (engine, module)
    return _MODULE_CACHE[cache_key]


class _BoundedOutputSink:
    """Accumulates guest stdout/stderr bytes up to a fixed cap.

    The WASI ``stdout_custom`` / ``stderr_custom`` callbacks hand every guest
    write to the host; appending unconditionally would let a guest that prints
    in a loop grow host RAM for the whole execution window. Bytes past
    ``limit`` are dropped, and ``getvalue()`` appends a truncation marker so the
    caller can tell output was cut.
    """

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._chunks: list[bytes] = []
        self._size = 0
        self._truncated = False

    def write(self, data: bytes) -> None:
        remaining = self._limit - self._size
        if remaining <= 0:
            self._truncated = True
            return
        if len(data) > remaining:
            data = data[:remaining]
            self._truncated = True
        self._chunks.append(data)
        self._size += len(data)

    def getvalue(self) -> str:
        text = b"".join(self._chunks).decode("utf-8", errors="replace")
        if self._truncated:
            text += f"\n[output truncated: exceeded {self._limit} bytes]"
        return text


def _run_wasm(binary_path: Path, code: str, timeout: int) -> ExecutionResult:
    """Execute *code* in a wasmtime WASI context. Runs in a thread."""
    import wasmtime as _wasm

    stdout_sink = _BoundedOutputSink(_MAX_OUTPUT_BYTES)
    stderr_sink = _BoundedOutputSink(_MAX_OUTPUT_BYTES)
    stdin_path: str | None = None

    try:
        engine, module = _get_engine_and_module(binary_path)

        linker = _wasm.Linker(engine)
        linker.define_wasi()

        wasi = _wasm.WasiConfig()
        wasi.stdout_custom = stdout_sink.write
        wasi.stderr_custom = stderr_sink.write

        # Inject code via a temp stdin file
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(code)
            stdin_path = f.name
        wasi.stdin_file = stdin_path

        store = _wasm.Store(engine)
        store.set_wasi(wasi)
        store.set_epoch_deadline(timeout)
        # Cap the guest's WebAssembly linear memory — one of the two host-RAM
        # vectors for a single execution (captured output, bounded by the
        # sinks above, is the other). Must be set before instantiate(), when
        # the guest memory is created; an over-cap memory.grow then fails
        # inside the guest rather than OOM-killing the Phoenix process.
        store.set_limits(memory_size=_MAX_WASM_MEMORY_BYTES)

        instance = linker.instantiate(store, module)
        exports = instance.exports(store)
        start = exports.get("_start")
        if isinstance(start, _wasm.Func):
            start(store)

        return ExecutionResult(stdout=stdout_sink.getvalue(), stderr=stderr_sink.getvalue())
    except Exception as exc:
        return ExecutionResult(
            stdout=stdout_sink.getvalue(),
            stderr=stderr_sink.getvalue(),
            error=str(exc),
        )
    finally:
        if stdin_path is not None:
            import os

            try:
                os.unlink(stdin_path)
            except OSError:
                pass


class WASMBackend(BaseNoSessionBackend):
    """Local CPython-WASM sandbox backend. Stateless and single-node."""

    def __init__(self) -> None:
        # secret_values stays at the SandboxBackend class default (frozenset()):
        # WASM takes no provider credentials and does not support user_env.
        pass

    def _resolve_binary(self) -> Path:
        from phoenix.server.sandbox._download import ensure_wasm_binary

        return ensure_wasm_binary()

    async def execute(
        self,
        code: str,
        session_key: str,
        timeout: Optional[int] = None,
    ) -> ExecutionResult:
        binary_path = self._resolve_binary()
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            _EXECUTOR,
            _run_wasm,
            binary_path,
            code,
            timeout if timeout is not None else _DEFAULT_TIMEOUT_SECONDS,
        )

    async def close(self) -> None:
        pass


@dataclass(frozen=True)
class WASMBinaryProbe:
    """Outcome of a non-network probe for the CPython WASM binary.

    ``available`` is True when a binary file is resolvable locally without any
    download — either via ``$PHOENIX_WASM_BINARY_PATH`` (when set and the file
    exists) or via the existing on-disk cache. ``detail`` is a human-readable
    explanation suitable for ``SandboxBackendInfo.statusDetail``; it is None
    when the binary is available.
    """

    available: bool
    detail: Optional[str]
    path: Optional[Path]


class WASMAdapter(SandboxAdapter[WASMConfig, NoCredentials, WASMDeployment]):
    backend_type = "WASM"
    display_name = "WebAssembly"
    hosting_type = "local"
    dependency_hints = (
        "Install Phoenix with the `wasm` extra so `wasmtime` is available.",
        (
            "Allow Phoenix to download the CPython WASM binary on first use, "
            "or pre-populate the local WASM cache."
        ),
    )
    config_model = WASMConfig
    credentials_model = NoCredentials
    deployment_config_model = WASMDeployment

    @classmethod
    def probe_dependencies(cls) -> None:
        """Verify ``wasmtime`` is installed; ImportError surfaces NOT_INSTALLED."""
        import wasmtime  # noqa: F401

    def build_backend(
        self,
        config: WASMConfig,
        *,
        credentials: NoCredentials,
        deployment: WASMDeployment,
        user_env: Optional[Mapping[str, str]] = None,
    ) -> SandboxBackend:
        return WASMBackend()

    @staticmethod
    def probe_binary() -> WASMBinaryProbe:
        """Report whether the CPython WASM binary is locally resolvable.

        This is the *capability-probe* path — it MUST NOT touch the network,
        MUST NOT create cache files, and MUST NOT write anywhere. It is called
        from the GraphQL ``sandboxBackends`` resolver to surface accurate
        ``SandboxBackendStatus`` for the WASM provider, layered on top of the
        wasmtime-importable check that ``_SANDBOX_ADAPTERS`` registration
        already provides.

        Outcomes:
        - ``available=True`` — a binary file exists at
          ``$PHOENIX_WASM_BINARY_PATH`` (when the env var is set) or at the
          default location under the Phoenix working directory (when the env
          var is unset).
        - ``available=False`` with detail
          ``"PHOENIX_WASM_BINARY_PATH=<path> is set but the file does not exist."``
          — the env var is set but the file is missing. The execution path
          treats the env var as authoritative and will NOT fall back to lazy
          download in that case, so this is the correct surfaced state.
        - ``available=False`` with the no-local-storage short-form detail —
          Phoenix is running with a postgres database and no
          ``PHOENIX_WORKING_DIR``, so the runtime cannot be saved locally
          and no operator-supplied binary path is set.
        - ``available=False`` with detail
          ``"WASM binary not present locally; will download on first use."``
          — env var unset, working directory writable, and the binary has
          not yet been downloaded. Execution will succeed via lazy download
          on first use, but operators may want to pre-warm the binary to
          avoid a cold-start cost.
        """
        from phoenix.config import _no_local_storage
        from phoenix.server.sandbox._download import (
            no_local_storage_message,
            resolve_wasm_binary_if_present,
        )

        resolved = resolve_wasm_binary_if_present()
        if resolved is not None:
            return WASMBinaryProbe(available=True, detail=None, path=resolved)

        env_path = os.environ.get(_WASM_BINARY_PATH_ENV)
        if env_path:
            return WASMBinaryProbe(
                available=False,
                detail=(f"{_WASM_BINARY_PATH_ENV}={env_path} is set but the file does not exist."),
                path=None,
            )
        if _no_local_storage():
            return WASMBinaryProbe(
                available=False,
                detail=no_local_storage_message(short=True),
                path=None,
            )
        return WASMBinaryProbe(
            available=False,
            detail="WASM binary not present locally; will download on first use.",
            path=None,
        )
