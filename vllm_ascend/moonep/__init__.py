"""
MoonEP expert-parallel communication runtime for Ascend950 (A5).

Two usage paths share this package:

1. **Call-chain ops** (C++ extension ``_C``): ``ShmemInstance`` + the
   ``Dispatch`` / ``Combine`` torch custom classes
   (ascend_deepep style). Business parameters (hidden/topk/expert shapes) are
   passed on every ``compute`` call.

2. **Buffer API**: ``Buffer`` allocates VMM-backed communication buffers
   and workspaces. ``ShmemRuntime`` registers them collectively before
   dispatch, prefetch, or combine can access peer memory.

Both paths share the patched SHMEM runtime packaged with MoonEP. Independent
``libshmem.so`` instances have separate PE state and symmetric heaps.
"""

import ctypes
import os
from pathlib import Path

_PKG_DIR = Path(__file__).resolve().parent


def _load_package_shmem_libs():
    """Load the SHMEM runtime built and packaged with the native extension."""
    from .runtime_audit import audit_loaded_shmem_library

    lib_dir = _PKG_DIR / "lib"
    loaded = audit_loaded_shmem_library(allow_unloaded=True)
    if loaded is not None:
        bundled = lib_dir / "libshmem.so"
        if not bundled.exists() or not bundled.samefile(str(loaded["realpath"])):
            raise ImportError(
                f"Another SHMEM runtime is already loaded at {loaded['realpath']}. "
                "Start a fresh process with the SHMEM libraries packaged with vllm-ascend."
            )

    required_libs = [
        "libshmem_utils.so",
        "aclshmem_bootstrap_config_store.so",
        "libshmem.so",
    ]
    optional_libs = [
        "aclshmem_bootstrap_uid.so",
    ]
    mode = getattr(os, "RTLD_NOW", 0) | getattr(ctypes, "RTLD_GLOBAL", 0)
    for lib_name in required_libs + optional_libs:
        lib_path = lib_dir / lib_name
        if not lib_path.exists():
            if lib_name in required_libs:
                raise ImportError(f"required SHMEM shared library not found: {lib_path}")
            continue
        try:
            ctypes.CDLL(str(lib_path), mode=mode)
        except OSError as exc:
            raise ImportError(f"failed to load SHMEM shared library {lib_path}: {exc}") from exc


def _has_cpp_extension() -> bool:
    """True when the C++ ``_C`` extension has been built into the package."""
    return any(_PKG_DIR.glob("_C*.so")) or any(_PKG_DIR.glob("_C*.pyd"))


if _has_cpp_extension():
    from vllm_ascend.utils import bootstrap_custom_op_env

    bootstrap_custom_op_env()
    _load_package_shmem_libs()
    # 先加载 torch/torch_npu：_C.so 的 RUNPATH 不含 torch 包 lib 目录，
    # 需在 _C 链接前让 libc10/libtorch_cpu/libtorch_npu 已可用（否则裸
    # ``import vllm_ascend.moonep`` 报 "libtorch_npu.so: cannot open shared object"）。
    import torch  # noqa: F401,E402
    import torch_npu  # noqa: F401,E402

    from . import _C as _C  # noqa: F401,E402

    ShmemInstance = torch.classes.AscendMoonEP.ShmemInstance
    PrefetchWeight = torch.classes.AscendMoonEP.PrefetchWeight
else:
    # Keep native exports discoverable when the extension is absent.
    _C = None
    ShmemInstance = None
    PrefetchWeight = None


def _load_buffer_api():
    """Import the MoonEP-style Buffer API modules on first access.

    The import is deferred so that C++-ops-only users (who may not have the
    ``shmem`` Python package / ``torch_npu`` installed) can import this package
    without pulling in the buffer API stack.
    """
    from .shmem_runtime import ShmemRuntime, runtime_library_info
    from .planning import MoonEPCommPlan
    from .api import Buffer

    return {
        "Buffer": Buffer,
        "MoonEPCommPlan": MoonEPCommPlan,
        "ShmemRuntime": ShmemRuntime,
        "runtime_library_info": runtime_library_info,
    }


_BUFFER_API_NAMES = frozenset({
    "Buffer", "MoonEPCommPlan", "ShmemRuntime", "runtime_library_info"
})
_BUF_API_CACHE = None


def __getattr__(name):
    if name in _BUFFER_API_NAMES:
        global _BUF_API_CACHE
        if _BUF_API_CACHE is None:
            _BUF_API_CACHE = _load_buffer_api()
        return _BUF_API_CACHE[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

from .launchers import launch_prefetch

__all__ = [
    "ShmemInstance",
    "Buffer",
    "MoonEPCommPlan",
    "ShmemRuntime",
    "runtime_library_info",
    "PrefetchWeight",
    "launch_prefetch",
]
