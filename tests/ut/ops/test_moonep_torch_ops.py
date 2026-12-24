# SPDX-License-Identifier: Apache-2.0
import subprocess
import sys
import textwrap
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def native_ops():
    from vllm_ascend.distributed.moonep import _C

    if _C is None:
        pytest.skip("requires the compiled A5 MoonEP extension")
    return torch.ops._C_ascend


def test_vmm_registration_and_release(native_ops, monkeypatch):
    from vllm_ascend.distributed.moonep import buffer_c

    monkeypatch.setattr(buffer_c, "_VMM_REGISTRY", [])
    monkeypatch.setattr(buffer_c, "_SHMEM_BACKING_LOCKED", False)
    monkeypatch.setattr(buffer_c, "acl_vmm_granularity", lambda device: 4096)
    fabric = bytes(range(64))
    allocate = Mock(return_value=(8192, 123, 0, 4096, fabric))
    release = Mock()
    monkeypatch.setattr(buffer_c, "acl_vmm_alloc_source", allocate)
    monkeypatch.setattr(buffer_c, "acl_vmm_free_source", release)
    view = torch.empty(3, 4, dtype=torch.bfloat16)
    monkeypatch.setattr(buffer_c, "create_sym_tensor_from_ptr", Mock(return_value=view))

    tensor = buffer_c.create_vmm_physical([3, 4], torch.bfloat16, 1)
    assert tensor is view
    allocate.assert_called_once_with(4096, 1)
    assert buffer_c.symmetric_descriptors() == ((8192, 4096, 123, fabric),)

    monkeypatch.setattr(buffer_c, "_SHMEM_BACKING_LOCKED", True)
    with pytest.raises(RuntimeError, match="before a successful collective shmem finalize"):
        tensor._vmm_allocation.destroy()
    release.assert_not_called()
    monkeypatch.setattr(buffer_c, "_SHMEM_BACKING_LOCKED", False)
    tensor._vmm_allocation.destroy()
    tensor._vmm_allocation.destroy()
    release.assert_called_once_with(8192, 123)
    assert buffer_c.symmetric_descriptors() == ()


@pytest.mark.parametrize("ip_port", [None, "tcp://127.0.0.1:12345"])
@pytest.mark.parametrize("overlap", [False, True])
def test_shmem_bootstrap_protects_registered_buffers(native_ops, monkeypatch, ip_port, overlap):
    from vllm_ascend.distributed.moonep import buffer_c
    from vllm_ascend.distributed.moonep._common import ACLSHMEM_DATA_OP_MTE, ACLSHMEM_DATA_OP_UDMA

    monkeypatch.setattr(buffer_c, "_SHMEM_BACKING_LOCKED", False)
    uid = b"binary\x00uid" if ip_port is None else None
    bootstrap = ip_port if ip_port is not None else uid
    entry = "acl_shmem_init_with_buffers_ip_port" if ip_port is not None else "acl_shmem_init_with_buffers"
    descriptors = [(8192, 4096, 123, bytes(64))]
    engines = ACLSHMEM_DATA_OP_MTE | ACLSHMEM_DATA_OP_UDMA
    status = 1

    def initialize(*args, prefetch_overlap):
        assert buffer_c._SHMEM_BACKING_LOCKED
        assert args == (0, 2, 0, engines, bootstrap, descriptors, 0, True, 2)
        assert prefetch_overlap is overlap
        return status

    monkeypatch.setattr(buffer_c, entry, initialize)

    def register():
        buffer_c.shmem_init_with_buffer(
            descriptors,
            0,
            2,
            uid_bytes=uid,
            ip_port=ip_port,
            device_id=0,
            data_op_engine_type=engines,
            enable_udma=True,
            qp_count=2,
            prefetch_overlap=overlap,
        )

    with pytest.raises(RuntimeError, match="failed with 1"):
        register()
    assert not buffer_c._SHMEM_BACKING_LOCKED
    status = 0
    register()
    assert buffer_c._SHMEM_BACKING_LOCKED
    monkeypatch.setattr(buffer_c, "acl_shmem_finalize", lambda: 0)
    assert buffer_c.shmem_finalize() == 0
    assert not buffer_c._SHMEM_BACKING_LOCKED


def test_shmem_keeps_cpp_symbols_private(native_ops):
    from vllm_ascend.distributed.moonep.runtime_audit import audit_loaded_shmem_library

    library = audit_loaded_shmem_library()["realpath"]
    symbols = subprocess.check_output(["nm", "-D", "--defined-only", "--format=posix", library], text=True)
    exports = {line.split()[0] for line in symbols.splitlines()}
    assert {"aclshmemx_init_attr_with_buffers", "aclshmem_finalize"} <= exports
    # Both SHMEM and MemFabric instantiate std::vector for incompatible hybm_exchange_info types.
    assert not {name for name in exports if name.startswith("_Z")}


def test_public_extension_registers_moonep_without_shmem(native_ops):
    # Test import order in a fresh interpreter. The parent has already loaded MoonEP.
    script = textwrap.dedent("""
        import sys
        from pathlib import Path

        import torch
        import torch_npu
        from vllm_ascend.utils import bootstrap_custom_op_env

        def shmem_paths():
            return {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                    if "/libshmem.so" in line}

        bootstrap_custom_op_env()
        before = shmem_paths()
        from vllm_ascend import vllm_ascend_C

        for op in ("planning", "dispatch", "dispatch.mxfp8", "prefetch", "combine_publish",
                   "combine_weighted", "gmm2_out"):
            assert torch._C._dispatch_has_kernel_for_dispatch_key("_C_ascend::moonep_" + op, "PrivateUse1"), op
        assert "vllm_ascend.distributed.moonep._C" not in sys.modules
        assert shmem_paths() == before
        assert not hasattr(torch.ops._moonep_runtime, "communication_state")

        from vllm_ascend.distributed import moonep
        assert moonep.ShmemRuntime is not None
        assert len(shmem_paths()) == 1
        try:
            torch.ops._moonep_runtime.communication_state()
        except RuntimeError as exc:
            assert "Initialize MoonEP SHMEM" in str(exc), str(exc)
        else:
            raise AssertionError("A fresh process unexpectedly has an initialized SHMEM group")
    """)
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize(
    ("name", "written"),
    [
        (
            "moonep_planning",
            {
                "dst",
                "cu_seqlens",
                "experts_to_copy",
                "local_workspace",
                "local_counts",
            },
        ),
        ("moonep_dispatch", {"hidden_buf", "weights_buf"}),
        ("moonep_dispatch.mxfp8", {"output", "output_scales", "hidden_buf", "weights_buf"}),
        ("moonep_prefetch", {"slots"}),
        ("moonep_combine_weighted", {"output"}),
        ("moonep_gmm2_out", {"out"}),
        ("moonep_combine_publish", {"destination"}),
    ],
)
def test_native_registration(native_ops, name, written):
    packet, _, overload = name.partition(".")
    op = getattr(getattr(native_ops, packet), overload or "default")
    assert op.has_kernel_for_dispatch_key(torch._C.DispatchKey.PrivateUse1)
    assert {arg.name for arg in op._schema.arguments if arg.alias_info and arg.alias_info.is_write} == written
