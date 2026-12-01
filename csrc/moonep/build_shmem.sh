#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

RUNTIME_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "${RUNTIME_DIR}/../.." && pwd)
SUBMODULE=csrc/third_party/shmem
SHMEM_DIR="${ROOT_DIR}/${SUBMODULE}"
PATCH="${RUNTIME_DIR}/patches/hide-internal-device-getter.patch"

if [[ ! -f "${SHMEM_DIR}/scripts/build.sh" ]]; then
    git -C "${ROOT_DIR}" submodule update --init -- "${SUBMODULE}"
fi
if git -C "${SHMEM_DIR}" apply --check "${PATCH}" 2>/dev/null; then
    git -C "${SHMEM_DIR}" apply "${PATCH}"
else
    git -C "${SHMEM_DIR}" apply --reverse --check "${PATCH}"
fi

args=()
if [[ "${1:-}" == ascend950* ]]; then
    args=(-soc_type Ascend950)
fi
cd "${SHMEM_DIR}"
bash scripts/build.sh "${args[@]}"
test -s install/shmem/lib/libshmem.so
