# SPDX-License-Identifier: Apache-2.0
include(ExternalProject)

set(MOONEP_ROOT "${CMAKE_CURRENT_LIST_DIR}/..")
set(MOONEP_SHMEM_DIR "${MOONEP_ROOT}/../third_party/shmem/install/shmem")
set(MOONEP_DEVICE_BUILD "${CMAKE_CURRENT_BINARY_DIR}/moonep-device")
set(MOONEP_DEVICE_LIB "${MOONEP_DEVICE_BUILD}/lib/libascend_moonep_kernels.so")
if(SOC_VERSION MATCHES "^ascend950")
  set(MOONEP_ARCH a5)
else()
  set(MOONEP_ARCH a2)
endif()
if(NOT EXISTS "${MOONEP_SHMEM_DIR}/lib/libshmem.so")
  message(FATAL_ERROR "Build MoonEP SHMEM before configuring with csrc/moonep/build_shmem.sh ${SOC_VERSION}")
endif()

if(NOT MOONEP_ARCH STREQUAL "a5")
  ExternalProject_Add(moonep_device
    SOURCE_DIR "${MOONEP_ROOT}"
    BINARY_DIR "${MOONEP_DEVICE_BUILD}"
    CMAKE_ARGS "-DASCEND_HOME_PATH=${ASCEND_HOME_PATH}" "-DASCEND_MOONEP_BISHENG_ARCH=${MOONEP_ARCH}"
    BUILD_ALWAYS TRUE
    BUILD_BYPRODUCTS "${MOONEP_DEVICE_LIB}"
    INSTALL_COMMAND ""
  )

endif()

pybind11_add_module(vllm_moonep_C NO_EXTRAS
  "${MOONEP_ROOT}/../aclnn_torch_adapter/NPUBridge.cpp"
  "${MOONEP_ROOT}/../aclnn_torch_adapter/NPUStorageImpl.cpp"
  "${MOONEP_ROOT}/csrc/acl_shared_buffer.cpp"
  "${MOONEP_ROOT}/csrc/aclnn_torch.cpp"
  "${MOONEP_ROOT}/csrc/launcher.cpp"
  "${MOONEP_ROOT}/csrc/ops/moonep_combine_weighted.cpp"
  "${MOONEP_ROOT}/csrc/ops/moonep_combine_udma_weighted.cpp"
  "${MOONEP_ROOT}/csrc/ops/moonep_dispatch.cpp"
  "${MOONEP_ROOT}/csrc/ops/planning.cpp"
  "${MOONEP_ROOT}/csrc/ops/prefetch.cpp"
  "${MOONEP_ROOT}/csrc/pybind.cpp"
  "${MOONEP_ROOT}/csrc/shmem_instance.cpp"
  "${MOONEP_ROOT}/csrc/torch_classes.cpp"
)
add_dependencies(vllm_ascend_C vllm_moonep_C)
set_target_properties(vllm_moonep_C PROPERTIES OUTPUT_NAME _C INSTALL_RPATH "$ORIGIN/lib:$ORIGIN/../_cann_ops_custom/vendors/custom_transformer/op_api/lib")
target_compile_definitions(vllm_moonep_C PRIVATE TORCH_EXTENSION_NAME=_C)
if(MOONEP_ARCH STREQUAL "a5")
  target_compile_definitions(vllm_moonep_C PRIVATE VLLM_MOONEP_ACLNN)
endif()
target_include_directories(vllm_moonep_C PRIVATE
  "${MOONEP_ROOT}" "${MOONEP_ROOT}/include" "${MOONEP_ROOT}/csrc"
  "${MOONEP_SHMEM_DIR}/include" "${MOONEP_SHMEM_DIR}/src"
  "${TORCH_NPU_PATH}/.." "${ASCEND_HOME_PATH}/include"
  "${ASCEND_HOME_PATH}/aarch64-linux/pkg_inc/runtime"
  "${ASCEND_HOME_PATH}/x86_64-linux/pkg_inc/runtime"
)
target_link_directories(vllm_moonep_C PRIVATE
  ${TORCH_LIBRARY_DIRS} "${TORCH_NPU_PATH}/lib" "${ASCEND_HOME_PATH}/lib64")
get_filename_component(MOONEP_TORCH_LIBRARY_DIR "${TORCH_LIBRARY}" DIRECTORY)
find_library(MOONEP_TORCH_PYTHON torch_python HINTS "${MOONEP_TORCH_LIBRARY_DIR}" REQUIRED)

target_link_libraries(vllm_moonep_C PRIVATE
  ${TORCH_LIBRARIES} "${MOONEP_TORCH_PYTHON}" torch_npu ascendcl runtime opapi dl
  "${MOONEP_SHMEM_DIR}/lib/libshmem.so")
if(TARGET moonep_device)
  target_link_libraries(vllm_moonep_C PRIVATE "${MOONEP_DEVICE_LIB}")
  add_dependencies(vllm_moonep_C moonep_device)
endif()
set(MOONEP_INSTALL_DIR "${VLLM_ASCEND_INSTALL_PATH}/moonep")
install(TARGETS vllm_moonep_C DESTINATION "${MOONEP_INSTALL_DIR}" COMPONENT moonep)
if(TARGET moonep_device)
  install(FILES "${MOONEP_DEVICE_LIB}" DESTINATION "${MOONEP_INSTALL_DIR}/lib" COMPONENT moonep)
endif()
install(DIRECTORY "${MOONEP_SHMEM_DIR}/lib/" DESTINATION "${MOONEP_INSTALL_DIR}/lib" COMPONENT moonep
  FILES_MATCHING PATTERN "*.so" PATTERN "*.so.*")
