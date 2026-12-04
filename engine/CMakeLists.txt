cmake_minimum_required(VERSION 3.16)
project(pissm_engine VERSION 3.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Kernels are compiled for the machine that builds them, so a Raspberry Pi gets
# NEON with the dot-product extension and a modern x86 host gets AVX2.
option(PISSM_NATIVE "Tune for the build host's CPU" ON)
option(PISSM_SANITIZE "Build with AddressSanitizer and UBSan" OFF)
option(PISSM_BUILD_TESTS "Build the native tests" ON)

set(PISSM_WARNINGS -Wall -Wextra -Wno-unused-parameter -Wno-psabi)
set(PISSM_OPT -O3 -fno-math-errno -fno-trapping-math)
if(PISSM_NATIVE)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    list(APPEND PISSM_OPT -mcpu=native)
  else()
    list(APPEND PISSM_OPT -march=native)
  endif()
endif()
if(PISSM_SANITIZE)
  set(PISSM_OPT -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined
      -fno-sanitize-recover=undefined)
endif()

find_package(Threads REQUIRED)

add_library(pissm_core OBJECT
  src/core/threadpool.cpp
  src/quant/quantize.cpp
  src/quant/qmatrix.cpp
  src/quant/matmul.cpp
  src/ops/ops.cpp
  src/sampling/sampler.cpp
  src/model/model.cpp
  src/model/session.cpp
  src/model/mamba.cpp
  src/model/llama.cpp
  src/model/forward.cpp
  src/api/selftest.cpp)
target_include_directories(pissm_core PUBLIC include)
target_compile_options(pissm_core PRIVATE ${PISSM_WARNINGS} ${PISSM_OPT})
target_link_libraries(pissm_core PUBLIC Threads::Threads)
if(PISSM_SANITIZE)
  target_link_options(pissm_core PUBLIC -fsanitize=address,undefined)
endif()

add_library(pissm SHARED src/api/c_api.cpp $<TARGET_OBJECTS:pissm_core>)
target_link_libraries(pissm PRIVATE Threads::Threads)
target_include_directories(pissm PUBLIC include)
target_compile_options(pissm PRIVATE ${PISSM_WARNINGS} ${PISSM_OPT})
set_target_properties(pissm PROPERTIES OUTPUT_NAME pissm)

if(PISSM_BUILD_TESTS)
  enable_testing()
  add_executable(dot_kernels_test tests/dot_kernels_test.cpp)
  target_link_libraries(dot_kernels_test PRIVATE pissm_core)
  target_include_directories(dot_kernels_test PRIVATE tests)
  target_compile_options(dot_kernels_test PRIVATE ${PISSM_OPT})
  add_test(NAME dot_kernels COMMAND dot_kernels_test)
endif()
