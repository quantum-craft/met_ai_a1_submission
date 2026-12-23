cmake_minimum_required(VERSION 3.24)
project(fabclash LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(FABCLASH_CUDA "Build the CUDA batch backend (needs the CUDA toolkit)" ON)
option(FABCLASH_PYTHON "Build the Python extension module" ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Deliberately no fast-math anywhere: the correctness arguments in geom.hpp rely on
# IEEE semantics (NaN-free guards, ordered comparisons).
# The flags are given to the C++ compiler only: nvcc does not understand them.
if(MSVC)
  set(FABCLASH_CXX_FLAGS /W3 /EHsc /permissive- /utf-8 /arch:AVX2 /fp:precise)
else()
  # -ffp-contract=off: GCC would otherwise fuse a*b+c into one FMA on the host, and the
  # float32 host reference would no longer match the GPU kernel (built with --fmad=false).
  set(FABCLASH_CXX_FLAGS -Wall -Wextra -march=native -ffp-contract=off)
endif()
add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:${FABCLASH_CXX_FLAGS}>")

add_library(fabclash_core STATIC
  cpp/src/bvh.cpp
  cpp/src/mesh.cpp
  cpp/src/meshquery.cpp
  cpp/src/meshdiag.cpp
  cpp/src/sweep.cpp
  cpp/src/filter.cpp
  cpp/src/tlas.cpp
  cpp/src/parallel.cpp
  cpp/src/scene.cpp)
target_include_directories(fabclash_core PUBLIC cpp/include)

set(FABCLASH_HAS_CUDA OFF)
if(FABCLASH_CUDA AND EXISTS ${CMAKE_SOURCE_DIR}/cpp/src/cuda_backend.cu)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    # Must be decided before the language is enabled: build for the GPU in this machine.
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    add_library(fabclash_cuda STATIC cpp/src/cuda_backend.cu)
    target_include_directories(fabclash_cuda PUBLIC cpp/include)
    # Static CUDA runtime: the Python module then depends only on the GPU driver.
    set_target_properties(fabclash_cuda PROPERTIES CUDA_RUNTIME_LIBRARY Static)
    # No fused multiply-add: the device then computes bit for bit what the host's float32
    # reference computes, which is how the tests check that both run the same algorithm.
    target_compile_options(fabclash_cuda PRIVATE --fmad=false)
    if(MSVC)
      target_compile_options(fabclash_cuda PRIVATE -Xcompiler=/utf-8)
    endif()
    target_link_libraries(fabclash_core PUBLIC fabclash_cuda)
    target_compile_definitions(fabclash_core PUBLIC FABCLASH_HAS_CUDA=1)
    set(FABCLASH_HAS_CUDA ON)
  else()
    message(STATUS "fabclash: CUDA compiler not found, building CPU-only")
  endif()
endif()
message(STATUS "fabclash: CUDA backend = ${FABCLASH_HAS_CUDA}")


if(FABCLASH_PYTHON)
  find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_fabclash cpp/bindings/module.cpp)
  target_link_libraries(_fabclash PRIVATE fabclash_core)
  set_target_properties(_fabclash PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/python/fabclash
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/python/fabclash)
endif()
