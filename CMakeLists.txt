cmake_minimum_required(VERSION 3.20)
project(fast_tensor_loader VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(FTL_WITH_CUDA "Enable cudaHostRegister pinned-memory support" OFF)
option(FTL_BUILD_TESTS "Build unit tests" ON)
option(FTL_BUILD_FUZZ "Build libFuzzer target (clang only)" OFF)
set(FTL_SANITIZE "" CACHE STRING "Comma-separated sanitizers, e.g. address,undefined")

if(FTL_SANITIZE)
  add_compile_options(-fsanitize=${FTL_SANITIZE} -fno-omit-frame-pointer -fno-sanitize-recover=all)
  add_link_options(-fsanitize=${FTL_SANITIZE})
endif()

find_package(Threads REQUIRED)

function(ftl_warnings target)
  target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Werror)
endfunction()

add_library(ftl STATIC
  src/checksum.cpp
  src/format.cpp
  src/mapped_file.cpp
  src/prefetch.cpp
  src/reader.cpp
  src/writer.cpp)
target_include_directories(ftl PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ftl PUBLIC Threads::Threads)
ftl_warnings(ftl)

if(FTL_WITH_CUDA)
  find_package(CUDAToolkit REQUIRED)
  target_sources(ftl PRIVATE src/cuda_pin.cpp)
  target_compile_definitions(ftl PUBLIC FTL_WITH_CUDA=1)
  target_link_libraries(ftl PUBLIC CUDA::cudart)
endif()

add_executable(ftl_cli tools/ftl_cli.cpp)
set_target_properties(ftl_cli PROPERTIES OUTPUT_NAME ftl)
target_link_libraries(ftl_cli PRIVATE ftl)
ftl_warnings(ftl_cli)

if(FTL_BUILD_TESTS)
  enable_testing()
  add_executable(ftl_tests tests/test_main.cpp tests/test_ftl.cpp)
  target_link_libraries(ftl_tests PRIVATE ftl)
  target_include_directories(ftl_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  ftl_warnings(ftl_tests)
  add_test(NAME unit COMMAND ftl_tests)

  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_FOUND)
    execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy"
                    RESULT_VARIABLE FTL_NUMPY_RC OUTPUT_QUIET ERROR_QUIET)
    if(FTL_NUMPY_RC EQUAL 0)
      add_test(NAME python_interop
               COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_python.py
                       $<TARGET_FILE:ftl_cli> ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    else()
      message(STATUS "numpy not found: skipping python_interop test")
    endif()
  endif()
endif()

if(FTL_BUILD_FUZZ)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR "FTL_BUILD_FUZZ requires clang (libFuzzer)")
  endif()
  add_executable(ftl_fuzz fuzz/fuzz_reader.cpp)
  target_link_libraries(ftl_fuzz PRIVATE ftl)
  target_compile_options(ftl_fuzz PRIVATE -fsanitize=fuzzer)
  target_link_options(ftl_fuzz PRIVATE -fsanitize=fuzzer)
  ftl_warnings(ftl_fuzz)
endif()
