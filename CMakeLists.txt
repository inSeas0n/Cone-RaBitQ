cmake_minimum_required(VERSION 3.20)
project(cone_rabitq VERSION 3.0.0 LANGUAGES CXX)

option(CONE_RABITQ_BUILD_TESTS "Build C++20 unit tests" ON)
option(CONE_RABITQ_BUILD_PYTHON "Build nanobind Python extension" OFF)
set(CONE_RABITQ_SIMD_ISA "AUTO" CACHE STRING "Target SIMD ISA: AUTO, AVX512, AVX2, SCALAR")

add_library(cone_rabitq INTERFACE)
add_library(cone_rabitq::cone_rabitq ALIAS cone_rabitq)
target_compile_features(cone_rabitq INTERFACE cxx_std_20)
target_compile_options(cone_rabitq INTERFACE
    $<$<CXX_COMPILER_ID:MSVC>:/fp:precise>
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-ffp-contract=off>
)
target_include_directories(cone_rabitq INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

function(cone_rabitq_apply_simd target_name isa_mode)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /fp:precise)
        if(isa_mode STREQUAL "AVX512")
            target_compile_options(${target_name} PRIVATE /arch:AVX512)
        elseif(isa_mode STREQUAL "AVX2" OR isa_mode STREQUAL "AUTO")
            target_compile_options(${target_name} PRIVATE /arch:AVX2)
        endif()
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
        if(isa_mode STREQUAL "AVX512")
            target_compile_options(${target_name} PRIVATE -mavx512f -mavx512bw -mavx512vl -mavx512vbmi -mgfni -mfma)
        elseif(isa_mode STREQUAL "AVX2" OR isa_mode STREQUAL "AUTO")
            target_compile_options(${target_name} PRIVATE -mavx2 -mfma)
        endif()
    endif()
endfunction()

if(CONE_RABITQ_BUILD_TESTS)
    enable_testing()

    add_executable(test_cone_rabitq_scalar tests/cpp/test_cone_rabitq.cpp)
    target_link_libraries(test_cone_rabitq_scalar PRIVATE cone_rabitq)
    cone_rabitq_apply_simd(test_cone_rabitq_scalar "SCALAR")
    add_test(NAME cpp_scalar COMMAND test_cone_rabitq_scalar)

    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        add_executable(test_cone_rabitq_avx2 tests/cpp/test_cone_rabitq.cpp)
        target_link_libraries(test_cone_rabitq_avx2 PRIVATE cone_rabitq)
        cone_rabitq_apply_simd(test_cone_rabitq_avx2 "AVX2")
        add_test(NAME cpp_avx2 COMMAND test_cone_rabitq_avx2)

        if(CONE_RABITQ_SIMD_ISA STREQUAL "AVX512" OR CONE_RABITQ_SIMD_ISA STREQUAL "AUTO")
            add_executable(test_cone_rabitq_avx512 tests/cpp/test_cone_rabitq.cpp)
            target_link_libraries(test_cone_rabitq_avx512 PRIVATE cone_rabitq)
            cone_rabitq_apply_simd(test_cone_rabitq_avx512 "AVX512")
            add_test(NAME cpp_avx512 COMMAND test_cone_rabitq_avx512)
        endif()
    endif()
endif()

if(CONE_RABITQ_BUILD_PYTHON)
    find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE nanobind_ROOT
        RESULT_VARIABLE _nb_rc
    )
    if(NOT _nb_rc EQUAL 0)
        message(FATAL_ERROR "Failed to locate nanobind CMake dir via ${Python_EXECUTABLE} -m nanobind --cmake_dir")
    endif()
    find_package(nanobind CONFIG REQUIRED)

    nanobind_add_module(_cone_rabitq_ext NB_STATIC python/bindings.cpp)
    target_link_libraries(_cone_rabitq_ext PRIVATE cone_rabitq)
    cone_rabitq_apply_simd(_cone_rabitq_ext "${CONE_RABITQ_SIMD_ISA}")
    install(TARGETS _cone_rabitq_ext LIBRARY DESTINATION cone_rabitq)
endif()
