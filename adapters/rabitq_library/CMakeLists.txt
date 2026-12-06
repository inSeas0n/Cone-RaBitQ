cmake_minimum_required(VERSION 3.20)
project(cone_rabitq_rabitqlib_adapter LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(RABITQ_LIB_DIR "${CMAKE_CURRENT_LIST_DIR}/../../third_party/RaBitQ-Library"
    CACHE PATH "Path to VectorDB-NTU/RaBitQ-Library checkout")
set(RABITQ_BUILD_DIR "$ENV{HOME}/.cache/cone-rabitq/rabitqlib_build"
    CACHE PATH "Path to compiled RaBitQ-Library build directory")

find_package(OpenMP REQUIRED COMPONENTS CXX)

add_executable(bench_ivf_rabitq bench_ivf_rabitq.cpp)
target_include_directories(bench_ivf_rabitq PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../include"
    "${RABITQ_LIB_DIR}/include"
    "${RABITQ_LIB_DIR}/include/rabitqlib/third"
)
target_compile_options(bench_ivf_rabitq PRIVATE -O3 -march=native -ffp-contract=off -Wall -Wextra)
target_link_libraries(bench_ivf_rabitq PRIVATE
    "${RABITQ_BUILD_DIR}/librabitq_fastscan.a"
    "${RABITQ_BUILD_DIR}/librabitq_core.a"
    OpenMP::OpenMP_CXX
)
