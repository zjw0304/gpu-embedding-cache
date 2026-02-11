cmake_minimum_required(VERSION 3.18)

project(gpu_embedding_cache
    VERSION 0.1.0
    LANGUAGES CXX CUDA
    DESCRIPTION "Two-tier GPU embedding cache with LRU eviction"
)

# ---- C++ / CUDA standards ----
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# H100 (compute capability 9.0)
set(CMAKE_CUDA_ARCHITECTURES 90)

# ---- Find CUDA ----
find_package(CUDAToolkit REQUIRED)

# ---- Shared library: gpu_embedding_cache ----
add_library(gpu_embedding_cache SHARED
    src/embedding_cache.cu
    src/lookup_pipeline.cu
    src/embedding_cache_api.cu
)

target_include_directories(gpu_embedding_cache
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(gpu_embedding_cache
    PUBLIC
        CUDA::cudart
)

set_target_properties(gpu_embedding_cache PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# ---- Benchmark executable ----
add_executable(cache_benchmark
    benchmark/benchmark.cu
)

target_include_directories(cache_benchmark
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/benchmark
)

target_link_libraries(cache_benchmark
    PRIVATE
        gpu_embedding_cache
        CUDA::cudart
)

set_target_properties(cache_benchmark PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# ---- Install targets ----
include(GNUInstallDirs)

install(TARGETS gpu_embedding_cache
    EXPORT gpu_embedding_cache-targets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

install(DIRECTORY include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/gpucache
)

install(EXPORT gpu_embedding_cache-targets
    FILE gpu_embedding_cache-targets.cmake
    NAMESPACE gpucache::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gpu_embedding_cache
)
