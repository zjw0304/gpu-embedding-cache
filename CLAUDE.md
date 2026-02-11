# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build Commands

### C++ library and benchmark (CMake)
```bash
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```
Produces `libgpu_embedding_cache.so` and `cache_benchmark` in `build/`.

### PyTorch extension
```bash
cd python
pip install -e .
```
Builds the `gpu_cache_ext` pybind11 module. Requires PyTorch with CUDA support.

### Run benchmark
```bash
cd build
LD_LIBRARY_PATH=. ./cache_benchmark
```
Outputs to stdout and writes `benchmark_results.json`.

### Quick Python smoke test
```bash
python3 -c "
import torch
from gpu_embedding_cache import GPUEmbeddingCache
table = torch.randn(10000, 128)
cache = GPUEmbeddingCache(cpu_table=table, cache_capacity=1000)
result = cache.lookup(torch.randint(0, 10000, (500,), dtype=torch.int64))
print(result.shape, cache.stats)
"
```

## Architecture

This is a two-tier embedding lookup library: full table in CPU pinned memory, LRU-managed subset cached in GPU HBM, with async DMA transfers.

### Three API layers (bottom to top)

1. **`EmbeddingCache<T>`** (`include/embedding_cache.h`, `src/embedding_cache.cu`) — Templated core (`float` / `__half`). Owns the GPU buffer, CPU pinned table pointer, host-side `std::unordered_map<int64_t, int64_t>` for ID→slot, `std::vector<SlotInfo>` for LRU ticks, and a free-slot stack. Methods: `lookup` (partitions hits/misses), `insert` (batch DMA + batch eviction), `gather` (GPU kernel), `find_lru_victims` (`partial_sort`), `evict`.

2. **`lookup_pipeline()`** (`include/lookup_pipeline.h`, `src/lookup_pipeline.cu`) — Orchestrates a full request: calls `EmbeddingCache::lookup` → `insert` for misses → stream sync via CUDA event → `scatter_kernel` to write outputs at correct positions. Accepts an optional `copy_stream` for overlapping DMA with compute.

3. **`EmbeddingCacheHandle`** (`include/embedding_cache_api.h`, `src/embedding_cache_api.cu`) — Type-erased wrapper holding either `EmbeddingCache<float>` or `EmbeddingCache<__half>`. Creates its own dedicated non-blocking copy stream. Factory: `create_embedding_cache(config, cpu_table)`.

### Python binding

`python/torch_binding.cpp` — pybind11 extension wrapping `EmbeddingCacheHandle`. Auto-pins the CPU table if needed. Copies CUDA-resident ID tensors to CPU for the host-side hash map. Uses `c10::cuda::getCurrentCUDAStream` for stream integration.

`python/gpu_embedding_cache.py` — `GPUEmbeddingCache` class providing the user-facing Python API (`lookup`, `prefetch`, `stats`, `size`, `capacity`).

### Key design decisions

- **Host-side hash map**: ID→slot mapping and LRU metadata live on CPU. DMA scheduling is inherently CPU-driven (must determine misses before issuing `cudaMemcpyAsync`), so the miss list is already on the host.
- **Batch eviction**: All victims for one `insert` call are found in a single `partial_sort` (cost: O(n + k log k)). Without batching, per-miss eviction was O(n log n) × misses, which was the primary performance bottleneck.
- **Two GPU kernels**: `gather_kernel` (contiguous output) and `scatter_kernel` (arbitrary output positions). Both use one CUDA block per embedding, `min(dim, 256)` threads.
- **Per-lookup temporaries** use `cudaMallocAsync`/`cudaFreeAsync` (stream-ordered allocation).

### CUDA architecture

Hardcoded to `sm_90` (H100) in both `CMakeLists.txt` and `python/setup.py`. Change `CMAKE_CUDA_ARCHITECTURES` and `--gpu-architecture` in `setup.py` to target other GPUs.

## Namespace

All C++ symbols are in `gpucache::`. Benchmark workload generators are in `gpucache::benchmark::`. The Python package is `gpu_embedding_cache`, the native extension module is `gpu_cache_ext`.
