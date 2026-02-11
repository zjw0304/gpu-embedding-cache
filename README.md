# GPU Embedding Cache

A two-tier embedding lookup library for GPU inference. The full embedding table resides in CPU pinned memory; a fixed-capacity subset is cached in GPU HBM with LRU eviction and asynchronous CPU-to-GPU DMA via CUDA streams. Provides both a C++/CUDA API and a PyTorch Python binding.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Data Flow](#data-flow)
3. [Project Structure](#project-structure)
4. [Building](#building)
5. [C++ API Reference](#c-api-reference)
6. [Python API Reference](#python-api-reference)
7. [Internal Design](#internal-design)
8. [Benchmark](#benchmark)
9. [Memory Budget Calculator](#memory-budget-calculator)
10. [Limitations and Future Work](#limitations-and-future-work)

---

## Architecture Overview

```
                         ┌───────────────────────────────────┐
   Request:              │         Lookup Pipeline           │
   int64 IDs ──────────► │  1. Hit/miss detection (CPU)      │
   (host array)          │  2. Batch DMA for misses          │
                         │  3. LRU eviction (if needed)      │
                         │  4. Scatter kernel (GPU)          │
                         └──────────┬────────────────────────┘
                                    │
              ┌─────────────────────┼─────────────────────────┐
              │                     │                         │
   ┌──────────▼──────────┐   cudaMemcpyAsync    ┌────────────▼────────────┐
   │  CPU Pinned Memory  │ ═══════════════════►  │     GPU HBM Cache      │
   │  (Full Table)       │  (dedicated stream)   │  (Fixed-slot buffer)   │
   │                     │                       │                        │
   │  num_embeddings     │                       │  cache_capacity slots  │
   │  × embedding_dim    │                       │  × embedding_dim       │
   │  × sizeof(T)        │                       │  × sizeof(T)           │
   │                     │                       │                        │
   │  Page-locked via    │                       │  Hash map (CPU-side):  │
   │  cudaMallocHost     │                       │  ID → slot index       │
   └─────────────────────┘                       │                        │
                                                 │  LRU via monotonic     │
                                                 │  tick counter          │
                                                 └────────────────────────┘
                                                          │
                                                  scatter_kernel
                                                          │
                                                          ▼
                                                 ┌────────────────────┐
                                                 │  Output Buffer     │
                                                 │  (GPU device mem)  │
                                                 │  num_ids × dim     │
                                                 └────────────────────┘
```

**Two tiers:**

| Tier | Storage | Contents | Managed by |
|------|---------|----------|------------|
| CPU  | Pinned (page-locked) host memory | Full embedding table, indexed by integer ID | Caller or cache (auto-allocated) |
| GPU  | Device HBM | Fixed-capacity cache buffer holding a subset of embeddings | LRU eviction policy |

---

## Data Flow

A single `lookup(ids, num_ids, d_output, stream)` call executes the following pipeline:

### Step 1 -- Hit/Miss Detection (CPU)

The host-side `std::unordered_map<int64_t, int64_t>` maps embedding IDs to cache slot indices. Each requested ID is probed in this map:

- **Hit**: ID found. The slot's LRU tick is updated to the current monotonic counter value. The slot index is recorded.
- **Miss**: ID not found. The ID and its position in the request array are recorded for later DMA.

Complexity: $O(n)$ expected, where $n$ is the number of requested IDs.

### Step 2 -- Batch Insertion with LRU Eviction (CPU + DMA)

All missed IDs are collected, deduplicated, and sorted. If there are not enough free slots:

1. **Batch eviction**: The required number of victims is determined as $\max(0, \text{need} - \text{free\_available})$. Victims are found via `std::partial_sort` on the LRU tick values -- an $O(k \log k + n)$ operation to find $k$ victims among $n$ cached entries. Evicted slots are freed, and their ID mappings are removed.

2. **DMA copy**: For each missed ID, `cudaMemcpyAsync` transfers the embedding vector from the CPU pinned table to the assigned GPU cache slot. All copies are enqueued on either a dedicated `copy_stream` or the caller's `stream`.

3. **Metadata update**: The slot's `embedding_id`, `last_access_tick`, and `valid` flag are set. The hash map is updated.

### Step 3 -- Stream Synchronization

If a separate `copy_stream` was used, a CUDA event is recorded on the copy stream and the compute stream waits for it via `cudaStreamWaitEvent`. This allows DMA and compute to overlap in the general case.

### Step 4 -- Scatter Kernel (GPU)

A GPU kernel (`scatter_kernel`) reads each embedding from its cache slot and writes it to the correct position in the output buffer. Each CUDA block handles one embedding, with threads cooperating over the embedding dimension.

Grid configuration: `<<<total_embeddings, min(embedding_dim, 256)>>>`.

---

## Project Structure

```
gpucache/
├── include/
│   ├── cache_types.h             # Core type definitions
│   ├── embedding_cache.h         # EmbeddingCache<T> template class
│   ├── embedding_cache_api.h     # High-level type-erased API
│   └── lookup_pipeline.h         # Pipeline function declarations
├── src/
│   ├── embedding_cache.cu        # Cache implementation + gather kernel
│   ├── lookup_pipeline.cu        # Pipeline orchestration + scatter kernel
│   └── embedding_cache_api.cu    # EmbeddingCacheHandle + factory
├── python/
│   ├── __init__.py               # Package init (exports GPUEmbeddingCache)
│   ├── gpu_embedding_cache.py    # Python wrapper class
│   ├── torch_binding.cpp         # pybind11/PyTorch C++ extension
│   └── setup.py                  # Build config (CUDAExtension)
├── benchmark/
│   ├── workload_gen.h            # Zipfian + uniform workload generators
│   └── benchmark.cu              # Benchmark harness
├── CMakeLists.txt                # CMake build system
└── README.md
```

---

## Building

### Prerequisites

| Requirement | Minimum Version |
|-------------|-----------------|
| CUDA Toolkit | 12.0 |
| C++ compiler | C++17 support (GCC 9+, Clang 10+) |
| CMake | 3.18 |
| PyTorch | 2.0+ (for Python bindings only) |

### Build the C++ library and benchmark

```bash
cd /mnt/data2/gpucache
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

Outputs:
- `libgpu_embedding_cache.so` -- shared library
- `cache_benchmark` -- benchmark executable

The default CUDA architecture is `sm_90` (H100). To target other GPUs, set `CMAKE_CUDA_ARCHITECTURES`:

```bash
cmake .. -DCMAKE_CUDA_ARCHITECTURES="80;90" -DCMAKE_BUILD_TYPE=Release
```

### Build the PyTorch extension

```bash
cd /mnt/data2/gpucache/python
pip install -e .
```

This compiles the C++ extension `gpu_cache_ext` against the installed PyTorch and CUDA toolkit.

---

## C++ API Reference

All types are in the `gpucache` namespace. Header: `embedding_cache_api.h`.

### `EmbeddingCacheConfig`

```cpp
struct EmbeddingCacheConfig {
    int64_t num_embeddings;   // Total rows in the CPU table
    int     embedding_dim;    // Vector dimensionality (default: 128)
    int64_t cache_capacity;   // Number of GPU cache slots
    bool    use_fp16;         // false = FP32, true = FP16
};
```

### `create_embedding_cache`

```cpp
std::unique_ptr<EmbeddingCacheHandle>
create_embedding_cache(const EmbeddingCacheConfig& config,
                       const void* cpu_table = nullptr);
```

Factory function. If `cpu_table` is null, pinned memory is allocated internally and accessible via `cpu_table_ptr()` for the caller to populate. If `cpu_table` is provided, it must point to pinned memory with `num_embeddings * embedding_dim` elements of the appropriate type, and must remain valid for the cache's lifetime.

A dedicated non-blocking CUDA stream is created internally for DMA copies.

### `EmbeddingCacheHandle`

```cpp
class EmbeddingCacheHandle {
public:
    // Main lookup: runs the full hit/miss/DMA/eviction/scatter pipeline.
    void lookup(const int64_t* ids, int num_ids,
                void* d_output, cudaStream_t stream = 0);

    // Warm the cache without producing output.
    void prefetch(const int64_t* ids, int num_ids,
                  cudaStream_t stream = 0);

    CacheStats get_stats() const;
    void reset_stats();

    EmbeddingCacheConfig config() const;
    void* cpu_table_ptr();          // For filling the CPU table
    int64_t size() const;           // Currently cached entries
    int64_t capacity() const;       // Total cache slots
};
```

### `CacheStats`

```cpp
struct CacheStats {
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    uint64_t lookups;

    double hit_rate() const;  // hits / lookups, or 0 if no lookups
    void reset();
};
```

### Usage Example

```cpp
#include "embedding_cache_api.h"

gpucache::EmbeddingCacheConfig config;
config.num_embeddings = 10'000'000;
config.embedding_dim  = 128;
config.cache_capacity = 1'000'000;
config.use_fp16       = false;

auto cache = gpucache::create_embedding_cache(config);

// Populate the CPU table.
float* table = static_cast<float*>(cache->cpu_table_ptr());
for (int64_t i = 0; i < config.num_embeddings; ++i)
    for (int d = 0; d < config.embedding_dim; ++d)
        table[i * config.embedding_dim + d] = /* ... */;

// Allocate output on GPU.
float* d_output;
cudaMalloc(&d_output, 1000 * 128 * sizeof(float));

// Lookup.
int64_t ids[1000] = { /* ... */ };
cudaStream_t stream;
cudaStreamCreate(&stream);
cache->lookup(ids, 1000, d_output, stream);
cudaStreamSynchronize(stream);

// Inspect stats.
auto stats = cache->get_stats();
printf("Hit rate: %.2f%%\n", stats.hit_rate() * 100.0);

// Cleanup is automatic (unique_ptr destructor frees GPU + pinned memory).
```

### Low-Level API

For users needing finer control, the templated `EmbeddingCache<T>` class
(header: `embedding_cache.h`) and the free function `lookup_pipeline` (header:
`lookup_pipeline.h`) are available. These are the building blocks used by
`EmbeddingCacheHandle`.

**`EmbeddingCache<T>`** (T = `float` or `__half`):

| Method | Description |
|--------|-------------|
| `init(config, cpu_table)` | Allocate GPU buffer, slot metadata, free-slot stack. |
| `destroy()` | Free GPU and (optionally) pinned memory. |
| `lookup(ids, n, hit_ids, hit_slots, miss_ids, miss_indices)` | Partition IDs into hits/misses. Updates LRU ticks. |
| `insert(ids, n, stream)` | Batch-insert missed IDs with DMA. Evicts LRU entries if full. |
| `gather(slots, n, output, stream)` | GPU kernel to copy cached embeddings to output. |
| `find_lru_victims(count)` | Return slot indices of the `count` least-recently-used entries. |
| `evict(slot_indices)` | Free specific slots and remove their hash map entries. |
| `get_stats()` / `reset_stats()` | Access/reset hit/miss/eviction counters. |

**`lookup_pipeline`**:

```cpp
void lookup_pipeline(EmbeddingCache<float>& cache,
                     const int64_t* ids, int num_ids,
                     float* d_output,
                     cudaStream_t stream = 0,
                     cudaStream_t copy_stream = 0);
// Also overloaded for __half.
```

Orchestrates the full pipeline: hit detection, insertion with eviction, stream
synchronization, scatter to output. The optional `copy_stream` enables
overlapping DMA with compute.

---

## Python API Reference

Module: `gpu_embedding_cache`. Requires the `gpu_cache_ext` C++ extension.

### `GPUEmbeddingCache`

```python
class GPUEmbeddingCache:
    def __init__(self, cpu_table: torch.Tensor, cache_capacity: int,
                 use_fp16: bool = False):
        """
        Args:
            cpu_table:       2D CPU tensor, shape [num_embeddings, embedding_dim].
                             dtype must match use_fp16 (float32 or float16).
                             Automatically pinned if not already.
            cache_capacity:  Number of embedding slots on GPU.
            use_fp16:        Use FP16 storage.
        """

    def lookup(self, ids: torch.Tensor) -> torch.Tensor:
        """
        Look up embedding IDs.

        Args:
            ids: 1D int64 tensor (CPU or CUDA). If CUDA, copied to CPU
                 internally for host-side hash map lookup.

        Returns:
            2D CUDA tensor, shape [len(ids), embedding_dim],
            dtype float32 or float16 matching the cache config.
        """

    def prefetch(self, ids: torch.Tensor) -> None:
        """Warm the cache with the given IDs without returning embeddings."""

    @property
    def stats(self) -> dict:
        """{'hits': int, 'misses': int, 'evictions': int,
            'lookups': int, 'hit_rate': float}"""

    def reset_stats(self) -> None: ...

    @property
    def size(self) -> int:
        """Number of embeddings currently in the GPU cache."""

    @property
    def capacity(self) -> int:
        """Total cache capacity (slots)."""

    @property
    def embedding_dim(self) -> int: ...
```

### Usage Example

```python
import torch
from gpu_embedding_cache import GPUEmbeddingCache

# Full table on CPU. 10M embeddings, dim=128, FP32.
table = torch.randn(10_000_000, 128, dtype=torch.float32)

# Cache 1M embeddings on GPU.
cache = GPUEmbeddingCache(cpu_table=table, cache_capacity=1_000_000)

# Lookup.
ids = torch.randint(0, 10_000_000, (100_000,), dtype=torch.int64)
embeddings = cache.lookup(ids)   # [100000, 128] on cuda:0

print(cache.stats)
# {'hits': 100000, 'misses': 100000, 'evictions': 0,
#  'lookups': 200000, 'hit_rate': 0.5}

# Repeat: all hits.
cache.reset_stats()
embeddings2 = cache.lookup(ids)
print(cache.stats['hit_rate'])   # 1.0

# FP16 mode.
table16 = table.half()
cache16 = GPUEmbeddingCache(cpu_table=table16, cache_capacity=1_000_000,
                            use_fp16=True)
emb16 = cache16.lookup(ids)      # dtype=torch.float16
```

---

## Internal Design

### Why Host-Side Hash Map?

The ID-to-slot mapping uses `std::unordered_map` on the CPU rather than a GPU
hash table. Rationale:

1. **Avoids kernel launch overhead** for the hash lookup itself, which matters
   when request sizes are small.
2. **Simplifies LRU tracking** -- the monotonic tick counter and slot metadata
   are plain host-side arrays, trivially updated.
3. **DMA scheduling is inherently CPU-driven** -- the CPU must decide _which_
   embeddings to copy before issuing `cudaMemcpyAsync`, so the miss list is
   already computed on the host.

The tradeoff: the hash map lookup is sequential on the CPU. For 100K IDs this
takes ~1-2 ms on a modern CPU, which is small relative to the DMA and kernel
costs at typical miss rates.

### LRU Eviction

Each cache slot carries a `last_access_tick` (uint64). A global monotonic
counter is incremented on every `lookup` or `insert` call. On eviction, the
$k$ slots with the smallest ticks are found via `std::partial_sort`, which is
$O(n + k \log k)$ where $n$ = number of cached entries.

Eviction is **batched**: all required victims for a single `insert` call are
found in one `partial_sort`, avoiding the per-miss $O(n \log n)$ cost that
would occur with individual evictions.

### CUDA Kernels

Two kernels are used:

1. **`gather_kernel`** (`embedding_cache.cu`): reads embeddings from cache
   slots to a contiguous output buffer. Used by `EmbeddingCache::gather()`.

2. **`scatter_kernel`** (`lookup_pipeline.cu`): reads embeddings from cache
   slots and writes them to _arbitrary_ positions in the output buffer
   (mapping each slot to its original request index). Used by the lookup
   pipeline to produce correctly-ordered output.

Both kernels use one CUDA block per embedding, with `min(embedding_dim, 256)`
threads per block. Each thread handles one or more elements via strided loop.

### Memory Allocation Strategy

| Allocation | API | Lifetime |
|------------|-----|----------|
| GPU cache buffer | `cudaMalloc` | Cache lifetime |
| CPU pinned table (owned) | `cudaMallocHost` | Cache lifetime |
| Per-lookup slot/position arrays | `cudaMallocAsync` / `cudaFreeAsync` | Single lookup call |

The per-lookup temporary arrays (slot indices and output positions uploaded to
GPU for the scatter kernel) use stream-ordered allocation
(`cudaMallocAsync`/`cudaFreeAsync`) for reduced overhead.

### Template Instantiation

`EmbeddingCache<T>` is explicitly instantiated for `T = float` and
`T = __half` in `embedding_cache.cu`. The high-level `EmbeddingCacheHandle`
holds exactly one of the two instantiations, selected at runtime based on
`use_fp16`.

---

## Benchmark

### Running

```bash
cd /mnt/data2/gpucache/build
LD_LIBRARY_PATH=. ./cache_benchmark
```

Results are printed to stdout and saved to `benchmark_results.json`.

### Workload Generator

The benchmark uses a Zipfian distribution to model realistic embedding access
patterns:

$$P(\text{rank } k) \propto \frac{1}{k^s}$$

where $s$ is the skew parameter:
- $s = 0.5$: low locality (mild skew, near-uniform)
- $s = 1.0$: moderate locality (standard Zipf's law)
- $s = 1.5$: high locality (heavy concentration on popular items)

A random permutation is applied to ranks so that popular IDs are spread across
the ID space rather than clustered at low indices.

The CDF is precomputed for the top 100K ranks. For virtual tables larger than
100K, tail probability mass is estimated via integral approximation, and tail
samples are drawn uniformly from the remaining ID range.

### Benchmark Matrix

| Parameter | Values |
|-----------|--------|
| Zipf skew ($s$) | 0.5, 1.0, 1.5 |
| Cache capacity | 100K, 500K, 1M slots |
| Data type | FP32, FP16 |
| Request size | 100,000 IDs per request |
| Embedding dim | 128 |
| Phases | 3 cold-start, 10 warm-up, 20 measured requests |

### Results (NVIDIA H100 NVL, 96GB HBM, CUDA 12.6)

```
═══════════════════════════════════════════════════════════════════════════════════════════════════
 Workload            DType  Cache Slots  Hit Rate   P50 (ms)   P90 (ms)   P99 (ms)  Mean (ms)  QPS
───────────────────────────────────────────────────────────────────────────────────────────────────
 zipf_s0.5           FP32       100,000    52.0%     239.90     241.66     244.92     239.09     4.2
 zipf_s0.5           FP32       500,000    59.4%     217.53     220.10     220.60     216.40     4.6
 zipf_s0.5           FP32     1,000,000    69.6%     180.79     206.58     211.99     179.93     5.6
 zipf_s1.0           FP32       100,000    75.2%      85.15      85.76      85.80      85.17    11.7
 zipf_s1.0           FP32       500,000    83.6%      76.16      79.55      81.08      69.94    14.3
 zipf_s1.0           FP32     1,000,000    84.4%      48.89      53.98      54.93      48.61    20.5
 zipf_s1.5           FP32       100,000    99.3%       3.00       3.18       3.18       3.02   321.9
 zipf_s1.5           FP32       500,000    99.3%       3.02       3.17       3.21       3.02   322.5
 zipf_s1.5           FP32     1,000,000    99.3%       3.01       3.18       3.19       3.02   321.7
 zipf_s0.5           FP16       100,000    52.0%     213.49     214.10     214.33     213.50     4.7
 zipf_s0.5           FP16       500,000    59.4%     212.88     216.05     217.28     212.46     4.7
 zipf_s0.5           FP16     1,000,000    69.6%     177.51     205.92     208.24     173.90     5.7
 zipf_s1.0           FP16       100,000    75.2%      82.18      82.78      82.90      82.21    12.1
 zipf_s1.0           FP16       500,000    83.6%      73.82      76.73      77.65      67.30    14.8
 zipf_s1.0           FP16     1,000,000    84.4%      46.21      50.94      52.01      45.86    21.8
 zipf_s1.5           FP16       100,000    99.3%       2.97       3.13       3.95       3.03   321.5
 zipf_s1.5           FP16       500,000    99.3%       2.99       3.16       3.16       3.00   324.7
 zipf_s1.5           FP16     1,000,000    99.3%       3.00       3.16       3.18       3.02   322.5
═══════════════════════════════════════════════════════════════════════════════════════════════════
```

### Analysis

**1. Access locality dominates performance.**

| Zipf $s$ | Hit Rate Range | P50 Latency Range | QPS Range |
|----------|----------------|-------------------|-----------|
| 0.5 | 52--70% | 178--240 ms | 4.2--5.7 |
| 1.0 | 75--84% | 46--85 ms | 11.7--21.8 |
| 1.5 | 99.3% | 2.97--3.02 ms | 321--325 |

The cache is most effective when the access distribution is concentrated.
At $s = 1.5$ (typical of production recommendation systems), even a 100K-slot
cache achieves 99.3% hit rate.

**2. Cache size impact is strongest at moderate locality.**

At $s = 1.0$, scaling from 100K to 1M slots improves P50 latency from 85 ms to
49 ms (1.7x) and QPS from 12 to 21 (1.8x). At $s = 1.5$ the working set
already fits in the smallest cache, so larger caches provide no benefit.
At $s = 0.5$ the working set is too large for any tested cache size, so
benefits are modest.

**3. FP16 provides 3--6% latency reduction.**

FP16 halves the DMA volume per embedding (256 bytes vs 512 bytes). The benefit
is most visible at high miss rates where DMA cost dominates total latency.
At 99% hit rate (s=1.5), FP16 and FP32 are equivalent because the bottleneck
shifts to the hash map lookup and scatter kernel.

**4. Cold start is 3--4x slower than steady state.**

First-request latency at $s = 1.5$: 9.6 ms (cold) vs 3.0 ms (warm). The
cache starts empty, so the first request is all misses. Use `prefetch()` to
warm the cache if cold-start latency matters.

**5. DMA is the bottleneck at low hit rates.**

At 52% hit rate, ~48K misses per 100K-ID request. Each miss transfers one
embedding: 48K × 512 bytes = 24.6 MB per request. On PCIe Gen5 (~64 GB/s
theoretical), this is ~0.38 ms for pure DMA -- but the per-embedding
`cudaMemcpyAsync` calls incur overhead that dominates.

---

## Memory Budget Calculator

GPU cache memory:

$$\text{GPU bytes} = \text{cache\_capacity} \times \text{embedding\_dim} \times \text{sizeof(T)}$$

CPU pinned memory (full table):

$$\text{CPU bytes} = \text{num\_embeddings} \times \text{embedding\_dim} \times \text{sizeof(T)}$$

Host metadata (approximate):

$$\text{metadata bytes} \approx \text{cache\_capacity} \times 48 \text{ bytes}$$

(SlotInfo: 17 bytes + hash map entry: ~30 bytes amortized + free-slot stack: ~8 bytes)

**Example for 200GB FP32 table (dim=128, 400M embeddings) with 10M-slot cache:**

| Component | Size |
|-----------|------|
| CPU pinned table | $400\text{M} \times 128 \times 4 = 200$ GB |
| GPU cache buffer | $10\text{M} \times 128 \times 4 = 4.88$ GB |
| Host metadata | $10\text{M} \times 48 \approx 0.46$ GB |
| **Total GPU** | **~4.9 GB** |
| **Total CPU** | **~200.5 GB** |

---

## Limitations and Future Work

| Area | Current State | Possible Improvement |
|------|---------------|---------------------|
| Thread safety | Not thread-safe | Add mutex or per-thread caches |
| Multi-GPU | Single GPU | Partition cache across devices |
| DMA batching | Per-embedding `cudaMemcpyAsync` | Consolidate into contiguous staging buffer + single large DMA |
| LRU eviction | `partial_sort` on host | Approximate LRU via clock/FIFO or GPU-side eviction |
| Hash map | `std::unordered_map` | Swiss table, `robin_map`, or GPU hash table |
| Deduplication | Sort + unique on miss list | Hash set for O(1) dedup |
| Prefetch overlap | Caller-driven prefetch | Background prefetch thread with lookahead |
