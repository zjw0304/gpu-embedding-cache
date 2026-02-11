#pragma once

#include "embedding_cache.h"
#include <cuda_runtime.h>

namespace gpucache {

/// Orchestrates a full embedding lookup through the cache:
///   1. Detect hits/misses via the host-side hash map.
///   2. Batch-copy missing embeddings from CPU pinned memory to GPU cache.
///   3. Insert newly cached entries (with LRU eviction if needed).
///   4. Gather all results (hits + new insertions) into a contiguous output buffer.
///
/// @tparam T  Embedding element type (float or __half).
/// @param cache       The embedding cache instance.
/// @param ids         Host array of embedding IDs to look up (num_ids elements).
/// @param num_ids     Number of IDs in the batch.
/// @param d_output    Device pointer to output buffer, sized num_ids * embedding_dim.
/// @param stream      CUDA stream for async operations (default stream if 0).
/// @param copy_stream Secondary CUDA stream for overlapping DMA copies (optional).
///                    If 0, uses `stream` for copies as well.
void lookup_pipeline(EmbeddingCache<float>& cache,
                     const int64_t* ids, int num_ids,
                     float* d_output,
                     cudaStream_t stream = 0,
                     cudaStream_t copy_stream = 0);

void lookup_pipeline(EmbeddingCache<__half>& cache,
                     const int64_t* ids, int num_ids,
                     __half* d_output,
                     cudaStream_t stream = 0,
                     cudaStream_t copy_stream = 0);

} // namespace gpucache
