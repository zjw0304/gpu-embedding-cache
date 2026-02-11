#pragma once

#include "cache_types.h"
#include "embedding_cache.h"
#include "lookup_pipeline.h"
#include <memory>
#include <cstdint>
#include <cuda_runtime.h>

namespace gpucache {

/// High-level configuration for the embedding cache API.
struct EmbeddingCacheConfig {
    /// Total number of embeddings in the full CPU table.
    int64_t num_embeddings = 0;
    /// Dimensionality of each embedding.
    int embedding_dim = 128;
    /// Number of cache slots on GPU.
    int64_t cache_capacity = 0;
    /// Use FP16 instead of FP32.
    bool use_fp16 = false;
};

/// Opaque handle to the cache, supporting both FP32 and FP16.
class EmbeddingCacheHandle {
public:
    ~EmbeddingCacheHandle();

    /// Look up a batch of embedding IDs and write results to d_output.
    /// This is the main entry point: handles hits, misses, DMA, eviction, and gather.
    ///
    /// @param ids       Host pointer to embedding IDs (num_ids elements).
    /// @param num_ids   Number of IDs.
    /// @param d_output  Device pointer to output buffer (num_ids * embedding_dim elements).
    /// @param stream    CUDA stream for compute operations.
    void lookup(const int64_t* ids, int num_ids, void* d_output,
                cudaStream_t stream = 0);

    /// Prefetch IDs into the cache without producing output.
    /// Useful for warming the cache ahead of inference.
    ///
    /// @param ids      Host pointer to embedding IDs.
    /// @param num_ids  Number of IDs.
    /// @param stream   CUDA stream for DMA.
    void prefetch(const int64_t* ids, int num_ids, cudaStream_t stream = 0);

    /// Get current cache statistics.
    CacheStats get_stats() const;

    /// Reset statistics counters.
    void reset_stats();

    /// Get the cache configuration.
    EmbeddingCacheConfig config() const { return api_config_; }

    /// Get pointer to the CPU pinned table (for filling with data).
    void* cpu_table_ptr();

    /// Current number of cached entries.
    int64_t size() const;

    /// Cache capacity.
    int64_t capacity() const { return api_config_.cache_capacity; }

private:
    friend std::unique_ptr<EmbeddingCacheHandle>
        create_embedding_cache(const EmbeddingCacheConfig& config,
                               const void* cpu_table);

    EmbeddingCacheHandle() = default;

    EmbeddingCacheConfig api_config_;

    // Exactly one of these is populated, depending on dtype.
    std::unique_ptr<EmbeddingCache<float>> cache_fp32_;
    std::unique_ptr<EmbeddingCache<__half>> cache_fp16_;

    // Dedicated stream for DMA copies.
    cudaStream_t copy_stream_ = 0;
};

/// Create an embedding cache.
///
/// @param config    Configuration.
/// @param cpu_table Optional pointer to a pre-populated CPU embedding table.
///                  If null, pinned memory is allocated and accessible via cpu_table_ptr().
/// @return Unique pointer to the cache handle.
std::unique_ptr<EmbeddingCacheHandle>
create_embedding_cache(const EmbeddingCacheConfig& config,
                       const void* cpu_table = nullptr);

} // namespace gpucache
