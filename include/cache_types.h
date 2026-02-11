#pragma once

#include <cstdint>
#include <cstddef>
#include <cuda_fp16.h>

namespace gpucache {

/// Supported data types for embeddings.
enum class EmbeddingDtype {
    FP32,
    FP16
};

/// Configuration for the embedding cache.
struct CacheConfig {
    /// Total number of embeddings in the full table (on CPU).
    int64_t num_embeddings = 0;
    /// Dimensionality of each embedding vector.
    int embedding_dim = 128;
    /// Number of slots available in the GPU cache.
    int64_t cache_capacity = 0;
    /// Data type of embeddings.
    EmbeddingDtype dtype = EmbeddingDtype::FP32;
};

/// Runtime statistics for the cache.
struct CacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t lookups = 0;

    void reset() {
        hits = 0;
        misses = 0;
        evictions = 0;
        lookups = 0;
    }

    double hit_rate() const {
        return lookups > 0 ? static_cast<double>(hits) / lookups : 0.0;
    }
};

/// Metadata for a single cache slot.
struct SlotInfo {
    /// The embedding ID stored in this slot, or -1 if empty.
    int64_t embedding_id = -1;
    /// Monotonic tick of the last access (for LRU eviction).
    uint64_t last_access_tick = 0;
    /// Whether this slot contains valid data.
    bool valid = false;
};

/// Size of a single embedding in bytes, given dimension and type.
inline size_t embedding_bytes(int embedding_dim, EmbeddingDtype dtype) {
    switch (dtype) {
        case EmbeddingDtype::FP32: return static_cast<size_t>(embedding_dim) * sizeof(float);
        case EmbeddingDtype::FP16: return static_cast<size_t>(embedding_dim) * sizeof(__half);
        default: return 0;
    }
}

} // namespace gpucache
