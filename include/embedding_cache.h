#pragma once

#include "cache_types.h"
#include <unordered_map>
#include <vector>
#include <memory>
#include <mutex>
#include <cuda_runtime.h>

namespace gpucache {

/// GPU embedding cache with LRU eviction.
///
/// The hash map (ID -> slot) and slot metadata live on the host for
/// simplicity and to avoid GPU kernel launch overhead for small lookups.
/// The actual embedding vectors live in GPU device memory.
/// The full embedding table is accessible via CPU pinned memory.
template <typename T>
class EmbeddingCache {
public:
    EmbeddingCache();
    ~EmbeddingCache();

    // Non-copyable, movable.
    EmbeddingCache(const EmbeddingCache&) = delete;
    EmbeddingCache& operator=(const EmbeddingCache&) = delete;
    EmbeddingCache(EmbeddingCache&&) noexcept;
    EmbeddingCache& operator=(EmbeddingCache&&) noexcept;

    /// Initialize the cache with the given configuration.
    /// @param config Cache parameters (capacity, dim, etc.)
    /// @param cpu_table Pointer to the full embedding table in host memory.
    ///                  If null, the cache will allocate pinned memory and
    ///                  the caller must fill it before lookups.
    /// @return true on success.
    bool init(const CacheConfig& config, const T* cpu_table = nullptr);

    /// Release all resources.
    void destroy();

    /// Look up a batch of embedding IDs.
    /// Determines which IDs are cached (hits) and which are not (misses).
    ///
    /// @param ids         Host array of embedding IDs to look up.
    /// @param num_ids     Number of IDs.
    /// @param hit_ids     [out] IDs that are in the cache.
    /// @param hit_slots   [out] Corresponding cache slot indices for hits.
    /// @param miss_ids    [out] IDs that are not in the cache.
    /// @param miss_indices [out] Original indices (into `ids`) of misses.
    void lookup(const int64_t* ids, int num_ids,
                std::vector<int64_t>& hit_ids,
                std::vector<int64_t>& hit_slots,
                std::vector<int64_t>& miss_ids,
                std::vector<int>& miss_indices);

    /// Insert embeddings into the cache, evicting LRU entries if needed.
    /// Copies data from the CPU table into GPU cache slots.
    ///
    /// @param ids     Host array of embedding IDs to insert.
    /// @param num_ids Number of IDs to insert.
    /// @param stream  CUDA stream for async copies.
    /// @return Number of embeddings actually inserted.
    int insert(const int64_t* ids, int num_ids, cudaStream_t stream = 0);

    /// Gather embeddings from the cache into an output buffer.
    /// The caller provides slot indices (from lookup) and an output buffer.
    ///
    /// @param slots      Host array of cache slot indices.
    /// @param num_slots  Number of slots to gather.
    /// @param output     Device pointer to output buffer (num_slots * embedding_dim elements).
    /// @param stream     CUDA stream.
    void gather(const int64_t* slots, int num_slots, T* output, cudaStream_t stream = 0);

    /// Find LRU slots to evict. Returns slot indices of the `count` least-recently-used entries.
    std::vector<int64_t> find_lru_victims(int count);

    /// Evict specific slots, freeing them for reuse.
    void evict(const std::vector<int64_t>& slot_indices);

    /// Get current statistics.
    CacheStats get_stats() const;

    /// Reset statistics counters.
    void reset_stats();

    /// Get the cache configuration.
    const CacheConfig& config() const { return config_; }

    /// Get pointer to the GPU cache buffer.
    T* gpu_buffer() const { return gpu_cache_buffer_; }

    /// Get pointer to the CPU pinned table.
    T* cpu_table() const { return cpu_pinned_table_; }

    /// Whether the cache owns the CPU pinned memory (and should free it).
    bool owns_cpu_table() const { return owns_cpu_table_; }

    /// Current number of valid entries in the cache.
    int64_t size() const { return id_to_slot_.size(); }

    /// Current monotonic tick value.
    uint64_t current_tick() const { return tick_; }

    /// Advance the tick counter and return the new value.
    uint64_t advance_tick() { return ++tick_; }

private:
    CacheConfig config_;

    /// GPU device memory for cached embeddings.
    /// Layout: cache_capacity * embedding_dim elements of type T.
    T* gpu_cache_buffer_ = nullptr;

    /// Full embedding table in CPU pinned memory.
    T* cpu_pinned_table_ = nullptr;
    bool owns_cpu_table_ = false;

    /// Slot metadata (host-side).
    std::vector<SlotInfo> slots_;

    /// Free slot stack for O(1) allocation.
    std::vector<int64_t> free_slots_;

    /// Host-side hash map: embedding_id -> slot_index.
    std::unordered_map<int64_t, int64_t> id_to_slot_;

    /// Monotonic tick counter for LRU ordering.
    uint64_t tick_ = 0;

    /// Runtime statistics.
    CacheStats stats_;

    bool initialized_ = false;
};

// Explicit template instantiation declarations.
extern template class EmbeddingCache<float>;
extern template class EmbeddingCache<__half>;

} // namespace gpucache
