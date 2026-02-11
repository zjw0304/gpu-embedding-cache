#include "embedding_cache.h"
#include <algorithm>
#include <numeric>
#include <cstring>
#include <stdexcept>
#include <cuda_runtime.h>

namespace gpucache {

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            throw std::runtime_error(                                           \
                std::string("CUDA error at ") + __FILE__ + ":" +               \
                std::to_string(__LINE__) + " - " + cudaGetErrorString(err));    \
        }                                                                       \
    } while (0)

// ---------------------------------------------------------------------------
// CUDA kernel: gather embeddings from cache buffer into contiguous output.
// Each block handles one embedding; threads cooperate on the elements.
// ---------------------------------------------------------------------------
template <typename T>
__global__ void gather_kernel(const T* __restrict__ cache_buffer,
                              const int64_t* __restrict__ slot_indices,
                              T* __restrict__ output,
                              int embedding_dim,
                              int num_slots) {
    int slot_idx_pos = blockIdx.x;
    if (slot_idx_pos >= num_slots) return;

    int64_t slot = slot_indices[slot_idx_pos];
    const T* src = cache_buffer + slot * embedding_dim;
    T* dst = output + static_cast<int64_t>(slot_idx_pos) * embedding_dim;

    for (int i = threadIdx.x; i < embedding_dim; i += blockDim.x) {
        dst[i] = src[i];
    }
}

// ---------------------------------------------------------------------------
// EmbeddingCache implementation
// ---------------------------------------------------------------------------

template <typename T>
EmbeddingCache<T>::EmbeddingCache() = default;

template <typename T>
EmbeddingCache<T>::~EmbeddingCache() {
    destroy();
}

template <typename T>
EmbeddingCache<T>::EmbeddingCache(EmbeddingCache&& other) noexcept
    : config_(other.config_),
      gpu_cache_buffer_(other.gpu_cache_buffer_),
      cpu_pinned_table_(other.cpu_pinned_table_),
      owns_cpu_table_(other.owns_cpu_table_),
      slots_(std::move(other.slots_)),
      free_slots_(std::move(other.free_slots_)),
      id_to_slot_(std::move(other.id_to_slot_)),
      tick_(other.tick_),
      stats_(other.stats_),
      initialized_(other.initialized_) {
    other.gpu_cache_buffer_ = nullptr;
    other.cpu_pinned_table_ = nullptr;
    other.owns_cpu_table_ = false;
    other.initialized_ = false;
}

template <typename T>
EmbeddingCache<T>& EmbeddingCache<T>::operator=(EmbeddingCache&& other) noexcept {
    if (this != &other) {
        destroy();
        config_ = other.config_;
        gpu_cache_buffer_ = other.gpu_cache_buffer_;
        cpu_pinned_table_ = other.cpu_pinned_table_;
        owns_cpu_table_ = other.owns_cpu_table_;
        slots_ = std::move(other.slots_);
        free_slots_ = std::move(other.free_slots_);
        id_to_slot_ = std::move(other.id_to_slot_);
        tick_ = other.tick_;
        stats_ = other.stats_;
        initialized_ = other.initialized_;
        other.gpu_cache_buffer_ = nullptr;
        other.cpu_pinned_table_ = nullptr;
        other.owns_cpu_table_ = false;
        other.initialized_ = false;
    }
    return *this;
}

template <typename T>
bool EmbeddingCache<T>::init(const CacheConfig& config, const T* cpu_table) {
    if (initialized_) {
        destroy();
    }

    config_ = config;
    int64_t capacity = config_.cache_capacity;
    int dim = config_.embedding_dim;

    // Allocate GPU cache buffer.
    size_t gpu_bytes = static_cast<size_t>(capacity) * dim * sizeof(T);
    CUDA_CHECK(cudaMalloc(&gpu_cache_buffer_, gpu_bytes));
    CUDA_CHECK(cudaMemset(gpu_cache_buffer_, 0, gpu_bytes));

    // CPU pinned table.
    if (cpu_table != nullptr) {
        // Caller provided the table; we do NOT own it. Cast away const
        // because we store a mutable pointer, but we won't free it.
        cpu_pinned_table_ = const_cast<T*>(cpu_table);
        owns_cpu_table_ = false;
    } else {
        // Allocate pinned memory for the full table.
        size_t table_bytes = static_cast<size_t>(config_.num_embeddings) * dim * sizeof(T);
        CUDA_CHECK(cudaMallocHost(&cpu_pinned_table_, table_bytes));
        std::memset(cpu_pinned_table_, 0, table_bytes);
        owns_cpu_table_ = true;
    }

    // Initialize slot metadata.
    slots_.resize(capacity);
    for (int64_t i = 0; i < capacity; ++i) {
        slots_[i] = SlotInfo{-1, 0, false};
    }

    // Free slot stack (all slots start free). Push in reverse order so slot 0
    // is popped first.
    free_slots_.resize(capacity);
    for (int64_t i = 0; i < capacity; ++i) {
        free_slots_[i] = capacity - 1 - i;
    }

    id_to_slot_.clear();
    id_to_slot_.reserve(capacity);
    tick_ = 0;
    stats_.reset();
    initialized_ = true;

    return true;
}

template <typename T>
void EmbeddingCache<T>::destroy() {
    if (!initialized_) return;

    if (gpu_cache_buffer_) {
        cudaFree(gpu_cache_buffer_);
        gpu_cache_buffer_ = nullptr;
    }
    if (cpu_pinned_table_ && owns_cpu_table_) {
        cudaFreeHost(cpu_pinned_table_);
    }
    cpu_pinned_table_ = nullptr;
    owns_cpu_table_ = false;

    slots_.clear();
    free_slots_.clear();
    id_to_slot_.clear();
    tick_ = 0;
    stats_.reset();
    initialized_ = false;
}

template <typename T>
void EmbeddingCache<T>::lookup(const int64_t* ids, int num_ids,
                                std::vector<int64_t>& hit_ids,
                                std::vector<int64_t>& hit_slots,
                                std::vector<int64_t>& miss_ids,
                                std::vector<int>& miss_indices) {
    hit_ids.clear();
    hit_slots.clear();
    miss_ids.clear();
    miss_indices.clear();

    uint64_t tick = advance_tick();

    for (int i = 0; i < num_ids; ++i) {
        int64_t id = ids[i];
        auto it = id_to_slot_.find(id);
        if (it != id_to_slot_.end()) {
            int64_t slot = it->second;
            hit_ids.push_back(id);
            hit_slots.push_back(slot);
            // Update LRU tick.
            slots_[slot].last_access_tick = tick;
            stats_.hits++;
        } else {
            miss_ids.push_back(id);
            miss_indices.push_back(i);
            stats_.misses++;
        }
        stats_.lookups++;
    }
}

template <typename T>
int EmbeddingCache<T>::insert(const int64_t* ids, int num_ids, cudaStream_t stream) {
    int dim = config_.embedding_dim;
    int inserted = 0;
    uint64_t tick = advance_tick();

    // First pass: count how many new IDs actually need insertion.
    std::vector<int64_t> to_insert;
    to_insert.reserve(num_ids);
    for (int i = 0; i < num_ids; ++i) {
        int64_t id = ids[i];
        if (id_to_slot_.count(id)) {
            slots_[id_to_slot_[id]].last_access_tick = tick;
        } else {
            to_insert.push_back(id);
        }
    }

    // Deduplicate to_insert.
    std::sort(to_insert.begin(), to_insert.end());
    to_insert.erase(std::unique(to_insert.begin(), to_insert.end()), to_insert.end());

    // Batch eviction: if we need more slots than are free, evict in bulk.
    int need = static_cast<int>(to_insert.size());
    int free_available = static_cast<int>(free_slots_.size());
    if (need > free_available) {
        int evict_count = need - free_available;
        auto victims = find_lru_victims(evict_count);
        evict(victims);
    }

    // Insert all new IDs.
    size_t emb_bytes = static_cast<size_t>(dim) * sizeof(T);
    for (auto id : to_insert) {
        if (free_slots_.empty()) break;

        int64_t slot = free_slots_.back();
        free_slots_.pop_back();

        const T* src = cpu_pinned_table_ + static_cast<size_t>(id) * dim;
        T* dst = gpu_cache_buffer_ + static_cast<size_t>(slot) * dim;
        CUDA_CHECK(cudaMemcpyAsync(dst, src, emb_bytes,
                                   cudaMemcpyHostToDevice, stream));

        slots_[slot].embedding_id = id;
        slots_[slot].last_access_tick = tick;
        slots_[slot].valid = true;
        id_to_slot_[id] = slot;
        inserted++;
    }

    return inserted;
}

template <typename T>
void EmbeddingCache<T>::gather(const int64_t* slots, int num_slots,
                                T* output, cudaStream_t stream) {
    if (num_slots == 0) return;
    int dim = config_.embedding_dim;

    // Upload slot indices to GPU.
    int64_t* d_slots = nullptr;
    size_t slots_bytes = static_cast<size_t>(num_slots) * sizeof(int64_t);
    CUDA_CHECK(cudaMallocAsync(&d_slots, slots_bytes, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_slots, slots, slots_bytes,
                               cudaMemcpyHostToDevice, stream));

    // Launch gather kernel.
    int threads = std::min(dim, 256);
    int blocks = num_slots;
    gather_kernel<T><<<blocks, threads, 0, stream>>>(
        gpu_cache_buffer_, d_slots, output, dim, num_slots);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaFreeAsync(d_slots, stream));
}

template <typename T>
std::vector<int64_t> EmbeddingCache<T>::find_lru_victims(int count) {
    // Build a list of (tick, slot_index) for valid slots, partial-sort to find
    // the `count` entries with the smallest tick values.
    std::vector<std::pair<uint64_t, int64_t>> candidates;
    candidates.reserve(id_to_slot_.size());

    for (auto& [id, slot] : id_to_slot_) {
        candidates.emplace_back(slots_[slot].last_access_tick, slot);
    }

    int n = std::min(count, static_cast<int>(candidates.size()));
    if (n == 0) return {};

    std::partial_sort(candidates.begin(), candidates.begin() + n,
                      candidates.end());

    std::vector<int64_t> result(n);
    for (int i = 0; i < n; ++i) {
        result[i] = candidates[i].second;
    }
    return result;
}

template <typename T>
void EmbeddingCache<T>::evict(const std::vector<int64_t>& slot_indices) {
    for (int64_t slot : slot_indices) {
        if (slot < 0 || slot >= static_cast<int64_t>(slots_.size())) continue;
        SlotInfo& info = slots_[slot];
        if (!info.valid) continue;

        id_to_slot_.erase(info.embedding_id);
        info.embedding_id = -1;
        info.last_access_tick = 0;
        info.valid = false;
        free_slots_.push_back(slot);
        stats_.evictions++;
    }
}

template <typename T>
CacheStats EmbeddingCache<T>::get_stats() const {
    return stats_;
}

template <typename T>
void EmbeddingCache<T>::reset_stats() {
    stats_.reset();
}

// Explicit instantiations.
template class EmbeddingCache<float>;
template class EmbeddingCache<__half>;

} // namespace gpucache
