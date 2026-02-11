#include "lookup_pipeline.h"
#include <vector>
#include <cstring>
#include <stdexcept>
#include <algorithm>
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
// CUDA kernel: scatter embeddings into their correct positions in the output.
// slot_indices[i] is the cache slot, output_positions[i] is the position in
// the output buffer.
// ---------------------------------------------------------------------------
template <typename T>
__global__ void scatter_kernel(const T* __restrict__ cache_buffer,
                               const int64_t* __restrict__ slot_indices,
                               const int* __restrict__ output_positions,
                               T* __restrict__ output,
                               int embedding_dim,
                               int count) {
    int idx = blockIdx.x;
    if (idx >= count) return;

    int64_t slot = slot_indices[idx];
    int out_pos = output_positions[idx];

    const T* src = cache_buffer + slot * embedding_dim;
    T* dst = output + static_cast<int64_t>(out_pos) * embedding_dim;

    for (int d = threadIdx.x; d < embedding_dim; d += blockDim.x) {
        dst[d] = src[d];
    }
}

// ---------------------------------------------------------------------------
// lookup_pipeline implementation (templated helper)
// ---------------------------------------------------------------------------

template <typename T>
static void lookup_pipeline_impl(EmbeddingCache<T>& cache,
                                  const int64_t* ids, int num_ids,
                                  T* d_output,
                                  cudaStream_t stream,
                                  cudaStream_t copy_stream) {
    if (num_ids == 0) return;

    cudaStream_t dma_stream = copy_stream ? copy_stream : stream;
    int dim = cache.config().embedding_dim;

    // ------------------------------------------------------------------
    // Step 1: Detect hits and misses via host-side hash map.
    // ------------------------------------------------------------------
    std::vector<int64_t> hit_ids, hit_slots, miss_ids;
    std::vector<int> miss_indices;
    cache.lookup(ids, num_ids, hit_ids, hit_slots, miss_ids, miss_indices);

    // ------------------------------------------------------------------
    // Step 2 & 3: Insert misses into the cache (copies from CPU pinned
    //             memory to GPU cache, with LRU eviction as needed).
    // ------------------------------------------------------------------
    int num_inserted = 0;
    std::vector<int64_t> miss_slots;
    if (!miss_ids.empty()) {
        num_inserted = cache.insert(miss_ids.data(),
                                     static_cast<int>(miss_ids.size()),
                                     dma_stream);

        // After insertion, look up the slots for the newly inserted IDs.
        // (They are now in the cache.)
        miss_slots.reserve(miss_ids.size());
        std::vector<int64_t> re_hit_ids, re_hit_slots, re_miss_ids;
        std::vector<int> re_miss_indices;
        cache.lookup(miss_ids.data(), static_cast<int>(miss_ids.size()),
                     re_hit_ids, re_hit_slots, re_miss_ids, re_miss_indices);
        miss_slots = std::move(re_hit_slots);
    }

    // If using separate streams, synchronize the copy stream before gathering.
    if (copy_stream && copy_stream != stream) {
        cudaEvent_t copy_done;
        CUDA_CHECK(cudaEventCreateWithFlags(&copy_done, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(copy_done, dma_stream));
        CUDA_CHECK(cudaStreamWaitEvent(stream, copy_done, 0));
        CUDA_CHECK(cudaEventDestroy(copy_done));
    }

    // ------------------------------------------------------------------
    // Step 4: Scatter all results into the output buffer at their
    //         original positions.
    // ------------------------------------------------------------------

    // Build combined slot/position arrays.
    int total = static_cast<int>(hit_ids.size()) + static_cast<int>(miss_slots.size());
    if (total == 0) return;

    std::vector<int64_t> all_slots(total);
    std::vector<int> all_positions(total);

    // Hits: compute original positions.
    // We need the original position of each hit in the input `ids` array.
    // Since lookup preserves order, hit i corresponds to the i-th hit
    // encountered scanning ids left-to-right. We need to rebuild positions.
    {
        // Build a quick ID->slot mapping from the hits.
        // Then scan ids[] and place hit/miss results at the right positions.
        int out_cursor = 0;

        // Rebuild by scanning the original ids array.
        std::unordered_map<int64_t, int64_t> hit_map;
        hit_map.reserve(hit_ids.size());
        for (size_t i = 0; i < hit_ids.size(); ++i) {
            hit_map[hit_ids[i]] = hit_slots[i];
        }

        // Map miss IDs to their new slots.
        std::unordered_map<int64_t, int64_t> miss_map;
        miss_map.reserve(miss_ids.size());
        for (size_t i = 0; i < miss_ids.size() && i < miss_slots.size(); ++i) {
            miss_map[miss_ids[i]] = miss_slots[i];
        }

        for (int i = 0; i < num_ids; ++i) {
            int64_t id = ids[i];
            auto hit_it = hit_map.find(id);
            if (hit_it != hit_map.end()) {
                all_slots[out_cursor] = hit_it->second;
                all_positions[out_cursor] = i;
                out_cursor++;
            } else {
                auto miss_it = miss_map.find(id);
                if (miss_it != miss_map.end()) {
                    all_slots[out_cursor] = miss_it->second;
                    all_positions[out_cursor] = i;
                    out_cursor++;
                }
                // If not found in either, the embedding could not be cached.
            }
        }
        total = out_cursor;
    }

    if (total == 0) return;

    // Upload slot/position arrays to GPU and launch scatter kernel.
    int64_t* d_slots = nullptr;
    int* d_positions = nullptr;
    CUDA_CHECK(cudaMallocAsync(&d_slots,
                               static_cast<size_t>(total) * sizeof(int64_t),
                               stream));
    CUDA_CHECK(cudaMallocAsync(&d_positions,
                               static_cast<size_t>(total) * sizeof(int),
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(d_slots, all_slots.data(),
                               static_cast<size_t>(total) * sizeof(int64_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_positions, all_positions.data(),
                               static_cast<size_t>(total) * sizeof(int),
                               cudaMemcpyHostToDevice, stream));

    int threads = std::min(dim, 256);
    scatter_kernel<T><<<total, threads, 0, stream>>>(
        cache.gpu_buffer(), d_slots, d_positions, d_output, dim, total);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaFreeAsync(d_slots, stream));
    CUDA_CHECK(cudaFreeAsync(d_positions, stream));
}

// Explicit instantiations for the public API.

void lookup_pipeline(EmbeddingCache<float>& cache,
                     const int64_t* ids, int num_ids,
                     float* d_output,
                     cudaStream_t stream,
                     cudaStream_t copy_stream) {
    lookup_pipeline_impl<float>(cache, ids, num_ids, d_output, stream, copy_stream);
}

void lookup_pipeline(EmbeddingCache<__half>& cache,
                     const int64_t* ids, int num_ids,
                     __half* d_output,
                     cudaStream_t stream,
                     cudaStream_t copy_stream) {
    lookup_pipeline_impl<__half>(cache, ids, num_ids, d_output, stream, copy_stream);
}

} // namespace gpucache
