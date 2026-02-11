#include "embedding_cache_api.h"
#include <stdexcept>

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

EmbeddingCacheHandle::~EmbeddingCacheHandle() {
    if (copy_stream_) {
        cudaStreamDestroy(copy_stream_);
        copy_stream_ = 0;
    }
}

void EmbeddingCacheHandle::lookup(const int64_t* ids, int num_ids,
                                   void* d_output, cudaStream_t stream) {
    if (cache_fp32_) {
        lookup_pipeline(*cache_fp32_, ids, num_ids,
                        static_cast<float*>(d_output), stream, copy_stream_);
    } else if (cache_fp16_) {
        lookup_pipeline(*cache_fp16_, ids, num_ids,
                        static_cast<__half*>(d_output), stream, copy_stream_);
    }
}

void EmbeddingCacheHandle::prefetch(const int64_t* ids, int num_ids,
                                     cudaStream_t stream) {
    if (cache_fp32_) {
        std::vector<int64_t> hit_ids, hit_slots, miss_ids;
        std::vector<int> miss_indices;
        cache_fp32_->lookup(ids, num_ids, hit_ids, hit_slots, miss_ids, miss_indices);
        if (!miss_ids.empty()) {
            cache_fp32_->insert(miss_ids.data(),
                                 static_cast<int>(miss_ids.size()), stream);
        }
    } else if (cache_fp16_) {
        std::vector<int64_t> hit_ids, hit_slots, miss_ids;
        std::vector<int> miss_indices;
        cache_fp16_->lookup(ids, num_ids, hit_ids, hit_slots, miss_ids, miss_indices);
        if (!miss_ids.empty()) {
            cache_fp16_->insert(miss_ids.data(),
                                 static_cast<int>(miss_ids.size()), stream);
        }
    }
}

CacheStats EmbeddingCacheHandle::get_stats() const {
    if (cache_fp32_) return cache_fp32_->get_stats();
    if (cache_fp16_) return cache_fp16_->get_stats();
    return CacheStats{};
}

void EmbeddingCacheHandle::reset_stats() {
    if (cache_fp32_) cache_fp32_->reset_stats();
    if (cache_fp16_) cache_fp16_->reset_stats();
}

void* EmbeddingCacheHandle::cpu_table_ptr() {
    if (cache_fp32_) return cache_fp32_->cpu_table();
    if (cache_fp16_) return cache_fp16_->cpu_table();
    return nullptr;
}

int64_t EmbeddingCacheHandle::size() const {
    if (cache_fp32_) return cache_fp32_->size();
    if (cache_fp16_) return cache_fp16_->size();
    return 0;
}

std::unique_ptr<EmbeddingCacheHandle>
create_embedding_cache(const EmbeddingCacheConfig& config,
                       const void* cpu_table) {
    auto handle = std::unique_ptr<EmbeddingCacheHandle>(new EmbeddingCacheHandle());
    handle->api_config_ = config;

    CUDA_CHECK(cudaStreamCreateWithFlags(&handle->copy_stream_,
                                         cudaStreamNonBlocking));

    CacheConfig internal_config;
    internal_config.num_embeddings = config.num_embeddings;
    internal_config.embedding_dim = config.embedding_dim;
    internal_config.cache_capacity = config.cache_capacity;

    if (config.use_fp16) {
        internal_config.dtype = EmbeddingDtype::FP16;
        handle->cache_fp16_ = std::make_unique<EmbeddingCache<__half>>();
        handle->cache_fp16_->init(internal_config,
                                  static_cast<const __half*>(cpu_table));
    } else {
        internal_config.dtype = EmbeddingDtype::FP32;
        handle->cache_fp32_ = std::make_unique<EmbeddingCache<float>>();
        handle->cache_fp32_->init(internal_config,
                                  static_cast<const float*>(cpu_table));
    }

    return handle;
}

} // namespace gpucache
