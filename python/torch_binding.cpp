#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <c10/cuda/CUDAStream.h>
#include "embedding_cache_api.h"
#include <memory>
#include <stdexcept>
#include <cuda_runtime.h>

namespace py = pybind11;

namespace {

/// Get the current CUDA stream from PyTorch for the given device.
cudaStream_t get_torch_cuda_stream(int device_index = -1) {
    if (device_index < 0) {
        cudaError_t err = cudaGetDevice(&device_index);
        TORCH_CHECK(err == cudaSuccess, "Failed to get current CUDA device");
    }
    return c10::cuda::getCurrentCUDAStream(device_index).stream();
}

class PyEmbeddingCache {
public:
    PyEmbeddingCache(int64_t num_embeddings, int embedding_dim,
                     int64_t cache_capacity, bool use_fp16,
                     torch::Tensor cpu_table) {
        // Validate cpu_table.
        TORCH_CHECK(cpu_table.is_contiguous(), "cpu_table must be contiguous");
        TORCH_CHECK(cpu_table.dim() == 2, "cpu_table must be 2D [num_embeddings, dim]");
        TORCH_CHECK(cpu_table.size(0) == num_embeddings,
                    "cpu_table.size(0) must match num_embeddings");
        TORCH_CHECK(cpu_table.size(1) == embedding_dim,
                    "cpu_table.size(1) must match embedding_dim");

        if (use_fp16) {
            TORCH_CHECK(cpu_table.scalar_type() == torch::kHalf,
                        "cpu_table must be float16 when use_fp16=True");
        } else {
            TORCH_CHECK(cpu_table.scalar_type() == torch::kFloat32,
                        "cpu_table must be float32 when use_fp16=False");
        }

        // Pin the table memory if not already pinned.
        if (!cpu_table.is_pinned()) {
            cpu_table_ = cpu_table.pin_memory();
        } else {
            cpu_table_ = cpu_table;
        }

        gpucache::EmbeddingCacheConfig config;
        config.num_embeddings = num_embeddings;
        config.embedding_dim = embedding_dim;
        config.cache_capacity = cache_capacity;
        config.use_fp16 = use_fp16;

        handle_ = gpucache::create_embedding_cache(
            config, cpu_table_.data_ptr());
    }

    /// Lookup a batch of embedding IDs. Returns a CUDA tensor.
    torch::Tensor lookup(torch::Tensor ids) {
        TORCH_CHECK(ids.is_contiguous(), "ids must be contiguous");
        TORCH_CHECK(ids.scalar_type() == torch::kInt64,
                    "ids must be int64 (torch.long)");
        // ids can be on CPU or CUDA; we need them on CPU for our host-side hash map.
        torch::Tensor cpu_ids = ids.cpu();

        int num_ids = static_cast<int>(cpu_ids.numel());
        auto cfg = handle_->config();

        auto dtype = cfg.use_fp16 ? torch::kHalf : torch::kFloat32;
        auto options = torch::TensorOptions().dtype(dtype).device(torch::kCUDA);
        torch::Tensor output = torch::empty({num_ids, cfg.embedding_dim}, options);

        cudaStream_t stream = get_torch_cuda_stream();
        handle_->lookup(cpu_ids.data_ptr<int64_t>(), num_ids,
                        output.data_ptr(), stream);

        return output;
    }

    /// Prefetch IDs into the cache.
    void prefetch(torch::Tensor ids) {
        TORCH_CHECK(ids.is_contiguous(), "ids must be contiguous");
        TORCH_CHECK(ids.scalar_type() == torch::kInt64, "ids must be int64");
        torch::Tensor cpu_ids = ids.cpu();

        cudaStream_t stream = get_torch_cuda_stream();
        handle_->prefetch(cpu_ids.data_ptr<int64_t>(),
                          static_cast<int>(cpu_ids.numel()), stream);
    }

    /// Get cache statistics as a dict.
    py::dict get_stats() {
        auto stats = handle_->get_stats();
        py::dict d;
        d["hits"] = stats.hits;
        d["misses"] = stats.misses;
        d["evictions"] = stats.evictions;
        d["lookups"] = stats.lookups;
        d["hit_rate"] = stats.hit_rate();
        return d;
    }

    void reset_stats() {
        handle_->reset_stats();
    }

    int64_t size() {
        return handle_->size();
    }

    int64_t capacity() {
        return handle_->capacity();
    }

private:
    std::unique_ptr<gpucache::EmbeddingCacheHandle> handle_;
    torch::Tensor cpu_table_; // Prevent garbage collection of pinned table.
};

} // anonymous namespace

PYBIND11_MODULE(gpu_cache_ext, m) {
    m.doc() = "GPU embedding cache with LRU eviction for large-scale inference";

    py::class_<PyEmbeddingCache>(m, "EmbeddingCache")
        .def(py::init<int64_t, int, int64_t, bool, torch::Tensor>(),
             py::arg("num_embeddings"),
             py::arg("embedding_dim"),
             py::arg("cache_capacity"),
             py::arg("use_fp16") = false,
             py::arg("cpu_table"),
             "Create an embedding cache.\n\n"
             "Args:\n"
             "    num_embeddings: Total number of embeddings in the table.\n"
             "    embedding_dim: Dimensionality of each embedding.\n"
             "    cache_capacity: Number of slots in the GPU cache.\n"
             "    use_fp16: Whether to use FP16 (default: False, uses FP32).\n"
             "    cpu_table: 2D tensor [num_embeddings, embedding_dim] on CPU.\n")
        .def("lookup", &PyEmbeddingCache::lookup,
             py::arg("ids"),
             "Look up embedding IDs. Returns a CUDA tensor [num_ids, dim].")
        .def("prefetch", &PyEmbeddingCache::prefetch,
             py::arg("ids"),
             "Prefetch IDs into the cache without returning embeddings.")
        .def("get_stats", &PyEmbeddingCache::get_stats,
             "Get cache statistics as a dictionary.")
        .def("reset_stats", &PyEmbeddingCache::reset_stats,
             "Reset all statistics counters.")
        .def_property_readonly("size", &PyEmbeddingCache::size,
             "Current number of cached entries.")
        .def_property_readonly("capacity", &PyEmbeddingCache::capacity,
             "Total cache capacity.");
}
