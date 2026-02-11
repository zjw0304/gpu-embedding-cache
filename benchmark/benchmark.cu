// benchmark/benchmark.cu
// Benchmark suite for gpucache::EmbeddingCache.
//
// Measures latency, throughput, and cache hit rates across:
//   - Zipfian distributions (s=0.5, 1.0, 1.5)
//   - Cache sizes: 1M, 5M, 10M slots
//   - FP32 vs FP16

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "embedding_cache.h"
#include "lookup_pipeline.h"
#include "workload_gen.h"

// ---------------------------------------------------------------------------
// Utility macros
// ---------------------------------------------------------------------------

#define CUDA_CHECK(call)                                                       \
    do {                                                                        \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err));                                   \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Benchmark parameters
// ---------------------------------------------------------------------------

struct BenchmarkConfig {
    // "Virtual" table size -- we pretend the full table has this many embeddings.
    int64_t virtual_table_size = 400'000'000; // 400M for FP32 (~200 GB)
    // Actual allocated CPU table size (fits in memory).
    int64_t allocated_table_size = 2'000'000; // 2M embeddings allocated

    int embedding_dim = 128;
    gpucache::EmbeddingDtype dtype = gpucache::EmbeddingDtype::FP32;

    int64_t cache_capacity = 1'000'000;

    size_t request_size = 100'000;

    // Workload.
    std::string workload_name;
    double zipf_skew = 1.0;

    // Phases.
    size_t cold_start_requests = 5;
    size_t warmup_requests = 20;
    size_t steady_state_requests = 30;

    uint64_t seed = 42;
};

// ---------------------------------------------------------------------------
// Latency statistics
// ---------------------------------------------------------------------------

struct LatencyStats {
    double p50_ms = 0;
    double p90_ms = 0;
    double p99_ms = 0;
    double mean_ms = 0;
    double min_ms = 0;
    double max_ms = 0;
};

static LatencyStats computeLatencyStats(std::vector<double>& latencies) {
    if (latencies.empty()) return {};
    std::sort(latencies.begin(), latencies.end());
    size_t n = latencies.size();
    LatencyStats s;
    s.min_ms = latencies.front();
    s.max_ms = latencies.back();
    s.mean_ms = std::accumulate(latencies.begin(), latencies.end(), 0.0) / n;
    s.p50_ms = latencies[n * 50 / 100];
    s.p90_ms = latencies[n * 90 / 100];
    s.p99_ms = latencies[std::min(n - 1, n * 99 / 100)];
    return s;
}

// ---------------------------------------------------------------------------
// Benchmark result for one scenario
// ---------------------------------------------------------------------------

struct BenchmarkResult {
    std::string workload;
    std::string dtype;
    int64_t cache_capacity;
    int embedding_dim;

    // Steady-state metrics.
    LatencyStats latency;
    double qps = 0;            // requests per second
    double hit_rate = 0;       // fraction

    // Cold-start first-request latency.
    double cold_first_ms = 0;
};

// ---------------------------------------------------------------------------
// Fill CPU table with deterministic data
// ---------------------------------------------------------------------------

template <typename T>
static void fillCpuTable(T* table, int64_t num_embeddings, int dim);

template <>
void fillCpuTable<float>(float* table, int64_t num_embeddings, int dim) {
    // Fill with simple deterministic pattern; only a few values per row.
    for (int64_t i = 0; i < num_embeddings; ++i) {
        float base = static_cast<float>(i % 1000) * 0.001f;
        for (int d = 0; d < dim; ++d) {
            table[i * dim + d] = base + static_cast<float>(d) * 1e-5f;
        }
    }
}

template <>
void fillCpuTable<__half>(__half* table, int64_t num_embeddings, int dim) {
    for (int64_t i = 0; i < num_embeddings; ++i) {
        float base = static_cast<float>(i % 1000) * 0.001f;
        for (int d = 0; d < dim; ++d) {
            table[i * dim + d] = __float2half(base + static_cast<float>(d) * 1e-5f);
        }
    }
}

// ---------------------------------------------------------------------------
// Run a single benchmark scenario
// ---------------------------------------------------------------------------

template <typename T>
static BenchmarkResult runScenario(const BenchmarkConfig& cfg) {
    using namespace gpucache;
    using namespace gpucache::benchmark;

    // --- Workload generation ---
    WorkloadConfig wcfg;
    wcfg.total_embeddings = cfg.virtual_table_size;
    wcfg.request_size = cfg.request_size;
    wcfg.num_requests = cfg.cold_start_requests + cfg.warmup_requests + cfg.steady_state_requests;
    wcfg.seed = cfg.seed;

    Workload wl;
    if (cfg.workload_name == "uniform") {
        wl = generateUniformWorkload(wcfg);
    } else {
        wl = generateZipfianWorkload(wcfg, cfg.zipf_skew);
    }

    // --- Allocate CPU table (pinned memory) ---
    T* cpu_table = nullptr;
    size_t table_bytes = static_cast<size_t>(cfg.allocated_table_size) * cfg.embedding_dim * sizeof(T);
    CUDA_CHECK(cudaMallocHost(&cpu_table, table_bytes));
    fillCpuTable<T>(cpu_table, cfg.allocated_table_size, cfg.embedding_dim);

    // --- Re-map workload IDs to allocated range ---
    // The workload generates IDs in [0, virtual_table_size). We map them
    // to [0, allocated_table_size) via modulo so that the CPU table always
    // has the data. The cache's own hash map still uses the original IDs,
    // so the cache sees the full virtual ID space and exercises the intended
    // hit/miss patterns. We accomplish this by wrapping the cpu_table pointer
    // through the cache's init, but we also need to handle the lookup_pipeline
    // which copies from cpu_table[id * dim]. Since our table is only
    // allocated_table_size rows, we need IDs to fit. The simplest correct
    // approach: remap IDs in the workload itself.
    for (auto& batch : wl.requests) {
        for (auto& id : batch) {
            id = id % cfg.allocated_table_size;
        }
    }

    // --- Initialize cache ---
    CacheConfig cc;
    cc.num_embeddings = cfg.allocated_table_size;
    cc.embedding_dim = cfg.embedding_dim;
    cc.cache_capacity = cfg.cache_capacity;
    cc.dtype = cfg.dtype;

    EmbeddingCache<T> cache;
    if (!cache.init(cc, cpu_table)) {
        fprintf(stderr, "ERROR: cache init failed for capacity=%ld\n",
                static_cast<long>(cfg.cache_capacity));
        CUDA_CHECK(cudaFreeHost(cpu_table));
        return {};
    }

    // --- Allocate device output buffer ---
    T* d_output = nullptr;
    size_t out_bytes = static_cast<size_t>(cfg.request_size) * cfg.embedding_dim * sizeof(T);
    CUDA_CHECK(cudaMalloc(&d_output, out_bytes));

    // CUDA streams.
    cudaStream_t stream, copy_stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaStreamCreate(&copy_stream));

    // CUDA events for timing.
    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    // --- Cold-start phase ---
    size_t req_idx = 0;
    double cold_first_ms = 0;
    for (size_t i = 0; i < cfg.cold_start_requests && req_idx < wl.requests.size(); ++i, ++req_idx) {
        auto& batch = wl.requests[req_idx];
        CUDA_CHECK(cudaEventRecord(ev_start, stream));
        lookup_pipeline(cache, batch.data(), static_cast<int>(batch.size()),
                        d_output, stream, copy_stream);
        CUDA_CHECK(cudaEventRecord(ev_stop, stream));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        if (i == 0) cold_first_ms = ms;
    }

    // --- Warm-up phase ---
    for (size_t i = 0; i < cfg.warmup_requests && req_idx < wl.requests.size(); ++i, ++req_idx) {
        auto& batch = wl.requests[req_idx];
        lookup_pipeline(cache, batch.data(), static_cast<int>(batch.size()),
                        d_output, stream, copy_stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Reset stats for steady-state measurement.
    cache.reset_stats();

    // --- Steady-state phase ---
    std::vector<double> latencies;
    latencies.reserve(cfg.steady_state_requests);

    auto wall_start = std::chrono::high_resolution_clock::now();

    for (size_t i = 0; i < cfg.steady_state_requests && req_idx < wl.requests.size(); ++i, ++req_idx) {
        auto& batch = wl.requests[req_idx];
        CUDA_CHECK(cudaEventRecord(ev_start, stream));
        lookup_pipeline(cache, batch.data(), static_cast<int>(batch.size()),
                        d_output, stream, copy_stream);
        CUDA_CHECK(cudaEventRecord(ev_stop, stream));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        latencies.push_back(static_cast<double>(ms));
    }

    auto wall_end = std::chrono::high_resolution_clock::now();
    double wall_sec = std::chrono::duration<double>(wall_end - wall_start).count();

    // --- Collect results ---
    auto stats = cache.get_stats();
    BenchmarkResult res;
    res.workload = cfg.workload_name;
    res.dtype = (cfg.dtype == EmbeddingDtype::FP32) ? "FP32" : "FP16";
    res.cache_capacity = cfg.cache_capacity;
    res.embedding_dim = cfg.embedding_dim;
    res.latency = computeLatencyStats(latencies);
    res.qps = latencies.empty() ? 0 : latencies.size() / wall_sec;
    res.hit_rate = stats.hit_rate();
    res.cold_first_ms = cold_first_ms;

    // --- Cleanup ---
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaStreamDestroy(copy_stream));
    CUDA_CHECK(cudaFree(d_output));
    cache.destroy();
    CUDA_CHECK(cudaFreeHost(cpu_table));

    return res;
}

// ---------------------------------------------------------------------------
// JSON output helpers
// ---------------------------------------------------------------------------

static std::string escapeJson(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else out += c;
    }
    return out;
}

static std::string resultToJson(const BenchmarkResult& r) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(4);
    os << "    {\n";
    os << "      \"workload\": \"" << escapeJson(r.workload) << "\",\n";
    os << "      \"dtype\": \"" << r.dtype << "\",\n";
    os << "      \"cache_capacity\": " << r.cache_capacity << ",\n";
    os << "      \"embedding_dim\": " << r.embedding_dim << ",\n";
    os << "      \"hit_rate\": " << r.hit_rate << ",\n";
    os << "      \"qps\": " << r.qps << ",\n";
    os << "      \"cold_first_ms\": " << r.cold_first_ms << ",\n";
    os << "      \"latency_p50_ms\": " << r.latency.p50_ms << ",\n";
    os << "      \"latency_p90_ms\": " << r.latency.p90_ms << ",\n";
    os << "      \"latency_p99_ms\": " << r.latency.p99_ms << ",\n";
    os << "      \"latency_mean_ms\": " << r.latency.mean_ms << ",\n";
    os << "      \"latency_min_ms\": " << r.latency.min_ms << ",\n";
    os << "      \"latency_max_ms\": " << r.latency.max_ms << "\n";
    os << "    }";
    return os.str();
}

// ---------------------------------------------------------------------------
// Print formatted table
// ---------------------------------------------------------------------------

static void printResultsTable(const std::vector<BenchmarkResult>& results) {
    printf("\n");
    printf("=============================================================================================================================================\n");
    printf(" %-18s  %-5s  %12s  %8s  %10s  %10s  %10s  %10s  %10s  %12s\n",
           "Workload", "DType", "Cache Slots", "Hit Rate",
           "P50 (ms)", "P90 (ms)", "P99 (ms)", "Mean (ms)", "Cold (ms)", "QPS");
    printf("---------------------------------------------------------------------------------------------------------------------------------------------\n");
    for (auto& r : results) {
        printf(" %-18s  %-5s  %12ld  %7.2f%%  %10.2f  %10.2f  %10.2f  %10.2f  %10.2f  %12.1f\n",
               r.workload.c_str(),
               r.dtype.c_str(),
               static_cast<long>(r.cache_capacity),
               r.hit_rate * 100.0,
               r.latency.p50_ms,
               r.latency.p90_ms,
               r.latency.p99_ms,
               r.latency.mean_ms,
               r.cold_first_ms,
               r.qps);
    }
    printf("=============================================================================================================================================\n\n");
}

// ---------------------------------------------------------------------------
// Save JSON
// ---------------------------------------------------------------------------

static void saveJsonResults(const std::vector<BenchmarkResult>& results,
                            const std::string& path) {
    std::ofstream f(path);
    if (!f.is_open()) {
        fprintf(stderr, "WARNING: could not open %s for writing\n", path.c_str());
        return;
    }
    f << "{\n  \"benchmark\": \"gpucache_embedding_cache\",\n  \"results\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        f << resultToJson(results[i]);
        if (i + 1 < results.size()) f << ",";
        f << "\n";
    }
    f << "  ]\n}\n";
    f.close();
    printf("Results saved to %s\n", path.c_str());
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    // Print GPU info.
    int device = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    printf("GPU: %s (compute %d.%d, %.1f GB HBM)\n",
           prop.name, prop.major, prop.minor,
           static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    // Benchmark scenarios.
    struct Scenario {
        std::string name;
        double zipf_skew;
        int64_t cache_capacity;
        gpucache::EmbeddingDtype dtype;
    };

    std::vector<double> skews = {0.5, 1.0, 1.5};
    std::vector<int64_t> cache_sizes = {100'000, 500'000, 1'000'000};
    std::vector<gpucache::EmbeddingDtype> dtypes = {
        gpucache::EmbeddingDtype::FP32,
        gpucache::EmbeddingDtype::FP16
    };

    std::vector<Scenario> scenarios;
    for (auto dt : dtypes) {
        for (auto skew : skews) {
            for (auto cap : cache_sizes) {
                std::string name = "zipf_s" + std::to_string(skew).substr(0, 3);
                scenarios.push_back({name, skew, cap, dt});
            }
        }
    }

    printf("Running %zu benchmark scenarios...\n\n", scenarios.size());

    std::vector<BenchmarkResult> results;
    results.reserve(scenarios.size());

    for (size_t i = 0; i < scenarios.size(); ++i) {
        auto& sc = scenarios[i];
        printf("[%zu/%zu] %s | %s | cache=%ldK ...",
               i + 1, scenarios.size(),
               sc.name.c_str(),
               (sc.dtype == gpucache::EmbeddingDtype::FP32 ? "FP32" : "FP16"),
               static_cast<long>(sc.cache_capacity / 1'000));
        fflush(stdout);

        BenchmarkConfig cfg;
        cfg.virtual_table_size = 5'000'000LL;  // 5M virtual IDs
        cfg.allocated_table_size = 2'000'000;
        cfg.embedding_dim = 128;
        cfg.dtype = sc.dtype;
        cfg.cache_capacity = sc.cache_capacity;
        cfg.request_size = 100'000;
        cfg.workload_name = sc.name;
        cfg.zipf_skew = sc.zipf_skew;
        cfg.cold_start_requests = 3;
        cfg.warmup_requests = 10;
        cfg.steady_state_requests = 20;
        cfg.seed = 42;

        BenchmarkResult res;
        if (sc.dtype == gpucache::EmbeddingDtype::FP32) {
            res = runScenario<float>(cfg);
        } else {
            res = runScenario<__half>(cfg);
        }

        results.push_back(res);
        printf(" done (hit=%.1f%%, p50=%.2fms, qps=%.1f)\n",
               res.hit_rate * 100.0, res.latency.p50_ms, res.qps);
    }

    // Print summary table.
    printResultsTable(results);

    // Save JSON.
    saveJsonResults(results, "benchmark_results.json");

    return 0;
}
