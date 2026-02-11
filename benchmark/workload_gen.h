#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace gpucache {
namespace benchmark {

// Zipfian distribution generator for embedding ID workloads.
// Produces IDs in [0, num_items) following Zipf's law with skew parameter s.
class ZipfianGenerator {
public:
    ZipfianGenerator(int64_t num_items, double skew, uint64_t seed = 42)
        : num_items_(num_items), skew_(skew), rng_(seed) {
        assert(num_items > 0);
        assert(skew >= 0.0);
        buildCDF();
    }

    // Draw a single sample.
    int64_t next() {
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        double u = uniform(rng_);
        // Binary search in the CDF.
        auto it = std::lower_bound(cdf_.begin(), cdf_.end(), u);
        int64_t rank = static_cast<int64_t>(it - cdf_.begin());
        if (rank >= cdf_size_) {
            // Fell into the tail beyond the CDF table. Map uniformly into
            // the remaining ID range [cdf_size_, num_items_).
            if (num_items_ > cdf_size_) {
                std::uniform_int_distribution<int64_t> tail_dist(cdf_size_, num_items_ - 1);
                return tail_dist(rng_);
            }
            rank = cdf_size_ - 1;
        }
        // Map rank to a shuffled item ID so that popular IDs are spread
        // across the ID space rather than clustered at low indices.
        return permutation_[rank];
    }

    // Generate a batch of IDs.
    std::vector<int64_t> nextBatch(size_t count) {
        std::vector<int64_t> batch(count);
        for (size_t i = 0; i < count; ++i) {
            batch[i] = next();
        }
        return batch;
    }

private:
    void buildCDF() {
        // For very large num_items we can't store per-item CDF.
        // Use a sampled approach: build CDF over a limited number of ranks,
        // then map uniformly within each bucket for the tail.
        const int64_t max_cdf_size = std::min(num_items_, static_cast<int64_t>(100'000));

        cdf_.resize(max_cdf_size);
        double sum = 0.0;
        for (int64_t i = 1; i <= max_cdf_size; ++i) {
            sum += 1.0 / std::pow(static_cast<double>(i), skew_);
        }

        // If num_items > max_cdf_size, estimate the tail contribution.
        // Integral of 1/x^s from max_cdf_size to num_items.
        if (num_items_ > max_cdf_size && skew_ != 1.0) {
            double tail = (std::pow(static_cast<double>(num_items_), 1.0 - skew_) -
                           std::pow(static_cast<double>(max_cdf_size), 1.0 - skew_)) /
                          (1.0 - skew_);
            sum += tail;
        } else if (num_items_ > max_cdf_size && skew_ == 1.0) {
            double tail = std::log(static_cast<double>(num_items_)) -
                          std::log(static_cast<double>(max_cdf_size));
            sum += tail;
        }

        double cumulative = 0.0;
        for (int64_t i = 0; i < max_cdf_size; ++i) {
            cumulative += 1.0 / std::pow(static_cast<double>(i + 1), skew_);
            cdf_[i] = cumulative / sum;
        }

        // Build a random permutation to spread popular ranks across the ID space.
        // For large num_items, only permute the CDF-covered portion and map the
        // tail uniformly.
        permutation_.resize(max_cdf_size);
        for (int64_t i = 0; i < max_cdf_size; ++i) {
            permutation_[i] = i;
        }
        std::mt19937_64 perm_rng(rng_());
        std::shuffle(permutation_.begin(), permutation_.end(), perm_rng);

        cdf_size_ = max_cdf_size;
    }

    int64_t num_items_;
    double skew_;
    std::mt19937_64 rng_;
    std::vector<double> cdf_;
    std::vector<int64_t> permutation_;
    int64_t cdf_size_ = 0;
};

// Uniform random generator for baseline comparison.
class UniformGenerator {
public:
    UniformGenerator(int64_t num_items, uint64_t seed = 42)
        : dist_(0, num_items - 1), rng_(seed) {
        assert(num_items > 0);
    }

    int64_t next() { return dist_(rng_); }

    std::vector<int64_t> nextBatch(size_t count) {
        std::vector<int64_t> batch(count);
        for (size_t i = 0; i < count; ++i) {
            batch[i] = next();
        }
        return batch;
    }

private:
    std::uniform_int_distribution<int64_t> dist_;
    std::mt19937_64 rng_;
};

// Workload configuration.
struct WorkloadConfig {
    int64_t total_embeddings;   // Virtual table size (e.g., 400M).
    size_t request_size;        // Number of IDs per request (e.g., 100K).
    size_t num_requests;        // Total number of requests to generate.
    uint64_t seed;              // Random seed for reproducibility.
};

// A pre-generated workload: a sequence of request batches.
struct Workload {
    std::string name;
    std::vector<std::vector<int64_t>> requests;
};

// Generate a Zipfian workload.
inline Workload generateZipfianWorkload(const WorkloadConfig& config, double skew) {
    ZipfianGenerator gen(config.total_embeddings, skew, config.seed);
    Workload wl;
    wl.name = "zipf_s" + std::to_string(skew);
    wl.requests.reserve(config.num_requests);
    for (size_t i = 0; i < config.num_requests; ++i) {
        wl.requests.push_back(gen.nextBatch(config.request_size));
    }
    return wl;
}

// Generate a uniform workload.
inline Workload generateUniformWorkload(const WorkloadConfig& config) {
    UniformGenerator gen(config.total_embeddings, config.seed);
    Workload wl;
    wl.name = "uniform";
    wl.requests.reserve(config.num_requests);
    for (size_t i = 0; i < config.num_requests; ++i) {
        wl.requests.push_back(gen.nextBatch(config.request_size));
    }
    return wl;
}

}  // namespace benchmark
}  // namespace gpucache
