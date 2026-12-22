#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <vector>
#include <cstdint>
#include <type_traits>

#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <cub/block/block_scan.cuh>

#define CHUNK_SIZE 8        // number of vectors for one chunk
#define DATA_BYTES 2        // input data type, 2 use bf16/fp16, 4 use fp32
#define PTYPE int2          // int4 for 16 Bytes, int2 for 8 Bytes

#include "copy_kernel.cuh"

constexpr int IMI_HASH_EMPTY = -1;

__device__ __forceinline__ uint32_t imi_hash_i64(int64_t key) {
    uint64_t x = static_cast<uint64_t>(key);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return static_cast<uint32_t>(x);
}

__device__ __forceinline__ int imi_hash_lookup(
    const int64_t* __restrict__ keys,
    const int32_t* __restrict__ values,
    int hash_size,
    int64_t key
) {
    int pos = static_cast<int>(imi_hash_i64(key) & static_cast<uint32_t>(hash_size - 1));
    for (int i = 0; i < hash_size; ++i) {
        int64_t cur = keys[pos];
        if (cur == key) {
            int value = atomicAdd(const_cast<int32_t*>(values) + pos, 0);
            return value >= 0 ? value : -1;
        }
        if (cur == IMI_HASH_EMPTY) {
            return -1;
        }
        pos = (pos + 1) & (hash_size - 1);
    }
    return -1;
}

// Per-cluster contribution to the retrieval plan, summed in selection order.
struct PlanCounts {
    int blocks = 0;
    int clusters = 0;
    int cluster_tokens = 0;
    int miss_blocks = 0;
    int miss_runs = 0;
    int hit_blocks = 0;
};

struct PlanSum {
    __device__ __forceinline__ PlanCounts operator()(const PlanCounts& a, const PlanCounts& b) const {
        PlanCounts r;
        r.blocks = a.blocks + b.blocks;
        r.clusters = a.clusters + b.clusters;
        r.cluster_tokens = a.cluster_tokens + b.cluster_tokens;
        r.miss_blocks = a.miss_blocks + b.miss_blocks;
        r.miss_runs = a.miss_runs + b.miss_runs;
        r.hit_blocks = a.hit_blocks + b.hit_blocks;
        return r;
    }
};

constexpr int PLAN_THREADS = 256;
using PlanScan = cub::BlockScan<PlanCounts, PLAN_THREADS>;

// Direct tables use one extra position per cluster for partial last pages.
// The host checks the immutable index layout before warming the cache.
template <bool Direct>
__global__ void build_cache_aware_retrieval_plan_kernel(
    const int64_t* __restrict__ selected_clusters,
    const int32_t* __restrict__ cluster_offsets,
    const int32_t* __restrict__ cluster_sizes,
    const int64_t* __restrict__ hash_keys,
    const int32_t* __restrict__ hash_values,
    int32_t* __restrict__ miss_offsets,
    int32_t* __restrict__ miss_sizes,
    int32_t* __restrict__ miss_cumsum,
    int32_t* __restrict__ miss_cluster_cumsum,
    int32_t* __restrict__ miss_counts,
    int32_t* __restrict__ miss_copy_offsets,
    int32_t* __restrict__ miss_copy_sizes,
    int32_t* __restrict__ miss_copy_cumsum,
    int32_t* __restrict__ miss_copy_counts,
    int32_t* __restrict__ cluster_copy_offsets,
    int32_t* __restrict__ cluster_copy_sizes,
    int32_t* __restrict__ cluster_copy_cumsum,
    int32_t* __restrict__ cluster_copy_counts,
    int64_t* __restrict__ miss_page_keys,
    int32_t* __restrict__ admit_starts,
    int32_t* __restrict__ hit_offsets,
    int32_t* __restrict__ hit_sizes,
    int32_t* __restrict__ hit_cumsum,
    int32_t* __restrict__ hit_counts,
    int32_t* __restrict__ valid_lengths,
    int groups,
    int nprobe,
    int n_clusters,
    int buffer_blocks,
    int block_size,
    int hash_size,
    int64_t padding_cluster_id
) {
    int row = blockIdx.x;
    if (row >= groups) {
        return;
    }

    const int64_t* row_selected = selected_clusters + static_cast<int64_t>(row) * nprobe;
    const int32_t* row_offsets = cluster_offsets + static_cast<int64_t>(row) * (n_clusters + 1);
    const int32_t* row_sizes = cluster_sizes + static_cast<int64_t>(row) * n_clusters;
    const int64_t* row_hash_keys = Direct ? nullptr : hash_keys + static_cast<int64_t>(row) * hash_size;
    const int32_t* row_hash_values = hash_values + static_cast<int64_t>(row) * hash_size;

    int32_t* row_miss_offsets = miss_offsets + static_cast<int64_t>(row) * buffer_blocks;
    int32_t* row_miss_sizes = miss_sizes + static_cast<int64_t>(row) * buffer_blocks;
    int32_t* row_miss_cumsum = miss_cumsum + static_cast<int64_t>(row) * buffer_blocks;
    int32_t* row_miss_cluster_cumsum = miss_cluster_cumsum + static_cast<int64_t>(row) * buffer_blocks;
    int32_t* row_miss_copy_offsets = miss_copy_offsets + static_cast<int64_t>(row) * buffer_blocks;
    int32_t* row_miss_copy_sizes = miss_copy_sizes + static_cast<int64_t>(row) * buffer_blocks;
    int32_t* row_miss_copy_cumsum = miss_copy_cumsum + static_cast<int64_t>(row) * buffer_blocks;
    int32_t* row_cluster_copy_offsets = cluster_copy_offsets + static_cast<int64_t>(row) * nprobe;
    int32_t* row_cluster_copy_sizes = cluster_copy_sizes + static_cast<int64_t>(row) * nprobe;
    int32_t* row_cluster_copy_cumsum = cluster_copy_cumsum + static_cast<int64_t>(row) * nprobe;
    int64_t* row_miss_page_keys = miss_page_keys + static_cast<int64_t>(row) * buffer_blocks;
    int32_t* row_admit_starts = admit_starts + static_cast<int64_t>(row) * nprobe;
    int32_t* row_hit_offsets = hit_offsets + static_cast<int64_t>(row) * buffer_blocks;
    int32_t* row_hit_sizes = hit_sizes + static_cast<int64_t>(row) * buffer_blocks;
    int32_t* row_hit_cumsum = hit_cumsum + static_cast<int64_t>(row) * buffer_blocks;

    // Descriptor positions come from a prefix sum over the selection in rank
    // order, so the execution-buffer layout is the same on every run. (Racing
    // atomics used to hand out positions in whatever order threads arrived,
    // which reordered the KV and changed attention's floating-point sums.)
    __shared__ PlanScan::TempStorage scan_storage;
    __shared__ PlanCounts s_base;
    __shared__ PlanCounts s_kept;
    __shared__ bool s_truncated;
    if (threadIdx.x == 0) {
        s_base = PlanCounts{};
        s_truncated = false;
    }
    __syncthreads();

    for (int chunk = 0; chunk < nprobe; chunk += PLAN_THREADS) {
        const int i = chunk + threadIdx.x;
        PlanCounts local{};
        int cluster = -1;
        int cluster_size = 0;
        int cluster_blocks = 0;
        unsigned long long hit_mask = 0;
        int cached_slots[16];
        if (i < nprobe) {
            row_admit_starts[i] = -1;
            cluster = static_cast<int>(row_selected[i]);
            if (cluster < 0 || cluster >= n_clusters || row_selected[i] == padding_cluster_id) {
                cluster = -1;
            } else {
                cluster_size = row_sizes[cluster];
                cluster_blocks = cluster_size > 0 ? (cluster_size + block_size - 1) / block_size : 0;
                if (cluster_blocks <= 0) {
                    cluster = -1;
                }
            }
        }
        auto lookup = [&](int page, int64_t key) {
            if constexpr (Direct) {
                const int pos = cluster + row_offsets[cluster] / 8 + page;
                CUDA_KERNEL_ASSERT(static_cast<unsigned>(pos) < static_cast<unsigned>(hash_size));
                return row_hash_values[pos];
            } else {
                return imi_hash_lookup(row_hash_keys, row_hash_values, hash_size, key);
            }
        };
        const bool use_slot_cache = cluster_blocks <= 16;
        const bool use_page_mask = cluster_blocks <= 64;
        if (cluster >= 0) {
            local.blocks = cluster_blocks;
            local.clusters = 1;
            local.cluster_tokens = cluster_size;
            bool prev_miss = false;
            for (int page = 0; page < cluster_blocks; ++page) {
                int64_t key = (static_cast<int64_t>(cluster) << 32) | static_cast<uint32_t>(page);
                int slot = lookup(page, key);
                if (use_slot_cache) {
                    cached_slots[page] = slot;
                }
                if (slot >= 0) {
                    if (use_page_mask) {
                        hit_mask |= (1ULL << page);
                    }
                    local.hit_blocks++;
                    prev_miss = false;
                } else {
                    if (!prev_miss) {
                        local.miss_runs++;
                    }
                    prev_miss = true;
                    local.miss_blocks++;
                }
            }
        }

        PlanCounts before, chunk_total;
        PlanScan(scan_storage).ExclusiveScan(local, before, PlanCounts{}, PlanSum(), chunk_total);
        before = PlanSum()(s_base, before);

        // Clusters past the descriptor capacity are dropped. The prefix only
        // grows, so the kept clusters are a prefix of the selection and exactly
        // one thread sees the first cluster that does not fit.
        if (cluster >= 0 && before.blocks + cluster_blocks > buffer_blocks) {
            if (before.blocks <= buffer_blocks) {
                s_kept = before;
                s_truncated = true;
            }
            cluster = -1;
        }
        if (cluster >= 0) {
            const int list_start = row_offsets[cluster];
            // Use one rank-ordered destination for misses, hits and promotion.
            const int cluster_copy_dst = before.cluster_tokens;
            row_cluster_copy_offsets[before.clusters] = list_start;
            row_cluster_copy_sizes[before.clusters] = cluster_size;
            row_cluster_copy_cumsum[before.clusters] = cluster_copy_dst;
            if (local.miss_blocks > 0) {
                row_admit_starts[i] = before.miss_blocks;
            }
            int miss_idx = before.miss_blocks;
            int miss_copy_idx = before.miss_runs;
            int active_copy_idx = -1;
            int hit_idx = before.hit_blocks;
            for (int page = 0; page < cluster_blocks; ++page) {
                int size = (page + 1 == cluster_blocks) ? (cluster_size - page * block_size) : block_size;
                int64_t key = (static_cast<int64_t>(cluster) << 32) | static_cast<uint32_t>(page);
                int slot = -1;
                if (use_slot_cache) {
                    slot = cached_slots[page];
                } else if (!use_page_mask || ((hit_mask >> page) & 1ULL)) {
                    slot = lookup(page, key);
                }
                if (slot >= 0) {
                    row_hit_offsets[hit_idx] = slot;
                    row_hit_sizes[hit_idx] = size;
                    row_hit_cumsum[hit_idx] = cluster_copy_dst + page * block_size;
                    hit_idx++;
                    active_copy_idx = -1;
                } else {
                    if (active_copy_idx < 0) {
                        active_copy_idx = miss_copy_idx++;
                        row_miss_copy_offsets[active_copy_idx] = list_start + page * block_size;
                        row_miss_copy_sizes[active_copy_idx] = 0;
                        // The foreground run descriptor must write to the same
                        // execution-buffer layout described by the page-level miss
                        // descriptor. Cache admission later reads page-level
                        // offsets from this buffer.
                        row_miss_copy_cumsum[active_copy_idx] = cluster_copy_dst + page * block_size;
                    }
                    row_miss_copy_sizes[active_copy_idx] += size;
                    row_miss_offsets[miss_idx] = list_start + page * block_size;
                    row_miss_sizes[miss_idx] = size;
                    row_miss_cumsum[miss_idx] = cluster_copy_dst + page * block_size;
                    row_miss_cluster_cumsum[miss_idx] = cluster_copy_dst + page * block_size;
                    row_miss_page_keys[miss_idx] = key;
                    miss_idx++;
                }
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            s_base = PlanSum()(s_base, chunk_total);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const PlanCounts total = s_truncated ? s_kept : s_base;
        miss_counts[row] = total.miss_blocks;
        miss_copy_counts[row] = total.miss_runs;
        cluster_copy_counts[row] = total.clusters;
        hit_counts[row] = total.hit_blocks;
        valid_lengths[row] = total.cluster_tokens;
    }
}

void build_cache_aware_retrieval_plan(
    torch::Tensor& selected_clusters,
    torch::Tensor& cluster_offsets,
    torch::Tensor& cluster_sizes,
    torch::Tensor& cache_hash_keys,
    torch::Tensor& cache_hash_values,
    torch::Tensor& miss_offsets,
    torch::Tensor& miss_sizes,
    torch::Tensor& miss_cumsum,
    torch::Tensor& miss_cluster_cumsum,
    torch::Tensor& miss_counts,
    torch::Tensor& miss_copy_offsets,
    torch::Tensor& miss_copy_sizes,
    torch::Tensor& miss_copy_cumsum,
    torch::Tensor& miss_copy_counts,
    torch::Tensor& cluster_copy_offsets,
    torch::Tensor& cluster_copy_sizes,
    torch::Tensor& cluster_copy_cumsum,
    torch::Tensor& cluster_copy_counts,
    torch::Tensor& miss_page_keys,
    torch::Tensor& admit_starts,
    torch::Tensor& hit_offsets,
    torch::Tensor& hit_sizes,
    torch::Tensor& hit_cumsum,
    torch::Tensor& hit_counts,
    torch::Tensor& valid_lengths,
    int groups,
    int nprobe,
    int n_clusters,
    int buffer_blocks,
    int block_size,
    int hash_size,
    int64_t padding_cluster_id
) {
    TORCH_CHECK(selected_clusters.is_cuda(), "selected_clusters must be CUDA");
    TORCH_CHECK(cluster_offsets.is_cuda(), "cluster_offsets must be CUDA");
    TORCH_CHECK(cluster_sizes.is_cuda(), "cluster_sizes must be CUDA");
    TORCH_CHECK(cache_hash_keys.is_cuda(), "cache_hash_keys must be CUDA");
    TORCH_CHECK(cache_hash_values.is_cuda(), "cache_hash_values must be CUDA");
    TORCH_CHECK(miss_offsets.is_cuda(), "miss_offsets must be CUDA");
    TORCH_CHECK(miss_sizes.is_cuda(), "miss_sizes must be CUDA");
    TORCH_CHECK(miss_cumsum.is_cuda(), "miss_cumsum must be CUDA");
    TORCH_CHECK(miss_cluster_cumsum.is_cuda(), "miss_cluster_cumsum must be CUDA");
    TORCH_CHECK(miss_counts.is_cuda(), "miss_counts must be CUDA");
    TORCH_CHECK(miss_copy_offsets.is_cuda(), "miss_copy_offsets must be CUDA");
    TORCH_CHECK(miss_copy_sizes.is_cuda(), "miss_copy_sizes must be CUDA");
    TORCH_CHECK(miss_copy_cumsum.is_cuda(), "miss_copy_cumsum must be CUDA");
    TORCH_CHECK(miss_copy_counts.is_cuda(), "miss_copy_counts must be CUDA");
    TORCH_CHECK(cluster_copy_offsets.is_cuda(), "cluster_copy_offsets must be CUDA");
    TORCH_CHECK(cluster_copy_sizes.is_cuda(), "cluster_copy_sizes must be CUDA");
    TORCH_CHECK(cluster_copy_cumsum.is_cuda(), "cluster_copy_cumsum must be CUDA");
    TORCH_CHECK(cluster_copy_counts.is_cuda(), "cluster_copy_counts must be CUDA");
    TORCH_CHECK(miss_page_keys.is_cuda(), "miss_page_keys must be CUDA");
    TORCH_CHECK(admit_starts.is_cuda(), "admit_starts must be CUDA");
    TORCH_CHECK(hit_offsets.is_cuda(), "hit_offsets must be CUDA");
    TORCH_CHECK(hit_sizes.is_cuda(), "hit_sizes must be CUDA");
    TORCH_CHECK(hit_cumsum.is_cuda(), "hit_cumsum must be CUDA");
    TORCH_CHECK(hit_counts.is_cuda(), "hit_counts must be CUDA");
    TORCH_CHECK(valid_lengths.is_cuda(), "valid_lengths must be CUDA");
    TORCH_CHECK((hash_size & (hash_size - 1)) == 0, "hash_size must be a power of two");

    const auto stream = at::cuda::getCurrentCUDAStream();
    // A zero-width key tensor identifies a direct page table in both native calls.
    const bool direct = cache_hash_keys.dim() == 2 && cache_hash_keys.size(1) == 0;
    TORCH_CHECK(hash_size > 0 && cache_hash_values.dim() == 2 &&
                cache_hash_values.size(0) == groups && cache_hash_values.size(1) == hash_size &&
                cache_hash_values.is_contiguous(), "invalid page table");
    TORCH_CHECK(cache_hash_keys.dim() == 2 && cache_hash_keys.size(0) == groups &&
                (direct ? block_size == 8 : cache_hash_keys.size(1) == hash_size),
                "invalid page lookup layout");
    auto launch = [&](auto mode) {
        build_cache_aware_retrieval_plan_kernel<decltype(mode)::value><<<groups, PLAN_THREADS, 0, stream>>>(
            reinterpret_cast<int64_t*>(selected_clusters.data_ptr<int64_t>()),
            reinterpret_cast<int32_t*>(cluster_offsets.data_ptr<int32_t>()),
            reinterpret_cast<int32_t*>(cluster_sizes.data_ptr<int32_t>()),
            cache_hash_keys.data_ptr<int64_t>(),
            reinterpret_cast<int32_t*>(cache_hash_values.data_ptr<int32_t>()),
            reinterpret_cast<int32_t*>(miss_offsets.data_ptr<int32_t>()),
            reinterpret_cast<int32_t*>(miss_sizes.data_ptr<int32_t>()),
            reinterpret_cast<int32_t*>(miss_cumsum.data_ptr<int32_t>()),
            reinterpret_cast<int32_t*>(miss_cluster_cumsum.data_ptr<int32_t>()),
            reinterpret_cast<int32_t*>(miss_counts.data_ptr<int32_t>()),
            reinterpret_cast<int32_t*>(miss_copy_offsets.data_ptr<int32_t>()),
            reinterpret_cast<int32_t*>(miss_copy_sizes.data_ptr<int32_t>()),
            reinterpret_cast<int32_t*>(miss_copy_cumsum.data_ptr<int32_t>()),
            reinterpret_cast<int32_t*>(miss_copy_counts.data_ptr<int32_t>()),
            reinterpret_cast<int32_t*>(cluster_copy_offsets.data_ptr<int32_t>()),
            reinterpret_cast<int32_t*>(cluster_copy_sizes.data_ptr<int32_t>()),
            reinterpret_cast<int32_t*>(cluster_copy_cumsum.data_ptr<int32_t>()),
            reinterpret_cast<int32_t*>(cluster_copy_counts.data_ptr<int32_t>()),
            reinterpret_cast<int64_t*>(miss_page_keys.data_ptr<int64_t>()),
            reinterpret_cast<int32_t*>(admit_starts.data_ptr<int32_t>()),
            reinterpret_cast<int32_t*>(hit_offsets.data_ptr<int32_t>()),
            reinterpret_cast<int32_t*>(hit_sizes.data_ptr<int32_t>()),
            reinterpret_cast<int32_t*>(hit_cumsum.data_ptr<int32_t>()),
            reinterpret_cast<int32_t*>(hit_counts.data_ptr<int32_t>()),
            reinterpret_cast<int32_t*>(valid_lengths.data_ptr<int32_t>()),
            groups,
            nprobe,
            n_clusters,
            buffer_blocks,
            block_size,
            hash_size,
            padding_cluster_id
        );
    };
    if (direct) launch(std::true_type{});
    else launch(std::false_type{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T>
__global__ void copy_static_chunks_kernel(
    const T* __restrict__ src_keys,
    const T* __restrict__ src_values,
    T* __restrict__ dst_keys,
    T* __restrict__ dst_values,
    int* __restrict__ valid_lengths,
    const int* __restrict__ static_len_ptr,
    int groups,
    int src_vectors_per_group,
    int dst_vectors_per_group,
    int chunks_per_group
) {
    int64_t work = static_cast<int64_t>(blockIdx.x);
    int row = static_cast<int>(work / chunks_per_group);
    int chunk = static_cast<int>(work - static_cast<int64_t>(row) * chunks_per_group);
    if (row >= groups) {
        return;
    }

    int static_len = *static_len_ptr;
    if (chunk == 0 && threadIdx.x == 0) {
        valid_lengths[row] += static_len;
    }
    int vector_start = chunk * CHUNK_SIZE;
    if (vector_start >= static_len) {
        return;
    }
    int remaining = static_len - vector_start;
    int copy_vectors = remaining < CHUNK_SIZE ? remaining : CHUNK_SIZE;
    int copy_elems = copy_vectors * VECTOR_SIZE_CP;

    int64_t src_base = (static_cast<int64_t>(row) * src_vectors_per_group + vector_start) * VECTOR_SIZE_CP;
    int64_t dst_base = (static_cast<int64_t>(row) * dst_vectors_per_group + vector_start) * VECTOR_SIZE_CP;
    for (int idx = threadIdx.x; idx < copy_elems; idx += blockDim.x) {
        dst_keys[dst_base + idx] = src_keys[src_base + idx];
        dst_values[dst_base + idx] = src_values[src_base + idx];
    }
}

// Copy the immutable static prefix plus a logically contiguous generated-KV
// ring window.  The ring is never compacted: `ring_start` is advanced when a
// 16-token chunk becomes a background page.  This replaces the old 512-token
// clone/copy shift on every flush.
__global__ void copy_static_prefix_and_ring_kernel(
    const PTYPE* __restrict__ src_keys,
    const PTYPE* __restrict__ src_values,
    PTYPE* __restrict__ dst_keys,
    PTYPE* __restrict__ dst_values,
    int* __restrict__ valid_lengths,
    int groups,
    int static_prefix,
    int ring_start,
    int ring_tokens,
    int ring_capacity,
    int src_vectors_per_group,
    int dst_vectors_per_group,
    int chunks_per_group
) {
    const int64_t work = static_cast<int64_t>(blockIdx.x);
    const int row = static_cast<int>(work / chunks_per_group);
    const int chunk = static_cast<int>(work - static_cast<int64_t>(row) * chunks_per_group);
    if (row >= groups) return;
    const int total_tokens = static_prefix + ring_tokens;
    if (chunk == 0 && threadIdx.x == 0) valid_lengths[row] += total_tokens;
    const int output_start = chunk * CHUNK_SIZE;
    if (output_start >= total_tokens) return;
    const int copy_vectors = min(CHUNK_SIZE, total_tokens - output_start);
    const int copy_elems = copy_vectors * VECTOR_SIZE_CP;
    for (int linear = threadIdx.x; linear < copy_elems; linear += blockDim.x) {
        const int output_token = output_start + linear / VECTOR_SIZE_CP;
        const int element = linear % VECTOR_SIZE_CP;
        int source_token = output_token;
        if (output_token >= static_prefix) {
            const int ring_offset = output_token - static_prefix;
            source_token = static_prefix + ((ring_start + ring_offset) % ring_capacity);
        }
        const int64_t src = (static_cast<int64_t>(row) * src_vectors_per_group + source_token) * VECTOR_SIZE_CP + element;
        const int64_t dst = (static_cast<int64_t>(row) * dst_vectors_per_group + output_token) * VECTOR_SIZE_CP + element;
        dst_keys[dst] = src_keys[src];
        dst_values[dst] = src_values[src];
    }
}

__global__ void copy_recent_ring_to_spill_kernel(
    const PTYPE* __restrict__ src_keys,
    const PTYPE* __restrict__ src_values,
    const int32_t* __restrict__ src_assignments,
    PTYPE* __restrict__ dst_keys,
    PTYPE* __restrict__ dst_values,
    int32_t* __restrict__ dst_assignments,
    int groups,
    int static_prefix,
    int ring_start,
    int copy_tokens,
    int ring_capacity,
    int src_vectors_per_group,
    int chunks_per_group
) {
    const int64_t work = static_cast<int64_t>(blockIdx.x);
    const int row = static_cast<int>(work / chunks_per_group);
    const int chunk = static_cast<int>(work - static_cast<int64_t>(row) * chunks_per_group);
    if (row >= groups) return;
    const int token_start = chunk * CHUNK_SIZE;
    if (token_start >= copy_tokens) return;
    const int copy_vectors = min(CHUNK_SIZE, copy_tokens - token_start);
    const int copy_elems = copy_vectors * VECTOR_SIZE_CP;
    for (int linear = threadIdx.x; linear < copy_elems; linear += blockDim.x) {
        const int token = token_start + linear / VECTOR_SIZE_CP;
        const int element = linear % VECTOR_SIZE_CP;
        const int source_token = static_prefix + ((ring_start + token) % ring_capacity);
        const int64_t src = (static_cast<int64_t>(row) * src_vectors_per_group + source_token) * VECTOR_SIZE_CP + element;
        const int64_t dst = (static_cast<int64_t>(row) * copy_tokens + token) * VECTOR_SIZE_CP + element;
        dst_keys[dst] = src_keys[src];
        dst_values[dst] = src_values[src];
    }
    for (int token = threadIdx.x; token < copy_vectors; token += blockDim.x) {
        const int output_token = token_start + token;
        const int source_ring_token = (ring_start + output_token) % ring_capacity;
        dst_assignments[static_cast<int64_t>(row) * copy_tokens + output_token] =
            src_assignments[static_cast<int64_t>(row) * ring_capacity + source_ring_token];
    }
}

template <typename T, int MaxBlocks = 0>
__global__ void copy_miss_chunks_kernel(
    const T* __restrict__ src_keys,
    const T* __restrict__ src_values,
    T* __restrict__ dst_keys,
    T* __restrict__ dst_values,
    const int* __restrict__ src_offsets,
    const int* __restrict__ copy_sizes,
    const int* __restrict__ dst_offsets,
    const int* __restrict__ copy_counts,
    const int* __restrict__ static_len_ptr,
    int groups,
    int src_vectors_per_group,
    int dst_vectors_per_group,
    int buffer_blocks
) {
    // A zero limit keeps the selected-cluster grid at one block per descriptor.
    const int blocks = MaxBlocks ? min(buffer_blocks, MaxBlocks) : buffer_blocks;
    const int row = blockIdx.x / blocks;
    const int first = blockIdx.x % blocks;
    if (row >= groups) {
        return;
    }

    // Keep the original descriptor stride, including on graph replays with new counts.
    const int count = min(copy_counts[row], buffer_blocks);
    const int row_base = row * buffer_blocks;
    for (int chunk = first; chunk < count; chunk += blocks) {
        int descriptor_offset = row_base + chunk;
        int copy_vectors = copy_sizes[descriptor_offset];
        if (copy_vectors <= 0) {
            continue;
        }

        int src_vector_start = src_offsets[descriptor_offset];
        int dst_offset = dst_offsets[descriptor_offset];
        int copy_elems = copy_vectors * VECTOR_SIZE_CP;
        int dst_vector_start = *static_len_ptr + dst_offset;

        int64_t src_base = (static_cast<int64_t>(row) * src_vectors_per_group + src_vector_start) * VECTOR_SIZE_CP;
        int64_t dst_base = (static_cast<int64_t>(row) * dst_vectors_per_group + dst_vector_start) * VECTOR_SIZE_CP;
        for (int idx = threadIdx.x; idx < copy_elems; idx += blockDim.x) {
            dst_keys[dst_base + idx] = src_keys[src_base + idx];
            dst_values[dst_base + idx] = src_values[src_base + idx];
        }
    }
}

// Select generated overflow leaves on GPU, then gather their pinned-CPU KV
// pages through UVA.  The worker only publishes immutable leaf metadata; no
// host-side top-k, D2H scalar readback, or decode/worker mutex is required.
template <typename T>
__global__ void gather_selected_overflow_leaves_kernel(
    const int64_t* __restrict__ selected_ids,
    const int32_t* __restrict__ leaf_indices,
    const int32_t* __restrict__ leaf_sizes,
    const T* __restrict__ src_keys,
    const T* __restrict__ src_values,
    T* __restrict__ dst_keys,
    T* __restrict__ dst_values,
    int32_t* __restrict__ valid_lengths,
    int rows,
    int leaves,
    int leaf_size,
    int history_tokens,
    int dim,
    int nprobe,
    int budget,
    int dst_stride
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    extern __shared__ int shared[];
    int* selected = shared;
    int* counts = selected + nprobe;
    int* offsets = counts + nprobe;
    int* old_length_ptr = offsets + nprobe;

    if (threadIdx.x == 0) {
        for (int i = 0; i < nprobe; ++i) {
            selected[i] = static_cast<int>(selected_ids[static_cast<int64_t>(row) * nprobe + i]);
            counts[i] = 0;
            offsets[i] = 0;
        }
        int cursor = 0;
        const int available = max(0, min(budget, dst_stride - valid_lengths[row]));
        for (int pos = 0; pos < nprobe; ++pos) {
            const int leaf = selected[pos];
            const int count = leaf >= 0 ? min(leaf_sizes[row * leaves + leaf], available - cursor) : 0;
            offsets[pos] = cursor;
            counts[pos] = count;
            cursor += count;
        }
        *old_length_ptr = valid_lengths[row];
        valid_lengths[row] += cursor;
    }
    __syncthreads();

    for (int pos = 0; pos < nprobe; ++pos) {
        const int leaf = selected[pos];
        const int count = counts[pos];
        const int offset = offsets[pos];
        if (leaf >= 0 && count > 0) {
            for (int linear = threadIdx.x; linear < count * dim; linear += blockDim.x) {
                const int token_pos = linear / dim;
                const int d = linear - token_pos * dim;
                const int source_token = leaf_indices[(row * leaves + leaf) * leaf_size + token_pos];
                if (source_token >= 0 && source_token < history_tokens) {
                    const int64_t src = (static_cast<int64_t>(row) * history_tokens + source_token) * dim + d;
                    const int64_t dst = (static_cast<int64_t>(row) * dst_stride + *old_length_ptr + offset + token_pos) * dim + d;
                    dst_keys[dst] = src_keys[src];
                    dst_values[dst] = src_values[src];
                }
            }
        }
        __syncthreads();
    }
}

void gather_selected_overflow_leaves(
    torch::Tensor& selected,
    torch::Tensor& leaf_indices,
    torch::Tensor& leaf_sizes,
    torch::Tensor& src_keys,
    torch::Tensor& src_values,
    torch::Tensor& dst_keys,
    torch::Tensor& dst_values,
    torch::Tensor& valid_lengths,
    int nprobe,
    int budget
) {
    TORCH_CHECK(selected.is_cuda() && selected.scalar_type() == torch::kInt64, "selected overflow leaves must be CUDA int64");
    TORCH_CHECK(leaf_indices.is_cuda() && leaf_sizes.is_cuda(), "overflow leaf tables must be CUDA");
    TORCH_CHECK(!src_keys.is_cuda() && !src_values.is_cuda() && src_keys.is_pinned() && src_values.is_pinned(), "overflow KV must be pinned CPU");
    TORCH_CHECK(dst_keys.is_cuda() && dst_values.is_cuda() && valid_lengths.is_cuda(), "overflow outputs must be CUDA");
    TORCH_CHECK(src_keys.scalar_type() == src_values.scalar_type() && src_keys.scalar_type() == dst_keys.scalar_type(), "overflow KV dtype mismatch");
    TORCH_CHECK(dst_values.scalar_type() == dst_keys.scalar_type(), "overflow output dtype mismatch");
    TORCH_CHECK(selected.dim() == 2 && leaf_indices.dim() == 3 && leaf_sizes.dim() == 2, "invalid overflow tensor rank");
    TORCH_CHECK(src_keys.dim() == 3 && src_values.sizes() == src_keys.sizes(), "invalid overflow source KV shape");
    TORCH_CHECK(dst_keys.dim() == 3 && dst_values.sizes() == dst_keys.sizes(), "invalid overflow destination KV shape");
    TORCH_CHECK(leaf_indices.size(0) == selected.size(0) && leaf_sizes.size(0) == selected.size(0) &&
                leaf_indices.size(1) == leaf_sizes.size(1), "overflow leaf row/leaf dimensions mismatch");
    TORCH_CHECK(src_keys.size(0) == selected.size(0) && dst_keys.size(0) == selected.size(0) &&
                src_keys.size(2) == dst_keys.size(2), "overflow KV rows or head dimension mismatch");
    TORCH_CHECK(valid_lengths.numel() == selected.size(0), "overflow valid_lengths row mismatch");
    TORCH_CHECK(selected.is_contiguous() && leaf_indices.is_contiguous() && leaf_sizes.is_contiguous() &&
                src_keys.is_contiguous() && src_values.is_contiguous() && dst_keys.is_contiguous() &&
                dst_values.is_contiguous() && valid_lengths.is_contiguous(), "overflow tensors must be contiguous");
    const int rows = static_cast<int>(selected.size(0));
    const int leaf_size = static_cast<int>(leaf_indices.size(2));
    TORCH_CHECK(nprobe > 0 && nprobe <= 64 && selected.size(1) == nprobe, "invalid selected overflow leaves");
    TORCH_CHECK(budget >= 0 && dst_keys.size(1) >= budget, "invalid overflow budget");
    const size_t shared_bytes = static_cast<size_t>(3 * nprobe + 1) * sizeof(int);
    const auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, src_keys.scalar_type(), "gather_selected_overflow_leaves", [&] {
        gather_selected_overflow_leaves_kernel<scalar_t><<<rows, 256, shared_bytes, stream>>>(
            selected.data_ptr<int64_t>(),
            leaf_indices.data_ptr<int32_t>(), leaf_sizes.data_ptr<int32_t>(),
            src_keys.data_ptr<scalar_t>(), src_values.data_ptr<scalar_t>(),
            dst_keys.data_ptr<scalar_t>(), dst_values.data_ptr<scalar_t>(), valid_lengths.data_ptr<int32_t>(),
            rows, static_cast<int>(leaf_sizes.size(1)), leaf_size, static_cast<int>(src_keys.size(1)),
            static_cast<int>(dst_keys.size(2)), nprobe, budget, static_cast<int>(dst_keys.size(1)));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Gather immutable, published delta pages belonging to the same compact
// clusters selected by the base IMI path.  Page metadata is GPU-resident;
// page KV lives in pinned host memory and is read through UVA.  The kernel
// never consults an in-flight page: publication writes page_counts only after
// the producer's D2H event has completed.
template <typename T>
__global__ void gather_selected_cluster_delta_pages_kernel(
    const int64_t* __restrict__ selected_clusters,
    const int32_t* __restrict__ cluster_tails,
    const int32_t* __restrict__ page_prev,
    const int32_t* __restrict__ page_sizes,
    const T* __restrict__ page_keys,
    const T* __restrict__ page_values,
    T* __restrict__ dst_keys,
    T* __restrict__ dst_values,
    int32_t* __restrict__ valid_lengths,
    int32_t* __restrict__ overflow_flags,
    int rows,
    int nprobe,
    int clusters,
    int pages_per_cluster,
    int total_pages,
    int page_tokens,
    int dim,
    int budget,
    int dst_stride
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    // One CTA per row. Scan contiguous tiles in probe order, never in
    // completion order. One source offset per output token bounds storage
    // even when nprobe is large and most candidates are padding.
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage scratch;
    extern __shared__ int64_t delta_sources[];
    const int tid = threadIdx.x;
    const int initial = valid_lengths[row];
    const int available = max(0, min(budget, dst_stride - initial));
    const int64_t page_base = int64_t(row) * total_pages;
    int used = 0;
    int flag = 0;
    for (int base = 0; base < nprobe; base += 256) {
        const int probe = base + tid;
        int tail = -1;
        if (probe < nprobe) {
            const int64_t cluster = selected_clusters[int64_t(row) * nprobe + probe];
            if (cluster >= 0 && cluster < clusters)
                tail = cluster_tails[int64_t(row) * clusters + cluster];
        }
        // No visible page in this tile: no prefix scan and no UVA reads.
        if (!__syncthreads_or(tail >= 0)) continue;

        int page = tail;
        int tokens = 0;
        for (int j = 0; j < pages_per_cluster && page >= 0; ++j) {
            if (page >= total_pages) {
                flag = 4;
                break;
            }
            const int count = page_sizes[page_base + page];
            if (count < 0 || count > page_tokens) {
                flag = 4;
                break;
            }
            // Saturating each contribution at budget+1 preserves truncation.
            tokens += min(count, budget + 1 - tokens);
            page = page_prev[page_base + page];
        }
        if (page >= 0 && page < total_pages) flag = max(flag, 2);

        int prefix, total;
        Scan(scratch).ExclusiveSum(tokens, prefix, total);
        __syncthreads();
        int offset = used + prefix;
        const int end = min(available, offset + tokens);
        if (used + total > available) flag = max(flag, 1);
        used = min(available, used + total);

        // Revisit only the selected prefix; preserve newest-page-first order.
        page = tail;
        for (int j = 0; j < pages_per_cluster && offset < end; ++j) {
            const int count = min(page_sizes[page_base + page], end - offset);
            const int64_t src = (page_base + page) * page_tokens;
            for (int k = 0; k < count; ++k) delta_sources[offset++] = src + k;
            page = page_prev[page_base + page];
        }
    }
    // Flag values are priorities (4 > 2 > 1), not a bit mask.
    const int bad = __syncthreads_or(flag == 4);
    const int limited = __syncthreads_or(flag == 2);
    const int truncated = __syncthreads_or(flag == 1);
    if (tid == 0) {
        valid_lengths[row] = initial + used;
        overflow_flags[row] = bad ? 4 : limited ? 2 : truncated;
    }
    // Independent warps copy disjoint tokens. No per-page CTA barriers.
    for (int token = tid / 32; token < used; token += 8) {
        const int64_t src = delta_sources[token] * dim;
        const int64_t dst = (int64_t(row) * dst_stride + initial + token) * dim;
        for (int d = tid % 32; d < dim; d += 32) {
            dst_keys[dst + d] = page_keys[src + d];
            dst_values[dst + d] = page_values[src + d];
        }
    }
}

void gather_selected_cluster_delta_pages(
    torch::Tensor& selected_clusters, torch::Tensor& cluster_tails, torch::Tensor& page_prev,
    torch::Tensor& page_sizes, torch::Tensor& page_keys, torch::Tensor& page_values,
    torch::Tensor& dst_keys, torch::Tensor& dst_values, torch::Tensor& valid_lengths,
    torch::Tensor& overflow_flags, int pages_per_cluster, int budget
) {
    TORCH_CHECK(selected_clusters.is_cuda() && selected_clusters.scalar_type() == torch::kInt64, "selected clusters must be CUDA int64");
    TORCH_CHECK(cluster_tails.is_cuda() && page_prev.is_cuda() && page_sizes.is_cuda(), "delta page metadata must be CUDA");
    TORCH_CHECK(!page_keys.is_cuda() && !page_values.is_cuda() && page_keys.is_pinned() && page_values.is_pinned(), "delta page KV must be pinned CPU");
    TORCH_CHECK(dst_keys.is_cuda() && dst_values.is_cuda() && valid_lengths.is_cuda() && overflow_flags.is_cuda(), "delta page outputs must be CUDA");
    TORCH_CHECK(selected_clusters.dim() == 2 && cluster_tails.dim() == 2 && page_prev.dim() == 2 && page_sizes.dim() == 2, "invalid delta page metadata rank");
    TORCH_CHECK(page_keys.dim() == 4 && page_values.sizes() == page_keys.sizes(), "invalid delta page KV shape");
    TORCH_CHECK(dst_keys.dim() == 3 && dst_values.sizes() == dst_keys.sizes(), "invalid delta page output shape");
    TORCH_CHECK(selected_clusters.is_contiguous() && cluster_tails.is_contiguous() && page_prev.is_contiguous() && page_sizes.is_contiguous() && page_keys.is_contiguous() && page_values.is_contiguous() && dst_keys.is_contiguous() && dst_values.is_contiguous() && valid_lengths.is_contiguous() && overflow_flags.is_contiguous(), "delta page tensors must be contiguous");
    const int rows = static_cast<int>(selected_clusters.size(0));
    const int nprobe = static_cast<int>(selected_clusters.size(1));
    const int clusters = static_cast<int>(cluster_tails.size(1));
    const int total_pages = static_cast<int>(page_keys.size(1));
    const int page_tokens = static_cast<int>(page_keys.size(2));
    const int dim = static_cast<int>(page_keys.size(3));
    TORCH_CHECK(overflow_flags.scalar_type() == torch::kInt32 && overflow_flags.numel() == rows, "delta page overflow flags must be int32[rows]");
    TORCH_CHECK(pages_per_cluster > 0 && pages_per_cluster <= total_pages, "invalid pages_per_cluster");
    TORCH_CHECK(rows == cluster_tails.size(0) && rows == page_prev.size(0) && rows == page_sizes.size(0) && rows == page_keys.size(0), "delta page row mismatch");
    TORCH_CHECK(page_prev.size(1) == total_pages && page_sizes.size(1) == total_pages && page_values.size(1) == total_pages && dst_keys.size(0) == rows && dst_keys.size(2) == dim && valid_lengths.numel() == rows, "delta page shape mismatch");
    TORCH_CHECK(budget >= 0 && dst_keys.size(1) >= budget, "invalid delta page budget");
    TORCH_CHECK(nprobe > 0, "delta page nprobe must be positive");
    const size_t shared_bytes = static_cast<size_t>(budget) * sizeof(int64_t);
    const size_t scan_bytes = sizeof(cub::BlockScan<int, 256>::TempStorage);
    int max_shared_bytes = 0;
    const auto shared_status = cudaDeviceGetAttribute(
        // page_keys is pinned CPU memory for UVA, so it has no CUDA device.
        // The kernel executes on the destination/metadata CUDA device.
        &max_shared_bytes, cudaDevAttrMaxSharedMemoryPerBlock, dst_keys.get_device());
    TORCH_CHECK(shared_status == cudaSuccess && shared_bytes + scan_bytes <= static_cast<size_t>(max_shared_bytes),
                "generated delta-page budget exceeds this GPU's per-block shared-memory capacity");
    const auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, page_keys.scalar_type(), "gather_selected_cluster_delta_pages", [&] {
        gather_selected_cluster_delta_pages_kernel<scalar_t><<<rows, 256, shared_bytes, stream>>>(
            selected_clusters.data_ptr<int64_t>(), cluster_tails.data_ptr<int32_t>(), page_prev.data_ptr<int32_t>(), page_sizes.data_ptr<int32_t>(),
            page_keys.data_ptr<scalar_t>(), page_values.data_ptr<scalar_t>(), dst_keys.data_ptr<scalar_t>(), dst_values.data_ptr<scalar_t>(), valid_lengths.data_ptr<int32_t>(),
            overflow_flags.data_ptr<int32_t>(), rows, nprobe, clusters, pages_per_cluster, total_pages, page_tokens, dim, budget, static_cast<int>(dst_keys.size(1)));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T>
__global__ void copy_hit_chunks_kernel(
    const T* __restrict__ src_keys,
    const T* __restrict__ src_values,
    T* __restrict__ dst_keys,
    T* __restrict__ dst_values,
    const int* __restrict__ miss_sizes,
    const int* __restrict__ miss_offsets,
    const int* __restrict__ miss_counts,
    const int* __restrict__ hit_offsets,
    const int* __restrict__ hit_sizes,
    const int* __restrict__ hit_dst_offsets,
    const int* __restrict__ hit_counts,
    const int* __restrict__ static_len_ptr,
    int groups,
    int cache_pages_per_group,
    int dst_vectors_per_group,
    int buffer_blocks
) {
    int64_t work = static_cast<int64_t>(blockIdx.x);
    int row = static_cast<int>(work / buffer_blocks);
    int chunk = static_cast<int>(work - static_cast<int64_t>(row) * buffer_blocks);
    if (row >= groups || chunk >= hit_counts[row]) {
        return;
    }

    int row_base = row * buffer_blocks;
    int descriptor_offset = row_base + chunk;
    int copy_vectors = hit_sizes[descriptor_offset];
    if (copy_vectors <= 0) {
        return;
    }
    int copy_elems = copy_vectors * VECTOR_SIZE_CP;
    int src_page = hit_offsets[descriptor_offset];
    // Hit and miss descriptors already share one destination space.
    int dst_vector_start = *static_len_ptr + hit_dst_offsets[descriptor_offset];

    int64_t src_base = (static_cast<int64_t>(row) * cache_pages_per_group + src_page) * CHUNK_SIZE * VECTOR_SIZE_CP;
    int64_t dst_base = (static_cast<int64_t>(row) * dst_vectors_per_group + dst_vector_start) * VECTOR_SIZE_CP;
    for (int idx = threadIdx.x; idx < copy_elems; idx += blockDim.x) {
        dst_keys[dst_base + idx] = src_keys[src_base + idx];
        dst_values[dst_base + idx] = src_values[src_base + idx];
    }
}

void gather_copy_static_chunks_profile(
    torch::Tensor& key_data,
    torch::Tensor& key_buffer,
    torch::Tensor& value_data,
    torch::Tensor& value_buffer,
    torch::Tensor& valid_lengths,
    int groups,
    int data_length,
    int buffer_length,
    torch::Tensor& copy_vectors
) {
    const int blockSize = BLOCK_SIZE_CP;
    TORCH_CHECK(groups >= 0, "groups must be non-negative");
    TORCH_CHECK(data_length >= 0, "data_length must be non-negative");
    TORCH_CHECK(buffer_length >= 0, "buffer_length must be non-negative");
    if (groups <= 0) {
        return;
    }

    int static_chunks = (data_length + CHUNK_SIZE - 1) / CHUNK_SIZE;
    if (static_chunks <= 0) {
        return;
    }
    int64_t static_work = static_cast<int64_t>(groups) * static_chunks;
    TORCH_CHECK(static_work <= 2147483647LL, "static chunk-parallel gather grid is too large");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    copy_static_chunks_kernel<PTYPE><<<static_cast<int>(static_work), blockSize, 0, stream>>>(
        reinterpret_cast<PTYPE*>(key_data.data_ptr()),
        reinterpret_cast<PTYPE*>(value_data.data_ptr()),
        reinterpret_cast<PTYPE*>(key_buffer.data_ptr()),
        reinterpret_cast<PTYPE*>(value_buffer.data_ptr()),
        reinterpret_cast<int*>(valid_lengths.data_ptr<int32_t>()),
        reinterpret_cast<int*>(copy_vectors.data_ptr<int32_t>()),
        groups,
        data_length,
        buffer_length,
        static_chunks
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gather_copy_static_prefix_and_ring(
    torch::Tensor& key_data,
    torch::Tensor& key_buffer,
    torch::Tensor& value_data,
    torch::Tensor& value_buffer,
    torch::Tensor& valid_lengths,
    int groups,
    int static_prefix,
    int ring_start,
    int ring_tokens,
    int ring_capacity,
    int data_length,
    int buffer_length
) {
    TORCH_CHECK(groups >= 0 && static_prefix >= 0 && ring_start >= 0 && ring_tokens >= 0 && ring_capacity > 0, "invalid generated KV ring parameters");
    TORCH_CHECK(ring_start < ring_capacity && ring_tokens <= ring_capacity, "generated KV ring range is invalid");
    TORCH_CHECK(data_length >= static_prefix + ring_capacity, "generated KV source buffer is too short");
    TORCH_CHECK(buffer_length >= static_prefix + ring_tokens, "generated KV destination buffer is too short");
    TORCH_CHECK(key_data.is_cuda() && value_data.is_cuda() && key_buffer.is_cuda() && value_buffer.is_cuda() && valid_lengths.is_cuda(), "generated KV ring copy tensors must be CUDA");
    TORCH_CHECK(key_data.is_contiguous() && value_data.is_contiguous() && key_buffer.is_contiguous() && value_buffer.is_contiguous() && valid_lengths.is_contiguous(), "generated KV ring copy tensors must be contiguous");
    TORCH_CHECK(key_data.scalar_type() == value_data.scalar_type() && key_data.scalar_type() == key_buffer.scalar_type() && key_data.scalar_type() == value_buffer.scalar_type(), "generated KV ring copy dtype mismatch");
    const int total_tokens = static_prefix + ring_tokens;
    if (groups <= 0 || total_tokens <= 0) return;
    const int chunks = (total_tokens + CHUNK_SIZE - 1) / CHUNK_SIZE;
    const int64_t work = static_cast<int64_t>(groups) * chunks;
    TORCH_CHECK(work <= 2147483647LL, "generated KV ring gather grid is too large");
    const auto stream = at::cuda::getCurrentCUDAStream();
    // PTYPE is the vectorized 8-byte load/store unit (int2), whereas each
    // BF16/FP16 tensor element is 2 bytes.  Comparing against sizeof(PTYPE)
    // rejects every valid KV tensor before the kernel launches.
    TORCH_CHECK(key_data.element_size() == DATA_BYTES, "generated KV ring copy requires BF16 or FP16");
    copy_static_prefix_and_ring_kernel<<<static_cast<int>(work), BLOCK_SIZE_CP, 0, stream>>>(
        reinterpret_cast<PTYPE*>(key_data.data_ptr()), reinterpret_cast<PTYPE*>(value_data.data_ptr()),
        reinterpret_cast<PTYPE*>(key_buffer.data_ptr()), reinterpret_cast<PTYPE*>(value_buffer.data_ptr()),
        reinterpret_cast<int*>(valid_lengths.data_ptr<int32_t>()), groups, static_prefix, ring_start,
        ring_tokens, ring_capacity, data_length, buffer_length, chunks);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void copy_recent_ring_to_spill(
    torch::Tensor& key_data,
    torch::Tensor& value_data,
    torch::Tensor& assignment_ring,
    torch::Tensor& spill_keys,
    torch::Tensor& spill_values,
    torch::Tensor& spill_assignments,
    int groups,
    int static_prefix,
    int ring_start,
    int copy_tokens,
    int ring_capacity,
    int data_length
) {
    TORCH_CHECK(groups >= 0 && static_prefix >= 0 && ring_start >= 0 && copy_tokens > 0 && ring_capacity > 0, "invalid generated spill ring parameters");
    TORCH_CHECK(ring_start < ring_capacity && copy_tokens <= ring_capacity && data_length >= static_prefix + ring_capacity, "generated spill ring range is invalid");
    TORCH_CHECK(key_data.is_cuda() && value_data.is_cuda() && assignment_ring.is_cuda() && spill_keys.is_cuda() && spill_values.is_cuda() && spill_assignments.is_cuda(), "generated spill copy tensors must be CUDA");
    TORCH_CHECK(key_data.is_contiguous() && value_data.is_contiguous() && assignment_ring.is_contiguous() && spill_keys.is_contiguous() && spill_values.is_contiguous() && spill_assignments.is_contiguous(), "generated spill copy tensors must be contiguous");
    TORCH_CHECK(key_data.scalar_type() == value_data.scalar_type() && key_data.scalar_type() == spill_keys.scalar_type() && key_data.scalar_type() == spill_values.scalar_type(), "generated spill KV dtype mismatch");
    TORCH_CHECK(assignment_ring.scalar_type() == torch::kInt32 && spill_assignments.scalar_type() == torch::kInt32, "generated spill assignments must be int32");
    TORCH_CHECK(assignment_ring.numel() == static_cast<int64_t>(groups) * ring_capacity && spill_assignments.numel() == static_cast<int64_t>(groups) * copy_tokens, "generated spill assignment shape mismatch");
    TORCH_CHECK(spill_keys.numel() == static_cast<int64_t>(groups) * copy_tokens * (key_data.numel() / (static_cast<int64_t>(groups) * data_length)), "generated spill key shape mismatch");
    TORCH_CHECK(spill_values.sizes() == spill_keys.sizes(), "generated spill value shape mismatch");
    const int chunks = (copy_tokens + CHUNK_SIZE - 1) / CHUNK_SIZE;
    const int64_t work = static_cast<int64_t>(groups) * chunks;
    TORCH_CHECK(work <= 2147483647LL, "generated spill gather grid is too large");
    const auto stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(key_data.element_size() == DATA_BYTES, "generated spill copy requires BF16 or FP16");
    copy_recent_ring_to_spill_kernel<<<static_cast<int>(work), BLOCK_SIZE_CP, 0, stream>>>(
        reinterpret_cast<PTYPE*>(key_data.data_ptr()), reinterpret_cast<PTYPE*>(value_data.data_ptr()),
        assignment_ring.data_ptr<int32_t>(), reinterpret_cast<PTYPE*>(spill_keys.data_ptr()),
        reinterpret_cast<PTYPE*>(spill_values.data_ptr()), spill_assignments.data_ptr<int32_t>(),
        groups, static_prefix, ring_start, copy_tokens, ring_capacity, data_length, chunks);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gather_copy_miss_chunks_profile(
    torch::Tensor& key_data,
    torch::Tensor& key_buffer,
    torch::Tensor& value_data,
    torch::Tensor& value_buffer,
    torch::Tensor& data_offsets,
    torch::Tensor& data_copy_sizes,
    torch::Tensor& buffer_offsets,
    torch::Tensor& copy_chunks,
    int groups,
    int data_length,
    int buffer_length,
    int offset_length,
    torch::Tensor& copy_vectors1
) {
    const int blockSize = BLOCK_SIZE_CP;
    TORCH_CHECK(groups >= 0, "groups must be non-negative");
    TORCH_CHECK(data_length >= 0, "data_length must be non-negative");
    TORCH_CHECK(buffer_length >= 0, "buffer_length must be non-negative");
    TORCH_CHECK(offset_length >= 0, "offset_length must be non-negative");
    if (groups <= 0 || offset_length <= 0) {
        return;
    }

    int64_t retrieval_work = static_cast<int64_t>(groups) * offset_length;
    TORCH_CHECK(retrieval_work <= 2147483647LL, "retrieval chunk-parallel gather grid is too large");

    constexpr int max_blocks = 64;
    retrieval_work = static_cast<int64_t>(groups) * std::min(offset_length, max_blocks);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    copy_miss_chunks_kernel<PTYPE, max_blocks><<<static_cast<int>(retrieval_work), blockSize, 0, stream>>>(
        reinterpret_cast<PTYPE*>(key_data.data_ptr()),
        reinterpret_cast<PTYPE*>(value_data.data_ptr()),
        reinterpret_cast<PTYPE*>(key_buffer.data_ptr()),
        reinterpret_cast<PTYPE*>(value_buffer.data_ptr()),
        reinterpret_cast<int*>(data_offsets.data_ptr<int32_t>()),
        reinterpret_cast<int*>(data_copy_sizes.data_ptr<int32_t>()),
        reinterpret_cast<int*>(buffer_offsets.data_ptr<int32_t>()),
        reinterpret_cast<int*>(copy_chunks.data_ptr<int32_t>()),
        reinterpret_cast<int*>(copy_vectors1.data_ptr<int32_t>()),
        groups,
        data_length,
        buffer_length,
        offset_length
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gather_copy_selected_clusters_profile(
    torch::Tensor& key_data,
    torch::Tensor& key_buffer,
    torch::Tensor& value_data,
    torch::Tensor& value_buffer,
    torch::Tensor& data_offsets,
    torch::Tensor& data_copy_sizes,
    torch::Tensor& buffer_offsets,
    torch::Tensor& copy_chunks,
    int groups,
    int data_length,
    int buffer_length,
    int offset_length,
    torch::Tensor& copy_vectors1
) {
    const int blockSize = BLOCK_SIZE_CP;
    TORCH_CHECK(groups >= 0, "groups must be non-negative");
    TORCH_CHECK(data_length >= 0, "data_length must be non-negative");
    TORCH_CHECK(buffer_length >= 0, "buffer_length must be non-negative");
    TORCH_CHECK(offset_length >= 0, "offset_length must be non-negative");
    if (groups <= 0 || offset_length <= 0) {
        return;
    }

    int64_t retrieval_work = static_cast<int64_t>(groups) * offset_length;
    TORCH_CHECK(retrieval_work <= 2147483647LL, "selected-cluster copy grid is too large");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    copy_miss_chunks_kernel<PTYPE><<<static_cast<int>(retrieval_work), blockSize, 0, stream>>>(
        reinterpret_cast<PTYPE*>(key_data.data_ptr()),
        reinterpret_cast<PTYPE*>(value_data.data_ptr()),
        reinterpret_cast<PTYPE*>(key_buffer.data_ptr()),
        reinterpret_cast<PTYPE*>(value_buffer.data_ptr()),
        reinterpret_cast<int*>(data_offsets.data_ptr<int32_t>()),
        reinterpret_cast<int*>(data_copy_sizes.data_ptr<int32_t>()),
        reinterpret_cast<int*>(buffer_offsets.data_ptr<int32_t>()),
        reinterpret_cast<int*>(copy_chunks.data_ptr<int32_t>()),
        reinterpret_cast<int*>(copy_vectors1.data_ptr<int32_t>()),
        groups,
        data_length,
        buffer_length,
        offset_length
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gather_copy_hit_chunks_profile(
    torch::Tensor& key_data,
    torch::Tensor& key_buffer,
    torch::Tensor& value_data,
    torch::Tensor& value_buffer,
    torch::Tensor& miss_sizes,
    torch::Tensor& miss_offsets,
    torch::Tensor& miss_counts,
    torch::Tensor& hit_offsets,
    torch::Tensor& hit_sizes,
    torch::Tensor& hit_dst_offsets,
    torch::Tensor& hit_counts,
    int groups,
    int cache_pages_per_group,
    int buffer_length,
    int offset_length,
    torch::Tensor& copy_vectors1
) {
    const int blockSize = BLOCK_SIZE_CP;
    TORCH_CHECK(groups >= 0, "groups must be non-negative");
    TORCH_CHECK(cache_pages_per_group >= 0, "cache_pages_per_group must be non-negative");
    TORCH_CHECK(buffer_length >= 0, "buffer_length must be non-negative");
    TORCH_CHECK(offset_length >= 0, "offset_length must be non-negative");
    if (groups <= 0 || offset_length <= 0) {
        return;
    }

    int64_t retrieval_work = static_cast<int64_t>(groups) * offset_length;
    TORCH_CHECK(retrieval_work <= 2147483647LL, "retrieval chunk-parallel gather grid is too large");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    copy_hit_chunks_kernel<PTYPE><<<static_cast<int>(retrieval_work), blockSize, 0, stream>>>(
        reinterpret_cast<PTYPE*>(key_data.data_ptr()),
        reinterpret_cast<PTYPE*>(value_data.data_ptr()),
        reinterpret_cast<PTYPE*>(key_buffer.data_ptr()),
        reinterpret_cast<PTYPE*>(value_buffer.data_ptr()),
        reinterpret_cast<int*>(miss_sizes.data_ptr<int32_t>()),
        reinterpret_cast<int*>(miss_offsets.data_ptr<int32_t>()),
        reinterpret_cast<int*>(miss_counts.data_ptr<int32_t>()),
        reinterpret_cast<int*>(hit_offsets.data_ptr<int32_t>()),
        reinterpret_cast<int*>(hit_sizes.data_ptr<int32_t>()),
        reinterpret_cast<int*>(hit_dst_offsets.data_ptr<int32_t>()),
        reinterpret_cast<int*>(hit_counts.data_ptr<int32_t>()),
        reinterpret_cast<int*>(copy_vectors1.data_ptr<int32_t>()),
        groups,
        cache_pages_per_group,
        buffer_length,
        offset_length
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("supports_direct_pages") = true;
    m.def("gather_selected_overflow_leaves", &gather_selected_overflow_leaves, "GPU select and UVA gather generated overflow leaves",
          py::arg("selected"), py::arg("leaf_indices"), py::arg("leaf_sizes"),
          py::arg("src_keys"), py::arg("src_values"), py::arg("dst_keys"), py::arg("dst_values"), py::arg("valid_lengths"),
          py::arg("nprobe"), py::arg("budget"));
    m.def("gather_selected_cluster_delta_pages", &gather_selected_cluster_delta_pages, "GPU gather published IMI delta pages",
        py::arg("selected_clusters"), py::arg("cluster_tails"), py::arg("page_prev"), py::arg("page_sizes"),
          py::arg("page_keys"), py::arg("page_values"), py::arg("dst_keys"), py::arg("dst_values"), py::arg("valid_lengths"),
          py::arg("overflow_flags"), py::arg("pages_per_cluster"), py::arg("budget"));
    m.def("gather_copy_static_chunks_profile", &gather_copy_static_chunks_profile, "Profile-only static chunk copy (CUDA)",
    py::arg("key_data"), py::arg("key_buffer"), py::arg("value_data"), py::arg("value_buffer"),
    py::arg("valid_lengths"), py::arg("groups"), py::arg("data_length"), py::arg("buffer_length"),
    py::arg("copy_vectors")),
    m.def("gather_copy_static_prefix_and_ring", &gather_copy_static_prefix_and_ring,
        "GPU gather for an immutable static prefix plus a logical recent-KV ring",
        py::arg("key_data"), py::arg("key_buffer"), py::arg("value_data"), py::arg("value_buffer"),
        py::arg("valid_lengths"), py::arg("groups"), py::arg("static_prefix"), py::arg("ring_start"),
        py::arg("ring_tokens"), py::arg("ring_capacity"), py::arg("data_length"), py::arg("buffer_length"));
    m.def("copy_recent_ring_to_spill", &copy_recent_ring_to_spill,
        "GPU copy the oldest generated-KV ring window and its assignments into a spill slot",
        py::arg("key_data"), py::arg("value_data"), py::arg("assignment_ring"),
        py::arg("spill_keys"), py::arg("spill_values"), py::arg("spill_assignments"),
        py::arg("groups"), py::arg("static_prefix"), py::arg("ring_start"), py::arg("copy_tokens"),
        py::arg("ring_capacity"), py::arg("data_length"));

    m.def("gather_copy_miss_chunks_profile", &gather_copy_miss_chunks_profile, "Profile-only miss chunk copy (CUDA)",
    py::arg("key_data"), py::arg("key_buffer"), py::arg("value_data"), py::arg("value_buffer"),
    py::arg("data_offsets"), py::arg("data_copy_sizes"), py::arg("buffer_offsets"), py::arg("copy_chunks"),
    py::arg("groups"), py::arg("data_length"), py::arg("buffer_length"), py::arg("offset_length"),
    py::arg("copy_vectors1")),

    m.def("gather_copy_selected_clusters_profile", &gather_copy_selected_clusters_profile, "Selected-cluster contiguous UVA copy (CUDA)",
    py::arg("key_data"), py::arg("key_buffer"), py::arg("value_data"), py::arg("value_buffer"),
    py::arg("data_offsets"), py::arg("data_copy_sizes"), py::arg("buffer_offsets"), py::arg("copy_chunks"),
    py::arg("groups"), py::arg("data_length"), py::arg("buffer_length"), py::arg("offset_length"),
    py::arg("copy_vectors1")),

    m.def("gather_copy_hit_chunks_profile", &gather_copy_hit_chunks_profile, "Profile-only hit chunk copy (CUDA)",
    py::arg("key_data"), py::arg("key_buffer"), py::arg("value_data"), py::arg("value_buffer"),
    py::arg("miss_sizes"), py::arg("miss_offsets"), py::arg("miss_counts"),
    py::arg("hit_offsets"), py::arg("hit_sizes"), py::arg("hit_dst_offsets"), py::arg("hit_counts"),
    py::arg("groups"), py::arg("cache_pages_per_group"), py::arg("buffer_length"), py::arg("offset_length"),
    py::arg("copy_vectors1")),

    m.def("build_cache_aware_retrieval_plan", &build_cache_aware_retrieval_plan, "Build GPU cache-aware retrieval descriptors (CUDA)",
    py::arg("selected_clusters"), py::arg("cluster_offsets"), py::arg("cluster_sizes"),
    py::arg("cache_hash_keys"), py::arg("cache_hash_values"),
    py::arg("miss_offsets"), py::arg("miss_sizes"), py::arg("miss_cumsum"), py::arg("miss_cluster_cumsum"), py::arg("miss_counts"),
    py::arg("miss_copy_offsets"), py::arg("miss_copy_sizes"), py::arg("miss_copy_cumsum"), py::arg("miss_copy_counts"),
    py::arg("cluster_copy_offsets"), py::arg("cluster_copy_sizes"), py::arg("cluster_copy_cumsum"), py::arg("cluster_copy_counts"),
    py::arg("miss_page_keys"), py::arg("admit_starts"), py::arg("hit_offsets"), py::arg("hit_sizes"), py::arg("hit_cumsum"), py::arg("hit_counts"),
    py::arg("valid_lengths"), py::arg("groups"), py::arg("nprobe"), py::arg("n_clusters"),
    py::arg("buffer_blocks"), py::arg("block_size"), py::arg("hash_size"), py::arg("padding_cluster_id"));
}
