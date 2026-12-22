/**
 * Python wrappers for AdaptiveIMI decode compute kernels.
 */

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/Optional.h>
#include <limits>

namespace imi_decode {

void fused_query_group_similarities_bf16(
    const void* query_grouped,
    const float* centroids,
    float* similarities,
    int num_query_groups,
    int n_clusters,
    int kv_heads,
    int dim,
    cudaStream_t stream = 0
);

void fused_query_group_similarities_fp16(
    const void* query_grouped,
    const float* centroids,
    float* similarities,
    int num_query_groups,
    int n_clusters,
    int kv_heads,
    int dim,
    cudaStream_t stream = 0
);

void apply_budget_after_topk(
    const int64_t* topk_indices,
    const int32_t* cluster_sizes,
    int64_t* selected,
    int64_t selected_stride0,
    int rows,
    int nprobe,
    int n_centroids,
    int max_retrieval_tokens,
    int64_t padding_cluster_id,
    cudaStream_t stream = 0
);

void route_generated_token_and_update_bf16(const void*, float*, const bool*, const int32_t*, int32_t*, int32_t*, int, int, int, int, int, cudaStream_t);
void route_generated_token_and_update_fp16(const void*, float*, const bool*, const int32_t*, int32_t*, int32_t*, int, int, int, int, int, cudaStream_t);
void route_generated_chunk_assignments_bf16(const void*, const float*, const bool*, int32_t*, int, int, int, int, cudaStream_t);
void route_generated_chunk_assignments_fp16(const void*, const float*, const bool*, int32_t*, int, int, int, int, cudaStream_t);
void publish_generated_page_metadata(const int32_t*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int32_t*, int32_t*, int32_t*, int, int, int, int, cudaStream_t);
void publish_generated_commit_bf16(const int32_t*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, const void*, const int32_t*, int32_t*, int32_t*, int32_t*, float*, int32_t*, int, int, int, int, int, int, cudaStream_t);
void publish_generated_commit_fp16(const int32_t*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, const void*, const int32_t*, int32_t*, int32_t*, int32_t*, float*, int32_t*, int, int, int, int, int, int, cudaStream_t);

torch::Tensor fused_query_group_similarities(
    const torch::Tensor& query_grouped,
    const torch::Tensor& centroids,
    c10::optional<torch::Tensor> out_tensor
) {
    TORCH_CHECK(query_grouped.is_cuda(), "query_grouped must be on GPU");
    TORCH_CHECK(centroids.is_cuda(), "centroids must be on GPU");
    TORCH_CHECK(query_grouped.dim() == 3, "query_grouped must be 3D");
    TORCH_CHECK(centroids.dim() == 3, "centroids must be 3D");
    TORCH_CHECK(centroids.scalar_type() == torch::kFloat32, "centroids must be FP32");
    TORCH_CHECK(query_grouped.is_contiguous(), "query_grouped must be contiguous");
    TORCH_CHECK(centroids.is_contiguous(), "centroids must be contiguous");

    constexpr int64_t int_max = static_cast<int64_t>(std::numeric_limits<int>::max());
    TORCH_CHECK(query_grouped.size(0) <= int_max, "query_grouped kv_heads exceeds int range");
    TORCH_CHECK(query_grouped.size(1) <= int_max, "query_grouped groups exceeds int range");
    TORCH_CHECK(query_grouped.size(2) <= int_max, "query_grouped dim exceeds int range");
    TORCH_CHECK(centroids.size(1) <= int_max, "centroids n_clusters exceeds int range");

    const int kv_heads = static_cast<int>(query_grouped.size(0));
    const int groups = static_cast<int>(query_grouped.size(1));
    const int dim = static_cast<int>(query_grouped.size(2));
    const int n_clusters = static_cast<int>(centroids.size(1));

    TORCH_CHECK(centroids.size(0) == kv_heads, "centroids kv_heads mismatch");
    TORCH_CHECK(centroids.size(2) == dim, "centroids dim mismatch");

    torch::Tensor similarities;
    if (out_tensor.has_value() && out_tensor->defined()) {
        auto out = out_tensor.value();
        TORCH_CHECK(out.is_cuda(), "fused_query_group_similarities: out tensor must be on GPU");
        TORCH_CHECK(out.scalar_type() == torch::kFloat32, "fused_query_group_similarities: out tensor must be FP32");
        TORCH_CHECK(out.dim() == 2, "fused_query_group_similarities: out tensor must be 2D");
        TORCH_CHECK(out.size(0) >= kv_heads && out.size(1) >= n_clusters,
                    "fused_query_group_similarities: out tensor shape insufficient");
        similarities = out.narrow(0, 0, kv_heads).narrow(1, 0, n_clusters);
    } else {
        similarities = torch::empty(
            {kv_heads, n_clusters},
            torch::TensorOptions().dtype(torch::kFloat32).device(query_grouped.device())
        );
    }

    c10::cuda::CUDAGuard device_guard(query_grouped.device());
    auto stream = c10::cuda::getCurrentCUDAStream(query_grouped.get_device());

    if (query_grouped.scalar_type() == torch::kBFloat16) {
        fused_query_group_similarities_bf16(
            query_grouped.data_ptr(),
            centroids.data_ptr<float>(),
            similarities.data_ptr<float>(),
            groups,
            n_clusters,
            kv_heads,
            dim,
            stream.stream()
        );
    } else if (query_grouped.scalar_type() == torch::kFloat16) {
        fused_query_group_similarities_fp16(
            query_grouped.data_ptr(),
            centroids.data_ptr<float>(),
            similarities.data_ptr<float>(),
            groups,
            n_clusters,
            kv_heads,
            dim,
            stream.stream()
        );
    } else {
        TORCH_CHECK(false, "fused_query_group_similarities: query dtype must be BF16 or FP16");
    }

    return similarities;
}

torch::Tensor apply_budget_after_topk(
    const torch::Tensor& topk_indices,
    const torch::Tensor& cluster_sizes,
    int64_t max_retrieval_tokens,
    int64_t padding_cluster_id,
    c10::optional<torch::Tensor> out_tensor
) {
    TORCH_CHECK(topk_indices.is_cuda(), "topk_indices must be on GPU");
    TORCH_CHECK(cluster_sizes.is_cuda(), "cluster_sizes must be on GPU");
    TORCH_CHECK(topk_indices.dim() == 2, "topk_indices must be 2D");
    TORCH_CHECK(cluster_sizes.dim() == 2, "cluster_sizes must be 2D");
    TORCH_CHECK(topk_indices.scalar_type() == torch::kInt64, "topk_indices must be int64");
    TORCH_CHECK(cluster_sizes.scalar_type() == torch::kInt32, "cluster_sizes must be int32");
    TORCH_CHECK(topk_indices.is_contiguous(), "topk_indices must be contiguous");
    TORCH_CHECK(cluster_sizes.is_contiguous(), "cluster_sizes must be contiguous");
    TORCH_CHECK(cluster_sizes.size(0) == topk_indices.size(0), "row count mismatch");
    TORCH_CHECK(max_retrieval_tokens >= 0, "max_retrieval_tokens must be non-negative");

    const int rows = static_cast<int>(topk_indices.size(0));
    const int nprobe = static_cast<int>(topk_indices.size(1));
    const int n_centroids = static_cast<int>(cluster_sizes.size(1));

    torch::Tensor selected;
    if (out_tensor.has_value() && out_tensor->defined()) {
        auto out = out_tensor.value();
        TORCH_CHECK(out.is_cuda(), "apply_budget_after_topk: out tensor must be on GPU");
        TORCH_CHECK(out.scalar_type() == torch::kInt64, "apply_budget_after_topk: out tensor must be int64");
        TORCH_CHECK(out.dim() == 2, "apply_budget_after_topk: out tensor must be 2D");
        TORCH_CHECK(out.stride(1) == 1, "apply_budget_after_topk: out tensor must have contiguous columns");
        TORCH_CHECK(out.size(0) >= rows && out.size(1) >= nprobe,
                    "apply_budget_after_topk: out tensor shape insufficient");
        selected = out.narrow(0, 0, rows).narrow(1, 0, nprobe);
    } else {
        selected = torch::empty_like(topk_indices);
    }

    c10::cuda::CUDAGuard device_guard(topk_indices.device());
    auto stream = c10::cuda::getCurrentCUDAStream(topk_indices.get_device());
    apply_budget_after_topk(
        topk_indices.data_ptr<int64_t>(),
        cluster_sizes.data_ptr<int32_t>(),
        selected.data_ptr<int64_t>(),
        selected.stride(0),
        rows,
        nprobe,
        n_centroids,
        static_cast<int>(max_retrieval_tokens),
        padding_cluster_id,
        stream.stream()
    );

    return selected;
}

void route_generated_token_and_update(
    const torch::Tensor& keys,
    const torch::Tensor& centroids,
    const torch::Tensor& centroid_mask,
    const torch::Tensor& base_cluster_counts,
    const torch::Tensor& generated_cluster_counts,
    const torch::Tensor& assignment_ring,
    int64_t assignment_column
) {
    TORCH_CHECK(keys.is_cuda() && centroids.is_cuda() && centroid_mask.is_cuda(), "generated routing inputs must be CUDA");
    TORCH_CHECK(base_cluster_counts.is_cuda() && generated_cluster_counts.is_cuda() && assignment_ring.is_cuda(), "generated routing state must be CUDA");
    TORCH_CHECK(keys.dim() == 2 && centroids.dim() == 3 && centroid_mask.dim() == 2, "invalid generated routing rank");
    TORCH_CHECK(base_cluster_counts.dim() == 2 && generated_cluster_counts.dim() == 2 && assignment_ring.dim() == 2, "invalid generated routing state rank");
    TORCH_CHECK(keys.is_contiguous() && centroids.is_contiguous() && centroid_mask.is_contiguous() && base_cluster_counts.is_contiguous() && generated_cluster_counts.is_contiguous() && assignment_ring.is_contiguous(), "generated routing tensors must be contiguous");
    TORCH_CHECK(centroids.scalar_type() == torch::kFloat32 && centroid_mask.scalar_type() == torch::kBool, "invalid generated routing centroid state");
    TORCH_CHECK(base_cluster_counts.scalar_type() == torch::kInt32 && generated_cluster_counts.scalar_type() == torch::kInt32 && assignment_ring.scalar_type() == torch::kInt32, "generated routing count tensors must be int32");
    const int rows = static_cast<int>(keys.size(0));
    const int dim = static_cast<int>(keys.size(1));
    const int clusters = static_cast<int>(centroids.size(1));
    const int ring_stride = static_cast<int>(assignment_ring.size(1));
    TORCH_CHECK(centroids.size(0) == rows && centroids.size(2) == dim, "generated routing centroid shape mismatch");
    TORCH_CHECK(centroid_mask.size(0) == rows && centroid_mask.size(1) == clusters, "generated routing mask shape mismatch");
    TORCH_CHECK(base_cluster_counts.sizes() == generated_cluster_counts.sizes() && base_cluster_counts.size(0) == rows && base_cluster_counts.size(1) == clusters, "generated routing count shape mismatch");
    TORCH_CHECK(ring_stride > 0 && assignment_column >= 0 && assignment_column < ring_stride, "generated routing assignment column is out of range");
    c10::cuda::CUDAGuard device_guard(keys.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(keys.get_device());
    if (keys.scalar_type() == torch::kBFloat16) {
        route_generated_token_and_update_bf16(keys.data_ptr(), centroids.data_ptr<float>(), centroid_mask.data_ptr<bool>(), base_cluster_counts.data_ptr<int32_t>(), generated_cluster_counts.data_ptr<int32_t>(), assignment_ring.data_ptr<int32_t>(), rows, clusters, dim, ring_stride, static_cast<int>(assignment_column), stream.stream());
    } else if (keys.scalar_type() == torch::kFloat16) {
        route_generated_token_and_update_fp16(keys.data_ptr(), centroids.data_ptr<float>(), centroid_mask.data_ptr<bool>(), base_cluster_counts.data_ptr<int32_t>(), generated_cluster_counts.data_ptr<int32_t>(), assignment_ring.data_ptr<int32_t>(), rows, clusters, dim, ring_stride, static_cast<int>(assignment_column), stream.stream());
    } else {
        TORCH_CHECK(false, "generated routing keys must be BF16 or FP16");
    }
}

void route_generated_chunk_assignments(
    const torch::Tensor& keys,
    const torch::Tensor& centroids,
    const torch::Tensor& centroid_mask,
    const torch::Tensor& assignments
) {
    TORCH_CHECK(keys.is_cuda() && centroids.is_cuda() && centroid_mask.is_cuda() && assignments.is_cuda(), "generated chunk routing tensors must be CUDA");
    TORCH_CHECK(keys.dim() == 3 && centroids.dim() == 3 && centroid_mask.dim() == 2 && assignments.dim() == 2, "invalid generated chunk routing rank");
    TORCH_CHECK(keys.is_contiguous() && centroids.is_contiguous() && centroid_mask.is_contiguous() && assignments.is_contiguous(), "generated chunk routing tensors must be contiguous");
    TORCH_CHECK(centroids.scalar_type() == torch::kFloat32 && centroid_mask.scalar_type() == torch::kBool && assignments.scalar_type() == torch::kInt32, "invalid generated chunk routing dtype");
    const int rows = static_cast<int>(keys.size(0));
    const int tokens = static_cast<int>(keys.size(1));
    const int dim = static_cast<int>(keys.size(2));
    const int clusters = static_cast<int>(centroids.size(1));
    TORCH_CHECK(centroids.size(0) == rows && centroids.size(2) == dim, "generated chunk centroid shape mismatch");
    TORCH_CHECK(centroid_mask.size(0) == rows && centroid_mask.size(1) == clusters, "generated chunk mask shape mismatch");
    TORCH_CHECK(assignments.size(0) == rows && assignments.size(1) == tokens, "generated chunk assignment shape mismatch");
    c10::cuda::CUDAGuard device_guard(keys.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(keys.get_device());
    if (keys.scalar_type() == torch::kBFloat16) {
        route_generated_chunk_assignments_bf16(keys.data_ptr(), centroids.data_ptr<float>(), centroid_mask.data_ptr<bool>(), assignments.data_ptr<int32_t>(), rows, tokens, clusters, dim, stream.stream());
    } else if (keys.scalar_type() == torch::kFloat16) {
        route_generated_chunk_assignments_fp16(keys.data_ptr(), centroids.data_ptr<float>(), centroid_mask.data_ptr<bool>(), assignments.data_ptr<int32_t>(), rows, tokens, clusters, dim, stream.stream());
    } else {
        TORCH_CHECK(false, "generated chunk keys must be BF16 or FP16");
    }
}

void publish_generated_page_metadata(
    const torch::Tensor& cluster_ids,
    const torch::Tensor& cluster_tails_in,
    const torch::Tensor& page_ids,
    const torch::Tensor& page_prev_in,
    const torch::Tensor& page_sizes_in,
    const torch::Tensor& cluster_tails_out,
    const torch::Tensor& page_prev_out,
    const torch::Tensor& page_sizes_out
) {
    TORCH_CHECK(cluster_ids.is_cuda() && cluster_tails_in.is_cuda() && page_ids.is_cuda() && page_prev_in.is_cuda() && page_sizes_in.is_cuda(), "generated page commit inputs must be CUDA");
    TORCH_CHECK(cluster_tails_out.is_cuda() && page_prev_out.is_cuda() && page_sizes_out.is_cuda(), "generated page commit state must be CUDA");
    TORCH_CHECK(cluster_ids.dim() == 2 && cluster_tails_in.sizes() == cluster_ids.sizes() && page_ids.sizes() == cluster_ids.sizes() && page_prev_in.sizes() == cluster_ids.sizes() && page_sizes_in.sizes() == cluster_ids.sizes(), "generated page commit input shape mismatch");
    TORCH_CHECK(cluster_tails_out.dim() == 2 && page_prev_out.dim() == 2 && page_sizes_out.sizes() == page_prev_out.sizes(), "generated page commit state shape mismatch");
    TORCH_CHECK(cluster_ids.is_contiguous() && cluster_tails_in.is_contiguous() && page_ids.is_contiguous() && page_prev_in.is_contiguous() && page_sizes_in.is_contiguous() && cluster_tails_out.is_contiguous() && page_prev_out.is_contiguous() && page_sizes_out.is_contiguous(), "generated page commit tensors must be contiguous");
    TORCH_CHECK(cluster_ids.scalar_type() == torch::kInt32 && cluster_tails_in.scalar_type() == torch::kInt32 && page_ids.scalar_type() == torch::kInt32 && page_prev_in.scalar_type() == torch::kInt32 && page_sizes_in.scalar_type() == torch::kInt32 && cluster_tails_out.scalar_type() == torch::kInt32 && page_prev_out.scalar_type() == torch::kInt32 && page_sizes_out.scalar_type() == torch::kInt32, "generated page commit tensors must be int32");
    const int rows = static_cast<int>(cluster_ids.size(0));
    const int updates = static_cast<int>(cluster_ids.size(1));
    const int clusters = static_cast<int>(cluster_tails_out.size(1));
    const int total_pages = static_cast<int>(page_prev_out.size(1));
    TORCH_CHECK(cluster_tails_out.size(0) == rows && page_prev_out.size(0) == rows, "generated page commit row mismatch");
    c10::cuda::CUDAGuard device_guard(cluster_tails_out.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(cluster_tails_out.get_device());
    publish_generated_page_metadata(cluster_ids.data_ptr<int32_t>(), cluster_tails_in.data_ptr<int32_t>(), page_ids.data_ptr<int32_t>(), page_prev_in.data_ptr<int32_t>(), page_sizes_in.data_ptr<int32_t>(), cluster_tails_out.data_ptr<int32_t>(), page_prev_out.data_ptr<int32_t>(), page_sizes_out.data_ptr<int32_t>(), rows, updates, clusters, total_pages, stream.stream());
}

void publish_generated_commit(
    const torch::Tensor& cluster_ids,
    const torch::Tensor& cluster_tails_in,
    const torch::Tensor& page_ids,
    const torch::Tensor& page_prev_in,
    const torch::Tensor& page_sizes_in,
    const torch::Tensor& keys,
    const torch::Tensor& assignments,
    const torch::Tensor& cluster_tails_out,
    const torch::Tensor& page_prev_out,
    const torch::Tensor& page_sizes_out,
    const torch::Tensor& centroids,
    const torch::Tensor& effective_counts
) {
    TORCH_CHECK(cluster_ids.is_cuda() && cluster_tails_in.is_cuda() && page_ids.is_cuda() && page_prev_in.is_cuda() && page_sizes_in.is_cuda(), "generated commit metadata inputs must be CUDA");
    TORCH_CHECK(keys.is_cuda() && assignments.is_cuda(), "generated commit KV/assignments must be CUDA");
    TORCH_CHECK(cluster_tails_out.is_cuda() && page_prev_out.is_cuda() && page_sizes_out.is_cuda() && centroids.is_cuda() && effective_counts.is_cuda(), "generated commit live state must be CUDA");
    TORCH_CHECK(cluster_ids.dim() == 2 && cluster_tails_in.sizes() == cluster_ids.sizes() && page_ids.sizes() == cluster_ids.sizes() && page_prev_in.sizes() == cluster_ids.sizes() && page_sizes_in.sizes() == cluster_ids.sizes(), "generated commit metadata shape mismatch");
    TORCH_CHECK(keys.dim() == 3 && assignments.dim() == 2 && assignments.size(0) == keys.size(0) && assignments.size(1) == keys.size(1), "generated commit assignment/KV shape mismatch");
    TORCH_CHECK(cluster_tails_out.dim() == 2 && page_prev_out.dim() == 2 && page_sizes_out.sizes() == page_prev_out.sizes(), "generated commit page state shape mismatch");
    TORCH_CHECK(centroids.dim() == 3 && effective_counts.dim() == 2, "generated commit centroid state rank mismatch");
    TORCH_CHECK(cluster_ids.is_contiguous() && cluster_tails_in.is_contiguous() && page_ids.is_contiguous() && page_prev_in.is_contiguous() && page_sizes_in.is_contiguous() && keys.is_contiguous() && assignments.is_contiguous() && cluster_tails_out.is_contiguous() && page_prev_out.is_contiguous() && page_sizes_out.is_contiguous() && centroids.is_contiguous() && effective_counts.is_contiguous(), "generated commit tensors must be contiguous");
    TORCH_CHECK(cluster_ids.scalar_type() == torch::kInt32 && cluster_tails_in.scalar_type() == torch::kInt32 && page_ids.scalar_type() == torch::kInt32 && page_prev_in.scalar_type() == torch::kInt32 && page_sizes_in.scalar_type() == torch::kInt32 && assignments.scalar_type() == torch::kInt32 && cluster_tails_out.scalar_type() == torch::kInt32 && page_prev_out.scalar_type() == torch::kInt32 && page_sizes_out.scalar_type() == torch::kInt32 && effective_counts.scalar_type() == torch::kInt32, "generated commit metadata/count tensors must be int32");
    TORCH_CHECK(centroids.scalar_type() == torch::kFloat32, "generated commit centroids must be FP32");
    const int rows = static_cast<int>(cluster_ids.size(0));
    const int updates = static_cast<int>(cluster_ids.size(1));
    const int tokens = static_cast<int>(keys.size(1));
    const int dim = static_cast<int>(keys.size(2));
    const int clusters = static_cast<int>(cluster_tails_out.size(1));
    const int total_pages = static_cast<int>(page_prev_out.size(1));
    TORCH_CHECK(keys.size(0) == rows && assignments.size(0) == rows, "generated commit row mismatch");
    TORCH_CHECK(cluster_tails_out.size(0) == rows && page_prev_out.size(0) == rows && page_sizes_out.size(0) == rows, "generated commit state row mismatch");
    TORCH_CHECK(centroids.size(0) == rows && centroids.size(1) == clusters && centroids.size(2) == dim, "generated commit centroid shape mismatch");
    TORCH_CHECK(effective_counts.size(0) == rows && effective_counts.size(1) == clusters, "generated commit count shape mismatch");
    c10::cuda::CUDAGuard device_guard(cluster_tails_out.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(cluster_tails_out.get_device());
    if (keys.scalar_type() == torch::kBFloat16) {
        publish_generated_commit_bf16(cluster_ids.data_ptr<int32_t>(), cluster_tails_in.data_ptr<int32_t>(), page_ids.data_ptr<int32_t>(), page_prev_in.data_ptr<int32_t>(), page_sizes_in.data_ptr<int32_t>(), keys.data_ptr(), assignments.data_ptr<int32_t>(), cluster_tails_out.data_ptr<int32_t>(), page_prev_out.data_ptr<int32_t>(), page_sizes_out.data_ptr<int32_t>(), centroids.data_ptr<float>(), effective_counts.data_ptr<int32_t>(), rows, updates, tokens, clusters, total_pages, dim, stream.stream());
    } else if (keys.scalar_type() == torch::kFloat16) {
        publish_generated_commit_fp16(cluster_ids.data_ptr<int32_t>(), cluster_tails_in.data_ptr<int32_t>(), page_ids.data_ptr<int32_t>(), page_prev_in.data_ptr<int32_t>(), page_sizes_in.data_ptr<int32_t>(), keys.data_ptr(), assignments.data_ptr<int32_t>(), cluster_tails_out.data_ptr<int32_t>(), page_prev_out.data_ptr<int32_t>(), page_sizes_out.data_ptr<int32_t>(), centroids.data_ptr<float>(), effective_counts.data_ptr<int32_t>(), rows, updates, tokens, clusters, total_pages, dim, stream.stream());
    } else {
        TORCH_CHECK(false, "generated commit keys must be BF16 or FP16");
    }
}

} // namespace imi_decode
