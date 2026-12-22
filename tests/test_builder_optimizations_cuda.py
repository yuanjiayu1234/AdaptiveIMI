import pytest
import torch
from adaptive_imi.index.native_builder import NativeGpuIMIIndexBuilder
from adaptive_imi.index.partition import build_sequential_rope_partition
from adaptive_imi.index.partition_cache import materialize_partition, partition_key
from adaptive_imi.kernels.native import load_index_builder

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')


def test_fused_metadata_exact_frozen_inputs():
    centers=torch.randn(3,13,128,device='cuda')
    sizes=torch.randint(0,12,(3,13),device='cuda',dtype=torch.int32)
    offsets=torch.cat([torch.zeros((3,1),device='cuda',dtype=torch.int32),sizes.cumsum(1).int()],1)
    counts=torch.tensor([0,5,13],device='cuda',dtype=torch.int32)
    args=(centers,sizes,offsets,counts)
    reference=NativeGpuIMIIndexBuilder._materialize_decode_metadata(*(x.cpu() for x in args))
    actual=NativeGpuIMIIndexBuilder._materialize_decode_metadata(*args)
    for a,b in zip(actual,reference): torch.testing.assert_close(a.cpu(),b,rtol=0,atol=0)


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_builder_accepts_strided_middle_view(dtype):
    # Exact separated groups isolate stride correctness from atomic roundoff.
    keys=torch.full((2,259,2,16),2,device='cuda',dtype=dtype)
    keys[:,:128]=-2
    view=keys[:,1:-1].transpose(1,2)
    assert not view.is_contiguous()
    counts=torch.full((4,),257,device='cuda',dtype=torch.int32)
    ids,mask=materialize_partition(partition_key(build_sequential_rope_partition(kv_heads=2,head_dim=16),2,2,16,'cuda:0'))
    ks=torch.tensor([2,1,1,1,1,1,1,1],device='cuda',dtype=torch.int32)
    module=load_index_builder()
    ref=module.run_hybrid_8way_kmeans(view.contiguous(),counts,ids,mask,ks,2,2,2)
    actual=module.run_hybrid_8way_kmeans(view,counts,ids,mask,ks,2,2,2)
    for a,b in zip(actual,ref): torch.testing.assert_close(a,b,rtol=0,atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("tokens,dim,k", [(512, 128, 3), (517, 48, 17), (1025, 16, 2)])
def test_assignment_transpose_matches_token_contiguous_input(dtype, tokens, dim, k):
    # Small integers keep atomic sums exact. Include offset views, padding
    # on both axes, unequal row lengths and both tiled reduction variants.
    data = torch.randint(-4, 5, (2, tokens + 2, 2, dim), device="cuda").to(dtype)
    view = data[:, 1:-1].transpose(1, 2)
    reference = view.transpose(2, 3).contiguous().transpose(2, 3)
    assert reference.stride(2) == 1
    counts = torch.tensor([tokens, tokens-1, tokens-13, tokens-32], device="cuda", dtype=torch.int32)
    ids, masks = materialize_partition(partition_key(
        build_sequential_rope_partition(kv_heads=2, head_dim=dim), 2, 2, dim, "cuda:0"))
    ks = torch.tensor([k, 2, 1, 1, 1, 1, 1, 1], device="cuda", dtype=torch.int32)
    build = load_index_builder().run_hybrid_8way_kmeans
    args = (counts, ids, masks, ks, 3, k, k * 2)
    expected = build(reference, *args)
    actual = build(view, *args)
    for row, length in enumerate(counts.tolist()):
        n = int(expected[3][row])
        assert int(actual[3][row]) == n
        for output, width in ((0, length), (1, n), (2, n+1), (4, n)):
            torch.testing.assert_close(actual[output][row, :width], expected[output][row, :width],
                                       rtol=0, atol=0)
    torch.testing.assert_close(actual[5], expected[5], rtol=0, atol=0)


@pytest.mark.parametrize("k", [3, 17, 33])
def test_kmeans_sampling_independent_of_batch_position(k):
    # Exact integer sums isolate seeding from floating-point reduction order.
    # More centroids than distinct points also exercises empty-cluster reseeding.
    heads, length, dim = 2, 513, 16
    gen = torch.Generator().manual_seed(42)
    keys = torch.randint(-1, 2, (2, heads, length, dim), generator=gen).half().cuda()
    build = load_index_builder().run_hybrid_8way_kmeans
    spec = build_sequential_rope_partition(kv_heads=heads, head_dim=dim)
    ks = torch.tensor([k] + [1] * 7, device="cuda", dtype=torch.int32)

    def run(x):
        sizes = torch.full((len(x)*heads,), length, device="cuda", dtype=torch.int32)
        ids, masks = materialize_partition(partition_key(spec, len(x), heads, dim, "cuda:0"))
        return build(x, sizes, ids, masks, ks, 3, k, k)

    batched = run(keys)
    for i in range(2):
        single = run(keys[i:i+1])
        for j in (0, 1, 2, 3, 5):
            torch.testing.assert_close(batched[j][i*heads:(i+1)*heads], single[j], rtol=0, atol=0)
