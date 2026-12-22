import pytest
import torch
from adaptive_imi.kernels.native import load_hard_budget

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')


@pytest.mark.parametrize('columns', [1, 257, 577, 1297, 2049, 4097, 8191, 9000])
def test_fused_selection_matches_stable_prefix_and_graph(columns):
    torch.manual_seed(72)
    scores = torch.randint(-3, 4, (4, columns+1), device='cuda').float()
    sizes = torch.randint(1, 20, scores.shape, device='cuda', dtype=torch.int32)
    mask = torch.rand(scores.shape, device='cuda') < .1
    mask[:, -1] = True
    sizes[mask] = 0
    budgets = torch.tensor([0, 17, columns, columns*20], device='cuda', dtype=torch.int32)
    limits = torch.tensor([columns, 1, max(1,columns//2), columns], device='cuda', dtype=torch.int32)
    output = torch.empty((4,columns),device='cuda',dtype=torch.int64)
    scratch = torch.empty((2,4,columns+1),device='cuda',dtype=torch.int64)
    order = scores.masked_fill(mask, -torch.inf).argsort(descending=True,stable=True)[:, :columns]
    lengths = sizes.gather(1,order)
    expected = torch.where((lengths.cumsum(1)<=budgets[:,None]) & (lengths>0)
                           & (torch.arange(columns,device='cuda')[None,:]<limits[:,None]),order,columns)
    module = load_hard_budget()
    def run():
        module.select_clusters_by_budget(scores,sizes,mask,budgets,limits,output,scratch,columns)
    run()
    torch.testing.assert_close(output,expected,rtol=0,atol=0)
    stream=torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream): run()
    output.fill_(-777)
    graph.replay(); torch.cuda.synchronize()
    torch.testing.assert_close(output,expected,rtol=0,atol=0)
    budgets.zero_()
    graph.replay(); torch.cuda.synchronize()
    assert (output==columns).all()


def test_fused_selection_singletons_exceed_typical_subset_size():
    columns=9000
    scores=torch.zeros((1,columns+1),device='cuda')
    sizes=torch.ones_like(scores,dtype=torch.int32); sizes[:,-1]=0
    mask=sizes==0
    budgets=torch.tensor([8193],device='cuda',dtype=torch.int32)
    limits=torch.tensor([columns],device='cuda',dtype=torch.int32)
    out=torch.empty((1,columns),device='cuda',dtype=torch.int64)
    scratch=torch.empty((2,1,columns+1),device='cuda',dtype=torch.int64)
    load_hard_budget().select_clusters_by_budget(scores,sizes,mask,budgets,limits,out,scratch,columns)
    expected=torch.arange(columns,device='cuda'); expected[8193:]=columns
    torch.testing.assert_close(out[0],expected,rtol=0,atol=0)

@pytest.mark.parametrize('columns',[10,9000])
def test_nonfinite_zero_size_and_probe_rank(columns):
    scores=torch.full((1,columns+1),-float('inf'),device='cuda')
    scores[0,:6]=torch.tensor([3.,2.,1.,-0.,0.,float('nan')],device='cuda')
    sizes=torch.ones_like(scores,dtype=torch.int32);sizes[0,0]=0;sizes[0,-1]=0
    mask=torch.zeros_like(scores,dtype=torch.bool);mask[0,-1]=True
    budget=torch.tensor([5],device='cuda',dtype=torch.int32)
    limit=torch.tensor([3],device='cuda',dtype=torch.int32)
    out=torch.empty((1,columns),device='cuda',dtype=torch.int64)
    scratch=torch.empty((2,1,columns+1),device='cuda',dtype=torch.int64)
    kernel=load_hard_budget()
    kernel.select_clusters_by_budget(scores,sizes,mask,budget,limit,out,scratch,columns)
    assert out[0,:2].tolist()==[1,2] # zero-sized cluster consumes one probe
    assert (out[0,2:]==columns).all()
    limit.fill_(columns);budget.fill_(columns)
    kernel.select_clusters_by_budget(scores,sizes,mask,budget,limit,out,scratch,columns)
    assert out[0,:columns-1].tolist()==list(range(1,columns))
    assert out[0,-1].item()==columns


@pytest.mark.parametrize("columns", [256, 257, 512, 513, 1024, 1025, 2048, 2049, 8192, 8193])
def test_equal_scores_preserve_cluster_ids_at_dispatch_boundaries(columns):
    # The blocked path relies on stable score-only sorting. The compacted
    # path must restore ID order even when warps append out of order.
    ids = torch.arange(columns, device="cuda")
    scores = torch.zeros((3, columns), device="cuda")
    scores[0, ::2] = -0.0
    scores[1, ::3] = torch.inf
    scores[2].fill_(-torch.inf)
    scores[2, ::2] = torch.nan
    mask = (ids % 11 == 3).expand_as(scores).contiguous()
    mask[:, -1] = True
    sizes = (~mask).int()
    budgets = torch.tensor([columns, 13, columns], device="cuda", dtype=torch.int32)
    limits = torch.tensor([columns, columns, 97], device="cuda", dtype=torch.int32)
    out = torch.empty_like(scores, dtype=torch.int64)
    scratch = torch.empty((2, *out.shape), device="cuda", dtype=torch.int64)
    load_hard_budget().select_clusters_by_budget(
        scores, sizes, mask, budgets, limits, out, scratch, columns - 1)
    valid = ids[~mask[0]]
    for row, expected in enumerate((valid, valid[valid % 3 == 0][:13], valid[:97])):
        assert torch.equal(out[row, :len(expected)], expected)
        assert (out[row, len(expected):] == columns - 1).all()
