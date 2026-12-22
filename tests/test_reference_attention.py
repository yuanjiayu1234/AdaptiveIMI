import pytest
import torch
from examples.partition_tools.reference_attention import exact_mask,full_kmeans


def test_exact_budget_static_generated_and_ties():
    scores=torch.zeros(2,3,83)
    mask=exact_mask(scores,80,.5,shared=True)
    assert mask[:,:,4:16].sum(-1).eq(6).all()
    assert mask[:,:,:4].all() and mask[:,:,16:].all()
    assert mask[:,:,4:10].all()
    assert exact_mask(scores,80,1,shared=False).all()


def test_shared_uses_normalized_probabilities_not_logit_sum():
    scores=torch.tensor([[[0.,10.,0.,0.],[0.,0.,2.,0.]]])
    mask=exact_mask(scores,4,.5,shared=True,prefix=1,suffix=1)
    assert mask[0,:,1].all() and not mask[0,:,2].any()
    individual=exact_mask(scores,4,.5,shared=False,prefix=1,suffix=1)
    assert individual[0,0,1] and individual[0,1,2]


def test_kmeans_returns_true_cell_means():
    x=torch.tensor([[0.,0.],[1.,0.],[9.,0.],[10.,0.]])
    labels,counts,centers=full_kmeans(x,2,seed=1)
    assert counts.sum()==4
    for i in range(len(counts)):torch.testing.assert_close(centers[i],x[labels==i].mean(0))


@pytest.mark.parametrize('mode',['exact_shared','exact_head','kmeans_matched','kmeans_target','sequential_control'])
def test_reference_backend_full_budget_matches_dense(mode):
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from examples.partition_tools.reference_attention import ReferenceAttention
    from adaptive_imi.config.model import ModelConfig
    from adaptive_imi.config.request import RequestContext
    from adaptive_imi.attention.full import FullAttentionBackend
    torch.manual_seed(7)
    model=ModelConfig('llama',1,256,2,1,128,64,2048)
    request=RequestContext(1,(256,),260,4,'cuda:0')
    backend=ReferenceAttention(mode,budget=1.)
    full=FullAttentionBackend();a=backend.create_session(model,request);b=full.create_session(model,request)
    q=torch.randn(1,256,2,128,device='cuda',dtype=torch.bfloat16)
    k=torch.randn(1,256,1,128,device='cuda',dtype=torch.bfloat16);v=torch.randn_like(k)
    try:
        for obj,session in [(backend,a),(full,b)]:
            obj.forward_prefill(q,k,v,layer_idx=0,session=session);obj.finalize_prefill(session);obj.prepare_decode(session)
        for _ in range(3):
            qq=torch.randn(1,1,2,128,device='cuda',dtype=torch.bfloat16);kk=torch.randn(1,1,1,128,device='cuda',dtype=torch.bfloat16);vv=torch.randn_like(kk)
            got=backend.forward_decode(qq,kk,vv,layer_idx=0,session=a)
            expected=full.forward_decode(qq,kk,vv,layer_idx=0,session=b)
            torch.testing.assert_close(got,expected,atol=.004,rtol=.01)
        assert all(min(x['selected_middle'][0])==188 for x in backend.records if 'selected_middle' in x)
    finally:backend.close_session(a);full.close_session(b)
