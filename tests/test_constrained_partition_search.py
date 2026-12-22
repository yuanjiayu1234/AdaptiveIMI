import copy
import pytest
import torch
from examples.partition_tools.constrained_search import output_error,accept_candidate,noise_tolerance,CandidateSearch,fingerprint
from adaptive_imi.index.partition import build_sequential_rope_partition,validate_partition_spec


def test_output_error_renormalizes_and_respects_generated_token():
    scores=torch.tensor([[[0.,0.,0.,float('-inf')]]])
    values=torch.tensor([[1.,0.],[0.,1.],[2.,2.],[99.,99.]])
    all_visible=torch.tensor([[[True,True,True,False]]])
    assert output_error(scores,values,all_visible).item()==0
    mask=torch.tensor([[[True,False,True,False]]])
    # dense=(1,1), sparse=(1.5,1): squared relative error=.25/2
    assert output_error(scores,values,mask).item()==pytest.approx(.125)
    with pytest.raises(ValueError):output_error(scores,values,torch.zeros_like(mask))


def test_guard_rejects_mse_only_improvement():
    base={'doc':dict(paper_mse=2.,output_error=.1)}
    candidate={'doc':dict(paper_mse=1.,output_error=.2)}
    assert not accept_candidate(base,candidate)[0]
    assert accept_candidate(base,candidate,guarded=False)[0]
    assert accept_candidate(base,candidate,tolerance=.11)[0]
    assert noise_tolerance([{'doc':.1},{'doc':.10001}])==pytest.approx(.00001)


def test_search_deduplicates_preserves_pairs_and_archive():
    baseline=[build_sequential_rope_partition(kv_heads=1,head_dim=128)]
    search=CandidateSearch(baseline,{},mode='B')
    original=copy.deepcopy(search.best)
    candidates=search.propose(4)
    assert len({fingerprint(p) for p in candidates})==4
    for p in candidates:validate_partition_spec(p[0],kv_heads=1,head_dim=128)
    search.update();search.update();search.propose(4)
    assert search.best==original==baseline


def test_value_capture_keeps_values_and_generated_positions(monkeypatch):
    from examples.partition_tools import runtime
    from examples.partition_tools.trajectory_training import ValueCapture
    class Attention:
        def prefill(self,q,k,v,**kwargs):return q
    monkeypatch.setattr(runtime,'FlashAttentionOps',Attention)
    received=[]
    capture=ValueCapture(lambda *args:received.append(args),runtime.EvalConfig(suffix=3,queries=2))
    k=torch.arange(6.).view(1,6,1,1)
    capture.forward_prefill_chunk(k,k,k+10,layer_idx=0,session=None,start=0,end=6,total=6)
    capture.finish(0)
    _,keys,values,q,positions=received[0]
    assert values.flatten().tolist()==list(range(10,16))
    assert positions.tolist()==[3,4,5]
    assert capture.values is None


def test_head_selection_guard_keeps_baseline_on_bad_output():
    from examples.partition_constrained_train import select
    baseline=[build_sequential_rope_partition(kv_heads=1,head_dim=128)]
    proposal=CandidateSearch(baseline,{},mode='A').propose(1)[0]
    rows=[dict(variant=name,layer=0,head=0,document_id='d',length=8192,paper_mse=mse,output_error=err)
          for name,mse,err in [('current',2.,.1),('candidate',1.,.2)]]
    variants={'current':baseline,'candidate':proposal}
    assert select(baseline,variants,rows,0,True)[0]==baseline
    assert select(baseline,variants,rows,0,False)[0]==proposal
