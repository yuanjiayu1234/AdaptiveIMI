import copy
import pytest
import torch
from examples.partition_tools.metrics import coverage, convert_partition, paired_accept, candidate_partitions
from examples.partition_tools.data import split_documents, assert_disjoint
from adaptive_imi.index.partition import build_sequential_rope_partition


def test_metrics_keep_gqa_heads_separate_and_mask_causality():
    scores = torch.tensor([[0., 8., 0., 2., -float('inf')], [0., 0., 8., 2., -float('inf')]])
    selected = torch.tensor([True, False])
    result = coverage(scores, selected, prefix=1, suffix=2, recall_k=1)
    expected = scores[:, :3].softmax(-1)[:, :2].sum(-1).mean()
    assert result['coverage'] == pytest.approx(float(expected))
    assert result['candidate_recall'] == .5
    assert result['selected_tokens'] == 1
    assert coverage(scores, torch.ones(2,dtype=torch.bool), 1, 2)['full_coverage'] == pytest.approx(1)
    assert coverage(scores, torch.zeros(2,dtype=torch.bool), 1, 2)['selected_tokens'] == 0


def test_conversion_removes_k_and_rejects_missing_or_overlap():
    spec = build_sequential_rope_partition(kv_heads=2, head_dim=128)
    spec.update(layer_start=0,layer_end=2,k_values=[3]*8,K=[3]*8)
    payload = {'layer_groups':[spec]}
    converted = convert_partition(payload,2,2,128)
    assert 'k_values' not in converted[0] and 'K' not in converted[0]
    assert 'k_values' in spec
    with pytest.raises(ValueError): convert_partition(payload,3,2,128)
    with pytest.raises(ValueError): convert_partition({'layer_groups':[spec,spec]},2,2,128)


def test_document_split_is_disjoint_and_deterministic():
    docs = [dict(source=s,document_id=f'{s}:{i}') for s in ['booksum','nolima','babilong'] for i in range(5)]
    splits = split_documents(docs,2)
    assert splits == split_documents(list(reversed(docs)),2)
    sets = [{r['document_id'] for r in rows} for rows in splits.values()]
    assert not sets[0]&sets[1] and not sets[0]&sets[2] and not sets[1]&sets[2]
    with pytest.raises(ValueError): assert_disjoint([dict(document_id='a',sha256='x')],[dict(document_id='a',sha256='y')])


def test_paired_gain_is_prompt_level_and_needs_evidence():
    base = {(str(i),8192): .8 for i in range(20)}
    improved = {k:v+.01 for k,v in base.items()}
    assert paired_accept(improved,base,.001)[0]
    assert not paired_accept(base,base,0)[0]
    assert not paired_accept({('one',8192):.9},{('one',8192):.8},0)[0]
    layers = [build_sequential_rope_partition(kv_heads=1,head_dim=128)]
    proposals = candidate_partitions(layers,{},3,0)
    assert len(proposals)==3
    for item in proposals: convert_partition(item,1,1,128)


def test_qwen_yarn_is_explicit_and_matches_reference_at_128k():
    from transformers import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
    from adaptive_imi.models.rope import qwen3_yarn_config
    config = Qwen3Config(head_dim=128,hidden_size=256,num_attention_heads=2,num_key_value_heads=1)
    before = copy.deepcopy(config.to_dict())
    extended = qwen3_yarn_config(config)
    assert config.to_dict() == before
    assert extended.max_position_embeddings == 131072
    rotary = Qwen3RotaryEmbedding(extended)
    positions = torch.tensor([[0,32768,65536,131071]])
    cos,sin = rotary(torch.zeros(1,1,128), positions)
    assert rotary.rope_type == 'yarn' and torch.isfinite(cos).all()
    # Independent analytic YaRN frequency construction, including attention scaling.
    import math
    d=128;theta=extended.to_dict().get('rope_theta',1000000.)
    params=getattr(extended,'rope_parameters',None) or extended.rope_scaling
    theta=params.get('rope_theta',theta)
    low=math.floor(d*math.log(32768/(32*2*math.pi))/(2*math.log(theta)))
    high=math.ceil(d*math.log(32768/(1*2*math.pi))/(2*math.log(theta)))
    ramp=((torch.arange(d//2)-max(low,0))/(min(high,d-1)-max(low,0))).clamp(0,1)
    freq=1/(theta**(torch.arange(0,d,2).float()/d))
    inv=freq*(1-ramp)+freq/4*ramp
    phase=positions.float().unsqueeze(-1)*inv
    phase=torch.cat([phase,phase],-1)
    torch.testing.assert_close(cos,phase.cos()*(1+.1*math.log(4)),atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(sin,phase.sin()*(1+.1*math.log(4)),atol=1e-5,rtol=1e-5)
    with pytest.raises(ValueError): qwen3_yarn_config(config,factor=0)


def test_per_head_search_and_validation_fallback():
    from examples.partition_train import select_heads,measurements
    baseline=[build_sequential_rope_partition(kv_heads=2,head_dim=128)]
    candidate=candidate_partitions(baseline,{},1,3)[0]
    rows=[]
    for label in ['base','new']:
        for doc in range(5):
            for head in range(2):
                rows.append(dict(variant=label,layer=0,head=head,id=str(doc),document_id=str(doc),length=8192,
                                 coverage=.8+(.02 if head==0 else -.02)*(label=='new')))
    result,decisions=select_heads(baseline,{'base':baseline,'new':candidate},rows,'base',.001)
    assert result[0]['heads']['0']==candidate[0]['heads']['0']
    assert result[0]['heads']['1']==baseline[0]['heads']['1']
    assert baseline!=candidate
    assert len(decisions)==2
    # Two chunks from one document become one observation.
    duplicated=[dict(rows[0],id='another',coverage=.6)]
    merged=measurements(rows+duplicated,'base')
    assert merged[(0,0)][('0',8192)]==pytest.approx(.7)


def test_manifest_hash_and_source_guards(tmp_path):
    import json
    from examples.partition_tools.data import read_records,digest
    row=dict(id='one',document_id='doc',prompt='hello',source='booksum',source_split='train',sha256=digest('hello'))
    p=tmp_path/'manifest.jsonl'
    p.write_text(json.dumps(row)+'\n')
    assert read_records(p)==[row]
    p.write_text(json.dumps(dict(row,prompt='changed'))+'\n')
    with pytest.raises(ValueError,match='hash'):read_records(p)
    p.write_text(json.dumps(dict(row,source='ruler'))+'\n')
    with pytest.raises(ValueError,match='source'):read_records(p)
    p.write_text((json.dumps(row)+'\n')*2)
    with pytest.raises(ValueError,match='unique'):read_records(p)


def test_layer_capture_preserves_tail_and_causal_chunks(monkeypatch):
    from examples.partition_tools import runtime
    class Attention:
        def prefill(self,q,k,v,*,causal):
            assert causal and k.shape==v.shape
            return q
    monkeypatch.setattr(runtime,'FlashAttentionOps',Attention)
    received=[]
    capture=runtime.LayerCapture(lambda *args:received.append(args),runtime.EvalConfig(lengths=(80,),suffix=4,queries=3))
    for start,end in [(0,5),(5,8)]:
        k=torch.arange(start,end).float().view(1,-1,1,1)
        capture.forward_prefill_chunk(k,k,k,layer_idx=0,session=None,start=start,end=end,total=8)
    capture.finish(0)
    layer,keys,queries,positions=received[0]
    assert keys.flatten().tolist()==list(range(8))
    assert positions.tolist()==[4,5,7]
    assert queries.flatten().tolist()==[4,5,7]
    assert capture.keys is None


def test_invalid_attention_scores_are_not_silently_reported():
    scores=torch.tensor([[0.,float('nan'),1.,2.]])
    with pytest.raises(ValueError,match='nonfinite'):
        coverage(scores,torch.tensor([True,False]),prefix=1,suffix=1)


def test_shuffled_nolima_is_one_overlap_group_not_independent_books():
    from examples.partition_tools.data import split_documents,assert_disjoint
    documents=[dict(source='nolima',source_split='haystack_rand_shuffle',document_id=f'book{i}',sha256=str(i)) for i in range(5)]
    splits=split_documents(documents,0)
    assert splits['train']==documents and not splits['validation'] and not splits['test']
    with pytest.raises(ValueError,match='overlap-group'):
        assert_disjoint(documents[:2],documents[2:])


def test_invalidated_catalog_manifest_is_rejected(tmp_path):
    import json
    from examples.partition_tools.data import read_records
    (tmp_path/'_manifest.json').write_text(json.dumps(dict(usage='invalidated')))
    path=tmp_path/'train.jsonl';path.write_text('{}\n')
    with pytest.raises(ValueError,match='invalidated'):read_records(path)
