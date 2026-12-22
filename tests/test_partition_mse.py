import pytest
import torch
from examples.partition_tools.teacher import build_teacher
from examples.partition_tools.objective import centroid_loss
from examples.partition_train import select_heads
from adaptive_imi.index.partition import build_sequential_rope_partition
from examples.partition_tools.metrics import candidate_partitions


def test_equation_three_weights_tokens_not_cells():
    keys=torch.tensor([[0.,0.],[2.,0.],[10.,0.]])
    labels=torch.tensor([0,0,1])
    loss=centroid_loss(keys,keys,labels)
    assert loss['paper_mse']==pytest.approx(2/3)
    assert centroid_loss(keys,torch.tensor([[1.,0.],[1.,0.],[10.,0.]]),labels)['paper_mse']==0
    assert centroid_loss(keys,keys,torch.tensor([8,8,99]))==loss


def test_teacher_reproducible_and_nonincreasing():
    x=torch.tensor([[0.,0.],[1.,0.],[8.,0.],[9.,0.]])
    teacher,meta=build_teacher(x,2,seed=3,iterations=5,chunk_size=2)
    other,_=build_teacher(x,2,seed=3,iterations=5,chunk_size=1)
    torch.testing.assert_close(teacher,other)
    assert all(b<=a+1e-6 for a,b in zip(meta['teacher_inertia'],meta['teacher_inertia'][1:]))
    with pytest.raises(ValueError):build_teacher(x,5)
    with pytest.raises(ValueError):build_teacher(x*float('nan'),2)


def test_mse_selection_minimizes_loss_not_coverage():
    base=[build_sequential_rope_partition(kv_heads=1,head_dim=128)]
    proposal=candidate_partitions(base,{},1,3)[0]
    rows=[dict(variant=v,layer=0,head=0,document_id=str(d),length=8192,paper_mse=loss,coverage=cov)
          for v,loss,cov in [('base',2.,.9),('new',1.,.1)] for d in range(2)]
    selected,_=select_heads(base,{'base':base,'new':proposal},rows,'base',0,'paper_mse')
    assert selected==proposal


def test_mse_cli_freezes_artifact_before_test(tmp_path,monkeypatch):
    import json
    import sys
    from types import SimpleNamespace
    from examples import partition_train as train
    from examples.partition_tools import objective
    from examples.partition_tools.runtime import EvalConfig
    output=tmp_path/'out'
    def records(path,limit):
        return [dict(id=path,document_id=path,sha256=path,source='booksum',split=path)]
    monkeypatch.setattr(train,'read_records',records)
    def load(args):
        output.mkdir()
        return SimpleNamespace(config=SimpleNamespace(num_layers=1,num_key_value_heads=1,head_dim=128)),EvalConfig(),dict(model_config={},model_config_sha256='test')
    monkeypatch.setattr(train,'load',load)
    monkeypatch.setattr(objective,'MSEEvaluator',lambda *a,**k:object())
    def evaluate(adapter,records,variants,config,report,evaluator=None):
        if records[0]['split']=='test':assert (output/'frozen-partition.json').exists()
        rows=[]
        for label in variants:
            row=dict(variant=label,layer=0,head=0,document_id=records[0]['document_id'],length=8192,
                     paper_mse=2. if label in ('current','sequential') else 1.,pair_energy=[1.]*64,
                     coverage=.5,full_coverage=.5,candidate_recall=.5,selected_tokens=100,oracle_at_selected_count=.6)
            rows.append(row)
        return rows
    monkeypatch.setattr(train,'evaluate_records',evaluate)
    monkeypatch.setattr(sys,'argv',['train','--model','unused','--output-dir',str(output),'--train','train',
                                  '--validation','validation','--test','test','--smoke','--iterations','1','--candidates','1'])
    train.main()
    result=json.loads((output/'partition.json').read_text())
    assert result['objective']=='paper_mse' and result['task_quality_accepted'] is False
    assert result['objective_test_summary']['trained']['0:0']==1.


def test_unreviewed_manifest_cannot_enter_training(tmp_path):
    import json
    from examples.partition_tools.data import read_records
    (tmp_path/'_manifest.json').write_text(json.dumps(dict(usage='review_required')))
    path=tmp_path/'train.jsonl'
    path.write_text('{}\n')
    with pytest.raises(ValueError,match='review_required'):read_records(path)


def test_work_aliases_union_different_bids():
    from examples.partition_tools.data import work_groups,canonical_title
    titles={'1108':{canonical_title('The Two Gentlemen of Verona')},
            '23043':{canonical_title('Two Gentlemen of Verona')},
            'a':{'alice in wonderland','alices adventures in wonderland'},
            'b':{'alices adventures in wonderland'},'c':{'dracula'}}
    groups=work_groups(titles)
    assert groups['1108']==groups['23043']
    assert groups['a']==groups['b']!=groups['c']
