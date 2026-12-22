import pytest
from examples.partition_teacher_forced import forced_token


def test_forcing_consumes_teacher_ids_and_rejects_overrun():
    trajectory=[7,2,9]
    assert [forced_token(trajectory,i,'cpu').item() for i in range(3)]==trajectory
    with pytest.raises(ValueError):forced_token(trajectory,3,'cpu')


def test_real_teacher_forcing_restores_state_and_records_decode(tmp_path):
    import json
    import torch
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from tests.test_decode_loop_cuda import _llm
    from examples.partition_teacher_forced import evaluate
    from adaptive_imi.index.partition import build_sequential_rope_partition
    llm=_llm();adapter=llm.engine.model;backend=llm.engine.attention_backend
    partition=tmp_path/'partition.json'
    partition.write_text(json.dumps(dict(layers=[build_sequential_rope_partition(kv_heads=1,head_dim=128) for _ in range(3)])))
    result=evaluate(llm,list(range(1,61))*2,{'sequential':partition},tmp_path,[0,2],tokens=4)
    assert len(result['teacher_tokens'])==4
    variant=result['variants']['sequential']
    assert len(variant['logits'])==4 and len(variant['attention'])==6
    assert llm.engine.model is adapter and llm.engine.attention_backend is backend
    assert not list(tmp_path.glob('teacher-*'))
