import pytest
import torch
from examples.partition_tools.runtime import NativeEvaluator,EvalConfig
from adaptive_imi.index.partition import build_sequential_rope_partition

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')


def test_native_partition_selection_matches_real_decode_three_layers():
    from adaptive_imi.attention.adaptive_imi import AdaptiveIMIAttentionBackend
    from adaptive_imi.config.adaptive_imi import AdaptiveIMIConfig
    from adaptive_imi.config.model import ModelConfig
    from adaptive_imi.config.request import RequestContext
    torch.manual_seed(29)
    length=512
    model=ModelConfig('llama',3,512,4,2,128,64,2048)
    cfg=AdaptiveIMIConfig(min_sparse_context_length=0,k_policy='adaptive',candidate_mode='all')
    backend=AdaptiveIMIAttentionBackend(cfg)
    session=backend.create_session(model,RequestContext(1,(length,),length+4,4,'cuda:0'))
    evaluator=NativeEvaluator(EvalConfig(lengths=(length,),queries=2))
    spec=build_sequential_rope_partition(kv_heads=2,head_dim=128)
    inputs=[]
    try:
        for layer in range(3):
            q=torch.randn(1,length,4,128,device='cuda',dtype=torch.bfloat16)
            k=torch.randn(1,length,2,128,device='cuda',dtype=torch.bfloat16)
            v=torch.randn_like(k)
            backend.forward_prefill(q,k,v,layer_idx=layer,session=session)
            inputs.append((q,k,v))
        backend.finalize_prefill(session)
        backend.prepare_decode(session)
        for layer,(q,k,v) in enumerate(inputs):
            index=evaluator.build(k,spec)
            real=session.cache.layer_index(layer)
            for name,actual in [('sizes',real.cluster_sizes),('centroids',real.centroids),('ids',real.token_ids_by_cluster)]:
                torch.testing.assert_close(index[name],actual,rtol=0,atol=0)
            query=q[:,-1:].contiguous()
            expected=evaluator.select(query[0,0].reshape(2,2,128),index)
            backend.forward_decode(query,k[:,-1:].contiguous(),v[:,-1:].contiguous(),layer_idx=layer,session=session)
            torch.testing.assert_close(session.cache.cache_aware_workspace(layer).selected_clusters,expected,rtol=0,atol=0)
            rows=evaluator.evaluate(k,q[:,-2:].contiguous(),torch.tensor([510,511],device='cuda'),spec)
            assert len(rows)==2
            assert all(0<=r['coverage']<=1.00001 and r['selected_tokens']<=int((length-68)*.1) for r in rows)
    finally:
        backend.close_session(session)
        backend.clear_host_pool()


def test_qwen_yarn_layer_matches_reference_at_long_positions():
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from adaptive_imi.models.qwen import QwenModelAdapter
    from adaptive_imi.models.rope import qwen3_yarn_config
    from adaptive_imi.kernels.attention_ops import FlashAttentionOps
    config=qwen3_yarn_config(Qwen3Config(vocab_size=64,hidden_size=256,intermediate_size=512,
        num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,head_dim=128))
    model=Qwen3ForCausalLM(config).eval().to('cuda',dtype=torch.float32)
    adapter=QwenModelAdapter(model)
    ids=torch.tensor([[1,2,3,4]],device='cuda')
    positions=torch.tensor([[32768,65536,100000,131071]],device='cuda')
    def attention(q,k,v,**kwargs):
        return torch.nn.functional.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),is_causal=True,enable_gqa=True).transpose(1,2)
    with torch.inference_mode():
        hidden=adapter.embed(ids)
        for layer in range(2):hidden=adapter.layer_forward(layer,hidden,positions,attention,prefill=True)
        # Explicit mask prevents HF treating discontinuous positions as packed sequences.
        torch.testing.assert_close(adapter.final_logits(hidden),model(ids,attention_mask=torch.ones_like(ids),position_ids=positions,use_cache=False).logits[:,-1:].float(),atol=2e-5,rtol=2e-5)


def test_qwen_yarn_full_and_sparse_graph_generation():
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from adaptive_imi import LLM,SamplingParams,AdaptiveIMIConfig
    from adaptive_imi.models.qwen import QwenModelAdapter
    from adaptive_imi.models.rope import qwen3_yarn_config
    from adaptive_imi.attention.full import FullAttentionBackend
    from adaptive_imi.attention.adaptive_imi import AdaptiveIMIAttentionBackend
    from tests.test_decode_loop_cuda import _Tokenizer
    torch.manual_seed(13)
    config=qwen3_yarn_config(Qwen3Config(vocab_size=64,hidden_size=256,intermediate_size=512,
        num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,head_dim=128))
    adapter=QwenModelAdapter(Qwen3ForCausalLM(config).eval().to('cuda',dtype=torch.float16),_Tokenizer())
    llm=LLM(model_adapter=adapter,backend=FullAttentionBackend(),device='cuda:0',prefill_chunk_size=16)
    prompt='abcdefghijklmnopqrstuvwxyz'*3
    params=SamplingParams(max_tokens=12,ignore_eos=True)
    llm.engine.capture_decode=False
    expected=llm.generate(prompt,params)[0].outputs[0].token_ids
    llm.engine.capture_decode=True
    assert llm.generate(prompt,params)[0].outputs[0].token_ids==expected
    backend=AdaptiveIMIAttentionBackend(AdaptiveIMIConfig(min_sparse_context_length=0,retrieval_budget=1.,k_policy='adaptive',candidate_mode='all'))
    llm.engine.attention_backend=backend
    try:
        assert llm.generate(prompt,params)[0].outputs[0].token_ids==expected
    finally:
        backend.clear_host_pool()


@pytest.mark.parametrize('kind',['llama','qwen'])
def test_real_partition_artifact_generation(kind):
    import json
    import os
    from transformers import AutoConfig
    from adaptive_imi import LLM,SamplingParams,AdaptiveIMIConfig
    from adaptive_imi.models.rope import qwen3_yarn_config
    model=os.environ.get(f'PARTITION_TEST_{kind.upper()}_MODEL')
    artifact=os.environ.get(f'PARTITION_TEST_{kind.upper()}_ARTIFACT')
    if not model or not artifact:
        pytest.skip('set PARTITION_TEST_<KIND>_MODEL and _ARTIFACT')
    config=AutoConfig.from_pretrained(model,local_files_only=True)
    if kind=='qwen':config=qwen3_yarn_config(config)
    with open(artifact) as handle:payload=json.load(handle)
    assert len(payload['layers'])==config.num_hidden_layers
    llm=LLM(model=model,config=config,dtype=torch.bfloat16,device='cuda:0',local_files_only=True,
        prefill_chunk_size=512,imi_config=AdaptiveIMIConfig(partition='learned',partition_path=artifact,
        min_sparse_context_length=0,k_policy='adaptive',candidate_mode='all'))
    prompt=('The library preserves a prefix, retrieves relevant keys, and keeps recent tokens. '*30)
    result=llm.generate(prompt,SamplingParams(max_tokens=4,ignore_eos=True))[0]
    assert len(result.outputs[0].token_ids)==4
    assert len(result.prompt_token_ids)>68
    llm.engine.attention_backend.clear_host_pool()
    del llm
    import gc
    gc.collect()
    torch.cuda.empty_cache()
