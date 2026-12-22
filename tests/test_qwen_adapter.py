import pytest
import torch
import torch.nn.functional as F
from adaptive_imi.models.qwen import QwenModelAdapter
from adaptive_imi.models.registry import ModelRegistry


@pytest.mark.parametrize('kind',['qwen2','qwen3'])
def test_qwen_prefill_and_teacher_forced_decode_match_reference(kind):
    from transformers import Qwen2Config,Qwen2ForCausalLM,Qwen3Config,Qwen3ForCausalLM
    config_class,model_class=(Qwen2Config,Qwen2ForCausalLM) if kind=='qwen2' else (Qwen3Config,Qwen3ForCausalLM)
    torch.manual_seed(9)
    config=config_class(vocab_size=64,hidden_size=64,intermediate_size=128,num_hidden_layers=2,
                        num_attention_heads=4,num_key_value_heads=2,head_dim=16,max_position_embeddings=128)
    config._attn_implementation='sdpa'
    model=model_class(config).eval();adapter=QwenModelAdapter(model)
    cache={};history=torch.tensor([[1,2,3,4]])
    def attention(q,k,v,*,layer_idx,prefill):
        if layer_idx in cache:
            oldk,oldv=cache[layer_idx];k=torch.cat([oldk,k],1);v=torch.cat([oldv,v],1)
        cache[layer_idx]=(k,v)
        return F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2).repeat_interleave(2,1),
            v.transpose(1,2).repeat_interleave(2,1),is_causal=prefill).transpose(1,2)
    with torch.inference_mode():
        for step in range(3):
            if step:history=torch.cat([history,torch.tensor([[step+4]])],1)
            ids=history if not step else history[:,-1:]
            positions=torch.arange(history.shape[1])[None] if not step else torch.tensor([[history.shape[1]-1]])
            hidden=adapter.embed(ids)
            for layer in range(2):hidden=adapter.layer_forward(layer,hidden,positions,attention,prefill=not step)
            torch.testing.assert_close(adapter.final_logits(hidden),model(history,use_cache=False).logits[:,-1:].float(),atol=2e-5,rtol=2e-5)
    assert kind in ModelRegistry.names()


def test_qwen_sliding_window_is_explicitly_unsupported():
    from transformers import Qwen2Config,Qwen2ForCausalLM
    config=Qwen2Config(vocab_size=32,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                       num_attention_heads=2,num_key_value_heads=1,use_sliding_window=True,
                       sliding_window=16,max_window_layers=0)
    with pytest.raises(NotImplementedError,match='sliding'):
        QwenModelAdapter(Qwen2ForCausalLM(config))

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
@pytest.mark.parametrize('kind',['qwen2','qwen3'])
def test_qwen_graph_and_sparse_full_budget(kind):
    from transformers import Qwen2Config,Qwen2ForCausalLM,Qwen3Config,Qwen3ForCausalLM
    from adaptive_imi import LLM,SamplingParams,AdaptiveIMIConfig
    from adaptive_imi.attention.full import FullAttentionBackend
    from adaptive_imi.attention.adaptive_imi import AdaptiveIMIAttentionBackend
    from tests.test_decode_loop_cuda import _Tokenizer
    config_cls,model_cls=(Qwen2Config,Qwen2ForCausalLM) if kind=='qwen2' else (Qwen3Config,Qwen3ForCausalLM)
    torch.manual_seed(12)
    config=config_cls(vocab_size=64,hidden_size=256,intermediate_size=512,num_hidden_layers=2,
                     num_attention_heads=2,num_key_value_heads=1,head_dim=128,max_position_embeddings=256)
    adapter=QwenModelAdapter(model_cls(config).eval().to('cuda',dtype=torch.float16),_Tokenizer())
    llm=LLM(model_adapter=adapter,backend=FullAttentionBackend(),device='cuda:0',prefill_chunk_size=16)
    prompt='abcdefghijklmnopqrstuvwxyz'*3;params=SamplingParams(max_tokens=12,ignore_eos=True)
    llm.engine.capture_decode=False
    reference=llm.generate(prompt,params)[0].outputs[0].token_ids
    llm.engine.capture_decode=True
    assert llm.generate(prompt,params)[0].outputs[0].token_ids==reference
    sparse=AdaptiveIMIAttentionBackend(AdaptiveIMIConfig(min_sparse_context_length=0,retrieval_budget=1.,k_policy='adaptive',candidate_mode='all'))
    llm.engine.attention_backend=sparse
    assert llm.generate(prompt,params)[0].outputs[0].token_ids==reference
    sparse.clear_host_pool()

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_real_qwen_checkpoint_full_matches_reference():
    import os
    from adaptive_imi import LLM,SamplingParams
    path=os.environ.get('ADAPTIVEIMI_TEST_QWEN_MODEL')
    if not path:pytest.skip('set ADAPTIVEIMI_TEST_QWEN_MODEL')
    llm=LLM(model=path,attention_backend='full',device='cuda:0',local_files_only=True)
    adapter=llm.engine.model
    prompt='The capital of France is'
    with torch.inference_mode():
        ids=adapter.encode([prompt]);expected=[]
        for step in range(4):
            token=adapter.model(ids,use_cache=False).logits[:,-1:].argmax(-1)
            expected.append(int(token));ids=torch.cat([ids,token],1)
    assert llm.generate(prompt,SamplingParams(max_tokens=4,ignore_eos=True))[0].outputs[0].token_ids==expected
