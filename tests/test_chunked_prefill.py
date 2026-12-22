"""Layer-chunk execution matches full causal attention, including prefix offsets."""
from types import SimpleNamespace
import pytest
import torch
import torch.nn.functional as F
from adaptive_imi.models.llama import LlamaModelAdapter
from adaptive_imi.engine.chunked_prefill import run_chunked_layer
from adaptive_imi.attention.full import FullAttentionBackend
from adaptive_imi.attention.adaptive_imi import AdaptiveIMIAttentionBackend, AdaptiveIMISession
from adaptive_imi.cache.adaptive_imi import AdaptiveIMIKVCache
from adaptive_imi.config.adaptive_imi import AdaptiveIMIConfig
from adaptive_imi.config.request import RequestContext
from tests.test_adaptive_prefill import _FakeIndexBuilder


class ReferenceAttention:
    def prefill(self, query, key, value, *, causal):
        q, k = query.shape[1], key.shape[1]
        mask = torch.arange(k)[None, :] <= (torch.arange(q)[:, None] + k-q)
        groups = query.shape[2] // key.shape[2]
        return F.scaled_dot_product_attention(query.transpose(1,2),
            key.transpose(1,2).repeat_interleave(groups,1),
            value.transpose(1,2).repeat_interleave(groups,1), attn_mask=mask).transpose(1,2)


@pytest.mark.parametrize('chunk', [1, 3, 7, 16])
@pytest.mark.parametrize('batch', [1, 2, 4])
def test_model_chunks_match_full_and_sparse_build_once(chunk, batch):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(23)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        max_position_embeddings=128)).eval()
    adapter = LlamaModelAdapter(model)
    attention = ReferenceAttention()
    tokens = torch.arange(1, batch * 7 + 1).reshape(batch, 7)
    positions = torch.arange(7)[None].expand(batch, -1)
    full_backend = FullAttentionBackend()
    from adaptive_imi.cache.full import FullKVCache
    cache = FullKVCache(adapter.config, RequestContext(batch,(7,)*batch,9,2,'cpu'))
    full_session = SimpleNamespace(cache=cache, kernels=SimpleNamespace(attention=attention))
    # Full backend checks the concrete session type.
    from adaptive_imi.attention.full import FullAttentionSession
    full_session = FullAttentionSession(cache=cache, kernels=full_session.kernels)
    builder = _FakeIndexBuilder()
    config = AdaptiveIMIConfig(static_prefix_tokens=1, static_suffix_tokens=1)
    from adaptive_imi.index.host_pool import PinnedOutputPool
    from adaptive_imi.index.partition_cache import PartitionTensorCache
    sparse_cache = AdaptiveIMIKVCache(adapter.config, config, batch_size=batch,input_lengths=[7]*batch,
        max_model_len=9,max_new_tokens=2,device='cpu',index_builder=builder,
        host_pool=PinnedOutputPool(),partition_cache=PartitionTensorCache())
    sparse_cache.begin_prefill(input_lengths=[7]*batch)
    sparse = AdaptiveIMIAttentionBackend(config)
    sparse_session = AdaptiveIMISession(sparse_cache, SimpleNamespace(attention=attention))
    with torch.inference_mode():
        reference = adapter.embed(tokens)
        dense = reference.clone()
        indexed = reference.clone()
        for layer in range(2):
            def callback(q,k,v,**kwargs):
                return attention.prefill(q,k,v,causal=True)
            reference = adapter.layer_forward(layer,reference,positions,callback,prefill=True)
            dense = run_chunked_layer(adapter,full_backend,full_session,layer,dense,positions,chunk)
            indexed = run_chunked_layer(adapter,sparse,sparse_session,layer,indexed,positions,chunk)
            torch.testing.assert_close(dense,reference,atol=1e-5,rtol=1e-5)
            torch.testing.assert_close(indexed,reference,atol=1e-5,rtol=1e-5)
        sparse_cache.finalize_prefill()
    assert len(builder.calls)==2
    assert all(call[0].shape[1]==7 for call in builder.calls)
    cache.close()
    sparse_cache.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA driver is unavailable')
@pytest.mark.parametrize('q_len,kv_len', [(1,7),(3,7),(7,7)])
def test_flash_chunk_prefix_causal_alignment(q_len,kv_len):
    from adaptive_imi.kernels.attention_ops import FlashAttentionOps
    ops = FlashAttentionOps()
    q=torch.randn(1,q_len,4,128,device='cuda',dtype=torch.float16)
    k=torch.randn(1,kv_len,2,128,device='cuda',dtype=torch.float16)
    v=torch.randn_like(k)
    mask=torch.arange(kv_len,device='cuda')[None,:] <= (torch.arange(q_len,device='cuda')[:,None]+kv_len-q_len)
    expected=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2).repeat_interleave(2,1),
        v.transpose(1,2).repeat_interleave(2,1),attn_mask=mask).transpose(1,2)
    torch.testing.assert_close(ops.prefill(q,k,v,causal=True),expected,atol=3e-3,rtol=3e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA driver is unavailable')
@pytest.mark.parametrize('batch', [1, 2, 4])
def test_chunk_offload_preserves_global_reorder_and_slot_reuse(batch):
    from adaptive_imi.index.native_builder import NativeGpuIMIIndexBuilder
    from tests.test_prefill_pipeline import cache_for
    native = NativeGpuIMIIndexBuilder()
    class Builder:
        def __init__(self):
            self.calls = 0
        def enqueue_layer(self, **kwargs):
            self.calls += 1
            assert kwargs['config'].raw_chunks_preloaded
            assert kwargs['config'].staging.raw_chunks_end == 64
            return native.enqueue_layer(**kwargs)
    builder = Builder()
    cache = cache_for(builder, device='cuda:0', layers=3, batch=batch)
    sources = []
    try:
        for layer in range(3):
            key = torch.randn(batch,66,1,16,device='cuda:0',dtype=torch.float16)
            value = key+1
            sources.append((key,value))
            for start in range(0,66,7):
                end=min(start+7,66)
                cache.append_prompt_chunk(layer_idx=layer,key=key[:,start:end],value=value[:,start:end],
                                          start=start,end=end,total=66)
                if end < 66:
                    assert builder.calls == layer
            cache.after_prefill_layer()
        cache.finalize_prefill()
        assert builder.calls == 3
        for layer,(key,value) in enumerate(sources):
            index=cache.layer_index(layer)
            for row in range(batch):
                ids = index.token_ids_by_cluster[row].cpu().long()
                assert torch.equal(ids.sort().values, torch.arange(64))
                for actual, source in ((index.list_keys, key), (index.list_values, value)):
                    torch.testing.assert_close(actual[row, 0], source[row, 1:65, 0].cpu()[ids],
                                               rtol=0, atol=0)
    finally:
        cache.close()


def test_first_chunk_initializes_complete_prompt_without_explicit_begin():
    from tests.test_prefill_pipeline import cache_for
    builder = _FakeIndexBuilder()
    cache = cache_for(builder, layers=1)
    key = torch.zeros(1,66,1,16)
    try:
        cache.append_prompt_chunk(layer_idx=0,key=key[:,:7],value=key[:,:7],start=0,end=7,total=66)
        assert cache._prefill_started
        assert cache._sequence_length == 66
        assert cache._prompt_stores[0].lifecycle.received_tokens == 7
        assert builder.calls == []
        cache.append_prompt_chunk(layer_idx=0,key=key[:,7:],value=key[:,7:],start=7,end=66,total=66)
        cache.finalize_prefill()
        assert len(builder.calls) == 1
        assert builder.calls[0][2].middle_length == 64
    finally:
        cache.close()


def test_invalid_total_does_not_initialize_chunk_request():
    from tests.test_prefill_pipeline import cache_for
    cache = cache_for(_FakeIndexBuilder(), layers=1)
    try:
        key = torch.zeros(1,7,1,16)
        with pytest.raises(ValueError, match='geometry'):
            cache.append_prompt_chunk(layer_idx=0,key=key,value=key,start=0,end=7,total=7)
        assert not cache._prefill_started
    finally:
        cache.close()


@pytest.mark.parametrize("lengths", [[1, 2], [1, 1]])
def test_chunked_engine_rejects_padded_rows_before_allocating_session(lengths):
    from dataclasses import replace
    from adaptive_imi import SamplingParams
    from adaptive_imi.engine.engine import InferenceEngine
    from adaptive_imi.models.capabilities import ModelCapabilities
    from tests.fakes import FakeModelAdapter

    model = FakeModelAdapter()
    model.capabilities = replace(ModelCapabilities.from_legacy_config(model.config), chunked_prefill=True)
    model.input_lengths = lambda ids: lengths
    engine = InferenceEngine(model, FullAttentionBackend(), tokenizer=None, device="cpu",
                             prefill_chunk_size=1)
    with pytest.raises(ValueError, match="without padding"):
        engine.generate(["one", "two"], SamplingParams(max_tokens=2))
