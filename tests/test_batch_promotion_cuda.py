"""Full batch policy + resource/payload replay against the CPU oracle."""
from types import SimpleNamespace
import random

import pytest
import torch

from adaptive_imi.cache.batch_promotion import BatchPromotionState
from tests.promotion_reference import plan_batch


def _workspace(groups, clusters, cap, probes, buffers, dtype):
    device, dim = "cuda", 128
    hash_size = 1 << (cap * 4 - 1).bit_length()
    def ints(shape, fill=0, dtype=torch.int32):
        return torch.full(shape,fill,device=device,dtype=dtype)
    return SimpleNamespace(groups=groups,cache_pages=cap,nprobe=probes,buffer_pages=buffers,
        slot_keys=ints((groups,cap),-1,torch.int64),free_slots=ints((groups,cap)),
        cluster_state=ints((groups,clusters),dtype=torch.int8),
        miss_page_keys=ints((groups,buffers),-1,torch.int64),miss_cumsum=ints((groups,buffers)),
        miss_sizes=ints((groups,buffers)),miss_counts=ints((groups,)),
        promote_src_offsets=ints((groups,buffers)),promote_dst_slots=ints((groups,buffers)),
        promote_sizes=ints((groups,buffers)),promote_counts=ints((groups,)),free_counts=ints((groups,),cap),
        hot_pages=ints((groups,)),cold_pages=ints((groups,)),
        execution_keys=torch.zeros(groups,buffers*8,1,dim,device=device,dtype=dtype),
        execution_values=torch.zeros(groups,buffers*8,1,dim,device=device,dtype=dtype),
        cache_keys=torch.zeros(groups,cap,8,1,dim,device=device,dtype=dtype),
        cache_values=torch.zeros(groups,cap,8,1,dim,device=device,dtype=dtype),
        hash_keys=ints((groups,hash_size),-1,torch.int64),hash_values=ints((groups,hash_size),-1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layout", [(21, 12, 10, 40, 30), (601, 400, 300, 900, 3), (81, 64, 60, 4096, 12)])
@pytest.mark.parametrize("hot_ratio", [0.5, 0.3])
def test_multistep_batch_policy_payload_and_resources(dtype, layout, hot_ratio):
    device="cuda"
    groups = 2
    clusters, cap, probes, buffers, steps = layout
    rng=random.Random(72)
    token_sizes=[rng.randint(1, 24) for _ in range(clusters-1)]+[0]
    pages={c:(n+7)//8 for c,n in enumerate(token_sizes[:-1])}
    sizes=torch.tensor([token_sizes]*groups,device=device,dtype=torch.int32)
    w = _workspace(groups, clusters, cap, probes, buffers, dtype)
    index=SimpleNamespace(cluster_sizes=sizes)
    state=BatchPromotionState.create(w,index,hot_ratio)
    hot_capacity=int(cap*hot_ratio)
    w.selected_clusters=torch.full((groups,probes),clusters-1,dtype=torch.int64,device=device)
    hot=[() for _ in range(groups)];cold=[() for _ in range(groups)]
    for step in range(steps):
        selections=[rng.sample(range(clusters-1), probes) for _ in range(groups)]
        if step%7==0:selections=[[] for _ in range(groups)]
        selected=w.selected_clusters
        selected.fill_(clusters-1)
        expected=[]
        for g,sel in enumerate(selections):
            expected.append(plan_batch(hot=hot[g],cold=cold[g],selected=sel,pages=pages,
                                      hot_capacity=hot_capacity,cold_capacity=cap-hot_capacity,promotion_budget=buffers))
            resident=set(hot[g]+cold[g]);page=offset=0
            selected[g,:len(sel)]=torch.tensor(sel,device=device,dtype=torch.int64)
            for c in sel:
                if c in resident:continue
                for p in range(pages[c]):
                    size=min(8,token_sizes[c]-p*8)
                    w.miss_page_keys[g,page]=(c<<32)|p
                    w.miss_cumsum[g,page]=offset;w.miss_sizes[g,page]=size
                    w.execution_keys[g,offset:offset+size].fill_(c*32+p)
                    w.execution_values[g,offset:offset+size].fill_(-c*32-p)
                    offset+=size;page+=1
            w.miss_counts[g]=page
        state.promote(w,index,selected,0)
        torch.cuda.synchronize()
        for g,result in enumerate(expected):
            hn,cn=state.counts[g].tolist()
            assert tuple(state.hot[g,:hn].tolist())==result.hot
            assert tuple(state.cold[g,:cn].tolist())==result.cold
            assert int(w.hot_pages[g])==result.hot_pages
            assert int(w.cold_pages[g])==result.cold_pages
            hot[g],cold[g]=result.hot,result.cold
            slot_keys=w.slot_keys[g].tolist()
            wanted={(c<<32)|p for c in hot[g]+cold[g] for p in range(pages[c])}
            actual=[k for k in slot_keys if k>=0]
            assert set(actual)==wanted and len(actual)==len(wanted)
            free=int(w.free_counts[g]);free_slots=w.free_slots[g,:free].tolist()
            assert len(set(free_slots))==free==cap-len(wanted)
            assert set(free_slots)=={i for i,k in enumerate(slot_keys) if k<0}
            hk,hv=w.hash_keys[g].tolist(),w.hash_values[g].tolist()
            assert {k:v for k,v in zip(hk,hv) if k>=0}=={k:i for i,k in enumerate(slot_keys) if k>=0}
            assert int(w.promote_counts[g])==result.admitted_pages
            for slot,key in enumerate(slot_keys):
                if key<0:continue
                c,p=key>>32,key&0xffffffff;n=min(8,token_sizes[c]-p*8)
                assert (w.cache_keys[g,slot,:n]==c*32+p).all()
                assert (w.cache_values[g,slot,:n]==-c*32-p).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_graph_policy_keeps_hit_offset_across_warps():
    """Multiple tiles of untouched hot IDs must follow the same hit prefix in every warp."""
    groups, clusters, cap, probes = 8, 2049, 2048, 2048
    w = _workspace(groups, clusters, cap, probes, 1, torch.bfloat16)
    sizes = torch.full((groups, clusters), 8, dtype=torch.int32, device="cuda")
    sizes[:, -1] = 0
    index = SimpleNamespace(cluster_sizes=sizes)
    state = BatchPromotionState.create(w, index, 0.5)
    hot = torch.arange(1000, device="cuda", dtype=torch.int32)
    selected = torch.full((groups, probes), clusters-1, dtype=torch.int64, device="cuda")
    selected[:, :257] = hot[::3][:257]
    prefix = torch.zeros(1, dtype=torch.int32, device="cuda")
    oracle = plan_batch(hot=tuple(range(1000)), cold=(), selected=range(0, 771, 3),
                        pages=dict.fromkeys(range(1000), 1), hot_capacity=1024,
                        cold_capacity=1024, promotion_budget=1)
    expected = torch.tensor(oracle.hot, dtype=torch.int32, device="cuda")
    keys = hot.long() << 32
    errors = torch.zeros((), dtype=torch.int32, device="cuda")

    def check():
        state.scratch.fill_(clusters-1)
        state.hot[:, :1000].copy_(hot)
        state.counts[:, 0].fill_(1000)
        state.counts[:, 1].zero_()
        w.cluster_state.zero_()
        w.cluster_state[:, :1000].fill_(2)
        w.slot_keys[:, :1000].copy_(keys)
        state.promote(w, index, selected, prefix)
        errors.add_((state.hot[:, :1000] != expected).any().int())

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        check()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            check()
        for _ in range(512):
            graph.replay()
    stream.synchronize()
    assert errors.item() == 0
    assert state.counts.tolist() == [[1000, 0]] * groups
    assert w.hot_pages.tolist() == [1000] * groups
