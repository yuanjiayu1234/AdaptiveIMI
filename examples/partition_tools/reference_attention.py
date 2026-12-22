"""G1 diagnostic reference backends. Eager only; never production defaults."""
import math
import torch
from adaptive_imi.attention.full import FullAttentionBackend
from .runtime import NativeEvaluator,EvalConfig
from adaptive_imi.index.partition import build_sequential_rope_partition


def exact_mask(scores,prompt_length,budget,*,shared,prefix=4,suffix=64):
    """scores [KV heads,GQA heads,total KV]; static/generated KV always visible."""
    if scores.ndim!=3 or not 0<budget<=1 or prompt_length>scores.shape[-1]:raise ValueError('invalid geometry/budget')
    end=prompt_length-suffix
    if end<=prefix:raise ValueError('no indexed middle')
    n=end-prefix;k=max(1,int(n*budget))
    probabilities=scores.float().softmax(-1)
    middle=probabilities[:,:,prefix:end]
    ranked=middle.mean(1,keepdim=True) if shared else middle
    # Stable ties: earliest original token index. Shared objective uses normalized head probabilities.
    chosen=ranked.argsort(dim=-1,descending=True,stable=True)[...,:k]
    mask=torch.ones_like(scores,dtype=torch.bool);mask[:,:,prefix:end]=False
    if shared:chosen=chosen.expand(-1,scores.shape[1],-1)
    mask.scatter_(-1,chosen+prefix,True)
    return mask


@torch.inference_mode()
def full_kmeans(keys,clusters,seed=0,iterations=10):
    if keys.ndim!=2 or not 1<=clusters<=len(keys):raise ValueError('invalid clusters')
    x=keys.float();generator=torch.Generator(device='cpu').manual_seed(seed)
    centers=x[torch.randperm(len(x),generator=generator)[:clusters].to(x.device)].clone()
    for _ in range(iterations):
        labels=torch.cat([torch.cdist(b,centers).argmin(-1) for b in x.split(512)])
        counts=torch.bincount(labels,minlength=clusters)
        means=torch.zeros_like(centers).index_add_(0,labels,x)/counts.clamp_min(1)[:,None]
        centers=torch.where(counts[:,None]>0,means,centers)
    labels=torch.cat([torch.cdist(b,centers).argmin(-1) for b in x.split(512)])
    _,labels=torch.unique(labels,sorted=True,return_inverse=True)
    counts=torch.bincount(labels)
    centers=torch.zeros((len(counts),x.shape[1]),device=x.device).index_add_(0,labels,x)/counts[:,None]
    return labels,counts,centers


class ReferenceAttention(FullAttentionBackend):
    def __init__(self,mode,*,budget=.1,seed=0):
        super().__init__()
        if mode not in {'exact_shared','exact_head','kmeans_matched','kmeans_target','sequential_control'}:raise ValueError('unknown G1 reference')
        self.mode,self.budget,self.seed=mode,budget,seed
        self.indices={};self.records=[]
        self.evaluator=None

    def finalize_prefill(self,session):
        super().finalize_prefill(session)
        self.indices={};self.records=[]
        if self.mode.startswith('exact'):return
        self.evaluator=NativeEvaluator(EvalConfig(budget=self.budget))
        prompt=session.cache.request.input_lengths[0]
        for layer,keys in enumerate(session.cache._keys):
            heads=keys.shape[2];spec=build_sequential_rope_partition(kv_heads=heads,head_dim=keys.shape[-1])
            native=self.evaluator.build(keys[:,:prompt],spec)
            if self.mode=='sequential_control':
                labels=torch.empty((heads,prompt-68),device=keys.device,dtype=torch.long)
                for h in range(heads):labels[h,native['ids'][h].long()]=torch.repeat_interleave(torch.arange(native['sizes'].shape[1],device=keys.device),native['sizes'][h].long())
                self.indices[layer]=(labels,native);continue
            built=[]
            for h in range(heads):
                middle=keys[0,4:prompt-64,h]
                count=int(native['counts'][h]) if self.mode=='kmeans_matched' else math.ceil(len(middle)/16)
                built.append(full_kmeans(middle,count,self.seed+layer*heads+h))
            width=max(len(x[1]) for x in built)+1
            sizes=torch.zeros((heads,width),device=keys.device,dtype=torch.int32)
            centers=torch.zeros((heads,width,keys.shape[-1]),device=keys.device,dtype=native['centroids'].dtype)
            for h,(_,counts,c) in enumerate(built):sizes[h,:len(counts)]=counts;centers[h,:len(c)]=c
            index=dict(sizes=sizes,centroids=centers,mask=sizes==0,tokens=prompt-68)
            self.indices[layer]=(torch.stack([x[0] for x in built]),index)
            self.records.append(dict(layer=layer,cluster_counts=[len(x[1]) for x in built],reference_native_counts=native['counts'].cpu().tolist(),mode=self.mode))

    def forward_decode(self,q,k,v,*,layer_idx,session):
        cache=session.cache;state=cache.begin_decode(layer_idx=layer_idx,key=k,value=v)
        start=int(state.cache_seqlens[0]);state.key_cache[:,start:start+1].copy_(k);state.value_cache[:,start:start+1].copy_(v)
        keys=state.key_cache[0,:start+1].transpose(0,1).float();values=state.value_cache[0,:start+1].transpose(0,1).float()
        heads=keys.shape[0];groups=q.shape[2]//heads;query=q[0,0].reshape(heads,groups,-1)
        scores=torch.einsum('hgd,htd->hgt',query.float(),keys)/math.sqrt(keys.shape[-1])
        prompt=cache.request.input_lengths[0]
        if self.mode.startswith('exact'):mask=exact_mask(scores,prompt,self.budget,shared=self.mode=='exact_shared')
        else:
            labels,index=self.indices[layer_idx]
            selected=self.evaluator.select(query,index)
            keep=torch.zeros_like(index['sizes'],dtype=torch.bool).scatter_(1,selected,True);keep[:,-1]=False
            mask=torch.ones_like(scores,dtype=torch.bool);mask[:,:,4:prompt-64]=keep.gather(1,labels)[:,None,:]
        output=torch.einsum('hgt,htd->hgd',scores.masked_fill(~mask,float('-inf')).softmax(-1),values)
        cache.commit_decode(layer_idx=layer_idx)
        self.records.append(dict(layer=layer_idx,position=start,selected_middle=mask[:,:,4:prompt-64].sum(-1).cpu().tolist()))
        return output.reshape_as(q).to(q.dtype)

    def close_session(self,session):
        try:super().close_session(session)
        finally:self.indices={};self.evaluator=None
