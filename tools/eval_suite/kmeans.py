"""Full-dimensional Lloyd reference index with host KV and native sparse decode.

Offline baseline construction, not an optimized production k-means trainer.
K=ceil(middle_tokens/16), 10 Lloyd iterations, fixed seed per KV head.
"""
import math
import torch
from adaptive_imi.index.metadata import LayerIndex


def cluster(keys, clusters, seed, iterations):
    x=keys.float()
    if not torch.isfinite(x).all():raise ValueError('nonfinite keys')
    g=torch.Generator(device='cpu').manual_seed(seed)
    centers=x[torch.randperm(len(x),generator=g)[:clusters].to(x.device)].clone()
    for _ in range(iterations):
        labels=torch.cat([torch.cdist(b,centers).argmin(-1) for b in x.split(512)])
        counts=torch.bincount(labels,minlength=clusters)
        means=torch.zeros_like(centers).index_add_(0,labels,x)/counts.clamp_min(1)[:,None]
        centers=torch.where(counts[:,None]>0,means,centers)
    labels=torch.cat([torch.cdist(b,centers).argmin(-1) for b in x.split(512)])
    _,labels=torch.unique(labels,sorted=True,return_inverse=True)
    counts=torch.bincount(labels)
    means=torch.zeros((len(counts),x.shape[1]),device=x.device).index_add_(0,labels,x)/counts[:,None]
    return labels,counts,means


class CompletedBuild:
    def __init__(self,index):self.index=index
    def finish(self):return self.index
    def cancel(self):pass


class FullKMeansBuilder:
    def __init__(self,seed=20261119):self.seed=seed

    @torch.inference_mode()
    def enqueue_layer(self,*,key,value,layout,config):
        if layout.batch_size!=1:raise ValueError('reference builder supports batch1')
        n=layout.middle_length;h=layout.kv_heads;d=layout.head_dim;start=layout.middle_start
        keys=key[0,start:start+n];values=value[0,start:start+n]
        k=max(1,math.ceil(n/config.target_cluster_size))
        output_k,output_v=config.output_leases.allocate((1,h,n,d),key.dtype,key.device)
        built=[];ids=[]
        for head in range(h):
            labels,counts,centers=cluster(keys[:,head],k,self.seed+head,config.kmeans_iters)
            order=labels.argsort(stable=True)
            # Transfer once per head; prompt KV is never retained across all GPU layers.
            output_k[0,head].copy_(keys[:,head][order],non_blocking=False)
            output_v[0,head].copy_(values[:,head][order],non_blocking=False)
            built.append((counts,centers));ids.append(order.to(torch.int32))
        width=max(len(c) for c,_ in built)+1
        sizes=torch.zeros((h,width),device=key.device,dtype=torch.int32)
        centers=torch.zeros((h,width,d),device=key.device,dtype=torch.float32)
        counts=torch.tensor([len(c) for c,_ in built],device=key.device,dtype=torch.int32)
        for head,(c,m) in enumerate(built):sizes[head,:len(c)]=c;centers[head,:len(c)]=m
        offsets=torch.cat([torch.zeros((h,1),device=key.device,dtype=torch.int32),sizes.cumsum(1,dtype=torch.int32)],1)
        index=LayerIndex(output_k,output_v,centers,sizes,offsets,counts,torch.full((h,),n,device=key.device,dtype=torch.int32),torch.stack(ids),sizes==0)
        torch.cuda.current_stream(key.device).synchronize()
        index.validate(batch_size=1,kv_heads=h,head_dim=d)
        return CompletedBuild(index)
