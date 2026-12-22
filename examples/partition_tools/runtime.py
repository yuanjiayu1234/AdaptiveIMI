"""Layer-streamed real model Q/K evaluation using production CUDA operators."""
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
import torch
from adaptive_imi.index.native_builder import NativeGpuIMIIndexBuilder
from adaptive_imi.index.partition import choose_k_values
from adaptive_imi.index.partition_cache import PartitionTensorCache
from adaptive_imi.kernels.native_adaptive_imi_ops import NativeAdaptiveIMIOps
from adaptive_imi.kernels.attention_ops import FlashAttentionOps
from adaptive_imi.engine.chunked_prefill import run_chunked_layer
from .metrics import coverage
from .data import independence_group


@dataclass(frozen=True)
class EvalConfig:
    lengths: tuple = (8192,32768,131072)
    layers: tuple = ()
    queries: int = 64
    chunk_size: int = 2048
    budget: float = .1
    k_policy: str = 'adaptive'
    candidate_mode: str = 'all'
    kmeans_iters: int = 10
    target_cluster_size: int = 16
    prefix: int = 4
    suffix: int = 64

    def validate(self):
        if self.prefix < 0 or self.suffix < 1 or self.kmeans_iters < 1 or self.target_cluster_size < 1:
            raise ValueError('invalid static region or clustering configuration')
        if not self.lengths or min(self.lengths) <= self.prefix+self.suffix:
            raise ValueError('contexts must contain an indexed middle')
        if not 1 <= self.queries <= self.suffix or self.chunk_size < 1 or not 0 < self.budget <= 1:
            raise ValueError('invalid query/chunk/budget configuration')
        if self.k_policy not in {'legacy','adaptive'} or self.candidate_mode not in {'legacy','all'}:
            raise ValueError('invalid retrieval policy')


class NativeEvaluator:
    def __init__(self, config):
        config.validate()
        self.config = config
        self.builder = NativeGpuIMIIndexBuilder()
        self.ops = NativeAdaptiveIMIOps()
        self.partition_cache = PartitionTensorCache()

    def build(self, keys, spec):
        """Same BHTD strides, metadata and K policy as NativeGpuIMIIndexBuilder."""
        cfg = self.config
        middle = keys[:,cfg.prefix:-cfg.suffix].transpose(1,2)
        _, heads, tokens, dim = middle.shape
        ids, mask = self.partition_cache.get(spec,batch_size=1,kv_heads=heads,head_dim=dim,device=keys.device)
        ks = choose_k_values(spec,token_count=tokens,target_cluster_size=cfg.target_cluster_size,policy=cfg.k_policy)
        counts = torch.full((heads,),tokens,device=keys.device,dtype=torch.int32)
        k_tensor = torch.tensor(ks,device=keys.device,dtype=torch.int32)
        out = self.builder._call_builder(middle,counts,ids,mask,k_tensor,cfg.kmeans_iters,max(ks),min(math.prod(ks),tokens))
        token_ids,sizes,offsets,counts,centroids = out[:5]
        centroids,sizes,offsets,mask = self.builder._materialize_decode_metadata(centroids,sizes,offsets,counts)
        return dict(ids=token_ids,sizes=sizes,offsets=offsets,counts=counts,centroids=centroids,mask=mask,k_values=ks,tokens=tokens)

    def select(self, query, index):
        cfg = self.config
        heads,_,_ = query.shape
        columns = index['sizes'].shape[1]
        probes = columns-1 if cfg.candidate_mode=='all' else max(1,min(columns-1,round((columns-1)*cfg.budget)))
        scores = self.ops.query_cluster_similarity(query.contiguous(),index['centroids'])
        selected = torch.empty((heads,probes),device=query.device,dtype=torch.int64)
        scratch = torch.empty((2,heads,columns),device=query.device,dtype=torch.int64)
        budgets = torch.full((heads,),max(1,int(index['tokens']*cfg.budget)),device=query.device,dtype=torch.int32)
        limits = torch.full_like(budgets,probes)
        self.ops.select_clusters_by_budget(scores,index['sizes'],index['mask'],budgets,limits,selected,scratch)
        return selected

    def evaluate(self, keys, queries, positions, spec):
        cfg = self.config
        index = self.build(keys,spec)
        heads = keys.shape[2]
        groups = queries.shape[2]//heads
        tokens = index['tokens']
        labels = torch.empty((heads,tokens),device=keys.device,dtype=torch.long)
        # Inverse compact token permutation. Offline only; no host KV transfer.
        for head in range(heads):
            ids = index['ids'][head].long()
            cluster_ids = torch.repeat_interleave(torch.arange(index['sizes'].shape[1],device=keys.device),index['sizes'][head].long())
            if cluster_ids.numel()!=tokens:
                raise RuntimeError('native index did not cover every middle token')
            labels[head,ids] = cluster_ids
        selected_masks = []
        for query in queries[0]:
            chosen = self.select(query.reshape(heads,groups,-1),index)
            cluster_keep = torch.zeros_like(index['sizes'],dtype=torch.bool)
            cluster_keep.scatter_(1,chosen,True)
            cluster_keep[:,-1] = False
            selected_masks.append(cluster_keep.gather(1,labels))
        selected_masks = torch.stack(selected_masks)
        rows = []
        for head in range(heads):
            q = queries[0,:,head*groups:(head+1)*groups].float()
            k = keys[0,:,head].float()
            scores = torch.einsum('qgd,td->qgt',q,k)/math.sqrt(k.shape[-1])
            future = torch.arange(k.shape[0],device=k.device)[None,:] > positions[:,None]
            scores.masked_fill_(future[:,None,:],float('-inf'))
            metrics = [coverage(scores[i],selected_masks[i,head],cfg.prefix,cfg.suffix) for i in range(len(positions))]
            energy = keys[0,cfg.prefix:-cfg.suffix,head].float().var(0,unbiased=False)
            half = energy.numel()//2
            row = {name:sum(m[name] for m in metrics)/len(metrics) for name in metrics[0]}
            row.update(head=head,cluster_count=int(index['counts'][head]),
                       max_cluster_size=int(index['sizes'][head].max()),k_values=index['k_values'],
                       pair_energy=(energy[:half]+energy[half:]).cpu().tolist())
            rows.append(row)
        return rows


class LayerCapture:
    def __init__(self, callback, config):
        self.callback,self.config = callback,config
        self.attention = FlashAttentionOps()
        self.keys = self.values = self.queries = None

    def forward_prefill_chunk(self, query,key,value,*,layer_idx,session,start,end,total):
        if start == 0:
            shape = (1,total,key.shape[2],key.shape[3])
            self.keys = torch.empty(shape,device=key.device,dtype=key.dtype)
            self.values = torch.empty_like(self.keys)
            self.queries = []
        self.keys[:,start:end].copy_(key)
        self.values[:,start:end].copy_(value)
        tail = max(start,total-self.config.suffix)
        if end > tail:
            self.queries.append(query[:,tail-start:].clone())
        return self.attention.prefill(query,self.keys[:,:end],self.values[:,:end],causal=True)

    def finish(self, layer):
        queries = torch.cat(self.queries,dim=1)
        indices = torch.linspace(0,queries.shape[1]-1,self.config.queries,device=queries.device).long()
        positions = indices + self.keys.shape[1]-self.config.suffix
        self.values = None
        try:
            self.callback(layer,self.keys,queries[:,indices],positions)
        finally:
            self.keys = self.queries = None


@torch.inference_mode()
def evaluate_records(adapter, records, variants, config, report, *, layer_observer=None, evaluator=None):
    """Recompute one prompt at a time. No dataset-size KV files or resident cache."""
    config.validate()
    if not records:
        raise ValueError('empty calibration set')
    layers = config.layers or tuple(range(adapter.config.num_layers))
    if min(layers)<0 or max(layers)>=adapter.config.num_layers:
        raise ValueError('layer selection outside model')
    if max(config.lengths)>adapter.config.max_position_embeddings:
        raise ValueError('requested context exceeds configured model; configure YaRN explicitly')
    evaluator = evaluator or NativeEvaluator(config)
    results = []
    for record in records:
        encoded = adapter.tokenizer.encode(record['prompt'],add_special_tokens=True)
        for length in config.lengths:
            if len(encoded)<length:
                raise ValueError(f"{record['id']} has {len(encoded)} tokens, requires {length}; no repeat/padding")
            ids = torch.tensor([encoded[:length]],device=adapter.device,dtype=torch.long)
            sha = hashlib.sha256(json.dumps(encoded[:length]).encode()).hexdigest()
            def callback(layer,keys,queries,positions):
                if layer not in layers:
                    return
                if layer_observer is not None:
                    layer_observer(layer,keys,queries,positions)
                for label,specs in variants.items():
                    for row in evaluator.evaluate(keys,queries,positions,specs[layer]):
                        row.update(id=record['id'],document_id=record['document_id'],independence_group=independence_group(record),source=record['source'],length=length,layer=layer,
                                   variant=label,prompt_sha256=sha,query_positions=positions.cpu().tolist())
                        results.append(row)
                        report.write(json.dumps(row)+'\n')
                    report.flush()
                finish = getattr(evaluator, 'finish_layer', None)
                if finish is not None:
                    finish()
                print(json.dumps(dict(event='layer',id=record['id'],length=length,layer=layer)),flush=True)
            capture = LayerCapture(callback,config)
            hidden = adapter.embed(ids)
            positions = torch.arange(length,device=ids.device)[None,:]
            for layer in range(max(layers)+1):
                hidden = run_chunked_layer(adapter,capture,None,layer,hidden,positions,config.chunk_size)
                capture.finish(layer)
            del hidden,ids,capture
    return results
