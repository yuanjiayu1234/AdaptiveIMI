"""Offline evaluator caches teacher probabilities across candidate partitions."""
import math
import torch
from .runtime import NativeEvaluator


class StudyEvaluator(NativeEvaluator):
    def __init__(self, config):
        super().__init__(config)
        self.finish_layer()

    def finish_layer(self):
        self.cache=None
        self.key_owner=None

    def prepare(self, keys, queries, positions):
        cfg=self.config
        _,length,heads,dim=keys.shape
        qcount=queries.shape[1]
        groups=queries.shape[2]//heads
        q=queries[0].reshape(qcount,heads,groups,dim).permute(1,0,2,3).float()
        k=keys[0].permute(1,0,2).float()
        scores=torch.einsum('hqgd,htd->hqgt',q,k)/math.sqrt(dim)
        end=length-cfg.suffix
        if not torch.isfinite(scores).all():raise ValueError('nonfinite teacher scores')
        future=torch.arange(length,device=k.device)[None,:]>positions[:,None]
        scores.masked_fill_(future[None,:,None,:],float('-inf'))
        full=scores.softmax(-1)
        conditional=scores[...,:end].softmax(-1)
        middle=conditional[...,cfg.prefix:]
        recall_k=min(100,end-cfg.prefix)
        truth=scores[...,cfg.prefix:end].topk(recall_k,dim=-1).indices
        grouped_truth=scores[...,cfg.prefix:end].sum(2).topk(recall_k,dim=-1).indices
        budget=max(1,int((end-cfg.prefix)*cfg.budget))
        top=middle.topk(budget,dim=-1).values.cumsum(-1)
        oracle=torch.cat((torch.zeros_like(top[...,:1]),top),-1)
        variance=k[:,cfg.prefix:end].var(1,unbiased=False)
        energies=(variance[:,:dim//2]+variance[:,dim//2:]).cpu().tolist()
        self.cache=dict(full_middle=full[...,cfg.prefix:end].contiguous(),conditional_middle=middle.contiguous(),
            prefix=conditional[...,:cfg.prefix].sum(-1),full_static=1-full[...,cfg.prefix:end].sum(-1),
            truth=truth,grouped_truth=grouped_truth,oracle=oracle,energies=energies)
        self.key_owner=keys

    def evaluate(self,keys,queries,positions,spec):
        if self.key_owner is not keys:self.prepare(keys,queries,positions)
        cache=self.cache
        index=self.build(keys,spec)
        heads=keys.shape[2];groups=queries.shape[2]//heads;tokens=index['tokens']
        labels=torch.empty((heads,tokens),device=keys.device,dtype=torch.long)
        for head in range(heads):
            cluster_ids=torch.repeat_interleave(torch.arange(index['sizes'].shape[1],device=keys.device),index['sizes'][head].long())
            if cluster_ids.numel()!=tokens:raise RuntimeError('invalid native token coverage')
            labels[head,index['ids'][head].long()]=cluster_ids
        masks=[]
        for query in queries[0]:
            chosen=self.select(query.reshape(heads,groups,-1),index)
            keep=torch.zeros_like(index['sizes'],dtype=torch.bool)
            keep.scatter_(1,chosen,True);keep[:,-1]=False
            masks.append(keep.gather(1,labels))
        mask=torch.stack(masks,dim=1)
        counts=mask.sum(-1)
        weights=mask.float()
        conditional=cache['prefix']+torch.einsum('hqgt,hqt->hqg',cache['conditional_middle'],weights)
        full=cache['full_static']+torch.einsum('hqgt,hqt->hqg',cache['full_middle'],weights)
        recall=mask[:,:,None,:].expand(-1,-1,groups,-1).gather(-1,cache['truth']).float().mean(-1)
        grouped=mask.gather(-1,cache['grouped_truth']).float().mean(-1)
        oracle=cache['oracle'].gather(-1,counts[:,:,None,None].expand(-1,-1,groups,1)).squeeze(-1)+cache['prefix']
        metrics=torch.stack([conditional.mean((1,2)),full.mean((1,2)),recall.mean((1,2)),
                             grouped.mean(1),oracle.mean((1,2)),counts.float().mean(1)],dim=1).cpu().tolist()
        sizes=index['sizes'].max(1).values.cpu().tolist()
        clusters=index['counts'].cpu().tolist()
        names=['coverage','full_coverage','candidate_recall','grouped_query_recall','oracle_at_selected_count','selected_tokens']
        return [dict(zip(names,values),head=head,cluster_count=clusters[head],max_cluster_size=sizes[head],
                     k_values=index['k_values'],pair_energy=cache['energies'][head]) for head,values in enumerate(metrics)]
