"""Native MSE plus output error on full-trajectory queries and original prompt index."""
import math
import torch
from .objective import MSEEvaluator
from .constrained_search import output_error


class OutputEvaluator(MSEEvaluator):
    def evaluate_output(self, keys, values, queries, positions, spec, prompt_length):
        if keys.shape!=values.shape or prompt_length>keys.shape[1]:raise ValueError('invalid KV geometry')
        if positions.numel()!=queries.shape[1] or (positions<0).any() or (positions>=keys.shape[1]).any():
            raise ValueError('query positions outside captured KV')
        rows=super().evaluate(keys[:,:prompt_length],queries,positions,spec)
        index=self.last_index
        heads=keys.shape[2];groups=queries.shape[2]//heads
        labels=torch.empty((heads,index['tokens']),device=keys.device,dtype=torch.long)
        for h in range(heads):
            labels[h,index['ids'][h].long()]=torch.repeat_interleave(
                torch.arange(index['sizes'].shape[1],device=keys.device),index['sizes'][h].long())
        masks=[]
        for query in queries[0]:
            selected=self.select(query.reshape(heads,groups,-1),index)
            keep=torch.zeros_like(index['sizes'],dtype=torch.bool).scatter_(1,selected,True)
            keep[:,-1]=False
            masks.append(keep.gather(1,labels))
        masks=torch.stack(masks)
        for row in rows:
            h=row['head'];k=keys[0,:,h].float();v=values[0,:,h].float()
            q=queries[0,:,h*groups:(h+1)*groups].float()
            scores=torch.einsum('qgd,td->qgt',q,k)/math.sqrt(k.shape[-1])
            causal=torch.arange(len(k),device=k.device)[None,:]<=positions[:,None]
            scores.masked_fill_(~causal[:,None,:],float('-inf'))
            keep=torch.ones_like(scores,dtype=torch.bool)
            end=prompt_length-self.config.suffix
            keep[:,:,self.config.prefix:end]=masks[:,h,None,:]
            keep &= causal[:,None,:]
            errors=output_error(scores,v,keep)
            row['output_error']=float(errors.mean())
            row['output_error_per_query']=errors.mean(1).cpu().tolist()
        return rows
