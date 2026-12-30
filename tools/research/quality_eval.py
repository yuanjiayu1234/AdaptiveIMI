"""Teacher-forced sparse quality diagnostics on a JSONL prompt set.

Each line contains {"id": ..., "prompt": ...}. Full greedy generation defines
one trajectory. Sparse runs consume exactly those tokens, not their own argmax.
Dense per-head probabilities are saved to disk to bound GPU residency. This is
an intentionally synchronizing evaluation, never a latency benchmark. Task-level
LongBench/RULER scores require their own datasets and scorers and are not implied
by these diagnostics.
"""
import argparse
import json
from pathlib import Path
import torch
from adaptive_imi import LLM, AdaptiveIMIConfig, SamplingParams
from adaptive_imi.attention.full import FullAttentionBackend
from adaptive_imi.attention.adaptive_imi import AdaptiveIMIAttentionBackend
from adaptive_imi.kernels.native_adaptive_imi_ops import NativeAdaptiveIMIOps
from adaptive_imi.kernels.provider import NativeCudaKernelProvider


def logit_metrics(teacher, student):
    if teacher.shape != student.shape or not torch.isfinite(teacher).all() or not torch.isfinite(student).all():
        raise ValueError('logits must have matching shapes and finite values')
    a,b=teacher.double().log_softmax(-1),student.double().log_softmax(-1)
    return dict(top1_agreement=float((teacher.argmax(-1)==student.argmax(-1)).double().mean()),
                kl_teacher_student=float((a.exp()*(a-b)).sum(-1).mean()))


def retained_mass(probabilities, positions):
    """Average teacher probability mass over KV heads and their query heads."""
    if len(positions)!=probabilities.shape[0]: raise ValueError('KV head count mismatch')
    values=[]
    for row,ids in enumerate(positions):
        if len(set(ids))!=len(ids) or any(i<0 or i>=probabilities.shape[-1] for i in ids):
            raise ValueError('selected token positions must be unique and in range')
        values.append(probabilities[row,:,ids].sum(-1).mean())
    return float(torch.stack(values).mean())


class TeacherBackend(FullAttentionBackend):
    def __init__(self, folder, diagnostic_layers=None):
        super().__init__();self.folder=folder;self.steps={}
        self.diagnostic_layers=diagnostic_layers
    def forward_decode(self, query,key,value,*,layer_idx,session):
        result=super().forward_decode(query,key,value,layer_idx=layer_idx,session=session)
        if self.diagnostic_layers is not None and layer_idx not in self.diagnostic_layers:return result
        step=self.steps.get(layer_idx,0);self.steps[layer_idx]=step+1
        length=int(session.cache.lengths_for_layer(layer_idx)[0])
        heads=key.shape[2];groups=query.shape[2]//heads
        q=query[0,0].float().reshape(heads,groups,-1)
        k=session.cache._keys[layer_idx][0,:length].float().transpose(0,1)
        scores=torch.einsum('hgd,htd->hgt',q,k)/(query.shape[-1]**.5)
        torch.save(scores.softmax(-1).cpu(),self.folder/f'attn-{step}-{layer_idx}.pt')
        return result


class StudentBackend:
    def __init__(self,folder,old_selection=False,diagnostic_layers=None,**config):
        provider = None
        if old_selection:
            ops=NativeAdaptiveIMIOps()
            # Explicit evaluation reference, never a production fallback.
            ops.select_clusters_by_budget=None
            provider=NativeCudaKernelProvider(adaptive_imi_ops=ops)
        self._inner=AdaptiveIMIAttentionBackend(AdaptiveIMIConfig(min_sparse_context_length=0,**config),kernel_provider=provider)
        self.capabilities=self._inner.capabilities
        self.folder=folder;self.mass=[];self.steps={}
        self.diagnostic_layers=diagnostic_layers
    def __getattr__(self,name):
        return getattr(self._inner,name)
    def forward_decode(self,query,key,value,*,layer_idx,session):
        result=self._inner.forward_decode(query,key,value,layer_idx=layer_idx,session=session)
        if self.diagnostic_layers is not None and layer_idx not in self.diagnostic_layers:return result
        step=self.steps.get(layer_idx,0);self.steps[layer_idx]=step+1
        w=session.cache.cache_aware_workspace(layer_idx);index=session.cache.layer_index(layer_idx)
        selected=w.selected_clusters.cpu().tolist()
        offsets=index.cluster_offsets.cpu();sizes=index.cluster_sizes.cpu()
        ids=index.token_ids_by_cluster.cpu();length=session.cache.input_lengths[0]
        positions=[]
        for row,clusters in enumerate(selected):
            chosen=list(range(self.config.static_prefix_tokens))
            chosen+=list(range(length-self.config.static_suffix_tokens,length))
            for cluster in clusters:
                if cluster==sizes.shape[1]-1:continue
                start=int(offsets[row,cluster]);count=int(sizes[row,cluster])
                chosen += [self.config.static_prefix_tokens+int(t) for t in ids[row,start:start+count]]
            chosen+=list(range(length,length+step+1)) # prior generated KV and current token
            positions.append(chosen)
        probabilities=torch.load(self.folder/f'attn-{step}-{layer_idx}.pt',weights_only=True)
        self.mass.append(dict(step=step+1,layer=layer_idx,retained_attention_mass=retained_mass(probabilities,positions)))
        return result


def evaluate(llm,prompt,folder,tokens):
    folder.mkdir(parents=True,exist_ok=False)
    adapter=llm.engine.model
    original_logits,original_sample=adapter.final_logits,adapter.sample
    teacher_logits=[]
    def record(hidden):
        logits=original_logits(hidden);teacher_logits.append(logits.detach().cpu());return logits
    llm.engine.capture_decode=False
    llm.engine.attention_backend=TeacherBackend(folder)
    adapter.final_logits=record
    params=SamplingParams(max_tokens=tokens,ignore_eos=True)
    try:
        reference=llm.generate(prompt,params)[0]
        trajectory=reference.outputs[0].token_ids
        variants={}
        for label,config in [('legacy',dict(k_policy='legacy',candidate_mode='legacy')),
                             ('adaptive_old_selection',dict(k_policy='adaptive',candidate_mode='all',old_selection=True)),
                             ('adaptive',dict(k_policy='adaptive',candidate_mode='all'))]:
            backend=StudentBackend(folder,**config)
            llm.engine.attention_backend=backend
            step=0;metrics=[]
            def compare_logits(hidden):
                logits=original_logits(hidden)
                metrics.append(dict(step=len(metrics),**logit_metrics(teacher_logits[len(metrics)],logits.detach().cpu())))
                return logits
            def force(logits,params):
                nonlocal step
                value=torch.tensor([[trajectory[step]]],device=logits.device,dtype=torch.long)
                step+=1;return value
            adapter.final_logits=compare_logits;adapter.sample=force
            output=llm.generate(prompt,params)[0]
            if output.outputs[0].token_ids!=trajectory:raise AssertionError('teacher trajectory changed')
            variants[label]=dict(logits=metrics,attention=backend.mass,
                top1_agreement=sum(m['top1_agreement'] for m in metrics)/len(metrics),
                mean_kl=sum(m['kl_teacher_student'] for m in metrics)/len(metrics),
                mean_attention_mass=sum(m['retained_attention_mass'] for m in backend.mass)/len(backend.mass))
            backend.clear_host_pool();backend.clear_partition_cache()
        return dict(prompt_tokens=len(reference.prompt_token_ids),teacher_tokens=trajectory,variants=variants,
                    acceptance='metrics only; no user quality threshold has been supplied')
    finally:
        adapter.final_logits=original_logits;adapter.sample=original_sample


def main():
    torch.set_num_threads(1)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True);p.add_argument('--prompts',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--tokens',type=int,default=16)
    args=p.parse_args()
    if args.tokens<2:p.error('tokens must be >=2 for decode attention metrics')
    records=[json.loads(line) for line in args.prompts.read_text().splitlines() if line.strip()]
    if not records or any(not isinstance(r.get('prompt'),str) or not r['prompt'] for r in records):p.error('nonempty prompt strings required')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    llm=LLM(model=args.model,attention_backend='full',device='cuda:0',prefill_chunk_size=4096,local_files_only=True)
    with (args.output_dir/'metrics.jsonl').open('x') as report:
        for number,record in enumerate(records):
            length=len(llm.engine.model.tokenizer.encode(record['prompt']))
            if length>32768 or length<=68:raise ValueError('quality prompts must have 69..32768 tokens')
            result=evaluate(llm,record['prompt'],args.output_dir/f'prompt-{number}',args.tokens)
            result['id']=record.get('id',number)
            report.write(json.dumps(result)+'\n');report.flush()
            print(json.dumps({k:v for k,v in result.items() if k!='variants'}),flush=True)


if __name__=='__main__':main()
