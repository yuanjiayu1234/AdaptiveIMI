"""Actual sparse multi-step teacher forcing for frozen partition variants."""
import hashlib
import json
import tempfile
from pathlib import Path
import torch
from adaptive_imi import LLM,SamplingParams
from adaptive_imi.benchmarks.runner import _PreparedInputAdapter
from tools.research.quality_eval import TeacherBackend,StudentBackend,logit_metrics
from examples.partition_tools.cli import parser,load
from examples.partition_tools.data import read_records


def forced_token(trajectory, step, device):
    if step>=len(trajectory):raise ValueError('student exceeded teacher trajectory')
    return torch.tensor([[trajectory[step]]],device=device,dtype=torch.long)


@torch.inference_mode()
def evaluate(llm, ids, variants, folder, layers, tokens=9):
    adapter=llm.engine.model
    prepared=_PreparedInputAdapter(adapter,ids,adapter.device)
    llm.engine.model=prepared
    original_backend=llm.engine.attention_backend
    original_capture=llm.engine.capture_decode
    llm.engine.capture_decode=False
    logits=[]
    params=SamplingParams(max_tokens=tokens,ignore_eos=True)
    try:
        with tempfile.TemporaryDirectory(prefix='teacher-',dir=folder) as temporary:
            temporary=Path(temporary)
            def record(hidden):
                value=adapter.final_logits(hidden);logits.append(value.detach().cpu());return value
            prepared.final_logits=record
            llm.engine.attention_backend=TeacherBackend(temporary,diagnostic_layers=layers)
            reference=llm.generate('prepared IDs',params)[0]
            trajectory=reference.outputs[0].token_ids
            if len(trajectory)!=tokens or len(logits)!=tokens:raise ValueError('incomplete teacher trajectory')
            results={}
            for label,path in variants.items():
                backend=StudentBackend(temporary,diagnostic_layers=layers,partition='learned',partition_path=str(path),
                    k_policy='adaptive',candidate_mode='all',retrieval_budget=.1)
                llm.engine.attention_backend=backend
                step=0;metrics=[]
                def compare(hidden):
                    value=adapter.final_logits(hidden)
                    metrics.append(dict(step=len(metrics),**logit_metrics(logits[len(metrics)],value.detach().cpu())))
                    return value
                def force(value,params):
                    nonlocal step
                    token=forced_token(trajectory,step,value.device);step+=1;return token
                prepared.final_logits=compare;prepared.sample=force
                try:
                    result=llm.generate('prepared IDs',params)[0]
                    if result.prompt_token_ids!=ids or result.outputs[0].token_ids!=trajectory:
                        raise ValueError('teacher-forced token IDs changed')
                    if len(metrics)!=tokens or len(backend.mass)!=(tokens-1)*len(layers):
                        raise ValueError('incomplete student observations')
                    # Prefill step0 is dense for all variants; exclude it from decode averages.
                    decode=metrics[1:]
                    results[label]=dict(logits=metrics,attention=backend.mass,
                        decode_top1=sum(m['top1_agreement'] for m in decode)/len(decode),
                        decode_kl=sum(m['kl_teacher_student'] for m in decode)/len(decode),
                        retained_mass=sum(m['retained_attention_mass'] for m in backend.mass)/len(backend.mass))
                finally:
                    backend.clear_host_pool();backend.clear_partition_cache()
                print(json.dumps(dict(event='variant_done',variant=label,**{k:v for k,v in results[label].items() if k not in ['logits','attention']})),flush=True)
            return dict(prompt_tokens=len(ids),prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),teacher_tokens=trajectory,variants=results)
    finally:
        llm.engine.model=adapter;llm.engine.attention_backend=original_backend;llm.engine.capture_decode=original_capture


def main():
    p=parser(__doc__)
    p.add_argument('--prompts',required=True)
    p.add_argument('--previous-run',type=Path,required=True)
    p.add_argument('--tokens',type=int,default=9)
    a=p.parse_args()
    if a.tokens<2:p.error('at least two generated tokens required')
    rows=read_records(a.prompts)
    if any(r['split']!='validation' for r in rows):p.error('validation only')
    adapter,cfg,metadata=load(a)
    previous=json.loads((a.previous_run/'run.json').read_text())
    if previous['model_config_sha256']!=metadata['model_config_sha256']:raise ValueError('model/RoPE changed')
    inputs=json.loads((a.previous_run/'inputs.json').read_text())
    by_id={r['id']:r for r in rows}
    selected=[by_id[r['id']] for r in inputs]
    if any(r['sha256']!=old['sha256'] for r,old in zip(selected,inputs)):raise ValueError('input content changed')
    (a.output_dir/'inputs.json').write_text(json.dumps(inputs,indent=2))
    payload=json.loads((a.previous_run/'variants.json').read_text())
    paths={}
    for label,specs in payload.items():
        path=a.output_dir/(label+'.json');path.write_text(json.dumps(dict(layers=specs),indent=2));paths[label]=path
    llm=LLM(model_adapter=adapter,attention_backend='full',device=a.device,prefill_chunk_size=cfg.chunk_size)
    with (a.output_dir/'metrics.jsonl').open('x') as report:
        for row in selected:
            encoded=adapter.tokenizer.encode(row['prompt'],add_special_tokens=True)
            for length in cfg.lengths:
                if len(encoded)<length:raise ValueError('insufficient tokens')
                result=evaluate(llm,encoded[:length],paths,a.output_dir,cfg.layers,a.tokens)
                result.update(id=row['id'],document_id=row['document_id'],length=length)
                report.write(json.dumps(result)+'\n');report.flush()
                print(json.dumps(dict(event='document_done',id=row['id'],length=length)),flush=True)
    (a.output_dir/'complete.json').write_text(json.dumps(dict(task_quality_accepted=False,scope='teacher-forced diagnostics, not benchmark scores')))


if __name__=='__main__':main()
