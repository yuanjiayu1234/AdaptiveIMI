"""Run one immutable method; completed samples are reused, never regenerated."""
import argparse,json,hashlib,random,time
from pathlib import Path
from tools.run_checkpoint import CheckpointRun,atomic_json,file_hash
from tools.eval_suite.store import identity,destination


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True);p.add_argument('--manifest',required=True)
    p.add_argument('--method',required=True,choices=['full','sequential','kmeans','trained'])
    p.add_argument('--partition');p.add_argument('--root',required=True);p.add_argument('--receipt',required=True)
    p.add_argument('--qwen3-yarn',action='store_true')
    p.add_argument('--truncation',choices=['error','middle'],default='error')
    p.add_argument('--max-model-len',type=int,default=131072)
    a=p.parse_args()
    import torch
    from transformers import AutoConfig
    from adaptive_imi import LLM,SamplingParams,AdaptiveIMIConfig
    from adaptive_imi.attention.full import FullAttentionBackend
    from adaptive_imi.attention.adaptive_imi import AdaptiveIMIAttentionBackend
    from adaptive_imi.models.registry import ModelRegistry
    from adaptive_imi.benchmarks import DatasetRegistry
    from adaptive_imi.benchmarks.runner import prepare_tokens,_PreparedInputAdapter
    from adaptive_imi.benchmarks.config import ModelSource,InferenceConfig
    torch.set_num_threads(1)
    ident=identity(a.model,a.manifest,a.method,a.partition,qwen3_yarn=a.qwen3_yarn,truncation=a.truncation,max_model_len=a.max_model_len);out=destination(a.root,ident)
    units=json.loads(Path(a.manifest).read_text());seen=set()
    for u in units:
        k=(u['file'],u['source_row'])
        if k in seen:raise ValueError('duplicate manifest sample')
        seen.add(k)
    for source in {u['file'] for u in units}:
        if {u['file_sha256'] for u in units if u['file']==source}!={file_hash(source)}:raise ValueError('source changed')
    with CheckpointRun(out,ident) as run:
        atomic_json(a.receipt,dict(directory=str(out),method=a.method,total=len(units)))
        partition_path=None
        if a.method=='trained':
            if file_hash(a.partition)!=ident['partition']:raise ValueError('partition changed during preflight')
            payload=json.loads(Path(a.partition).read_text())
            partition_path=out/'partition.json'
            if partition_path.exists():
                if json.loads(partition_path.read_text())!=payload:raise ValueError('partition snapshot mismatch')
            else:atomic_json(partition_path,payload)
        adapter=None;files={};completed=0
        for u in units:
            key=[u['file'],u['source_row']]
            if run.read(key) is not None:
                completed+=1;continue
            if adapter is None:
                config=AutoConfig.from_pretrained(a.model,local_files_only=True)
                if a.qwen3_yarn:
                    from adaptive_imi.models.rope import qwen3_yarn_config
                    config=qwen3_yarn_config(config)
                if a.method=='trained':
                    part=json.loads(partition_path.read_text())
                    if part['model_config_sha256']!=hashlib.sha256(json.dumps(config.to_dict(),sort_keys=True).encode()).hexdigest():raise ValueError('partition model mismatch')
                adapter=ModelRegistry.from_pretrained(a.model,config=config,dtype=torch.bfloat16,device='cuda:0',local_files_only=True)
                llm=LLM(model_adapter=adapter,attention_backend='full',device='cuda:0',prefill_chunk_size=2048)
            if u['file'] not in files:
                payload=Path(u['file']).read_bytes()
                if hashlib.sha256(payload).hexdigest()!=u['file_sha256']:raise ValueError('source changed before loading')
                files[u['file']]=[json.loads(line) for line in payload.splitlines() if line.strip()]
            dataset=DatasetRegistry.create(u['dataset'],u['task']);sample=dataset.parse(files[u['file']][u['source_row']],u['source_row'])
            ids,info=prepare_tokens(sample,adapter.tokenizer,ModelSource(a.model),InferenceConfig(max_model_len=a.max_model_len,truncation=a.truncation),sample.max_tokens,adapter.config.max_position_embeddings)
            if hashlib.sha256(json.dumps(ids).encode()).hexdigest()!=u['prompt_sha256']:raise ValueError('token hash mismatch')
            dataset.score('preflight',sample)
            if a.method=='full':
                backend=FullAttentionBackend()
                sparse_active=False
            else:
                opts=dict(k_policy='adaptive',candidate_mode='all',retrieval_budget=.1,cache_reserve_bytes=1024**3,partition='sequential_rope_pairs')
                if a.method=='trained':opts.update(partition='learned',partition_path=str(partition_path))
                builder=None
                if a.method=='kmeans':
                    from tools.eval_suite.kmeans import FullKMeansBuilder
                    builder=FullKMeansBuilder()
                backend=AdaptiveIMIAttentionBackend(AdaptiveIMIConfig(**opts),index_builder=builder)
                sparse_active=len(ids)>=backend.config.min_sparse_context_length and len(ids)>backend.config.static_prefix_tokens+backend.config.static_suffix_tokens
            llm.engine.attention_backend=backend;llm.engine.model=_PreparedInputAdapter(adapter,ids,'cuda:0')
            random.seed(20261119);torch.manual_seed(20261119);start=time.monotonic()
            try:
                result=llm.generate(sample.prompt,SamplingParams(max_tokens=u.get('max_tokens',sample.max_tokens),ignore_eos=u.get('ignore_eos',False)))[0]
                if result.prompt_token_ids!=ids:raise ValueError('engine changed input')
                answer=result.outputs[0]
                row=dict(u,method=a.method,actual_prompt_tokens=len(ids),truncated=bool(info['truncated']),sparse_active=sparse_active,prediction=answer.text,token_ids=answer.token_ids,finish_reason=answer.finish_reason,score=dataset.score(answer.text,sample),wall_seconds=time.monotonic()-start)
                run.commit(key,[row]);completed+=1
                atomic_json(out/'progress.json',dict(completed=completed,total=len(units)))
                print(json.dumps(dict(method=a.method,completed=completed,total=len(units),task=u['task'],length=u.get('nominal_length',0))),flush=True)
            finally:
                llm.engine.model=adapter
                if hasattr(backend,'clear_host_pool'):backend.clear_host_pool()
                if hasattr(backend,'clear_partition_cache'):backend.clear_partition_cache()
        atomic_json(out/'complete.json',dict(completed=completed,total=len(units),task_quality_accepted=False))

if __name__=='__main__':main()
