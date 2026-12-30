"""A/B/C calibration search pilot; no task-score or production acceptance."""
import copy
import json
import time
from collections import defaultdict
from pathlib import Path
from examples.partition_tools.cli import parser,load,sequential
from examples.partition_tools.data import read_records,assert_disjoint,independence_group
from examples.partition_tools.constrained_search import CandidateSearch,accept_candidate,noise_tolerance
from examples.partition_tools.output_evaluator import OutputEvaluator
from examples.partition_tools.trajectory_training import evaluate_trajectories
from examples.partition_tools.strategies import pair_statistics
from tools.research.partition_train import measurements


def select(base,variants,rows,tolerance,guarded):
    mse={name:measurements(rows,name,'paper_mse') for name in variants}
    errors={name:measurements(rows,name,'output_error') for name in variants}
    result=copy.deepcopy(base);decisions=[]
    for scope,samples in mse['current'].items():
        reference={k:dict(paper_mse=v,output_error=errors['current'][scope][k]) for k,v in samples.items()}
        best=sum(samples.values())/len(samples)
        for name in variants:
            if name=='current':continue
            candidate={k:dict(paper_mse=v,output_error=errors[name][scope][k]) for k,v in mse[name][scope].items()}
            accepted,stats=accept_candidate(reference,candidate,tolerance=tolerance,guarded=guarded)
            decisions.append(dict(layer=scope[0],head=scope[1],variant=name,accepted=accepted,**stats))
            value=sum(r['paper_mse'] for r in candidate.values())/len(candidate)
            if accepted and value<best:
                result[scope[0]]['heads'][str(scope[1])]=copy.deepcopy(variants[name][scope[0]]['heads'][str(scope[1])]);best=value
    return result,decisions


def main():
    p=parser(__doc__)
    p.add_argument('--train',required=True);p.add_argument('--validation',required=True)
    p.add_argument('--rounds',type=int,default=2);p.add_argument('--candidates',type=int,default=2)
    p.add_argument('--decode-steps',type=int,default=2)
    p.add_argument('--pilot-groups',type=int,default=3)
    a=p.parse_args()
    if min(a.rounds,a.candidates,a.decode_steps,a.pilot_groups)<1:p.error('positive budgets required')
    train=read_records(a.train);validation=read_records(a.validation);assert_disjoint(train,validation)
    if any(r['split']!='train' for r in train) or any(r['split']!='validation' for r in validation):p.error('split mismatch')
    adapter,cfg,metadata=load(a)
    def choose(rows):
        chosen=[];seen=set()
        for row in rows:
            key=independence_group(row)
            if key in seen:continue
            if len(adapter.tokenizer.encode(row['prompt'],add_special_tokens=True))<max(cfg.lengths):continue
            chosen.append(row);seen.add(key)
            if len(chosen)==a.pilot_groups:return chosen
        raise ValueError('insufficient eligible groups')
    train,validation=choose(train),choose(validation)
    (a.output_dir/'inputs.json').write_text(json.dumps({k:[{n:v for n,v in r.items() if n!='prompt'} for r in rows] for k,rows in [('train',train),('validation',validation)]},indent=2))
    evaluator=OutputEvaluator(cfg,seed=a.seed,teacher_iterations=10)
    stats=defaultdict(list);timings={}
    def observe(layer,keys):
        for head,value in pair_statistics(keys,cfg.prefix,cfg.suffix).items():stats[(layer,head)].append(value)
    def evaluate(name,records,variants,observer=None):
        start=time.perf_counter()
        (a.output_dir/(name+'-partitions.json')).write_text(json.dumps(variants))
        with (a.output_dir/(name+'.jsonl')).open('x') as report:
            rows=evaluate_trajectories(adapter,records,variants,cfg,evaluator,report,decode_steps=a.decode_steps,observer=observer)
        timings[name]=time.perf_counter()-start
        print(json.dumps(dict(stage=name,seconds=timings[name])),flush=True)
        return rows
    base=sequential(adapter)
    repeats=[evaluate('noise0',train,{'current':base},observe),evaluate('noise1',train,{'current':base})]
    def noise_rows(rows):return {(r['id'],r['length'],r['layer'],r['head']):r['output_error'] for r in rows}
    tolerance=noise_tolerance([noise_rows(r) for r in repeats])
    statistics={scope:{k:sum(v[k] for v in values)/len(values) for k in values[0]} for scope,values in stats.items()}
    (a.output_dir/'noise.json').write_text(json.dumps(dict(output_error_tolerance=tolerance,timing=timings),indent=2))
    artifacts={}
    for mode in ['A','B','C']:
        search=CandidateSearch(base,statistics,mode=mode,seed=a.seed)
        for step in range(a.rounds):
            variants={'current':search.best,**{f'candidate{i}':v for i,v in enumerate(search.propose(a.candidates))}}
            rows=evaluate(f'{mode}-round{step}',train,variants)
            selected,decisions=select(search.best,variants,rows,tolerance,mode=='C')
            (a.output_dir/f'{mode}-decisions{step}.json').write_text(json.dumps(decisions,indent=2))
            search.update(selected if selected!=search.best else None)
        artifacts[mode]=search.best
        (a.output_dir/f'{mode}-partition.json').write_text(json.dumps(dict(layers=search.best,
            model_config_sha256=metadata['model_config_sha256'],status='pilot_not_validated',task_quality_accepted=False),indent=2))
    evaluate('validation',validation,{'sequential':base,**artifacts})
    (a.output_dir/'complete.json').write_text(json.dumps(dict(timings=timings,task_quality_accepted=False,
        scope='small pilot only; no full-model checkpoint gate, no independent test, no formal training benefit claim'),indent=2))


if __name__=='__main__':main()
