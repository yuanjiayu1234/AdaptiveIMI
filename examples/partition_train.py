"""Experimental native-metric partition search with per-head sequential fallback.

Q2 diagnostics must precede a production campaign. This command delivers a
research artifact, never a task-quality acceptance claim. Every iteration
recomputes layer-streamed Q/K, trading compute for bounded memory/disk usage.
"""
import copy
import json
from collections import defaultdict
from examples.partition_tools.cli import parser,load,sequential,summarize
from examples.partition_tools.data import read_records,assert_disjoint,independence_group
from examples.partition_tools.runtime import evaluate_records
from examples.partition_tools.metrics import candidate_partitions,paired_accept


def measurements(rows,variant,metric="coverage"):
    grouped=defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row['variant']==variant:
            grouped[(row['layer'],row['head'])][(row.get('independence_group',row['document_id']),row['length'])].append(row[metric])
    return {scope:{key:sum(values)/len(values) for key,values in samples.items()} for scope,samples in grouped.items()}


def select_heads(current,variants,rows,baseline_label,minimum_gain,metric="coverage"):
    output=copy.deepcopy(current)
    base=measurements(rows,baseline_label,metric)
    decisions=[]
    for scope,reference in base.items():
        best_label=baseline_label
        best=reference
        for label in variants:
            if label==baseline_label:continue
            candidate=measurements(rows,label,metric)[scope]
            if metric == 'paper_mse':
                import math
                if not all(math.isfinite(v) for v in [*candidate.values(), *reference.values()]):
                    raise ValueError('nonfinite MSE')
                if candidate.keys()!=reference.keys():raise ValueError('unpaired MSE observations')
                gain=sum(reference[k]-candidate[k] for k in reference)/len(reference)
                accepted,stats=gain>minimum_gain,dict(gain=gain)
            else:
                accepted,stats=paired_accept(candidate,reference,minimum_gain)
            decisions.append(dict(layer=scope[0],head=scope[1],variant=label,accepted=accepted,**stats))
            if accepted and ((sum(candidate.values())<sum(best.values())) if metric=='paper_mse' else (sum(candidate.values())>sum(best.values()))):
                best_label,best=label,candidate
        output[scope[0]]['heads'][str(scope[1])]=copy.deepcopy(variants[best_label][scope[0]]['heads'][str(scope[1])])
    return output,decisions


def measurements_summary(rows,variant,metric):
    values=measurements(rows,variant,metric)
    return {f'{layer}:{head}':sum(samples.values())/len(samples) for (layer,head),samples in values.items()}


def main():
    p=parser(__doc__)
    p.add_argument('--train',required=True)
    p.add_argument('--validation',required=True)
    p.add_argument('--test',required=True)
    p.add_argument('--iterations',type=int,default=4)
    p.add_argument('--candidates',type=int,default=4)
    p.add_argument('--minimum-gain',type=float,default=0.)
    p.add_argument('--objective',choices=['paper_mse','coverage'],default='paper_mse')
    p.add_argument('--teacher-iterations',type=int,default=10)
    p.add_argument('--smoke',action='store_true',help='allow tiny samples; artifact is NOT eligible for deployment')
    a=p.parse_args()
    if a.iterations<1 or a.candidates<1 or a.minimum_gain<0:p.error('positive search counts and nonnegative gain required')
    datasets=[read_records(path,a.limit) for path in (a.train,a.validation,a.test)]
    assert_disjoint(*datasets)
    for name,records,minimum in zip(('train','validation','test'),datasets,(50,20,20)):
        required={'booksum','babilong','nolima'} if name=='train' else {'booksum','babilong'}
        if name!='train' and any(r['source']=='nolima' for r in records):p.error('NoLiMa is training-only')
        if not a.smoke and (len({independence_group(r) for r in records if r['source']!='nolima'})<minimum or {r['source'] for r in records}!=required):
            p.error(f'{name} needs >= {minimum} non-NoLiMa documents and sources {required}')
        if any(r.get('split')!=name for r in records):p.error(f'{name} manifest split mismatch')
    if a.teacher_iterations<1:p.error('positive teacher iterations required')
    adapter,config,metadata=load(a)
    from examples.partition_tools.objective import MSEEvaluator
    evaluator=MSEEvaluator(config,seed=a.seed,teacher_iterations=a.teacher_iterations) if a.objective=='paper_mse' else None
    baseline=sequential(adapter)
    current=copy.deepcopy(baseline)
    (a.output_dir/'inputs.json').write_text(json.dumps({name:[{k:v for k,v in r.items() if k!='prompt'} for r in rows]
        for name,rows in zip(('train','validation','test'),datasets)},indent=2))
    def evaluate(name,records,variants):
        with (a.output_dir/f'{name}.jsonl').open('x') as report:
            return evaluate_records(adapter,records,variants,config,report,evaluator=evaluator)
    energies={}
    initial=evaluate('train-initial',datasets[0],{'current':current})
    energy_rows=defaultdict(list)
    for row in initial:energy_rows[(row['layer'],row['head'])].append(row['pair_energy'])
    for scope,values in energy_rows.items():
        energies[scope]=[sum(v[i] for v in values)/len(values) for i in range(len(values[0]))]
    for step in range(a.iterations):
        variants={'current':current}
        if a.objective=='paper_mse':
            import random
            from examples.partition_tools.strategies import swap
            rng=random.Random(a.seed+step)
            proposals=[]
            for _ in range(a.candidates):
                proposal=copy.deepcopy(current)
                for layer in proposal:
                    for head in layer['heads'].values():head['groups']=swap(head['groups'],rng)
                proposals.append(proposal)
        else:
            proposals=candidate_partitions(current,energies,a.candidates,a.seed+step)
        variants.update({f'candidate{i}':v for i,v in enumerate(proposals)})
        (a.output_dir/f'candidates-{step}.json').write_text(json.dumps(variants,indent=2))
        rows=evaluate(f'train-{step}',datasets[0],variants)
        following,decisions=select_heads(current,variants,rows,'current',a.minimum_gain,a.objective)
        (a.output_dir/f'decisions-{step}.json').write_text(json.dumps(decisions,indent=2))
        (a.output_dir/f'checkpoint-{step}.json').write_text(json.dumps(dict(layers=following,model_config_sha256=metadata['model_config_sha256']),indent=2))
        if following==current:break
        current=following
    validation=evaluate('validation',datasets[1],{'sequential':baseline,'trained':current})
    final,decisions=select_heads(baseline,{'sequential':baseline,'trained':current},validation,'sequential',a.minimum_gain,a.objective)
    (a.output_dir/'validation-decisions.json').write_text(json.dumps(decisions,indent=2))
    (a.output_dir/'frozen-partition.json').write_text(json.dumps(dict(layers=final,objective=a.objective),indent=2))
    test=evaluate('test',datasets[2],{'sequential':baseline,'trained':final})
    payload=dict(objective=a.objective,teacher_iterations=a.teacher_iterations,layers=final,model_config_sha256=metadata['model_config_sha256'],
                 model_config=metadata['model_config'],status='smoke_only' if a.smoke else 'research_not_task_validated',
                 test_summary=summarize(test),task_quality_accepted=False,
                 objective_test_summary={label:measurements_summary(test,label,a.objective) for label in ['sequential','trained']},
                 notes=['per-head validation fallback; independent test never drives selection',
                        'paired standard error is heuristic, not multiple-comparison-corrected',
                        'Q2/Q3 hypothesis diagnostics and task quality gates remain separate'])
    (a.output_dir/'partition.json').write_text(json.dumps(payload,indent=2))
    print(json.dumps(payload['test_summary']),flush=True)


if __name__=='__main__':main()
