"""Native per-head independent multistart MSE training; no benchmark selection."""
import copy,json,time
from examples.partition_tools.cli import parser,load,sequential
from examples.partition_tools.data import read_records,assert_disjoint,independence_group
from examples.partition_tools.runtime import evaluate_records
from examples.partition_tools.objective import MSEEvaluator
from examples.partition_tools.multistart_search import HeadSearch
from tools.research.partition_train import measurements


def main():
    p=parser(__doc__);p.add_argument('--train',required=True);p.add_argument('--validation',required=True)
    p.add_argument('--starts',type=int,default=8);p.add_argument('--rounds',type=int,default=16)
    p.add_argument('--archive-size',type=int,default=8);p.add_argument('--patience',type=int,default=8)
    p.add_argument('--objective',choices=['attention_retention','paper_mse'],default='attention_retention')
    p.add_argument('--decode-steps',type=int,default=8)
    p.add_argument('--groups',type=int,default=0,help='0 means all records; positive explicitly marks pilot')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if min(a.starts,a.rounds,a.archive_size,a.patience)<1 or a.groups<0 or a.decode_steps<1:p.error('invalid search budgets')
    if a.decode_steps>a.queries:p.error('decode-steps must not exceed queries')
    from tools.run_checkpoint import CheckpointRun
    from examples.partition_tools.training_checkpoint import identity
    if a.output_dir.exists() and not a.resume:raise FileExistsError('output exists; use --resume')
    with CheckpointRun(a.output_dir/'checkpoint',identity(a)) as run:
        a.resume=True
        train(a,run)


def train(a,run):
    from tools.run_checkpoint import atomic_json
    from examples.partition_tools.training_checkpoint import evaluate_units,rng_state,restore_rng
    train,validation=read_records(a.train),read_records(a.validation);assert_disjoint(train,validation)
    if any(r['split']!='train' for r in train) or any(r['split']!='validation' for r in validation):raise ValueError('split mismatch')
    adapter,cfg,meta=load(a)
    def select(rows):
        selected=[];seen=set()
        for row in rows:
            group=independence_group(row)
            if group in seen:continue
            if len(adapter.tokenizer.encode(row['prompt'],add_special_tokens=True))<max(cfg.lengths):continue
            selected.append(row);seen.add(group)
            if a.groups and len(selected)==a.groups:break
        if a.groups and len(selected)<a.groups:raise ValueError('insufficient groups')
        return selected
    train,validation=select(train),select(validation)
    if not a.groups and (len({independence_group(r) for r in train if r['source']!='nolima'})<50 or len(validation)<20):raise ValueError('formal run needs >=50/20 independent groups')
    assert_disjoint(train,validation)
    (a.output_dir/'inputs.json').write_text(json.dumps({split:[{k:v for k,v in r.items() if k!='prompt'} for r in rows] for split,rows in [('train',train),('validation',validation)]},indent=2))
    base=sequential(adapter);layers=cfg.layers or tuple(range(len(base)))
    searches={(l,int(h)):HeadSearch(item['groups'],starts=a.starts,archive_size=a.archive_size,patience=a.patience,seed=a.seed+l*1000+int(h)) for l in layers for h,item in base[l]['heads'].items()}
    from examples.partition_tools.attention_objective import AttentionRetentionEvaluator
    from examples.partition_tools.trajectory_training import evaluate_trajectories
    attention = a.objective == 'attention_retention'
    metric = 'attention_loss' if attention else 'paper_mse'
    evaluator = AttentionRetentionEvaluator(cfg,seed=a.seed) if attention else MSEEvaluator(cfg,seed=a.seed,diagnostics=False)
    timings={}
    def evaluate(name,rows,variants):
        start=time.perf_counter()
        (a.output_dir/f'{name}-variants.json').write_text(json.dumps(variants))
        def unit(records,variants,unit_cfg,report):
            return (evaluate_trajectories(adapter,records,variants,unit_cfg,evaluator,report,decode_steps=a.decode_steps)
                    if attention else evaluate_records(adapter,records,variants,unit_cfg,report,evaluator=evaluator))
        result=evaluate_units(run,name,rows,variants,cfg,unit)
        timings[name]=time.perf_counter()-start
        return result
    baseline=evaluate('baseline',train,{'sequential':base});scores=measurements(baseline,'sequential',metric)
    for scope,search in searches.items():search.observe(0,search.initial,sum(scores[scope].values())/len(scores[scope]));search.seen.add(tuple(tuple(g) for g in search.initial))
    for step in range(a.rounds):
        completed=run.read(['search',step])
        if completed is not None:
            searches={tuple(map(int,k.split(':'))):HeadSearch.restore(v) for k,v in completed['searches'].items()}
            restore_rng(completed['rng'])
            continue
        variants={};proposals={}
        for chain in range(a.starts):
            spec=copy.deepcopy(base)
            for scope,search in searches.items():
                g=search.propose(chain);spec[scope[0]]['heads'][str(scope[1])]['groups']=g;proposals[(chain,scope)]=g
            variants[f'chain{chain}']=spec
        rows=evaluate(f'round{step}',train,variants);decisions=[]
        for chain in range(a.starts):
            values=measurements(rows,f'chain{chain}',metric)
            for scope,search in searches.items():
                loss=sum(values[scope].values())/len(values[scope]);accepted=search.observe(chain,proposals[(chain,scope)],loss)
                decisions.append(dict(layer=scope[0],head=scope[1],chain=chain,loss=loss,accepted=accepted))
        (a.output_dir/f'decisions-{step}.json').write_text(json.dumps(decisions,indent=2))
        (a.output_dir/f'archive-{step}.json').write_text(json.dumps({f'{l}:{h}':s.snapshot() for (l,h),s in searches.items()},indent=2))
        checkpoint=copy.deepcopy(base)
        for (l,h),search in searches.items():checkpoint[l]['heads'][str(h)]['groups']=min(search.archive.values(),key=lambda x:x['loss'])['groups']
        (a.output_dir/f'partition-round{step}.json').write_text(json.dumps(dict(layers=checkpoint,status='training_in_progress',task_quality_accepted=False,model_config_sha256=meta['model_config_sha256'])))
        run.commit(['search',step],dict(searches={f'{l}:{h}':v.state_dict() for (l,h),v in searches.items()},rng=rng_state()))
        print(json.dumps(dict(event='search_round',round=step,seconds=timings[f'round{step}'])),flush=True)
    final=copy.deepcopy(base)
    for (l,h),search in searches.items():final[l]['heads'][str(h)]['groups']=min(search.archive.values(),key=lambda x:x['loss'])['groups']
    validation_rows=evaluate('validation',validation,{'sequential':base,'trained':final})
    from examples.partition_tools.retention_selection import validation_fallback
    final, decisions=validation_fallback(base,final,validation_rows,metric)
    (a.output_dir/'validation-decisions.json').write_text(json.dumps(decisions,indent=2))
    payload=dict(layers=final,model_config_sha256=meta['model_config_sha256'],status='pilot_not_validated' if a.groups else 'research_candidate',task_quality_accepted=False,objective=a.objective,selection='training minimum per head; per-length validation fallback',timings=timings)
    atomic_json(a.output_dir/'partition.json',payload)
    atomic_json(a.output_dir/'complete.json',dict(task_quality_accepted=False,timings=timings))


if __name__=='__main__':main()
