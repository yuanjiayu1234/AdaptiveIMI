"""Immutable training state and evaluation units under a single output lock."""
import io
import json
import random
from dataclasses import replace
from pathlib import Path
import torch
from tools.run_checkpoint import file_hash


def identity(args):
    root=Path(__file__).resolve().parents[2]
    files=[p for folder in ('adaptive_imi','examples','tools') for p in (root/folder).rglob('*')
           if p.suffix in {'.py','.cu','.cpp','.hpp','.cuh'}]
    model=Path(args.model)
    model_files=[p for p in model.rglob('*') if p.is_file()]
    return dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k!='resume'},
                inputs={p:file_hash(p) for p in (args.train,args.validation)},
                code={str(p.relative_to(root)):file_hash(p) for p in files},
                model={str(p.relative_to(model)):file_hash(p) for p in model_files})


def rng_state():
    return dict(python=random.getstate(),cpu=torch.get_rng_state().tolist(),
                cuda=[x.tolist() for x in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [])


def restore_rng(state):
    def tuples(x):return tuple(tuples(v) for v in x) if isinstance(x,(tuple,list)) else x
    random.setstate(tuples(state['python']))
    torch.set_rng_state(torch.tensor(state['cpu'],dtype=torch.uint8))
    if state['cuda']:torch.cuda.set_rng_state_all([torch.tensor(x,dtype=torch.uint8) for x in state['cuda']])


def evaluate_units(run,name,records,variants,cfg,evaluate):
    rows=[]
    for record in records:
        for length in cfg.lengths:
            key=[name,record['id'],length]
            saved=run.read(key)
            if saved is None:
                # Replayed units and uninterrupted units use identical RNG inputs.
                random.seed(0);torch.manual_seed(0)
                partial=run.directory/(name+'-'+str(length)+'-'+__import__('hashlib').sha256(str(record['id']).encode()).hexdigest()+'.partial.jsonl')
                with partial.open('a') as report:
                    values=evaluate([record],variants,replace(cfg,lengths=(length,)),report)
                    report.flush();__import__('os').fsync(report.fileno())
                saved=dict(rows=values,rng=rng_state())
                run.commit(key,saved)
            restore_rng(saved['rng'])
            rows.extend(saved['rows'])
    return rows
