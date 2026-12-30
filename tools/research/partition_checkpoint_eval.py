"""Resumable MSE evaluation: commit each complete document/length atomically."""
import io
import json
import os
from dataclasses import replace
from pathlib import Path
from tools.run_checkpoint import CheckpointRun, atomic_json, file_hash
from examples.partition_tools.cli import parser, load, sequential, read_partition
from examples.partition_tools.data import read_records
from examples.partition_tools.runtime import evaluate_records
from examples.partition_tools.objective import MSEEvaluator


def main():
    p=parser(__doc__)
    p.add_argument('--prompts', required=True)
    p.add_argument('--partition', required=True)
    p.add_argument('--resume', action='store_true')
    a=p.parse_args()
    args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items() if k!='resume'}
    sources=[*Path('adaptive_imi').rglob('*.py'),*Path('adaptive_imi/kernels/csrc').rglob('*.cu'),*Path('adaptive_imi/kernels/csrc').rglob('*.cpp'),*Path('examples/partition_tools').glob('*.py'),Path(__file__),Path('tools/run_checkpoint.py')]
    identity=dict(args=args, prompts=file_hash(a.prompts),partition=file_hash(a.partition),code={str(f):file_hash(f) for f in sources})
    checkpoint=a.output_dir/'checkpoint'
    if a.output_dir.exists() and not a.resume:
        raise FileExistsError('output exists; use --resume')
    with CheckpointRun(checkpoint,identity) as run:
        # The exclusive checkpoint lock owns creation; cli.load permits this directory.
        a.resume=True
        adapter,cfg,meta=load(a)
        records=read_records(a.prompts,a.limit)
        variants={'sequential':sequential(adapter),'trained':read_partition(a.partition,adapter,meta)}
        expected=(len(cfg.layers) or adapter.config.num_layers)*adapter.config.num_key_value_heads*len(variants)
        keys=[]
        for record in records:
            for length in cfg.lengths:
                key=json.dumps([record['id'],length]);keys.append(key)
                saved=run.read(key)
                if saved is not None:
                    if len(saved)!=expected:raise ValueError('incomplete committed unit')
                    continue
                rows=evaluate_records(adapter,[record],variants,replace(cfg,lengths=(length,)),io.StringIO(),evaluator=MSEEvaluator(cfg,seed=a.seed,diagnostics=True))
                if len(rows)!=expected:raise ValueError('incomplete evaluation unit')
                run.commit(key,rows)
        # Rebuild derived report from committed units; interrupted rebuild is safe.
        temporary=a.output_dir/'metrics.jsonl.pending'
        with temporary.open('w') as f:
            for key in keys:
                for row in run.read(key):f.write(json.dumps(row,allow_nan=False)+'\n')
            f.flush();os.fsync(f.fileno())
        os.replace(temporary,a.output_dir/'metrics.jsonl')
        atomic_json(a.output_dir/'complete.json',dict(units=len(keys),task_quality_accepted=False))


if __name__=='__main__':main()
