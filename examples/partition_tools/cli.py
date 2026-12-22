"""Shared explicit model/config/artifact handling for offline commands."""
import argparse
import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path
import torch
from adaptive_imi.models.registry import ModelRegistry
from adaptive_imi.index.partition import build_sequential_rope_partition
from .runtime import EvalConfig
from .metrics import convert_partition


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--model',required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--lengths',default='8192,32768,131072')
    p.add_argument('--layers',default='all')
    p.add_argument('--queries',type=int,default=64)
    p.add_argument('--chunk-size',type=int,default=2048)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--qwen3-yarn',action='store_true')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--k-policy',choices=['legacy','adaptive'],default='adaptive')
    p.add_argument('--candidate-mode',choices=['legacy','all'],default='all')
    return p


def load(a):
    from transformers import AutoConfig, __version__
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    config = AutoConfig.from_pretrained(a.model,local_files_only=True)
    if a.qwen3_yarn:
        from adaptive_imi.models.rope import qwen3_yarn_config
        config = qwen3_yarn_config(config)
    evaluation = EvalConfig(lengths=tuple(int(x) for x in a.lengths.split(',')),
        layers=() if a.layers=='all' else tuple(int(x) for x in a.layers.split(',')),
        queries=a.queries,chunk_size=a.chunk_size,k_policy=a.k_policy,candidate_mode=a.candidate_mode)
    evaluation.validate()
    if max(evaluation.lengths)>config.max_position_embeddings:
        raise ValueError('context exceeds checkpoint config; Qwen3 requires explicit --qwen3-yarn for 128K')
    a.output_dir.mkdir(parents=True,exist_ok=getattr(a,'resume',False))
    model_config = config.to_dict()
    fingerprint = hashlib.sha256(json.dumps(model_config,sort_keys=True).encode()).hexdigest()
    files = [*Path('examples/partition_tools').glob('*.py'), *Path('examples').glob('partition*.py'), *Path('adaptive_imi').rglob('*.py'), *Path('adaptive_imi/kernels/csrc').rglob('*.cu')]
    metadata = dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
        eval_config=asdict(evaluation),model_config=model_config,model_config_sha256=fingerprint,
        torch_version=torch.__version__,transformers_version=__version__,
        code_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        native_seed='fixed salts 42424242 / 12345; no external seed ABI',
        acceptance='diagnostics only; task-level quality gates are not evaluated by this tool')
    run_path=a.output_dir/'run.json'
    if run_path.exists():
        prior=json.loads(run_path.read_text())
        for field in ['eval_config','model_config_sha256','code_sha256']:
            if json.dumps(prior[field],sort_keys=True)!=json.dumps(metadata[field],sort_keys=True):
                raise ValueError(f'resume mismatch: {field}')
        before={k:v for k,v in prior['args'].items() if k!='resume'}
        after={k:v for k,v in metadata['args'].items() if k!='resume'}
        if before!=after:raise ValueError('resume arguments changed')
    else:
        run_path.write_text(json.dumps(metadata,indent=2))
    adapter = ModelRegistry.from_pretrained(a.model,config=config,dtype=torch.bfloat16,
                                           device=a.device,local_files_only=True)
    return adapter,evaluation,metadata


def sequential(adapter):
    c = adapter.config
    return [build_sequential_rope_partition(kv_heads=c.num_key_value_heads,head_dim=c.head_dim) for _ in range(c.num_layers)]


def random_partition(adapter, seed):
    specs = sequential(adapter)
    rng = random.Random(seed)
    for spec in specs:
        for head in spec['heads'].values():
            pairs = [p for g in head['groups'] for p in g]
            rng.shuffle(pairs)
            offset=0
            for i,group in enumerate(head['groups']):
                head['groups'][i]=sorted(pairs[offset:offset+len(group)])
                offset+=len(group)
    return specs


def read_partition(path,adapter,metadata):
    payload=json.loads(Path(path).read_text())
    recorded=payload.get('model_config_sha256') if isinstance(payload,dict) else None
    if recorded and recorded!=metadata['model_config_sha256']:
        raise ValueError('partition model/RoPE configuration mismatch')
    c=adapter.config
    return convert_partition(payload,c.num_layers,c.num_key_value_heads,c.head_dim)


def summarize(rows):
    groups={}
    for row in rows:
        key=(row['variant'],row['length'])
        groups.setdefault(key,[]).append(row)
    return [dict(variant=k[0],length=k[1],rows=len(v),
                 **{metric:sum(r[metric] for r in v)/len(v) for metric in
                    ['coverage','full_coverage','candidate_recall','selected_tokens','oracle_at_selected_count']})
            for k,v in groups.items()]
