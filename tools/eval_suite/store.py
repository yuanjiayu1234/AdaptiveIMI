"""Baseline identity deliberately excludes trained partitions and training code."""
from pathlib import Path
from tools.run_checkpoint import digest,file_hash


def identity(model,manifest,method,partition=None,*,qwen3_yarn=False,truncation='error',max_model_len=131072):
    if method not in {'full','sequential','kmeans','trained'}:raise ValueError('unknown method')
    if truncation not in {'error','middle'}:raise ValueError('truncation must be error or middle')
    if type(max_model_len) is not int or max_model_len<1:raise ValueError('max_model_len must be a positive integer')
    if method=='trained' and not partition:raise ValueError('trained requires partition')
    code=[*Path('adaptive_imi').rglob('*.py'),*Path('adaptive_imi/kernels/csrc').rglob('*.cu'),*Path('adaptive_imi/kernels/csrc').rglob('*.cpp'),*Path('adaptive_imi/kernels/csrc').rglob('*.hpp'),*Path('adaptive_imi/kernels/csrc').rglob('*.cuh'),Path('tools/run_checkpoint.py'),Path(__file__),Path('tools/eval_suite/run.py')]
    if method=='kmeans':code.append(Path('tools/eval_suite/kmeans.py'))
    import torch,transformers
    protocol='bf16/greedy/chunk2048/adaptive-all/budget0.1/static4+64/target16/iters10/seed20261119/kmeans-ceilN16'
    if qwen3_yarn:protocol+='/qwen3-yarn4-orig32768'
    if truncation!='error':protocol+=f'/trunc-{truncation}'
    if max_model_len!=131072:protocol+=f'/maxlen-{max_model_len}'
    result=dict(method=method,manifest=file_hash(manifest),model={str(p.relative_to(model)):file_hash(p) for p in Path(model).rglob('*') if p.is_file()},code={str(p):file_hash(p) for p in code},runtime=dict(torch=torch.__version__,transformers=transformers.__version__),protocol=protocol)
    if qwen3_yarn:result['qwen3_yarn']=True
    if truncation!='error':result['truncation']=truncation
    if max_model_len!=131072:result['max_model_len']=max_model_len
    if method=='trained':result['partition']=file_hash(partition)
    return result


def destination(root,ident):
    kind='candidates' if ident['method']=='trained' else 'baselines'
    return Path(root)/kind/ident['method']/digest(ident)
