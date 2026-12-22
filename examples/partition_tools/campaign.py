"""Serial local two-model engineering validation, explicitly not task acceptance."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from .data import read_records


def select_inputs(tokenizer,records,length,output):
    groups={}
    for row in records:
        if row['source'] in groups:continue
        if len(tokenizer.encode(row['prompt'],add_special_tokens=True))>=length:
            groups[row['source']]=row
        if len(groups)==3:break
    if len(groups)!=3:
        raise ValueError(f'not enough real text for {length} tokens across all sources: {sorted(groups)}')
    with output.open('x') as handle:
        for row in groups.values():handle.write(json.dumps(row)+'\n')


def main():
    from transformers import AutoTokenizer,AutoConfig
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--llama',required=True)
    p.add_argument('--qwen',required=True)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--lengths',default='8192,32768,131072')
    a=p.parse_args()
    a.output_dir.mkdir(parents=True,exist_ok=False)
    jobs=[]
    for label,model in [('llama',a.llama),('qwen',a.qwen)]:
        tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True)
        config=AutoConfig.from_pretrained(model,local_files_only=True)
        layers=f'0,{config.num_hidden_layers//2},{config.num_hidden_layers-1}'
        extra=['--qwen3-yarn'] if label=='qwen' else []
        for length in map(int,a.lengths.split(',')):
            manifest=a.output_dir/f'{label}-{length}-inputs.jsonl'
            select_inputs(tokenizer,read_records(a.data_dir/'test.jsonl'),length,manifest)
            jobs.append([sys.executable,'-m','examples.partition_eval','--model',model,'--output-dir',str(a.output_dir/f'{label}-eval-{length}'),
                '--prompts',str(manifest),'--lengths',str(length),'--layers',layers,'--queries','4','--random-partitions','1',*extra])
        manifests=[]
        for split in ['train','validation','test']:
            manifest=a.output_dir/f'{label}-smoke-{split}.jsonl'
            select_inputs(tokenizer,read_records(a.data_dir/f'{split}.jsonl'),8192,manifest)
            manifests.append(str(manifest))
        jobs.append([sys.executable,'-m','examples.partition_train','--model',model,'--output-dir',str(a.output_dir/f'{label}-train-smoke'),
            '--train',manifests[0],'--validation',manifests[1],'--test',manifests[2],'--lengths','8192','--layers',layers,
            '--queries','2','--iterations','1','--candidates','1','--smoke',*extra])
    (a.output_dir/'commands.json').write_text(json.dumps(jobs,indent=2))
    for i,command in enumerate(jobs):
        print(json.dumps(dict(job=i,command=command)),flush=True)
        with (a.output_dir/f'job-{i}.log').open('x') as log:
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        with (a.output_dir/'status.jsonl').open('a') as status:
            status.write(json.dumps(dict(job=i,returncode=result.returncode))+'\n')
        if result.returncode:raise RuntimeError(f'job {i} failed; see job-{i}.log')


if __name__=='__main__':main()
