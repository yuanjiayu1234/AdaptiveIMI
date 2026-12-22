"""Evaluate native partitions with real post-RoPE Q/K, one prompt/layer at a time."""
import json
from examples.partition_tools.cli import parser,load,sequential,random_partition,read_partition,summarize
from examples.partition_tools.data import read_records
from examples.partition_tools.runtime import evaluate_records


def main():
    p=parser(__doc__)
    p.add_argument('--prompts',required=True)
    p.add_argument('--partition',action='append',default=[],help='label=JSON; legacy layer_groups is converted without K overrides')
    p.add_argument('--random-partitions',type=int,default=3)
    a=p.parse_args()
    adapter,config,metadata=load(a)
    variants={'sequential':sequential(adapter)}
    for i in range(a.random_partitions):variants[f'random{i}']=random_partition(adapter,a.seed+i)
    for item in a.partition:
        label,path=item.split('=',1)
        if label in variants:raise ValueError('duplicate partition label')
        variants[label]=read_partition(path,adapter,metadata)
    (a.output_dir/'partitions.json').write_text(json.dumps(variants,indent=2))
    records=read_records(a.prompts,a.limit)
    (a.output_dir/'inputs.json').write_text(json.dumps([{k:v for k,v in r.items() if k!='prompt'} for r in records],indent=2))
    with (a.output_dir/'metrics.jsonl').open('x') as report:
        rows=evaluate_records(adapter,records,variants,config,report)
    summary=summarize(rows)
    (a.output_dir/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
