"""Freeze 50/20/20 unique-document manifests before observing study metrics."""
import json
import random
from pathlib import Path
from collections import Counter
from .data import read_records,assert_disjoint


def prepare_study(source_dir, counts_path, prior_campaign, output):
    counts=json.loads(Path(counts_path).read_text())
    documents={}
    for split in ['train','validation','test']:
        for row in read_records(Path(source_dir)/f'{split}.jsonl'):
            old=documents.get(row['document_id'])
            if old is None or row['char_start']<old['char_start']:documents[row['document_id']]=row
    seen=set()
    for path in Path(prior_campaign).glob('*.jsonl'):
        if 'inputs' not in path.name and 'smoke-' not in path.name:continue
        for line in path.read_text().splitlines():seen.add(json.loads(line)['document_id'])
    # Documents appearing in the two historical eleven-prompt calibration manifests.
    historical={'booksum:24869','booksum:766',*(f'nolima:rand_book_{i}' for i in [2,3,5])}
    for name in ['qa10_indefinite-knowledge','qa15_basic-deduction','qa16_basic-induction','qa20_agents-motivations']:
        historical.add(f'babilong:tasks_1-20_v1-2/en-10k/{name}_train.txt')
    excluded_test=seen|historical
    selected={};used=set()
    rng=random.Random(20261118)
    for split,quotas in [('test',dict(booksum=16,babilong=4)),
                         ('validation',dict(booksum=16,babilong=4)),
                         ('train',dict(booksum=41,babilong=9))]:
        rows=[]
        for source,number in quotas.items():
            eligible=[r for r in documents.values() if r['source']==source and r['document_id'] not in used
                and min(counts[r['document_id']].values()) >= (32768 if split=='train' else 131072)
                and (split!='test' or r['document_id'] not in excluded_test)
                and (split!='validation' or (r['document_id'] not in seen and (source=='nolima' or r['document_id'] not in historical)))]
            eligible=sorted(eligible,key=lambda r:r['document_id']);rng.shuffle(eligible)
            if len(eligible)<number:raise ValueError(f'insufficient {split}/{source}: {len(eligible)} < {number}')
            for row in eligible[:number]:
                rows.append(dict(row,split=split,token_counts=counts[row['document_id']]))
                used.add(row['document_id'])
        if split=='train':
            nolima=[r for r in documents.values() if r['source']=='nolima'
                    and min(counts[r['document_id']].values())>=32768]
            if not nolima:raise ValueError('no sufficiently long NoLiMa training input')
            rows.extend(dict(r,split=split,token_counts=counts[r['document_id']]) for r in nolima)
        rng.shuffle(rows);selected[split]=rows
    assert_disjoint(*selected.values())
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    for split,rows in selected.items():
        with (output/f'{split}.jsonl').open('x') as handle:
            for row in rows:handle.write(json.dumps(row)+'\n')
    manifest=dict(seed=20261118,counts={split:dict(Counter(r['source'] for r in rows)) for split,rows in selected.items()},
        documents={split:len(rows) for split,rows in selected.items()},
        old_training_overlap={split:sorted({r['document_id'] for r in rows}&historical) for split,rows in selected.items()},
        prior_smoke_overlap={split:sorted({r['document_id'] for r in rows}&seen) for split,rows in selected.items()},
        notes=['one earliest chunk per original document; no pseudo-replicates',
               'test excludes prior smoke and historical eleven-prompt training documents',
               'NoLiMa training-only, counted as one overlap pool, excluded from independent sample counts',
               'all validation/test documents support 131072 tokens on both tokenizers',
               'no cross-corpus near-duplicate audit; no task-score acceptance'])
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    return manifest


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir',required=True);p.add_argument('--counts',required=True)
    p.add_argument('--prior-campaign',required=True);p.add_argument('--output-dir',required=True)
    a=p.parse_args()
    print(json.dumps(prepare_study(a.source_dir,a.counts,a.prior_campaign,a.output_dir),indent=2))
