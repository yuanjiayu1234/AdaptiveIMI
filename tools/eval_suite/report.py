"""Generate paired coverage-aware CSV/Markdown tables; never zero-fill missing work."""
import argparse,csv,json
from pathlib import Path
from collections import defaultdict
from tools.run_checkpoint import atomic_json,digest
from tools.quality_intervals import paired_interval


def report(manifest,receipts,output,*,title='固定基线与训练版本对照'):
    plan=json.loads(Path(manifest).read_text(encoding='utf-8'));groups=defaultdict(list)
    for u in plan:groups[(u['dataset'],u.get('nominal_length',0),u['task'])].append((u['file'],u['source_row']))
    methods={}; reference=None
    for name,path in receipts.items():
        if not Path(path).exists():methods[name]={};continue
        directory=Path(json.loads(Path(path).read_text(encoding='utf-8'))['directory']);rows={}
        identity=json.loads((directory/'identity.json').read_text(encoding='utf-8'))
        common={k:identity.get(k) for k in ['manifest','model','runtime','protocol','qwen3_yarn','truncation','max_model_len']}
        common['code']={k:v for k,v in identity.get('code',{}).items() if not k.endswith('/kmeans.py')}
        if reference is not None and common!=reference:raise ValueError('incompatible baseline identity')
        reference=common
        for f in (directory/'units').glob('*.json'):
            d=json.loads(f.read_text(encoding='utf-8'))
            if digest(d['rows'])!=d['sha256']:raise ValueError('corrupt result: '+str(f))
            row=d['rows'][0];key=(row['file'],row['source_row'])
            if key in rows:raise ValueError('duplicate result')
            rows[key]=row
        methods[name]=rows
    include_full='full' in receipts
    method_order=['full','sequential','kmeans','trained'] if include_full else ['sequential','kmeans','trained']
    base_order=['full','kmeans','sequential'] if include_full else ['kmeans','sequential']
    display=dict(zip('narrativeqa qasper multifieldqa_en hotpotqa 2wikimqa musique gov_report qmsum multi_news trec triviaqa samsum passage_count passage_retrieval_en lcc repobench-p'.split(),['NarrativeQA','Qasper','MultiFieldQA','HotpotQA','2WikiMQA','Musique','GovReport','QMSum','MultiNews','TREC','TriviaQA','SAMSum','PCount','Passage Retrieval EN','LCC','RepoBench-P']))
    order={name:i for i,name in enumerate(display)}
    result=[]
    for (family,length,task),keys in sorted(groups.items(),key=lambda item:(item[0][0],item[0][1],order.get(item[0][2],99),item[0][2])):
        entry=dict(dataset=family,length=length,task=task,expected=len(keys))
        for method in method_order:
            values=[methods.get(method,{}).get(k) for k in keys];values=[v for v in values if v is not None]
            entry[method+'_n']=len(values)
            entry[method+'_score']=100*sum(v['score'] for v in values)/len(values) if len(values)==len(keys) else None
        for base in base_order:
            paired=[]
            for k in keys:
                a=methods.get('trained',{}).get(k);b=methods.get(base,{}).get(k)
                if a and b:
                    if a['prompt_sha256']!=b['prompt_sha256']:raise ValueError('paired token mismatch')
                    paired.append(100*(a['score']-b['score']))
            entry['paired_'+base+'_n']=len(paired)
            entry['trained_minus_'+base]=sum(paired)/len(paired) if len(paired)==len(keys) else None
            if len(paired)==len(keys) and len(paired)>=2:
                iv=paired_interval({str(i):[val] for i,val in enumerate(paired)})
                entry['trained_minus_'+base+'_ci95_low']=iv['lower']
                entry['trained_minus_'+base+'_ci95_high']=iv['upper']
            else:
                entry['trained_minus_'+base+'_ci95_low']=None
                entry['trained_minus_'+base+'_ci95_high']=None
        result.append(entry)
    out=Path(output);out.mkdir(parents=True,exist_ok=True);atomic_json(out/'summary.json',result)
    with (out/'results.csv').open('w', encoding='utf-8', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
    lines=[f'# {title}','', '仅完整单元显示分数，未完成显示—；差值单位为百分点。KMeans=全维Lloyd，K=ceil(N/16)，10轮。','']
    for name,path in receipts.items():
        if Path(path).exists():lines += [f"- {name}: `{json.loads(Path(path).read_text(encoding='utf-8'))['directory']}`"]
    lines += ['']
    for family,length in sorted({(r['dataset'],r['length']) for r in result}):
        if include_full:
            header='|任务|样本|Full|Sequential|KMeans|Trained|Trained−Full|Trained−KMeans|Trained−Sequential|进度 F/S/K/T|'
            sep='|---|---:|---:|---:|---:|---:|---:|---:|---:|---|'
            score_cols=['full_score','sequential_score','kmeans_score','trained_score','trained_minus_full','trained_minus_kmeans','trained_minus_sequential']
        else:
            header='|任务|样本|Sequential|KMeans|Trained|Trained−KMeans|Trained−Sequential|进度 S/K/T|'
            sep='|---|---:|---:|---:|---:|---:|---:|---|'
            score_cols=['sequential_score','kmeans_score','trained_score','trained_minus_kmeans','trained_minus_sequential']
        lines += [f"## {'LongBench' if family=='longbench' else 'RULER'}"+(f' {length//1024}K' if length else ''),'',header,sep]
        for r in result:
            if (r['dataset'],r['length'])!=(family,length):continue
            fmt=lambda x:'—' if x is None else f'{x:.2f}'
            lines.append('|'+ '|'.join([display.get(r['task'],r['task']),str(r['expected']),*[fmt(r[k]) for k in score_cols],'/'.join(str(r[m+'_n']) for m in method_order)])+'|')
        selected=[r for r in result if (r['dataset'],r['length'])==(family,length)]
        macro={}
        for m in method_order:
            vals=[r[m+'_score'] for r in selected]
            macro[m]=sum(vals)/len(vals) if all(v is not None for v in vals) else None
        lines += ['', '任务等权平均：'+', '.join(f'{m}={fmt(v)}' for m,v in macro.items()), '']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--receipts',required=True);p.add_argument('--output',required=True);p.add_argument('--title',default='固定基线与训练版本对照');a=p.parse_args()
    report(a.manifest,json.loads(Path(a.receipts).read_text(encoding='utf-8')),a.output,title=a.title)
