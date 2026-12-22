"""Built-in dataset families. No model paths, tokenizers or engine imports."""
import json
from importlib.resources import files
import re
from .base import BaseDataset,BenchmarkSample
from .metrics import score


def resource(name):return json.loads(files('adaptive_imi.benchmarks.resources').joinpath(name).read_text(encoding='utf-8'))


class LongBench(BaseDataset):
    def __init__(self,task):
        self.tasks=resource('longbench.json')
        # LongBench-E uses the same prompt and metric as its base task.
        self.task=task[:-2] if task and task.endswith('_e') else task
        if self.task not in self.tasks:raise ValueError(f'unknown LongBench task {task}; available: {sorted(self.tasks)}')
        self.spec=self.tasks[self.task]
    def parse(self,row,index):
        answers=row.get('answers')
        if not isinstance(answers,list) or not answers:raise ValueError('LongBench answers must be a nonempty list')
        return BenchmarkSample(str(row.get('_id',row.get('id',index))),self.spec['prompt'].format(**row),
                               tuple(map(str,answers)),self.spec['max_tokens'],self.spec['chat'],
                               dict(all_classes=row.get('all_classes',[]),length=row.get('length'),task=self.task))
    def score(self,prediction,sample):
        if self.task in {'trec','triviaqa','samsum','lsht'}:prediction=prediction.lstrip('\n').split('\n')[0]
        return max(score(self.spec['metric'],prediction,answer,sample.metadata['all_classes']) for answer in sample.answers)
    def aggregate(self,scores,samples):
        result=super().aggregate(scores,samples)
        for label,lower,upper in [('0-4k',0,4000),('4-8k',4000,8000),('8k+',8000,float('inf'))]:
            values=[value for value,sample in zip(scores,samples) if isinstance(sample.metadata.get('length'),(int,float)) and lower<=sample.metadata['length']<upper]
            if values:result[label]=100*sum(values)/len(values)
        return result


class LongBenchV2(BaseDataset):
    def __init__(self,task=None):
        if task not in (None,'default'):raise ValueError('LongBench v2 uses task=default')
        self.template=resource('longbenchv2.json')['prompt']
    def parse(self,row,index):
        answer=str(row['answer']).strip().upper()
        if answer not in 'ABCD' or len(answer)!=1:raise ValueError('LongBench v2 answer must be A/B/C/D')
        return BenchmarkSample(str(row.get('_id',row.get('id',index))),self.template.format(**row),(answer,),128,True,
                               {k:row[k] for k in ['difficulty','length','domain','sub_domain'] if k in row})
    @staticmethod
    def extract_answer(text):
        text=text.replace('*','')
        if '</think>' in text:text=text.rsplit('</think>',1)[1]
        elif text.lstrip().startswith('<think>'):return None
        for pattern in [r'(?:the correct )?answer is\s*\(?([A-D])\)?',r'\(([A-D])\)',r'\b([A-D])\b']:
            match=re.search(pattern,text,re.IGNORECASE)
            if match:return match[1].upper()
        return None
    def score(self,prediction,sample):return float(self.extract_answer(prediction)==sample.answers[0])
    def aggregate(self,scores,samples):
        result=super().aggregate(scores,samples)
        for key in ['difficulty','length','domain','sub_domain']:
            for value in sorted({str(s.metadata[key]) for s in samples if key in s.metadata}):
                values=[score for score,sample in zip(scores,samples) if str(sample.metadata.get(key))==value]
                result[f'{key}:{value}']=100*sum(values)/len(values)
        return result


class Ruler(BaseDataset):
    def __init__(self,task):
        tasks=resource('ruler.json')
        if task not in tasks:raise ValueError(f'unknown RULER task {task}; available: {sorted(tasks)}')
        self.task=task;self.spec=tasks[task]
    def parse(self,row,index):
        answers=row.get('outputs',[row['output']] if 'output' in row else None)
        if not isinstance(answers,list) or not answers:raise ValueError('RULER outputs must be a nonempty list')
        prefix=row.get('answer_prefix','')
        if not isinstance(prefix,str):raise ValueError('RULER answer_prefix must be a string')
        return BenchmarkSample(str(row.get('index',row.get('id',index))),str(row['input']),tuple(map(str,answers)),
                               self.spec['max_tokens'],False,dict(task=self.task,others=row.get('others',{})),answer_prefix=prefix)
    def score(self,prediction,sample):
        prediction=re.sub(r'[\x00-\x1f]','\n',prediction.strip()).strip().lower()
        hits=[float(answer.lower() in prediction) for answer in sample.answers]
        return max(hits) if self.spec['metric']=='any' else sum(hits)/len(hits)
