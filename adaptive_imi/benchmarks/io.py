"""Local JSON/JSONL or explicitly requested remote dataset loading."""
import json
from pathlib import Path


def load_rows(config):
    if config.path.startswith('hf://'):
        from datasets import load_dataset
        source=config.path.removeprefix('hf://')
        data=load_dataset(source,config.task,split=config.split) if config.task else load_dataset(source,split=config.split)
        iterator=iter(data)
    else:
        path=Path(config.path).expanduser()
        if path.is_dir():
            if not config.task:raise ValueError('a local dataset directory requires task')
            candidates=[path/f'{config.task}.jsonl',path/config.task/f'{config.split}.jsonl',path/f'{config.task}.json']
            path=next((p for p in candidates if p.is_file()),candidates[0])
        if path.suffix=='.jsonl':
            def stream():
                with path.open(encoding='utf-8') as handle:
                    for line_number,line in enumerate(handle,1):
                        if line.strip():
                            row=json.loads(line)
                            if not isinstance(row,dict):raise ValueError(f'{path}:{line_number}: expected an object')
                            yield row
            iterator=stream()
        else:
            data=json.loads(path.read_text(encoding='utf-8'))
            if isinstance(data,dict):data=list(data.values())
            if not isinstance(data,list):raise ValueError('dataset JSON must be a list or ID-to-record mapping')
            iterator=iter(data)
    from itertools import islice
    stop=None if config.limit is None else config.start+config.limit
    yield from islice(iterator,config.start,stop)
