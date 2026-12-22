"""Portable run configuration: dataset, model and inference stay independent."""
from dataclasses import dataclass,field,fields
import json
from pathlib import Path


def construct(cls,data):
    if not isinstance(data,dict):raise ValueError(f'{cls.__name__} must be an object')
    unknown=set(data)-{f.name for f in fields(cls)}
    if unknown:raise ValueError(f'unknown {cls.__name__} fields: {sorted(unknown)}')
    try:return cls(**data)
    except TypeError as exc:raise ValueError(f'invalid {cls.__name__}: {exc}') from exc


@dataclass(frozen=True)
class DatasetConfig:
    name:str
    path:str
    task:str|None=None
    split:str='test'
    start:int=0
    limit:int|None=None


@dataclass(frozen=True)
class ModelSource:
    path:str
    tokenizer:str|None=None
    dtype:str='auto'
    device:str='cuda:0'
    local_files_only:bool=True
    chat_template:str='auto'
    enable_thinking:bool=False
    options:dict=field(default_factory=dict)


@dataclass(frozen=True)
class InferenceConfig:
    backend:str='adaptive_imi'
    max_model_len:int|None=None
    prefill_chunk_size:int|None=4096
    max_input_tokens:int|None=None
    truncation:str='error'
    imi:dict=field(default_factory=dict)
    sampling:dict=field(default_factory=dict)


@dataclass(frozen=True)
class RunConfig:
    dataset:DatasetConfig
    model:ModelSource
    inference:InferenceConfig
    output:str
    seed:int=42

    @classmethod
    def from_dict(cls,data):
        allowed={'dataset','model','inference','output','seed'}
        if not isinstance(data,dict) or set(data)-allowed:raise ValueError('unknown run configuration fields')
        if not all(k in data for k in ['dataset','model','output']):raise ValueError('dataset, model and output are required')
        result=cls(construct(DatasetConfig,data['dataset']),construct(ModelSource,data['model']),
                   construct(InferenceConfig,data.get('inference',{})),data['output'],data.get('seed',42))
        if not result.dataset.path or not result.model.path or not result.output:raise ValueError('dataset/model/output paths must be nonempty')
        if result.dataset.start<0 or (result.dataset.limit is not None and result.dataset.limit<1):raise ValueError('invalid dataset start/limit')
        if result.model.chat_template not in {'auto','always','never'}:raise ValueError('invalid chat_template')
        if result.inference.truncation not in {'error','middle'}:raise ValueError('truncation must be error or middle')
        if result.inference.max_input_tokens is not None and result.inference.max_input_tokens<1:raise ValueError('max_input_tokens must be positive')
        if result.inference.backend not in {'full','adaptive_imi'}:raise ValueError('unsupported inference backend')
        if result.inference.backend=='full' and result.inference.imi:raise ValueError('full backend does not accept IMI options')
        reserved={'model','model_adapter','tokenizer','dtype','device','backend','attention_backend','imi_config','kernel_provider','max_model_len','prefill_chunk_size','local_files_only'}
        if reserved & result.model.options.keys():raise ValueError('model.options conflicts with explicit run fields')
        return result

    @classmethod
    def load(cls,path):
        path=Path(path)
        data=json.loads(path.read_text(encoding='utf-8'))
        # Filesystem paths resolve relative to the config, not the caller's cwd.
        for section,key in [('dataset','path'),('model','path'),('model','tokenizer')]:
            value=data.get(section,{}).get(key)
            if value and ((section=='dataset' and not value.startswith('hf://')) or value.startswith(('./','../'))):data[section][key]=str((path.parent/value).resolve())
        if data.get('output') and not Path(data['output']).is_absolute():data['output']=str((path.parent/data['output']).resolve())
        return cls.from_dict(data)
