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
    devices:list[int]|None=None
    qwen3_yarn:bool=False


@dataclass(frozen=True)
class InferenceConfig:
    backend:str='adaptive_imi'
    max_model_len:int|None=None
    prefill_chunk_size:int|None=4096
    max_input_tokens:int|None=None
    truncation:str='error'
    imi:dict=field(default_factory=dict)
    sampling:dict=field(default_factory=dict)
    batch_size:int=1
    joint_decode:bool=False
    mode:str="quality"
    input_length:int|None=None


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
        # Older configs could pass joint_decode through model.options.
        model_data = data["model"]
        inf_data = data.get("inference", {})
        if not isinstance(model_data, dict) or not isinstance(model_data.get("options", {}), dict):
            raise ValueError("model and model.options must be objects")
        if not isinstance(inf_data, dict) or not isinstance(inf_data.get("imi", {}), dict):
            raise ValueError("inference and inference.imi must be objects")
        if "joint_decode" in model_data.get("options", {}):
            if "joint_decode" in inf_data:
                raise ValueError("joint_decode given twice")
            options = dict(model_data["options"])
            inf_data = dict(inf_data, joint_decode=options.pop("joint_decode"))
            model_data = dict(model_data, options=options)
        result=cls(construct(DatasetConfig,data['dataset']),construct(ModelSource,model_data),
                   construct(InferenceConfig,inf_data),data['output'],data.get('seed',42))
        if not result.dataset.path or not result.model.path or not result.output:raise ValueError('dataset/model/output paths must be nonempty')
        if result.dataset.start<0 or (result.dataset.limit is not None and result.dataset.limit<1):raise ValueError('invalid dataset start/limit')
        if result.model.chat_template not in {'auto','always','never'}:raise ValueError('invalid chat_template')
        if result.inference.truncation not in {'error','middle'}:raise ValueError('truncation must be error or middle')
        if result.inference.max_input_tokens is not None and result.inference.max_input_tokens<1:raise ValueError('max_input_tokens must be positive')
        if result.inference.backend not in {'full','adaptive_imi'}:raise ValueError('unsupported inference backend')
        if result.inference.backend=='full' and result.inference.imi:raise ValueError('full backend does not accept IMI options')
        model, inf = result.model, result.inference
        devices = model.devices
        if devices is not None:
            if (not isinstance(devices, list) or not devices or
                    any(type(d) is not int or d < 0 for d in devices) or
                    len(set(devices)) != len(devices)):
                raise ValueError("devices must be distinct nonnegative GPU indices")
            if "device" in data["model"] and model.device != "cuda:0":
                raise ValueError("use devices instead of device")
        if type(inf.batch_size) is not int or inf.batch_size < 1:
            raise ValueError("batch_size must be a positive integer per device")
        if type(model.qwen3_yarn) is not bool or type(inf.joint_decode) is not bool:
            raise ValueError("qwen3_yarn and joint_decode must be booleans")
        if inf.mode not in ("quality", "performance"):
            raise ValueError("mode must be quality or performance")
        if inf.input_length is not None and (inf.mode != "performance" or
                type(inf.input_length) is not int or inf.input_length < 1 or
                inf.max_input_tokens is not None or inf.truncation != "error"):
            raise ValueError("input_length requires performance mode without other truncation")
        from .. import SamplingParams
        try:
            construct(SamplingParams, inf.sampling).validate()
        except TypeError as exc:
            raise ValueError(f"invalid sampling parameters: {exc}") from exc
        if inf.mode == "performance" and (type(inf.sampling.get("max_tokens")) is not int or
                inf.sampling["max_tokens"] < 1 or inf.sampling.get("stop") or
                not inf.sampling.get("ignore_eos", True)):
            raise ValueError("performance requires positive max_tokens and no early stopping")
        if (inf.joint_decode or len(devices or []) > 1) and inf.sampling.get("temperature", 0) != 0:
            raise ValueError("joint_decode and multi-GPU evaluation require greedy sampling")
        if model.qwen3_yarn and "config" in model.options:
            raise ValueError("qwen3_yarn conflicts with model.options.config")
        if inf.backend == "adaptive_imi":
            from .. import AdaptiveIMIConfig
            construct(AdaptiveIMIConfig, inf.imi).validate()
        reserved={"devices","batch_size","joint_decode","factory","method_config",'model','model_adapter','tokenizer','dtype','device','backend','attention_backend','imi_config','kernel_provider','max_model_len','prefill_chunk_size','local_files_only'}
        if reserved & result.model.options.keys():raise ValueError('model.options conflicts with explicit run fields')
        return result

    @classmethod
    def load(cls,path):
        path=Path(path)
        data=json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(data, dict) or any(not isinstance(data.get(k, {}), dict)
                                            for k in ("dataset", "model", "inference")):
            raise ValueError("expected a run configuration with object sections")
        # Filesystem paths resolve relative to the config, not the caller's cwd.
        for section,key in [('dataset','path'),('model','path'),('model','tokenizer')]:
            value=data.get(section,{}).get(key)
            if value and ((section=='dataset' and not value.startswith('hf://')) or value.startswith(('./','../'))):data[section][key]=str((path.parent/value).resolve())
        imi = data.get("inference", {}).get("imi", {})
        if isinstance(imi, dict) and imi.get("partition_path"):
            imi["partition_path"] = str((path.parent / imi["partition_path"]).resolve())
        if data.get('output') and not Path(data['output']).is_absolute():data['output']=str((path.parent/data['output']).resolve())
        return cls.from_dict(data)
