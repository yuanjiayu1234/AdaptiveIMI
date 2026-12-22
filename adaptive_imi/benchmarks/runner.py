"""Orchestrate independent dataset, tokenizer, model and attention interfaces."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
from collections.abc import Mapping
from .. import LLM,AdaptiveIMIConfig,SamplingParams
from . import DatasetRegistry
from .io import load_rows


def prepare_tokens(sample,tokenizer,model_config,inference_config,max_tokens,model_limit):
    use_chat=model_config.chat_template=='always' or (model_config.chat_template=='auto' and sample.use_chat_template and bool(getattr(tokenizer,'chat_template',None)))
    if sample.answer_prefix and use_chat:
        rendered=tokenizer.apply_chat_template([{'role':'user','content':sample.prompt}],tokenize=False,
            add_generation_prompt=True,enable_thinking=model_config.enable_thinking)
        ids=tokenizer.encode(rendered+sample.answer_prefix,add_special_tokens=False)
    elif use_chat:
        ids=tokenizer.apply_chat_template([{'role':'user','content':sample.prompt}],tokenize=True,
            add_generation_prompt=True,enable_thinking=model_config.enable_thinking)
    else:
        bos=getattr(tokenizer,'bos_token',None)
        has_bos=bool(sample.answer_prefix and bos and sample.prompt.startswith(bos))
        ids=tokenizer.encode(sample.prompt+sample.answer_prefix,add_special_tokens=not has_bos)
    if isinstance(ids, Mapping):
        ids=ids['input_ids']
    if not isinstance(ids,list) or not ids or any(not isinstance(i,int) for i in ids):raise ValueError('tokenizer must produce a nonempty list of token IDs')
    limits=[value for value in [model_limit,inference_config.max_model_len] if value is not None]
    input_limit=min(limits)-max_tokens if limits else None
    if inference_config.max_input_tokens is not None:
        input_limit=min(input_limit,inference_config.max_input_tokens) if input_limit is not None else inference_config.max_input_tokens
    original=len(ids)
    if input_limit is not None and input_limit<1:raise ValueError('generation budget leaves no room for a prompt')
    if input_limit is not None and len(ids)>input_limit:
        if inference_config.truncation=='error':raise ValueError(f'prompt has {len(ids)} tokens; input limit is {input_limit}; choose truncation=middle explicitly')
        head=(input_limit+1)//2;tail=input_limit-head
        ids=ids[:head]+(ids[-tail:] if tail else [])
    return ids,dict(chat_template_applied=use_chat,original_prompt_tokens=original,
                    actual_prompt_tokens=len(ids),truncated=len(ids)!=original)


class _PreparedInputAdapter:
    """Request-local tokenization override; model execution is unchanged.

    Token IDs are passed directly to the engine so chat formatting/truncation is
    not undone by decode-and-reencode or duplicate BOS insertion.
    """
    def __init__(self,adapter,ids,device):
        self.adapter,self.ids,self.device=adapter,ids,device
    def __getattr__(self,name):return getattr(self.adapter,name)
    def encode(self,prompts):
        import torch
        if len(prompts)!=1:raise ValueError('benchmark runner processes one sample per request')
        return torch.tensor([self.ids],device=self.device,dtype=torch.long)
    def input_lengths(self,input_ids):return [len(self.ids)]


def run(config,llm=None):
    """Run all selected samples; retain partial outputs and propagate failures."""
    import torch
    dataset=DatasetRegistry.create(config.dataset.name,config.dataset.task)
    output=Path(config.output);output.parent.mkdir(parents=True,exist_ok=True)
    metadata=output.with_suffix(output.suffix+'.config.json')
    summary_path=output.with_suffix(output.suffix+'.scores.json')
    if any(p.exists() for p in [output,metadata,summary_path]):raise FileExistsError('output/config/scores already exist; choose a new output path')
    metadata.write_text(json.dumps(asdict(config),ensure_ascii=False,indent=2))
    torch.manual_seed(config.seed)
    if llm is None:
        model=config.model;inference=config.inference
        dtype={'bf16':'bfloat16','fp16':'float16'}.get(model.dtype,model.dtype)
        options=dict(model.options)
        if dtype!='auto':
            if dtype not in {'bfloat16','float16','float32'}:raise ValueError('unsupported dtype')
            dtype=getattr(torch,dtype)
        llm=LLM(model=model.path,tokenizer=model.tokenizer,dtype=dtype,device=model.device,
                attention_backend=inference.backend,
                imi_config=AdaptiveIMIConfig(**inference.imi) if inference.backend=='adaptive_imi' else None,
                max_model_len=inference.max_model_len,prefill_chunk_size=inference.prefill_chunk_size,
                local_files_only=model.local_files_only,**options)
    adapter=llm.engine.model
    scores=[];samples=[];seen=set()
    try:
        with output.open('x',encoding='utf-8') as handle:
            for index,row in enumerate(load_rows(config.dataset),config.dataset.start):
                sample=dataset.parse(row,index)
                if sample.id in seen:raise ValueError(f'duplicate sample id {sample.id}')
                seen.add(sample.id)
                params=SamplingParams(**dict({'max_tokens':sample.max_tokens},**config.inference.sampling))
                params.validate()
                ids,prompt_info=prepare_tokens(sample,adapter.tokenizer,config.model,config.inference,
                                               params.max_tokens,adapter.config.max_position_embeddings)
                llm.engine.model=_PreparedInputAdapter(adapter,ids,llm.engine.device)
                start=time.perf_counter()
                result=llm.generate(sample.prompt,params)[0]
                prediction=result.outputs[0].text
                value=dataset.score(prediction,sample)
                record=dict(id=sample.id,dataset=config.dataset.name,task=config.dataset.task,
                            prediction=prediction,answers=sample.answers,score=value,
                            token_ids=result.outputs[0].token_ids,finish_reason=result.outputs[0].finish_reason,
                            prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                            **prompt_info,metadata=sample.metadata,wall_seconds=time.perf_counter()-start)
                handle.write(json.dumps(record,ensure_ascii=False)+'\n');handle.flush()
                scores.append(value);samples.append(sample)
    finally:
        llm.engine.model=adapter
    summary=dataset.aggregate(scores,samples)
    summary_path.write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    return summary
