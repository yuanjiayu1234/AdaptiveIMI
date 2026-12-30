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
    length = inference_config.input_length
    if length is not None:
        if length > len(ids) or (input_limit is not None and length > input_limit):
            raise ValueError(f"cannot take {length} real input tokens from {len(ids)} within limit {input_limit}")
        ids = ids[:length]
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


def _runtime(config, llm, stack):
    """Share model construction across local and replicated inference."""
    import torch
    from .. import DataParallelLLM
    model, inf = config.model, config.inference
    devices = model.devices or []
    if llm is None:
        dtype = {"bf16": "bfloat16", "fp16": "float16"}.get(model.dtype, model.dtype)
        if dtype != "auto":
            if dtype not in {"bfloat16", "float16", "float32"}:
                raise ValueError("unsupported dtype")
            dtype = getattr(torch, dtype)
        options = dict(model=model.path, tokenizer=model.tokenizer, dtype=dtype,
                       attention_backend=inf.backend, joint_decode=inf.joint_decode,
                       max_model_len=inf.max_model_len, prefill_chunk_size=inf.prefill_chunk_size,
                       local_files_only=model.local_files_only, **model.options)
        if inf.backend == "adaptive_imi":
            options["imi_config"] = AdaptiveIMIConfig(**inf.imi)
        if model.qwen3_yarn or len(devices) > 1:
            from transformers import AutoConfig
            from ..models.rope import qwen3_yarn_config
            cfg = AutoConfig.from_pretrained(model.path, local_files_only=model.local_files_only)
            if model.qwen3_yarn:
                cfg = qwen3_yarn_config(cfg)
                options["config"] = cfg
        if len(devices) > 1:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(model.tokenizer or model.path,
                                                       local_files_only=model.local_files_only)
            pool = stack.enter_context(DataParallelLLM(devices=devices, batch_size=inf.batch_size,
                                                        **options))
            return pool.generate_rows, tokenizer, cfg.max_position_embeddings
        device = f"cuda:{devices[0]}" if devices else model.device
        llm = LLM(device=device, **options)
    elif len(devices) > 1:
        raise ValueError("cannot use an injected single LLM with multiple devices")
    adapter = llm.engine.model
    return llm.engine.generate_rows, adapter.tokenizer, adapter.config.max_position_embeddings


def _waves(config, dataset, tokenizer, model_limit):
    """Bound queued input size and never mix incompatible generation limits."""
    inf = config.inference
    capacity = inf.batch_size * len(config.model.devices or [config.model.device])
    seen = set()
    wave = []
    params = None
    for index, row in enumerate(load_rows(config.dataset), config.dataset.start):
        sample = dataset.parse(row, index)
        if sample.id in seen:
            raise ValueError(f"duplicate sample id {sample.id}")
        seen.add(sample.id)
        args = {"max_tokens": sample.max_tokens, **inf.sampling}
        if inf.mode == "performance":
            args["ignore_eos"] = True
        current = SamplingParams(**args)
        current.validate()
        if wave and current != params:
            yield params, wave
            wave = []
        params = current
        ids, info = prepare_tokens(sample, tokenizer, config.model, inf, params.max_tokens, model_limit)
        wave.append((sample, ids, info))
        if len(wave) == capacity:
            yield params, wave
            wave = []
    if wave:
        yield params, wave


def run(config, llm=None):
    """Run one dataset task. A failed run retains only complete prediction rows."""
    from ..plugins import load_plugins
    load_plugins()
    from contextlib import ExitStack
    import torch
    ds, inf = config.dataset, config.inference
    perf = inf.mode == "performance"
    dataset = DatasetRegistry.create(ds.name, ds.task)
    output = Path(config.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = Path(str(output) + ".config.json")
    summary_path = Path(str(output) + (".performance.json" if perf else ".scores.json"))
    if any(p.exists() for p in (output, metadata, summary_path)):
        raise FileExistsError("output/config/summary already exists; choose a new output path")
    with metadata.open("x", encoding="utf-8") as f:
        json.dump(asdict(config), f, ensure_ascii=False, indent=2)
    torch.manual_seed(config.seed)
    scores, samples = [], []
    total_tokens = total_rows = 0
    total_seconds = 0.
    warmed = set()
    with ExitStack() as stack:
        generate, tokenizer, limit = _runtime(config, llm, stack)
        handle = stack.enter_context(output.open("x", encoding="utf-8"))
        for wave_id, (params, wave) in enumerate(_waves(config, dataset, tokenizer, limit)):
            prompts = [s.prompt for s, _, _ in wave]
            rows = [ids for _, ids, _ in wave]
            # Warm each distinct shape once. In particular, initialize lazy GPU workers
            # outside the timed region, including a previously unused final replica.
            shape = tuple(map(len, rows))
            if perf and shape not in warmed:
                generate(prompts, rows, SamplingParams(max_tokens=min(8, params.max_tokens),
                                                       ignore_eos=True))
                warmed.add(shape)
            start = time.perf_counter()
            results = generate(prompts, rows, params)
            elapsed = time.perf_counter() - start
            total_seconds += elapsed
            if len(results) != len(wave):
                raise RuntimeError("generation returned the wrong batch size")
            for (sample, ids, info), result in zip(wave, results, strict=True):
                if result.prompt_token_ids != ids or result.prompt != sample.prompt:
                    raise RuntimeError("generation changed prompt IDs or input order")
                answer = result.outputs[0]
                if perf and len(answer.token_ids) != params.max_tokens:
                    raise RuntimeError("performance run stopped early")
                record = dict(id=sample.id, dataset=ds.name, task=ds.task,
                              prediction=answer.text, answers=sample.answers,
                              token_ids=answer.token_ids, finish_reason=answer.finish_reason,
                              prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                              **info, metadata=sample.metadata, wave=wave_id,
                              wave_size=len(wave), wave_seconds=elapsed)
                if len(wave) == 1:
                    record["wall_seconds"] = elapsed
                if not perf:
                    record["score"] = dataset.score(answer.text, sample)
                    scores.append(record["score"])
                    samples.append(sample)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                total_tokens += len(answer.token_ids)
                total_rows += 1
    if not total_rows:
        raise ValueError("no samples selected")
    summary = (dict(samples=total_rows, generated_tokens=total_tokens, seconds=total_seconds,
                    output_tokens_per_second=total_tokens / total_seconds)
               if perf else dataset.aggregate(scores, samples))
    with summary_path.open("x", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary
