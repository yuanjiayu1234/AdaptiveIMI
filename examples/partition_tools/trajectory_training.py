"""Layer-streamed full greedy calibration trajectories; no benchmark access."""
import hashlib
import json
from dataclasses import replace
import torch
from adaptive_imi.engine.chunked_prefill import run_chunked_layer
from .runtime import LayerCapture
from .data import independence_group


class ValueCapture(LayerCapture):
    def finish(self,layer):
        queries=torch.cat(self.queries,dim=1)
        positions=torch.arange(self.keys.shape[1]-queries.shape[1],self.keys.shape[1],device=queries.device)
        try:self.callback(layer,self.keys,self.values,queries,positions)
        finally:self.keys=self.values=self.queries=None


@torch.inference_mode()
def forward(adapter,ids,config,callback,last_layer):
    capture=ValueCapture(callback,config)
    hidden=adapter.embed(ids)
    positions=torch.arange(ids.shape[1],device=ids.device)[None,:]
    for layer in range(last_layer+1):
        hidden=run_chunked_layer(adapter,capture,None,layer,hidden,positions,config.chunk_size)
        capture.finish(layer)
    return hidden


@torch.inference_mode()
def evaluate_trajectories(adapter,records,variants,config,evaluator,report,*,decode_steps=4,observer=None):
    """Recompute dense trajectory each pass with fixed greedy inputs; bounded layer KV."""
    if decode_steps<1:raise ValueError('positive decode steps required')
    layers=config.layers or tuple(range(adapter.config.num_layers))
    output=[]
    for record in records:
        if record['source'] not in {'booksum','babilong','nolima'}:raise ValueError('calibration sources only')
        encoded=adapter.tokenizer.encode(record['prompt'],add_special_tokens=True)
        for length in config.lengths:
            if len(encoded)<length or length+decode_steps>adapter.config.max_position_embeddings:
                raise ValueError('invalid trajectory length')
            ids=torch.tensor([encoded[:length]],device=adapter.device)
            for _ in range(decode_steps):
                hidden=forward(adapter,ids,config,lambda *args:None,adapter.config.num_layers-1)
                token=adapter.final_logits(hidden).argmax(-1)
                ids=torch.cat([ids,token],dim=1)
                del hidden
            capture_config=replace(config,suffix=config.suffix+decode_steps)
            def callback(layer,keys,values,queries,positions):
                if layer not in layers:return
                if observer is not None:observer(layer,keys[:,:length])
                q=queries[:,-decode_steps:];pos=positions[-decode_steps:]
                try:
                    for name,spec in variants.items():
                        for row in evaluator.evaluate_output(keys,values,q,pos,spec[layer],length):
                            row.update(id=record['id'],document_id=record['document_id'],independence_group=independence_group(record),
                                source=record['source'],layer=layer,length=length,variant=name,
                                prompt_sha256=hashlib.sha256(json.dumps(encoded[:length]).encode()).hexdigest(),
                                generated_ids=ids[0,length:].cpu().tolist(),query_positions=pos.cpu().tolist())
                            output.append(row);report.write(json.dumps(row,allow_nan=False)+'\n')
                        report.flush()
                finally:evaluator.finish_layer()
            hidden=forward(adapter,ids,capture_config,callback,max(layers))
            del hidden,ids
    return output
