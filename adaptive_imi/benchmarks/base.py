"""Model-independent benchmark sample and adapter contracts."""
from dataclasses import dataclass,field
from typing import Any,Protocol


@dataclass(frozen=True)
class BenchmarkSample:
    id: str
    prompt: str
    answers: tuple[str,...]
    max_tokens: int
    use_chat_template: bool=True
    metadata: dict[str,Any]=field(default_factory=dict)
    answer_prefix: str=""


class DatasetAdapter(Protocol):
    def parse(self,row:dict,index:int)->BenchmarkSample: ...
    def score(self,prediction:str,sample:BenchmarkSample)->float: ...
    def aggregate(self,scores:list[float],samples:list[BenchmarkSample])->dict: ...


class BaseDataset:
    def aggregate(self,scores,samples):
        if len(scores)!=len(samples) or not scores:raise ValueError('nonempty aligned scores/samples required')
        return {'overall':100*sum(scores)/len(scores),'samples':len(scores)}
