import json
from types import SimpleNamespace
import pytest
from adaptive_imi import LLM
from adaptive_imi.benchmarks.config import RunConfig,ModelSource,InferenceConfig
from adaptive_imi.benchmarks.base import BenchmarkSample
from adaptive_imi.benchmarks.runner import run,prepare_tokens
from tests.fakes import FakeModelAdapter,FakeAttentionBackend


class Tokenizer:
    chat_template='template'
    def encode(self,text,add_special_tokens=True):return list(range(1,len(text)+1))
    def apply_chat_template(self,messages,**kwargs):return [90]+self.encode(messages[0]['content'])+[91]


def test_prompt_truncation_is_explicit_and_reserves_generation():
    sample=BenchmarkSample('x','abcdefgh',('x',),3)
    model=ModelSource('fake')
    with pytest.raises(ValueError,match='truncation=middle'):
        prepare_tokens(sample,Tokenizer(),model,InferenceConfig(),3,8)
    ids,info=prepare_tokens(sample,Tokenizer(),model,InferenceConfig(truncation='middle'),3,8)
    assert ids==[90,1,2,8,91] and info['original_prompt_tokens']==10 and info['actual_prompt_tokens']==5


def test_runner_uses_prepared_ids_restores_adapter_and_preserves_output(tmp_path):
    data=tmp_path/'data.jsonl';data.write_text(json.dumps({'input':'abc','outputs':['answer'],'index':7})+'\n')
    model=FakeModelAdapter();model.tokenizer=Tokenizer()
    model.decode=lambda ids:['answer']*ids.shape[0]
    llm=LLM(model_adapter=model,backend=FakeAttentionBackend(),device='cpu')
    config=RunConfig.from_dict(dict(dataset=dict(name='ruler',task='niah_single_1',path=str(data)),
        model=dict(path='unused',device='cpu'),inference=dict(backend='full',sampling=dict(max_tokens=2)),
        output=str(tmp_path/'result.jsonl')))
    assert run(config,llm)['overall']==100
    assert llm.engine.model is model
    row=json.loads((tmp_path/'result.jsonl').read_text())
    assert row['actual_prompt_tokens']==3 and row['id']=='7' and row['token_ids']==[0,0]
    with pytest.raises(FileExistsError):run(config,llm)


def test_relative_dataset_path_is_resolved_against_config(tmp_path):
    path=tmp_path/'run.json'
    path.write_text(json.dumps(dict(dataset=dict(name='ruler',task='qa_1',path='data.jsonl'),model=dict(path='./weights'),output='out.jsonl')))
    config=RunConfig.load(path)
    assert config.dataset.path==str(tmp_path/'data.jsonl')
    assert config.model.path==str(tmp_path/'weights')


def test_custom_dataset_registry_extension():
    from adaptive_imi.benchmarks import DatasetRegistry
    from adaptive_imi.benchmarks.base import BaseDataset
    @DatasetRegistry.register('test_custom')
    class Custom(BaseDataset):
        def __init__(self,task):self.task=task
    try:assert DatasetRegistry.create('test_custom','anything').task=='anything'
    finally:DatasetRegistry._custom.pop('test_custom')


def test_chat_template_batch_encoding_is_normalized_without_retokenizing():
    class MappingTokenizer(Tokenizer):
        def apply_chat_template(self,*args,**kwargs):return {'input_ids':[90,1,91],'attention_mask':[1,1,1]}
    sample=BenchmarkSample('x','a',('x',),2)
    ids,info=prepare_tokens(sample,MappingTokenizer(),ModelSource('fake'),InferenceConfig(),2,10)
    assert ids==[90,1,91] and info['chat_template_applied']


@pytest.mark.parametrize("chat", [False, True])
def test_ruler_prefix_is_part_of_input_once_and_consumes_context(chat):
    from adaptive_imi.benchmarks import DatasetRegistry

    class Recorder:
        bos_token = "<s>"
        chat_template = "test"

        def apply_chat_template(self, messages, **kwargs):
            assert not kwargs["tokenize"] and kwargs["add_generation_prompt"]
            assert messages == [{"role": "user", "content": "question"}]
            return "<s>question|assistant|"

        def encode(self, text, add_special_tokens):
            assert not add_special_tokens
            assert text == "<s>question|assistant| Answer: "
            return [1, 2, 3, 4]

    ds = DatasetRegistry.create("ruler", "qa_1")
    row = dict(input="question" if chat else "<s>question|assistant|",
               answer_prefix=" Answer: ", outputs=["correct"])
    sample = ds.parse(row, 0)
    source = ModelSource("fake", chat_template="always" if chat else "never")
    ids, _ = prepare_tokens(sample, Recorder(), source, InferenceConfig(), 32, 36)
    assert ids == [1, 2, 3, 4]
    with pytest.raises(ValueError, match="input limit"):
        prepare_tokens(sample, Recorder(), source, InferenceConfig(), 32, 35)
    with pytest.raises(ValueError, match="answer_prefix"):
        ds.parse(dict(row, answer_prefix=42), 0)
