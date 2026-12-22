import pytest
from adaptive_imi.benchmarks import DatasetRegistry
from adaptive_imi.benchmarks.config import RunConfig


def test_longbench_task_prompt_and_metric_are_model_independent():
    dataset=DatasetRegistry.create('longbench','qasper')
    sample=dataset.parse({'_id':'x','context':'Article text','input':'What?','answers':['yes']},0)
    assert 'Article text' in sample.prompt and 'What?' in sample.prompt
    assert dataset.score('yes',sample)==1.0
    assert sample.max_tokens==128


def test_longbenchv2_mcq_ignores_thinking_and_reports_buckets():
    dataset=DatasetRegistry.create('longbenchv2')
    row=dict(context='Document',question='Question',choice_A='one',choice_B='two',choice_C='three',choice_D='four',answer='B',difficulty='hard',length='long')
    sample=dataset.parse(row,0)
    assert '(B) two' in sample.prompt
    assert dataset.score('<think>A</think>The correct answer is (B)',sample)==1
    assert dataset.score('<think>The correct answer is (B)',sample)==0
    summary=dataset.aggregate([1],[sample])
    assert summary['overall']==100 and summary['difficulty:hard']==100


def test_ruler_task_mapping_and_all_vs_any_match():
    all_dataset=DatasetRegistry.create('ruler','niah_single_1')
    sample=all_dataset.parse({'input':'Find keys','outputs':['alpha','beta'],'index':3},0)
    assert all_dataset.score('alpha',sample)==.5
    any_dataset=DatasetRegistry.create('ruler','qa_1')
    sample=any_dataset.parse({'input':'Question','outputs':['alpha','beta']},0)
    assert any_dataset.score('alpha',sample)==1


def test_unknown_dataset_and_task_fail_explicitly():
    with pytest.raises(ValueError):DatasetRegistry.create('missing')
    with pytest.raises(ValueError):DatasetRegistry.create('longbench','missing')


def test_config_keeps_dataset_model_and_inference_separate():
    config=RunConfig.from_dict({'dataset':{'name':'ruler','task':'niah_single_1','path':'data.jsonl'},
                                'model':{'path':'weights'},'inference':{'backend':'full'},'output':'results.jsonl'})
    assert config.dataset.name=='ruler' and config.model.path=='weights'
    assert config.inference.backend=='full'
    with pytest.raises(ValueError):RunConfig.from_dict({'dataset':{},'model':{},'output':'x','typo':1})
