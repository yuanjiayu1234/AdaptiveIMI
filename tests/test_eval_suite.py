import json
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest
import torch
from tools.run_checkpoint import CheckpointRun,atomic_json
from tools.eval_suite.store import destination
from tools.eval_suite.report import report


def test_baseline_does_not_depend_on_candidate(tmp_path, monkeypatch):
    try:
        import transformers  # noqa: F401
    except ModuleNotFoundError:
        monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(__version__="0.0-test"))
    from tools.eval_suite.store import identity
    model=tmp_path/'model';model.mkdir();(model/'config.json').write_text('{}')
    manifest=tmp_path/'manifest.json';manifest.write_text('[]')
    a=tmp_path/'a.json';a.write_text('old')
    b=tmp_path/'b.json';b.write_text('new')
    assert identity(str(model),manifest,'full',a)==identity(str(model),manifest,'full',b)
    assert identity(str(model),manifest,'sequential',a)==identity(str(model),manifest,'sequential',b)
    assert identity(str(model),manifest,'kmeans',a)==identity(str(model),manifest,'kmeans',b)
    assert identity(str(model),manifest,'trained',a)!=identity(str(model),manifest,'trained',b)
    assert identity(str(model),manifest,'sequential',qwen3_yarn=False)!=identity(str(model),manifest,'sequential',qwen3_yarn=True)
    assert 'qwen3_yarn' not in identity(str(model),manifest,'sequential',qwen3_yarn=False)
    assert identity(str(model),manifest,'sequential',qwen3_yarn=True)['qwen3_yarn'] is True
    assert identity(str(model),manifest,'sequential',truncation='error')!=identity(str(model),manifest,'sequential',truncation='middle')
    assert 'truncation' not in identity(str(model),manifest,'sequential',truncation='error')
    assert identity(str(model),manifest,'sequential',truncation='middle')['truncation']=='middle'
    assert identity(str(model),manifest,'sequential',max_model_len=131072)!=identity(str(model),manifest,'sequential',max_model_len=32768)
    assert 'max_model_len' not in identity(str(model),manifest,'sequential',max_model_len=131072)
    assert identity(str(model),manifest,'sequential',max_model_len=32768)['max_model_len']==32768
    before=identity(str(model),manifest,'sequential')
    (model/'config.json').write_text('{"changed":true}')
    assert before!=identity(str(model),manifest,'sequential')


def test_report_supports_full_and_paired_intervals(tmp_path):
    plan=tmp_path/'plan.json'
    atomic_json(plan,[
        dict(file='x',source_row=0,dataset='ruler',task='vt',nominal_length=8192),
        dict(file='x',source_row=1,dataset='ruler',task='vt',nominal_length=8192),
    ])
    receipts={}
    scores={'full':[1.0,1.0],'sequential':[0.5,0.5],'kmeans':[0.8,0.8],'trained':[0.9,1.0]}
    for method,vals in scores.items():
        directory=tmp_path/method
        with CheckpointRun(directory,dict(manifest='m',model='q',runtime='r',protocol='p',qwen3_yarn=True,code={})) as run:
            for idx,val in enumerate(vals):
                run.commit(['x',idx],[dict(file='x',source_row=idx,prompt_sha256=f'p{idx}',score=val)])
        receipt=tmp_path/(method+'.json');atomic_json(receipt,dict(directory=str(directory)));receipts[method]=str(receipt)
    report(plan,receipts,tmp_path/'report',title='Qwen3-8B 对照')
    row=json.loads((tmp_path/'report/summary.json').read_text())[0]
    assert row['full_score']==pytest.approx(100.0)
    assert row['trained_score']==pytest.approx(95.0)
    assert row['trained_minus_full']==pytest.approx(-5.0)
    assert row['trained_minus_sequential']==pytest.approx(45.0)
    assert row['trained_minus_sequential_ci95_low'] is not None
    md=(tmp_path/'report/REPORT.md').read_text(encoding='utf-8')
    assert '# Qwen3-8B 对照' in md and '|Full|' in md and 'Trained−Full' in md


def test_manifest_builder_records_token_lengths_and_refuses_overwrite(tmp_path):
    from tools.eval_suite.manifest import build_manifest_units, write_frozen_manifest

    class _FakeTokenizer:
        chat_template = None
        def encode(self, text, add_special_tokens=True):
            return [1] + [len(w) for w in text.split()]

    src_file = tmp_path / "validation.jsonl"
    src_file.write_text(
        json.dumps({"index": 0, "input": "alpha beta gamma", "outputs": ["alpha"]}) + "\n",
        encoding="utf-8",
    )
    units, summary = build_manifest_units(
        [dict(dataset="ruler", task="vt", nominal_length=8192, path=src_file)],
        tokenizer=_FakeTokenizer(),
        model_path="/fake/qwen3",
        model_limit=131072,
    )
    assert len(units) == 1
    assert units[0]["actual_prompt_tokens"] == 4
    assert units[0]["truncated"] is False
    assert summary["buckets"]["ruler:8192"]["max_tokens"] == 4

    out = tmp_path / "nested" / "qwen3-suite-v1" / "manifest.json"
    write_frozen_manifest(out, units, summary)
    # Identical rewrite succeeds idempotently; differing rewrite is rejected.
    write_frozen_manifest(out, units, summary)
    with pytest.raises(FileExistsError):
        write_frozen_manifest(out, units + units, summary)

    # Explicit middle truncation records truncated=True and caps actual_prompt_tokens.
    long_file = tmp_path / "long_validation.jsonl"
    long_file.write_text(
        json.dumps({"index": 0, "input": " ".join(["word"] * 200), "outputs": ["word"]}) + "\n",
        encoding="utf-8",
    )
    trunc_units, trunc_summary = build_manifest_units(
        [dict(dataset="ruler", task="vt", nominal_length=8192, path=long_file)],
        tokenizer=_FakeTokenizer(),
        model_path="/fake/qwen3",
        model_limit=100,
        max_model_len=100,
        truncation="middle",
    )
    assert trunc_units[0]["truncated"] is True
    assert trunc_units[0]["actual_prompt_tokens"] < trunc_units[0]["original_prompt_tokens"]
    assert trunc_summary["buckets"]["ruler:8192"]["truncated"] == 1


def test_missing_results_not_reported_as_zero(tmp_path):
    plan=tmp_path/'plan.json';atomic_json(plan,[dict(file='x',source_row=0,dataset='ruler',task='vt',nominal_length=8192)])
    report(plan,{},tmp_path/'report')
    row=json.loads((tmp_path/'report/summary.json').read_text())[0]
    assert row['kmeans_score'] is None and row['trained_minus_kmeans'] is None


def test_paired_tokens_must_match(tmp_path):
    plan=tmp_path/'plan.json';atomic_json(plan,[dict(file='x',source_row=0,dataset='ruler',task='vt',nominal_length=8192)])
    receipts={}
    for method in ['trained','kmeans']:
        directory=tmp_path/method
        with CheckpointRun(directory,{}) as run:run.commit(['x',0],[dict(file='x',source_row=0,prompt_sha256=method,score=1)])
        receipt=tmp_path/(method+'.json');atomic_json(receipt,dict(directory=str(directory)));receipts[method]=str(receipt)
    with pytest.raises(ValueError,match='token mismatch'):report(plan,receipts,tmp_path/'report')


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_kmeans_index_reconstructs_permutation_and_true_means():
    from tools.eval_suite.kmeans import FullKMeansBuilder,cluster
    from adaptive_imi.index.layout import PrefillLayout
    from types import SimpleNamespace
    torch.manual_seed(7)
    keys=torch.randn(1,256,2,128,device='cuda',dtype=torch.bfloat16);values=torch.randn_like(keys)
    class Leases:
        def allocate(self,shape,dtype,device):return tuple(torch.empty(shape,dtype=dtype,pin_memory=True) for _ in range(2))
    layout=PrefillLayout.from_kv(keys,static_prefix_tokens=4,static_suffix_tokens=64,token_counts=[256])
    cfg=SimpleNamespace(target_cluster_size=16,kmeans_iters=10,output_leases=Leases())
    index=FullKMeansBuilder().enqueue_layer(key=keys,value=values,layout=layout,config=cfg).finish()
    for h in range(2):
        order=index.token_ids_by_cluster[h].long()
        assert torch.equal(order.sort().values,torch.arange(188,device='cuda'))
        assert torch.equal(index.list_keys[0,h].cuda(),keys[0,4:192,h][order])
        assert torch.equal(index.list_values[0,h].cuda(),values[0,4:192,h][order])
        offset=0
        for c in range(int(index.cluster_counts[h])):
            n=int(index.cluster_sizes[h,c]);expected=keys[0,4:192,h][order[offset:offset+n]].float().mean(0)
            torch.testing.assert_close(index.centroids[h,c],expected,atol=1e-6,rtol=1e-5);offset+=n
        assert int(index.cluster_offsets[h,-1])==188
    assert index.centroid_mask[:,-1].all()
