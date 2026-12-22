import json
from examples.partition_tools.multistart_search import HeadSearch


def test_search_restore_matches_continuous():
    groups=[list(range(i*8,(i+1)*8)) for i in range(8)]
    a=HeadSearch(groups,starts=3,patience=1,seed=7)
    for i in range(9):
        g=a.propose(i%3);a.observe(i%3,g,1+i)
    b=HeadSearch.restore(json.loads(json.dumps(a.state_dict())))
    for i in range(30):
        x=a.propose(i%3);y=b.propose(i%3)
        assert x==y
        a.observe(i%3,x,40+i);b.observe(i%3,y,40+i)
    assert a.state_dict()==b.state_dict()


def test_process_death_resumes_units(tmp_path):
    import subprocess,sys,os
    script='''
import os,random
from types import SimpleNamespace
from tools.run_checkpoint import CheckpointRun
from examples.partition_tools.training_checkpoint import evaluate_units
from examples.partition_tools.runtime import EvalConfig
calls=[]
def evaluate(records,variants,cfg,report):
    if os.environ.get('INTERRUPT') and records[0]['id']=='b':os._exit(91)
    calls.append(records[0]['id'])
    return [dict(id=records[0]['id'],value=random.random())]
with CheckpointRun(os.environ['OUT'],{'fixed':1}) as run:
    rows=evaluate_units(run,'round0',[{'id':'a'},{'id':'b'}],{},EvalConfig(lengths=(128,)),evaluate)
    from tools.run_checkpoint import atomic_json
    atomic_json(run.directory/'result.json',dict(rows=rows,calls=calls))
'''
    env=dict(os.environ,OUT=str(tmp_path/'resume'),INTERRUPT='1',CUDA_VISIBLE_DEVICES='')
    assert subprocess.run([sys.executable,'-c',script],env=env).returncode==91
    env.pop('INTERRUPT')
    subprocess.run([sys.executable,'-c',script],env=env,check=True)
    resumed=json.loads((tmp_path/'resume/result.json').read_text())
    env['OUT']=str(tmp_path/'continuous')
    subprocess.run([sys.executable,'-c',script],env=env,check=True)
    continuous=json.loads((tmp_path/'continuous/result.json').read_text())
    assert resumed['rows']==continuous['rows']
    assert resumed['calls']==['b']
