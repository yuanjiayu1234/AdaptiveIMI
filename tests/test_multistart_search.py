import pytest
from examples.partition_tools.multistart_search import HeadSearch,key


def groups():return [list(range(i*8,(i+1)*8)) for i in range(8)]


def test_independent_chains_and_archive_survive_restart():
    s=HeadSearch(groups(),starts=2,patience=1,seed=2)
    a=s.propose(0);s.observe(0,a,1.)
    b=s.propose(1);s.observe(1,b,2.)
    assert s.chains[0]['loss']==1 and s.chains[1]['loss']==2
    c=s.propose(1);s.observe(1,c,3.);s.propose(1)
    assert s.chains[1]['restarts']==1 and min(x['loss'] for x in s.archive.values())==1
    assert s.chains[0]['groups']==a


def test_proposals_balanced_unique_reproducible():
    a=HeadSearch(groups(),starts=3,seed=3);b=HeadSearch(groups(),starts=3,seed=3)
    seen=set()
    for i in range(9):
        x=a.propose(i%3);y=b.propose(i%3)
        assert x==y and key(x) not in seen;seen.add(key(x))
        assert sorted(p for g in x for p in g)==list(range(64)) and all(len(g)==8 for g in x)
        a.observe(i%3,x,10-i);b.observe(i%3,y,10-i)
    with pytest.raises(ValueError):a.observe(0,groups(),float('nan'))
