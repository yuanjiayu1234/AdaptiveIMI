"""Independent per-head MSE chains, bounded archives and explicit restart states."""
import copy
import math
import random
from .strategies import swap


def key(groups):
    # Group order is semantic when K differs across subspaces.
    return tuple(tuple(sorted(g)) for g in groups)


class HeadSearch:
    def __init__(self,groups,*,starts=8,archive_size=8,patience=8,seed=0):
        if min(starts,archive_size,patience)<1:raise ValueError('positive search parameters required')
        self.rng=random.Random(seed);self.archive_size=archive_size;self.patience=patience
        self.initial=copy.deepcopy(groups);self.archive={};self.seen=set();self.evaluations=0
        self.chains=[]
        for i in range(starts):
            g=copy.deepcopy(groups) if i==0 else self.random_groups()
            self.chains.append(dict(groups=g,loss=None,stalled=0,restarts=0))

    def random_groups(self):
        pairs=[p for g in self.initial for p in g];self.rng.shuffle(pairs)
        result=[];offset=0
        for group in self.initial:
            result.append(sorted(pairs[offset:offset+len(group)]));offset+=len(group)
        return result

    def propose(self,chain):
        state=self.chains[chain]
        if state['stalled']>=self.patience:
            state.update(groups=self.random_groups(),loss=None,stalled=0,restarts=state['restarts']+1)
        groups=copy.deepcopy(state['groups'])
        for _ in range(1000):
            if key(groups) not in self.seen:
                self.seen.add(key(groups));return groups
            groups=swap(state['groups'],self.rng)
        raise RuntimeError('unique candidate generation exhausted')

    def observe(self,chain,groups,loss):
        if not math.isfinite(loss) or loss<0:raise ValueError('finite nonnegative MSE required')
        self.evaluations+=1;k=key(groups)
        self.archive[k]=dict(groups=copy.deepcopy(groups),loss=loss)
        self.archive=dict(sorted(self.archive.items(),key=lambda pair:(pair[1]['loss'],pair[0]))[:self.archive_size])
        state=self.chains[chain]
        accepted=state['loss'] is None or loss<state['loss']
        if accepted:state.update(groups=copy.deepcopy(groups),loss=loss,stalled=0)
        else:state['stalled']+=1
        return accepted

    def snapshot(self):
        return dict(chains=copy.deepcopy(self.chains),archive=list(copy.deepcopy(self.archive).values()),
                    evaluations=self.evaluations,unique_proposals=len(self.seen))

    def state_dict(self):
        return dict(initial=self.initial,archive_size=self.archive_size,patience=self.patience,
                    chains=copy.deepcopy(self.chains),archive=copy.deepcopy(list(self.archive.values())),
                    seen=[[list(g) for g in k] for k in sorted(self.seen)],
                    evaluations=self.evaluations,rng=self.rng.getstate())

    @classmethod
    def restore(cls, state):
        result=cls(state['initial'],starts=len(state['chains']),
                   archive_size=state['archive_size'],patience=state['patience'])
        result.chains=copy.deepcopy(state['chains'])
        result.archive={key(v['groups']):copy.deepcopy(v) for v in state['archive']}
        result.seen={key(g) for g in state['seen']}
        result.evaluations=state['evaluations']
        def tuples(x):return tuple(tuples(v) for v in x) if isinstance(x,(tuple,list)) else x
        result.rng.setstate(tuples(state['rng']))
        return result
