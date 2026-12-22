"""Offline search primitives: MSE ordering with a separately audited output guard."""
import copy
import hashlib
import json
import math
import random
from .strategies import swap, dependency_groups


def fingerprint(partition):
    return hashlib.sha256(json.dumps(partition,sort_keys=True).encode()).hexdigest()


def output_error(scores, values, keep, epsilon=1e-12):
    """scores [queries, GQA heads, tokens], values [tokens,dim], causal bool keep.

    The sparse softmax is renormalized over visible selected tokens. Scores may
    contain -inf for future positions; generated KV must be marked visible.
    """
    import torch
    if scores.ndim!=3 or values.ndim!=2 or scores.shape[-1]!=len(values):
        raise ValueError('invalid attention geometry')
    if keep.shape!=scores.shape or keep.dtype!=torch.bool or epsilon<=0:
        raise ValueError('invalid attention mask/epsilon')
    if torch.isnan(scores).any() or torch.isposinf(scores).any() or not torch.isfinite(values).all():
        raise ValueError('nonfinite attention inputs')
    if not torch.isfinite(scores).any(-1).all() or not (keep & torch.isfinite(scores)).any(-1).all():
        raise ValueError('empty causal attention support')
    full=scores.float().softmax(-1) @ values.float()
    sparse=scores.float().masked_fill(~keep,float('-inf')).softmax(-1) @ values.float()
    return (sparse-full).square().sum(-1)/(full.square().sum(-1)+epsilon)


def accept_candidate(reference, candidate, *, tolerance=0., guarded=True):
    """Group/length paired observations; no metric mixing or implicit threshold."""
    if not reference or reference.keys()!=candidate.keys() or not math.isfinite(tolerance) or tolerance<0:
        raise ValueError('invalid paired measurements/tolerance')
    for rows in (reference,candidate):
        if any(not math.isfinite(r[k]) or r[k]<0 for r in rows.values() for k in ('paper_mse','output_error')):
            raise ValueError('invalid objective measurement')
    mse_gain=sum(reference[k]['paper_mse']-candidate[k]['paper_mse'] for k in reference)/len(reference)
    error_change=sum(candidate[k]['output_error']-reference[k]['output_error'] for k in reference)/len(reference)
    passed=mse_gain>0 and (not guarded or error_change<=tolerance)
    return passed,dict(mse_gain=mse_gain,output_error_change=error_change,tolerance=tolerance,
                       reason='accepted' if passed else ('mse_not_improved' if mse_gain<=0 else 'output_guard'))


def noise_tolerance(repeats):
    """Maximum paired repeat discrepancy, frozen before candidate evaluation."""
    if len(repeats)<2 or not repeats[0]:raise ValueError('need at least two nonempty repeats')
    base=repeats[0]
    if any(r.keys()!=base.keys() for r in repeats):raise ValueError('unpaired noise observations')
    values=[abs(r[k]-base[k]) for r in repeats[1:] for k in base]
    if any(not math.isfinite(v) for v in values):raise ValueError('nonfinite repeat')
    return max(values)


class CandidateSearch:
    """Two exploration states, immutable best archive, deduplicated proposals."""
    def __init__(self, sequential, statistics, *, mode='A',seed=0):
        if mode not in {'A','B','C'}:raise ValueError('unknown ablation')
        self.mode=mode;self.rng=random.Random(seed)
        self.best=copy.deepcopy(sequential)
        self.states=[copy.deepcopy(sequential)]
        if mode!='A':
            dependent=copy.deepcopy(sequential)
            for (layer,head),stats in statistics.items():
                dependent[layer]['heads'][str(head)]['groups']=dependency_groups(stats['energy'],stats['correlation'])
            self.states.append(dependent)
        self.seen={fingerprint(sequential)}
        self.stalled=0

    def propose(self,count):
        if count<1:raise ValueError('positive candidate budget required')
        proposals=[]
        for attempt in range(count*100):
            if len(proposals)==count:break
            state=self.states[attempt%len(self.states)]
            candidate=copy.deepcopy(state)
            # Include the independent initializer before perturbing it.
            if fingerprint(candidate) in self.seen:
                swaps=4 if self.mode!='A' and self.stalled>=2 else 1
                for layer in candidate:
                    for head in layer['heads'].values():
                        for _ in range(swaps):head['groups']=swap(head['groups'],self.rng)
            key=fingerprint(candidate)
            if key not in self.seen:self.seen.add(key);proposals.append(candidate)
        if len(proposals)!=count:raise RuntimeError('candidate space exhausted within proposal budget')
        return proposals

    def update(self,accepted_partition=None):
        if accepted_partition is None:self.stalled+=1;return
        self.best=copy.deepcopy(accepted_partition)
        self.states[0]=copy.deepcopy(accepted_partition)
        self.stalled=0
