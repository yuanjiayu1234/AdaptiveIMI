"""Predeclared candidate families and document-level comparison statistics."""
import copy
import random
from collections import defaultdict
import torch
from .metrics import candidate_partitions

FAMILIES = ('random_local', 'variance', 'frequency', 'dependency')


def pair_statistics(keys, prefix=4, suffix=64):
    result={}
    for head in range(keys.shape[2]):
        x=keys[0,prefix:-suffix,head].float()
        half=x.shape[-1]//2
        energy=x[:,:half].square()+x[:,half:].square()
        centered=energy-energy.mean(0)
        covariance=centered.T@centered/max(len(x),1)
        scale=covariance.diag().clamp_min(1e-20).sqrt()
        correlation=(covariance/(scale[:,None]*scale[None,:])).clamp(-1,1).abs()
        correlation.fill_diagonal_(0)
        variance=x.var(0,unbiased=False)
        result[head]=dict(energy=(variance[:half]+variance[half:]).cpu(),correlation=correlation.cpu())
    return result


def dependency_groups(energy, correlation):
    """Capacity-constrained greedy affinity initializer, not an optimal solver."""
    count=len(energy)
    if count%8:raise ValueError('eight equal groups required')
    width=count//8
    energy=torch.as_tensor(energy,dtype=torch.float64).tolist()
    affinity=torch.as_tensor(correlation,dtype=torch.float64).tolist()
    remaining=set(range(count))
    seeds=[max(range(count),key=lambda p:energy[p])]
    remaining.remove(seeds[0])
    while len(seeds)<8:
        selected=min(remaining,key=lambda p:(max(affinity[p][s] for s in seeds),-energy[p],p))
        seeds.append(selected);remaining.remove(selected)
    groups=[[p] for p in seeds]
    target=sum(energy)/8+1e-12
    while remaining:
        choices=[]
        for p in sorted(remaining):
            for g,group in enumerate(groups):
                if len(group)==width:continue
                gain=sum(affinity[p][j] for j in group)/len(group)-.1*(sum(energy[j] for j in group)+energy[p])/target
                choices.append((gain,-p,-g))
        _,negative_pair,negative_group=max(choices)
        pair,group=-negative_pair,-negative_group
        groups[group].append(pair);remaining.remove(pair)
    return [sorted(group) for group in groups]


def swap(groups, rng, nearby=False):
    groups=copy.deepcopy(groups)
    if nearby:
        owners={p:g for g,group in enumerate(groups) for p in group}
        choices=[(p,q) for p in owners for q in range(p+1,min(len(owners),p+5)) if owners[p]!=owners[q]]
        if not choices:raise ValueError('no legal local frequency swap')
        p,q=rng.choice(choices);a,b=owners[p],owners[q]
    else:
        a,b=rng.sample(range(8),2);p=rng.choice(groups[a]);q=rng.choice(groups[b])
    groups[a]=sorted(q if x==p else x for x in groups[a])
    groups[b]=sorted(p if x==q else x for x in groups[b])
    return groups


def make_candidates(baseline, statistics, count=4, seed=0):
    if count<1:raise ValueError('positive candidate budget required')
    energies={scope:torch.as_tensor(value['energy']).tolist() for scope,value in statistics.items()}
    initializers={scope:dependency_groups(value['energy'],value['correlation']) for scope,value in statistics.items()}
    result={}
    for family in FAMILIES:
        for candidate in range(count):
            layers=copy.deepcopy(baseline)
            rng=random.Random(f'{seed}:{family}:{candidate}')
            if family=='dependency':
                for (layer,head),stats in statistics.items():
                    layers[layer]['heads'][str(head)]['groups']=copy.deepcopy(initializers[(layer,head)])
            swaps=0 if family=='dependency' and candidate==0 else 2**candidate
            for step in range(swaps):
                if family=='variance':
                    layers=candidate_partitions(layers,energies,1,rng.randrange(2**31))[0]
                else:
                    for spec in layers:
                        for head in spec['heads'].values():
                            head['groups']=swap(head['groups'],rng,nearby=family=='frequency')
            result[f'{family}/{candidate}']=layers
    return result


def paired_document_summary(rows, variant, metric='coverage', baseline='sequential', draws=5000, seed=0, confidence=.95):
    if not 0<confidence<1:raise ValueError('confidence must lie in (0,1)')
    by_variant=defaultdict(dict)
    for row in rows:
        if row['variant'] in {baseline,variant}:
            key=(row['document_id'],row['length'],row['layer'],row['head'])
            if key in by_variant[row['variant']]:raise ValueError('duplicate document/scope observation')
            by_variant[row['variant']][key]=row[metric]
    reference,candidate=by_variant[baseline],by_variant[variant]
    if not reference or reference.keys()!=candidate.keys():raise ValueError('unpaired document/scope observations')
    docs=defaultdict(list)
    for key,value in reference.items():docs[key[0]].append(candidate[key]-value)
    deltas=torch.tensor([sum(v)/len(v) for _,v in sorted(docs.items())],dtype=torch.float64)
    if len(deltas)<2:
        return dict(documents=len(deltas),gain=float(deltas.mean()),confidence_interval=[None,None],confidence=confidence,
                    improved_documents=int((deltas>0).sum()),worse_documents=int((deltas<0).sum()),note='insufficient independent documents for interval')
    generator=torch.Generator().manual_seed(seed)
    indices=torch.randint(len(deltas),(draws,len(deltas)),generator=generator)
    means=deltas[indices].mean(1)
    alpha=(1-confidence)/2
    intervals=torch.quantile(means,torch.tensor([alpha,1-alpha],dtype=torch.float64)).tolist()
    return dict(documents=len(deltas),gain=float(deltas.mean()),confidence_interval=intervals,confidence=confidence,
                improved_documents=int((deltas>0).sum()),worse_documents=int((deltas<0).sum()))
