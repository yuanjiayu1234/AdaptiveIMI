"""Paired source-cluster bootstrap and explicit noninferiority decisions."""
import math
import random


def paired_interval(groups,*,draws=10000,seed=20261118):
    if len(groups)<2 or draws<1000:raise ValueError('need >=2 independent groups and >=1000 draws')
    values=list(groups.values())
    if any(not v or any(not math.isfinite(x) for x in v) for v in values):raise ValueError('finite nonempty paired groups required')
    rng=random.Random(seed);means=[]
    for _ in range(draws):
        selected=[rng.choice(values) for _ in values]
        means.append(sum(map(sum,selected))/sum(map(len,selected)))
    means.sort()
    low=means[int(.025*draws)];high=means[min(draws-1,int(.975*draws))]
    degenerate=all(x==values[0][0] for group in values for x in group)
    return dict(degenerate=degenerate,estimate=sum(map(sum,values))/sum(map(len,values)),lower=low,upper=high,
                confidence=.95,groups=len(values),questions=sum(map(len,values)),
                noninferior=(low>-.5 and not degenerate),improved=(low>0 and not degenerate),
                note='single predeclared contrast; not simultaneous or optional-stopping valid')
