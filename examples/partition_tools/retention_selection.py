"""Paired development-set fallback; does not certify task quality."""
import copy
import math
from examples.partition_train import measurements


def validation_fallback(base, candidate, rows, metric):
    baseline = measurements(rows, 'sequential', metric)
    trained = measurements(rows, 'trained', metric)
    if not baseline or baseline.keys() != trained.keys():
        raise ValueError('unpaired validation heads')
    final = copy.deepcopy(base)
    decisions = []
    for (layer, head), reference in baseline.items():
        values = trained[layer, head]
        if values.keys() != reference.keys():
            raise ValueError('unpaired validation documents/lengths')
        gains = {}
        for key, value in reference.items():
            if not math.isfinite(value) or not math.isfinite(values[key]):
                raise ValueError('nonfinite validation loss')
            gains.setdefault(key[1], []).append(value-values[key])
        gains = {length: sum(v)/len(v) for length, v in gains.items()}
        accepted = min(gains.values()) >= 0 and sum(gains.values()) > 0
        if accepted:
            final[layer]['heads'][str(head)] = copy.deepcopy(candidate[layer]['heads'][str(head)])
        decisions.append(dict(layer=layer,head=head,accepted=accepted,gain_by_length=gains,
                              reason='retained' if accepted else 'no gain or length regression'))
    return final, decisions
