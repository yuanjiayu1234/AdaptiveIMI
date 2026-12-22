"""Pure metric and artifact contracts shared by evaluation and search."""
import copy
import math
import random
import torch
from adaptive_imi.index.partition import validate_partition_spec


def convert_partition(payload, layers, heads, dim):
    if isinstance(payload, dict) and 'layer_groups' in payload:
        result = [None] * layers
        for item in payload['layer_groups']:
            for layer in range(int(item['layer_start']), int(item['layer_end'])):
                if layer < 0 or layer >= layers or result[layer] is not None:
                    raise ValueError('overlapping or out-of-range layer group')
                result[layer] = copy.deepcopy(item)
    else:
        result = copy.deepcopy(payload.get('layers') if isinstance(payload, dict) else payload)
    if not isinstance(result, list) or len(result) != layers or any(x is None for x in result):
        raise ValueError('partition must cover every model layer')
    for item in result:
        item.pop('k_values', None)
        item.pop('K', None)
        validate_partition_spec(item, kv_heads=heads, head_dim=dim)
    return result


def coverage(scores, selected, prefix=4, suffix=64, recall_k=100):
    """scores [query_heads, all_keys], selected bool over indexed middle.

    Caller masks future keys to -inf. Normalize each query head separately.
    Conditional coverage excludes ALL suffix keys, not just future keys.
    """
    end = scores.shape[-1] - suffix
    if prefix < 0 or suffix < 1 or end <= prefix or selected.shape != (end-prefix,):
        raise ValueError('invalid static/indexed geometry')
    if selected.dtype != torch.bool or recall_k < 1:
        raise ValueError('boolean selection and positive recall_k required')
    if not torch.isfinite(scores[:, :end]).all() or torch.isnan(scores).any() or torch.isposinf(scores).any():
        raise ValueError('attention scores contain invalid nonfinite values')
    conditional = scores[:, :end].softmax(-1)
    full = scores.softmax(-1)
    keep = torch.ones(scores.shape[-1], dtype=torch.bool, device=scores.device)
    keep[prefix:end] = selected
    k = min(recall_k, end-prefix)
    truth = scores[:, prefix:end].topk(k, dim=-1).indices
    oracle = conditional[:, :prefix].sum(-1) + conditional[:, prefix:end].topk(int(selected.sum()), dim=-1).values.sum(-1)
    return dict(coverage=float(conditional[:, keep[:end]].sum(-1).mean()),
                full_coverage=float(full[:, keep].sum(-1).mean()),
                candidate_recall=float(selected[truth].float().mean()),
                grouped_query_recall=float(selected[scores[:,prefix:end].sum(0).topk(k).indices].float().mean()),
                oracle_at_selected_count=float(oracle.mean()), selected_tokens=int(selected.sum()))


def candidate_partitions(current, energies, count, seed):
    """Guided pair swaps: prioritize high-energy pairs and uneven group energy.

    Energy is a proposal heuristic only; acceptance uses native retrieval mass.
    Each candidate can improve different heads independently.
    """
    rng = random.Random(seed)
    candidates = []
    for _ in range(count):
        proposal = copy.deepcopy(current)
        for layer, spec in enumerate(proposal):
            for head, item in spec['heads'].items():
                groups = item['groups']
                energy = energies.get((layer, int(head)), [1.0] * sum(map(len, groups)))
                totals = [sum(energy[p] for p in g) for g in groups]
                a = rng.choices(range(8), weights=[v + 1e-8 for v in totals])[0]
                other = [g for g in range(8) if g != a]
                b = rng.choices(other, weights=[1/(totals[g]+1e-8) for g in other])[0]
                p = rng.choices(groups[a], weights=[energy[x]+1e-8 for x in groups[a]])[0]
                q = rng.choice(groups[b])
                groups[a] = sorted(q if x == p else x for x in groups[a])
                groups[b] = sorted(p if x == q else x for x in groups[b])
        candidates.append(proposal)
    return candidates


def paired_accept(candidate, baseline, minimum_gain):
    """Prompt-level paired uncertainty, never treat heads/queries as IID samples."""
    if candidate.keys() != baseline.keys() or not candidate:
        raise ValueError('paired measurements require identical prompt/length keys')
    by_prompt = {}
    for (prompt, length), value in candidate.items():
        by_prompt.setdefault(prompt, []).append(value-baseline[(prompt, length)])
    delta = torch.tensor([sum(v)/len(v) for v in by_prompt.values()], dtype=torch.float64)
    mean = float(delta.mean())
    se = float(delta.std(unbiased=True)/math.sqrt(len(delta))) if len(delta)>1 else float('inf')
    return mean > minimum_gain + 1.96*se, dict(gain=mean, standard_error=se if math.isfinite(se) else None, prompts=len(delta))
