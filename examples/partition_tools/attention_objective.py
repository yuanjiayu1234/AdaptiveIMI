"""Offline decode attention retention objective with a fixed KMeans reference."""
import math
import torch
from .runtime import NativeEvaluator
from .reference_attention import full_kmeans
from adaptive_imi.index.partition import build_sequential_rope_partition


def retained_mass(scores, middle_mask, prefix, end):
    """Full causal softmax mass; static and generated KV remain visible."""
    probabilities = scores.float().softmax(-1)
    middle = probabilities[..., prefix:end]
    selected = (middle * middle_mask[:, None, :]).sum(-1)
    total = middle.sum(-1)
    return 1 - total + selected, selected / total.clamp_min(1e-12)


class AttentionRetentionEvaluator(NativeEvaluator):
    def __init__(self, config, *, seed=0):
        super().__init__(config)
        self.seed = seed
        self.reference = None

    def finish_layer(self):
        self.reference = None

    @staticmethod
    def labels(index):
        labels = torch.empty_like(index['ids'], dtype=torch.long)
        for h in range(len(labels)):
            labels[h, index['ids'][h].long()] = torch.repeat_interleave(
                torch.arange(index['sizes'].shape[1], device=labels.device), index['sizes'][h].long())
        return labels

    def masks(self, queries, index, labels):
        heads = len(labels)
        masks = []
        for query in queries[0]:
            chosen = self.select(query.reshape(heads, -1, query.shape[-1]), index)
            keep = torch.zeros_like(index['sizes'], dtype=torch.bool).scatter_(1, chosen, True)
            keep[:, -1] = False
            masks.append(keep.gather(1, labels))
        return torch.stack(masks)

    def evaluate_output(self, keys, values, queries, positions, spec, prompt_length):
        cfg = self.config
        heads = keys.shape[2]
        groups = queries.shape[2] // heads
        end = prompt_length - cfg.suffix
        if self.reference is None:
            baseline = self.build(keys[:, :prompt_length], build_sequential_rope_partition(
                kv_heads=heads, head_dim=keys.shape[-1]))
            built = [full_kmeans(keys[0, cfg.prefix:end, h], int(baseline['counts'][h]),
                                 self.seed + h, cfg.kmeans_iters) for h in range(heads)]
            width = max(len(counts) for _, counts, _ in built) + 1
            sizes = torch.zeros((heads, width), device=keys.device, dtype=torch.int32)
            centers = torch.zeros((heads, width, keys.shape[-1]), device=keys.device,
                                  dtype=baseline['centroids'].dtype)
            for h, (_, counts, center) in enumerate(built):
                sizes[h, :len(counts)] = counts
                centers[h, :len(counts)] = center
            reference = dict(sizes=sizes, centroids=centers, mask=sizes == 0, tokens=end-cfg.prefix)
            self.reference = (reference, torch.stack([item[0] for item in built]))
        index = self.build(keys[:, :prompt_length], spec)
        masks = self.masks(queries, index, self.labels(index))
        reference_masks = self.masks(queries, *self.reference)
        rows = []
        for h in range(heads):
            q = queries[0, :, h*groups:(h+1)*groups].float()
            k = keys[0, :, h].float()
            scores = torch.einsum('qgd,td->qgt', q, k) / math.sqrt(k.shape[-1])
            scores.masked_fill_(torch.arange(len(k), device=k.device)[None, None, :] >
                                positions[:, None, None], float('-inf'))
            mass, conditional = retained_mass(scores, masks[:, h], cfg.prefix, end)
            reference_mass, _ = retained_mass(scores, reference_masks[:, h], cfg.prefix, end)
            # Raw loss remains sensitive to gains above KMeans; reference is diagnostic,
            # not a clipped target or a claim of a mathematical upper bound.
            rows.append(dict(head=h, attention_loss=float((1-mass).clamp_min(0).mean()),
                attention_retained=float(mass.mean()), middle_retained=float(conditional.mean()),
                kmeans_retained=float(reference_mass.mean()),
                kmeans_gap=float((reference_mass-mass).mean()),
                attention_retained_per_query=mass.mean(1).cpu().tolist(),
                selected_tokens=float(masks[:, h].sum(-1).float().mean())))
        return rows
