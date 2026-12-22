"""Equation (3) with true full-dimensional cell means, not subspace centroids."""
import math
import torch
from .runtime import NativeEvaluator
from .teacher import build_teacher


def centroid_loss(keys, teacher, labels):
    x = keys.float()
    if x.ndim != 2 or teacher.shape != x.shape or labels.shape != (len(x),):
        raise ValueError('invalid objective geometry')
    if not torch.isfinite(x).all() or not torch.isfinite(teacher).all():
        raise ValueError('nonfinite objective input')
    if labels.dtype != torch.long or (labels < 0).any():
        raise ValueError('invalid cell labels')
    _, inverse = torch.unique(labels, return_inverse=True)
    counts = torch.bincount(inverse)
    means = torch.zeros((len(counts), x.shape[1]), device=x.device).index_add_(0, inverse, x)
    means /= counts[:, None]
    loss = (teacher.float()-means[inverse]).square().sum(1).mean()
    scale = (x-x.mean(0)).square().sum(1).mean()
    return dict(paper_mse=float(loss), normalized_mse=float(loss/scale.clamp_min(1e-12)))


class MSEEvaluator(NativeEvaluator):
    """Reuse fixed teachers across variants of one layer; regenerate deterministically across passes."""
    def __init__(self, config, *, seed=0, teacher_iterations=10, diagnostics=True):
        super().__init__(config)
        self.seed, self.teacher_iterations = seed, teacher_iterations
        self.teachers = None
        self.diagnostics = diagnostics

    def finish_layer(self):
        self.teachers = None
        self.last_index = None

    def build(self, keys, spec):
        index = super().build(keys, spec)
        self.last_index = index
        return index

    def evaluate(self, keys, queries, positions, spec):
        if self.diagnostics:
            rows = super().evaluate(keys, queries, positions, spec)
            index = self.last_index
        else:
            index = self.build(keys,spec)
            rows = [dict(head=h) for h in range(keys.shape[2])]
        middle = keys[0,self.config.prefix:-self.config.suffix]
        clusters = math.prod(index['k_values'])
        if self.teachers is None:
            self.teachers = [build_teacher(middle[:,h], clusters, seed=self.seed+h,
                iterations=self.teacher_iterations) for h in range(middle.shape[1])]
        if any(meta['teacher_clusters'] != clusters for _,meta in self.teachers):
            raise ValueError('candidate changed K/teacher geometry')
        for row in rows:
            h = row['head']
            ids = index['ids'][h].long()
            if not torch.equal(ids.sort().values, torch.arange(len(middle),device=ids.device)):
                raise ValueError('native token IDs are not a permutation')
            labels = torch.empty(len(middle),device=keys.device,dtype=torch.long)
            labels[ids] = torch.repeat_interleave(torch.arange(index['sizes'].shape[1],device=keys.device),index['sizes'][h].long())
            teacher, metadata = self.teachers[h]
            row.update(centroid_loss(middle[:,h],teacher,labels), **metadata)
        return rows
