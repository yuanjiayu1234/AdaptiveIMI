"""Offline full-dimensional Lloyd teacher; bounded GPU distance workspace."""
import torch


@torch.inference_mode()
def build_teacher(keys, clusters, *, seed=0, iterations=10, chunk_size=1024):
    if keys.ndim != 2 or not 1 <= clusters <= len(keys) or iterations < 1 or chunk_size < 1:
        raise ValueError('invalid teacher geometry or iteration budget')
    x = keys.float()
    if not torch.isfinite(x).all():
        raise ValueError('nonfinite teacher keys')
    generator = torch.Generator(device='cpu').manual_seed(seed)
    centers = x[torch.randperm(len(x), generator=generator)[:clusters].to(x.device)].clone()
    history = []
    for _ in range(iterations):
        labels = torch.cat([torch.cdist(block, centers).argmin(1) for block in x.split(chunk_size)])
        sums = torch.zeros_like(centers).index_add_(0, labels, x)
        counts = torch.bincount(labels, minlength=clusters)
        centers = torch.where(counts[:, None] > 0, sums / counts.clamp_min(1)[:, None], centers)
        history.append(float((x-centers[labels]).square().sum(1).mean()))
    # Reassign against the final centers; empty centers retain their previous value.
    labels = torch.cat([torch.cdist(block, centers).argmin(1) for block in x.split(chunk_size)])
    return centers[labels], dict(teacher_clusters=clusters, teacher_seed=seed,
        teacher_iterations=iterations, teacher_inertia=history,
        teacher_final_inertia=float((x-centers[labels]).square().sum(1).mean()))
