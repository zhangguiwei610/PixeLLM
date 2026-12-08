"""Sample selection of the gFID protocol: per class, n of the K samples drawn by PixeLLM-AR are kept.
  1. pairwise agreement of the K samples = share of the 256 codes that are equal
  2. groups = connected components of agreement >= thr
  3. representative of a group = its medoid (largest summed agreement with the other members)
  4. groups ordered by size (largest first, ties by first member); the first n representatives are kept. A class with
     fewer than n groups is filled with further members of the largest groups.
Only the generated codes are used."""
import numpy as np


def select_class(samples, n=50, thr=0.5):
    """samples (K, 4, 64) of one class -> (indices of the n kept samples, number of groups)"""
    k = len(samples)
    g = samples.reshape(k, -1)
    match = (g[:, None, :] == g[None, :, :]).mean(-1)
    parent = list(range(k))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in zip(*np.nonzero(np.triu(match >= thr, 1))):
        parent[find(i)] = find(j)
    groups = {}
    for i in range(k):
        groups.setdefault(find(i), []).append(i)
    groups = sorted(groups.values(), key=lambda m: (-len(m), m[0]))
    ranked = []
    for m in groups:
        m = np.array(m)
        score = match[np.ix_(m, m)].sum(1)
        ranked.append(list(m[np.argsort(-score, kind='stable')]))
    order = [m[0] for m in ranked][:n]
    depth = 1
    while len(order) < n:
        extra = [m[depth] for m in ranked if len(m) > depth]
        assert extra, 'not enough samples'
        order += extra[:n - len(order)]
        depth += 1
    return np.array(order), len(groups)


def select(samples, per_class_in, n=50, thr=0.5, num_classes=1000):
    """samples (num_classes * per_class_in, 4, 64), class-major -> (num_classes * n, 4, 64) class-major + stats"""
    out = np.zeros((num_classes * n,) + samples.shape[1:], samples.dtype)
    n_groups = []
    for c in range(num_classes):
        block = samples[c * per_class_in:(c + 1) * per_class_in]
        order, groups = select_class(block, n, thr)
        out[c * n:(c + 1) * n] = block[order]
        n_groups.append(groups)
    n_groups = np.array(n_groups)
    stats = {'groups_per_class_mean': float(n_groups.mean()), 'groups_per_class_min': int(n_groups.min()),
             'classes_with_fewer_groups_than_n': int((n_groups < n).sum()),
             'filled_rows': int(np.maximum(n - n_groups, 0).sum())}
    return out, stats
