"""gFID: Inception-v3 pool features (torch-fidelity 'inception-v3-compat', the TF-FID network) of uint8 images and the
Frechet distance to the reference statistics (assets/jit_in256_stats.npz: ImageNet 256x256 statistics released with JiT)."""
from pathlib import Path

import numpy as np
import torch

REF_STATS = Path(__file__).resolve().parent.parent / 'assets' / 'jit_in256_stats.npz'
REF_STATS_SHA256 = '412046720c0d496dc6d72a30eac3e22b9ef6ddac3501cce7f996674ad227ba4c'


def feature_extractor(weights=None, device='cuda'):
    """weights: local path of weights-inception-2015-12-05-6726825d.pth (None: torch-fidelity downloads it)"""
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
    kwargs = {'feature_extractor_weights_path': str(weights)} if weights else {}
    return FeatureExtractorInceptionV3('inception-v3-compat', ['2048'], **kwargs).to(device).eval()


def to_uint8(images):
    """[-1, 1] float images -> uint8 (N, 3, H, W)"""
    return ((images.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def fid(features, ref=REF_STATS):
    """features (N, 2048) -> (FID, statistics of the features)"""
    from torch_fidelity.metric_fid import fid_features_to_statistics, fid_statistics_to_metric
    if Path(ref) == REF_STATS:
        assert sha256(ref) == REF_STATS_SHA256, 'unexpected reference statistics file'
    ref = dict(np.load(ref))
    stats = fid_features_to_statistics(torch.from_numpy(features.astype(np.float32)))
    stats = {k: v.astype(ref[k].dtype) for k, v in stats.items()}
    return float(fid_statistics_to_metric(stats, ref, False)['frechet_inception_distance']), stats
