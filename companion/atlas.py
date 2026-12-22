"""Frozen granule morphology transfer. No fitting or patient identifiers."""
import argparse
from pathlib import Path
import numpy as np


def assign(x, params, chunk=16384):
    """Return source cluster, displayed class and winning source-cluster vote share."""
    if chunk < 1:
        raise ValueError('Positive chunk size required')
    with np.load(params, allow_pickle=False) as p:
        centers, prec, labels = (p[k] for k in ('centers', 'precisions', 'labels'))
        med, mean, scale = (p[k] for k in ('median', 'mean', 'scale'))
    if (centers.shape != (18, 8) or prec.shape != (18, 8, 8) or
            labels.shape != (18,) or labels.dtype.kind not in 'iu' or
            not np.array_equal(np.sort(labels), np.repeat(np.arange(6), 3)) or
            any(a.shape != (8,) for a in (mean, med, scale)) or
            not all(np.isfinite(a).all() for a in (centers, prec, mean, med, scale))):
        raise ValueError('Expected 18 finite prototypes, six source labels and eight features')
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(mean) or not np.all(scale > 0):
        raise ValueError('Expected N rows in the eight-feature atlas order')
    source = np.empty(len(x), dtype=np.uint8)
    support = np.empty(len(x), dtype=np.float64)
    for i in range(0, len(x), chunk):
        u = x[i:i + chunk]
        normalized = (np.where(np.isfinite(u), u, med) - mean) / scale
        delta = normalized[:, None, :] - centers
        d2 = np.einsum('nki,kij,nkj->nk', delta, prec, delta)
        nearest = np.argsort(d2, kind='stable', axis=1)[:, :5]
        dist = np.sqrt(np.maximum(0, np.take_along_axis(d2, nearest, axis=1)))
        weights = 1.0 / (dist + 1e-8)
        votes = (np.eye(6)[labels[nearest]] * weights[:, :, None]).sum(axis=1)
        source[i:i + len(u)] = votes.argmax(axis=1)
        support[i:i + len(u)] = votes.max(axis=1) / weights.sum(axis=1)
    return source, np.array([2, 1, 1, 3, 4, 5], dtype=np.uint8)[source], support


def verify(path, params):
    with np.load(path, allow_pickle=False) as data, np.load(params, allow_pickle=False) as p:
        values = np.column_stack([data[k] for k in p['features']])
        source, cls, support = assign(values, params)
        np.testing.assert_array_equal(source, data['source_cluster'])
        np.testing.assert_array_equal(cls, data['display_class'])
        np.testing.assert_allclose(support, data['prototype_vote_share'], atol=1e-7)
        return np.bincount(cls, minlength=6)[1:]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('table', type=Path)
    parser.add_argument('--parameters', required=True, type=Path,
                        help='Path to the separately supplied atlas_parameters.npz')
    args = parser.parse_args()
    print('Verified C1-C5:', verify(args.table, args.parameters))
