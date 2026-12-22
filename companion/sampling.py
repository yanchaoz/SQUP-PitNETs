"""Independent grid resampling, using public study IDs for reproducible streams."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
if __package__:
    from .grids import read_grid
else:
    from grids import read_grid


def stream(seed, *parts):
    b = '|'.join(map(str, parts)).encode()
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), 'little')
    return np.random.default_rng((h + seed) % (2**32-1))


def windows(counts, area_px, k, shape):
    """Lattice offsets; within one offset all k by k blocks are disjoint."""
    groups = []
    h, w = shape
    for i in range(k):
        for j in range(k):
            ny, nx = (h-i)//k, (w-j)//k
            if min(ny, nx) <= 0:
                continue
            def block_sum(x):
                part = x[i:i+ny*k, j:j+nx*k]
                return part.reshape(ny, k, nx, k, *x.shape[2:]).sum(axis=(1, 3))
            area = block_sum(area_px)
            use = area >= k*k*500000
            if np.any(use):
                groups.append((block_sum(counts)[use], area[use]*.0001))
    return groups


def draw(groups, m, rng, repeats):
    eligible = [(c, a) for c, a in groups if len(a) >= m]
    if not eligible:
        return None
    counts, areas = [], []
    for _ in range(repeats):
        c, a = eligible[rng.integers(len(eligible))]
        ix = rng.choice(len(a), m, replace=False)
        counts.append(c[ix].sum(axis=0))
        areas.append(a[ix].sum())
    return np.asarray(counts), np.asarray(areas)


def analyze(data, repeats=1000):
    if repeats <= 0:
        raise ValueError('Positive repeats required')
    cases = list(csv.DictReader((Path(data)/'specimens.csv').read_text('utf-8-sig').splitlines()))
    reference, = [r['specimen_id'] for r in cases if r['specimen_role'] != 'PitNET']
    estimates, errors, required, secondary = {}, {}, [], {20: [], 50: []}
    if len(cases) != len({r['specimen_id'] for r in cases}):
        raise ValueError('Duplicate specimen in specimens.csv')
    with zipfile.ZipFile(Path(data)/'02_Quantitative.zip') as z:
        normal = read_grid(z, reference)['class_count'].sum((0, 1))
        if not normal.sum():
            raise ValueError('Empty reference composition')
        normal = normal / normal.sum()
        for r in cases:
            case = r['specimen_id']
            grid = read_grid(z, case)
            area = grid['area_px']
            for org in ['SG', 'Mito']:
                count = grid[org.lower() + '_count']
                if not count.sum() or not area.sum():
                    raise ValueError(f'Undefined relative error for {case} {org}')
                full = count.sum() / (area.sum()*.0001)
                groups = windows(count, area, 2, area.shape)
                rng = stream(20260829, case, org, 20, 'random')
                for m in (1, 3, 5, 10, 20, 50, 100):
                    sample = draw(groups, m, rng, repeats)
                    if sample is not None:
                        n, a = sample
                        error = 100*np.abs(n/a-full)/full
                        estimates.setdefault((org, m), []).append(np.median(error))
            if case == reference:
                continue
            count = grid['class_count'].astype('int64')
            shape = int(r['height_px'])//1000, int(r['width_px'])//1000
            if not count.sum():
                raise ValueError(f'Empty composition for {case}')
            f = count.sum((0, 1)) / count.sum()
            enriched = np.flatnonzero(f > normal)
            order = enriched[np.argsort(-f[enriched])]
            success = []
            for side in [20, 50]:
                groups = windows(count, area, side//10, shape)
                for m in ((1,) if side == 20 else (1, 2, 4, 8, 16, 32, 64)):
                    parts = (case, m, '20um_composition') if side == 20 else (case, side, m, 'composition')
                    sample = draw(groups, m, stream(20261009, *parts), repeats)
                    if sample is None:
                        continue
                    n, a = sample
                    total = n.sum(axis=1)
                    frac = n / np.maximum(1, total[:, None])
                    tvd = .5*np.abs(frac-f).sum(axis=1)
                    if side == 50:
                        if (total > 0).any():
                            errors.setdefault(m, []).append(np.median(tvd[total > 0]))
                        success.append((m, np.mean((tvd <= .05) & (total > 0)) >= .90))
                    if m == 1 and len(order) > 1:
                        k = order[1]
                        secondary[side].append([np.mean(frac[:, k] <= normal[k]), np.mean(n[:, k] == 0)])
            sustained = [m for i, (m, _) in enumerate(success) if all(v for _, v in success[i:])]
            if sustained:
                required.append(sustained[0]*2500)
    return {
        'repeats': repeats,
        'fig4D': [{'layer': org, 'm': m, 'n': len(v), 'error_percent_q25_median_q75':
                   np.percentile(v, [25, 50, 75]).tolist()} for (org, m), v in estimates.items()],
        'fig5D': [{'m': m, 'n': len(v), 'tvd_median': float(np.median(v)),
                   'tvd_q25_q75': np.percentile(v, [25, 75]).tolist(),
                   'median_at_most_005': int(np.sum(np.array(v) <= .05))} for m, v in errors.items()],
        'fig5E': {'n_reaching_criterion': len(required),
                  'coverage_histogram_um2': {str(a): required.count(a) for a in sorted(set(required))},
                  'median_required_um2': float(np.median(required)) if required else None},
        'fig5F': [{'side_um': side, 'n': len(v), 'median_under_call_absent_percent':
                   (100*np.median(v, axis=0)).tolist() if v else None} for side, v in secondary.items()]}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=1000)
    args = p.parse_args()
    print(json.dumps(analyze(args.data, args.repeats), indent=2, allow_nan=False))
