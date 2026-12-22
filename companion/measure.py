"""Reproduce the released densities or measure a user-supplied tissue mask."""
from pathlib import Path
import argparse
import zipfile
import numpy as np
import tifffile as tf
if __package__:
    from .tiles import tiles, tile_input
    from .grids import read_grid
else:
    from tiles import tiles, tile_input
    from grids import read_grid


def summarize(n, area_px):
    area = area_px.astype(float) * .0001
    use = area >= 5
    if not use.any():
        raise ValueError('No cell with at least 5 square micrometres of valid area')
    return dict(retained=int(n.sum()), area_um2=area.sum(), density=n.sum()/area.sum(),
                local_p95=np.percentile(n[use] / area[use], 95))


def from_labels(data, case, layer, mask, step):
    """Mask True = valid tissue. Step 1 or 8: 10 or 80 nm, anchored at the image origin."""
    layout = list(tiles(data, case))
    w, h = (max(box[j] for box, _ in layout) for j in (2, 3))
    if step not in (1, 8) or mask.shape != ((h+step-1)//step, (w+step-1)//step):
        raise ValueError('Expected a registered two-dimensional mask at the specified step')
    # Merge partial areas and coordinate sums by global ID BEFORE testing the centroid.
    totals = np.zeros((3, 1), dtype=np.int64)
    for (x0, y0, _, _), files in layout:
        image = tf.imread(tile_input(files[layer]))
        y, x = np.nonzero(image)
        ids = image[y, x]
        if not len(ids):
            continue
        size = int(ids.max())+1
        if size > totals.shape[1]:
            totals = np.pad(totals, ((0, 0), (0, size-totals.shape[1])))
        for i, weights in enumerate((None, x+x0, y+y0)):
            totals[i, :size] += np.bincount(ids, weights=weights).astype('int64')
        del image, x, y, ids
    size, sx, sy = totals[:, totals[0] > 0]
    x, y = sx//size, sy//size
    valid = mask[y//step, x//step] != 0
    n = np.zeros(((h+999)//1000, (w+999)//1000), 'int64')
    np.add.at(n, (y[valid]//1000, x[valid]//1000), 1)
    area = np.zeros_like(n)
    for j, i in np.ndindex(n.shape):
        ix, wx = np.unique(np.arange(i*1000, min((i+1)*1000, w))//step, return_counts=True)
        iy, wy = np.unique(np.arange(j*1000, min((j+1)*1000, h))//step, return_counts=True)
        area[j, i] = wy @ (mask[np.ix_(iy, ix)] != 0) @ wx
    return n, area


def grid_summaries(archive):
    """Yield one set of measurements per specimen and density layer."""
    with zipfile.ZipFile(archive) as z:
        cases = sorted(Path(p).stem for p in z.namelist()
                       if p.startswith('Spatial_grids/') and p.endswith('.npz'))
        if not cases or len(set(cases)) != len(cases):
            raise ValueError('Missing or duplicated specimen grids')
        for case in cases:
            grid = read_grid(z, case)
            for layer in ('SG', 'Mito'):
                yield case, layer, summarize(grid[layer.lower() + '_count'], grid['area_px'])

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--case')
    p.add_argument('--layer', choices=['SG', 'Mito'])
    p.add_argument('--mask', type=Path)
    p.add_argument('--step', type=int, choices=[1, 8], default=1)
    args = p.parse_args()
    if args.mask:
        if not args.case or not args.layer:
            p.error('--mask requires --case and --layer')
        print(summarize(*from_labels(args.data, args.case, args.layer, tf.imread(args.mask), args.step)))
    else:
        for c, layer, values in grid_summaries(args.data/'02_Quantitative.zip'):
            print(c, layer, values)
