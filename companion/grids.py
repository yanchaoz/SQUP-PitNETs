"""Read the co-registered 10-micrometre measurements in the data archive."""
import io
import numpy as np


def read_grid(archive, case):
    with np.load(io.BytesIO(archive.read(f'Spatial_grids/{case}.npz')), allow_pickle=False) as source:
        grid = {key: source[key] for key in ('area_px', 'sg_count', 'mito_count', 'class_count')}
    area = grid['area_px']
    if any(a.dtype.kind not in 'iu' or np.any(a < 0) for a in grid.values()):
        raise ValueError(f'Expected nonnegative integer grids for {case}')
    if area.ndim != 2 or np.any(area > 1000000):
        raise ValueError(f'Invalid analyzable tissue area for {case}')
    for key in ('sg_count', 'mito_count'):
        if grid[key].shape != area.shape or np.any(grid[key][area == 0]):
            raise ValueError(f'Inconsistent density grid: {case} {key}')
    if grid['class_count'].shape != (*area.shape, 4):
        raise ValueError(f'Expected four morphology channels for {case}')
    return grid
