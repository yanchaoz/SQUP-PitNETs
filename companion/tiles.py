"""Read matching image windows or stitch one layer to a disk-backed TIFF."""
from pathlib import Path, PurePosixPath
import io
import re
import zipfile
import argparse
import csv
import inspect

import numpy as np
import tifffile as tf

LAYERS = ('SEM', 'SG', 'Mito', 'Nucleus')


def _index(data, case):
    """Use the published ZIP directly, or fall back to an extracted specimen."""
    if not re.fullmatch(r'P[0-9]{3}', case):
        raise ValueError('Use a study ID in the format P followed by three digits')
    base = Path(data) / '01_Images'
    folder = base / case
    archive = base / (case + '.zip')
    packed = archive.is_file()
    if packed:
        with zipfile.ZipFile(archive) as z:
            idx = z.read(case + '/tile_pairs.csv').decode('utf-8-sig')
    else:
        idx = (folder / 'tile_pairs.csv').read_text(encoding='utf-8-sig')
    return folder, archive if packed else None, list(csv.DictReader(io.StringIO(idx)))


def layer_dtype(data, case, layer):
    """Use a lossless output type across all tiles, including mixed-width label IDs."""
    if layer not in LAYERS:
        raise ValueError('Unknown layer')
    if layer == 'SEM':
        return np.dtype('uint8')
    rows = _index(data, case)[2]
    types = {r[layer + '_tiff_dtype'] for r in rows}
    if not types or not types.issubset({'uint16', 'uint32'}):
        raise ValueError('Unexpected label dtype in tile_pairs.csv')
    return np.dtype('uint32' if 'uint32' in types else 'uint16')


def tiles(data, case):
    folder, archive, rows = _index(data, case)
    for row in rows:
        edges = tuple(int(row[k]) for k in ('x0_px', 'y0_px', 'x1_exclusive_px', 'y1_exclusive_px'))
        files = {}
        for k in LAYERS:
            rel = PurePosixPath(row[k])
            if (rel.is_absolute() or '..' in rel.parts or '\\' in row[k] or ':' in row[k]
                    or rel.suffix.lower() != '.tif'):
                raise ValueError('Invalid TIFF path: ' + row[k])
            files[k] = (archive, case + '/' + rel.as_posix()) if archive is not None else folder / rel
        yield edges, files


def tile_input(source):
    """Buffer only one TIFF member, never the whole specimen ZIP."""
    if isinstance(source, tuple):
        archive, member = source
        with zipfile.ZipFile(archive) as z:
            return io.BytesIO(z.read(member))
    return source


def read_window(data, case, layer, box, output=None):
    """Zero-based (x0, y0, x1, y1); upper bounds excluded. Only intersecting files are read."""
    x0, y0, x1, y1 = box
    if not 0 <= x0 < x1 or not 0 <= y0 < y1:
        raise ValueError('Invalid window')
    covered = 0
    for (l, t, r, b), files in tiles(data, case):
        left, right = max(l, x0), min(r, x1)
        top, bottom = max(t, y0), min(b, y1)
        if left >= right or top >= bottom:
            continue
        a = tf.imread(tile_input(files[layer]))
        if a.shape != (b-t, r-l):
            raise ValueError('Tile shape does not agree with tile_pairs.csv')
        if output is None:
            output = np.empty((y1-y0, x1-x0), layer_dtype(data, case, layer))
        if not np.can_cast(a.dtype, output.dtype, casting='safe'):
            raise ValueError('Output dtype cannot preserve the tile values')
        output[top-y0:bottom-y0, left-x0:right-x0] = a[top-t:bottom-t, left-l:right-l]
        covered += (right-left)*(bottom-top)
        del a
    if covered != (y1-y0)*(x1-x0):
        raise ValueError('Window outside mosaic or incomplete layout')
    return output


def stitch(data, case, layer, target):
    """Write a new, uncompressed BigTIFF without allocating a whole mosaic in RAM."""
    if Path(target).exists():
        raise FileExistsError(target)
    layout = list(tiles(data, case))
    w, h = (max(box[j] for box, _ in layout) for j in (2, 3))
    dtype = layer_dtype(data, case, layer)
    scale = (1000000, 1000000)
    calibration = (dict(resolution=scale, resolutionunit='CENTIMETER')
                   if 'resolutionunit' in inspect.signature(tf.TiffWriter.write).parameters
                   else dict(resolution=(*scale, 'CENTIMETER')))
    out = tf.memmap(str(target), shape=(h, w), dtype=dtype, bigtiff=True,
                    photometric='minisblack', metadata=None, **calibration)
    read_window(data, case, layer, (0, 0, w, h), out)
    out.flush()


def overlay(image, sg, mito, nucleus):
    """Draw label boundaries on a copy of a grayscale image."""
    out = np.repeat(image[:, :, None], 3, axis=2)
    for mask, color in [(sg, (245, 133, 24)), (mito, (0, 205, 199)), (nucleus, (180, 104, 206))]:
        edge = np.zeros(mask.shape, bool)
        edge[:-1] |= mask[1:] != mask[:-1]
        edge[1:] |= mask[1:] != mask[:-1]
        edge[:, :-1] |= mask[:, 1:] != mask[:, :-1]
        edge[:, 1:] |= mask[:, 1:] != mask[:, :-1]
        out[edge & (mask != 0)] = color
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--case', required=True)
    p.add_argument('--out', required=True, type=Path)
    options = p.add_mutually_exclusive_group(required=True)
    options.add_argument('--stitch', choices=LAYERS)
    options.add_argument('--box', nargs=4, type=int, metavar=('X0', 'Y0', 'X1', 'Y1'))
    args = p.parse_args()
    if any(args.out.resolve().is_relative_to(d.resolve()) for d in
           (args.data, Path(__file__).resolve().parents[1])):
        p.error('Choose an output path outside the dataset and checkout')
    if args.out.exists():
        p.error('Choose a new output path')
    if args.stitch:
        stitch(args.data, args.case, args.stitch, args.out)
    else:
        from PIL import Image
        Image.fromarray(overlay(*(read_window(args.data, args.case, k, args.box) for k in LAYERS))).save(args.out)
