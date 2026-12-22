"""Check the download as distributed, not a directory of derived outputs."""
import argparse
import csv
import hashlib
import io
from pathlib import Path, PurePosixPath
import re
import zipfile


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as fp:
        return list(csv.DictReader(fp))


def check_hash(fp, expected, label):
    h = hashlib.sha256()
    for block in iter(lambda: fp.read(4 * 1024**2), b''):
        h.update(block)
    if h.hexdigest() != expected:
        raise ValueError('SHA-256 mismatch: ' + label)


def check_pixels(fp, record):
    import numpy as np
    import tifffile
    a = tifffile.imread(fp)
    pixels = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder('<'))
    if hashlib.sha256(memoryview(pixels)).hexdigest() != record['decoded_pixel_sha256']:
        raise ValueError('Decoded pixels do not match: ' + record['path'])


def local_path(root, name):
    rel = PurePosixPath(name)
    if not name or rel.as_posix() != name or rel.is_absolute() or '..' in rel.parts or '\\' in name or ':' in name:
        raise ValueError('Invalid relative path: ' + name)
    path = root / rel
    if not path.resolve().is_relative_to(root):
        raise ValueError('Path outside the dataset: ' + name)
    return path


def check_file(root, row, pixels=False):
    f = local_path(root, row['path'])
    if not f.is_file() or f.stat().st_size != int(row['bytes']):
        raise ValueError('Missing file or wrong size: ' + row['path'])
    if row['file_sha256']:
        with f.open('rb') as fp:
            check_hash(fp, row['file_sha256'], row['path'])
    elif not row.get('decoded_pixel_sha256'):
        raise ValueError('Missing checksum: ' + row['path'])
    if pixels and row.get('decoded_pixel_sha256'):
        check_pixels(f, row)


def check_archive(path, records, members, pixels):
    names = {r['member']: r for r in records}
    if len(records) != 106 or len(names) != 106:
        raise ValueError('Expected 106 distinct files: ' + path.name)
    n_tiff = 0
    with zipfile.ZipFile(path) as z:
        if set(z.namelist()) != set(names) or len(z.namelist()) != len(names):
            raise ValueError('Incorrect ZIP contents: ' + path.name)
        for info in z.infolist():
            row = names[info.filename]
            if row['specimen_id'] != path.stem or not info.filename.startswith(path.stem + '/'):
                raise ValueError('Incorrect specimen: ' + info.filename)
            if row['path'] != '01_Images/' + info.filename or info.file_size != int(row['bytes']):
                raise ValueError('ZIP member path or size mismatch: ' + info.filename)
            image = info.filename.lower().endswith('.tif')
            if image and not row['decoded_pixel_sha256']:
                raise ValueError('Missing pixel hash: ' + info.filename)
            n_tiff += image
            if pixels and image:
                data = io.BytesIO(z.read(info))
                check_hash(data, row['file_sha256'], row['path'])
                data.seek(0)
                check_pixels(data, row)
                data.close()
            elif members or pixels:
                with z.open(info) as fp:
                    check_hash(fp, row['file_sha256'], row['path'])
    if n_tiff != 100:
        raise ValueError('Expected 100 TIFFs: ' + path.name)
    return n_tiff


def verify(root, pixels=False, members=False, case=None):
    root = Path(root).resolve()
    rows = csv_rows(root / 'manifest.csv')
    listed = {r['path']: r for r in rows}
    if not rows or len(listed) != len(rows):
        raise ValueError('Empty or duplicate manifest records')
    index = '01_Images/image_manifest.csv'
    if case:
        if not re.fullmatch('P[0-9]{3}', case):
            raise ValueError('Use a study ID in the format P followed by three digits')
        one = f'01_Images/{case}.zip'
        if one not in listed or index not in listed:
            raise ValueError('Specimen ZIP not listed in manifest.csv: ' + case)
        wanted = {index, one}
    else:
        wanted = set(listed)
        found = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()} - {'manifest.csv'}
        if found != wanted:
            raise ValueError(f'Download differs from manifest. Missing: {sorted(wanted-found)[:3]}; '
                             f'extra: {sorted(found-wanted)[:3]}. Keep extracted copies outside the download.')
    for name in sorted(wanted):
        check_file(root, listed[name], pixels)
    if index not in wanted:
        # Original unpacked release: TIFF rows had decoded-pixel checksums only.
        if members:
            raise ValueError('This release has no per-specimen ZIP archives')
        print(f'Checked {len(rows)} unpacked paths and sizes, ancillary hashes. Pixels: {pixels}')
        return
    records = csv_rows(root / index)
    archives = {n for n in listed if n.startswith('01_Images/') and n.endswith('.zip')}
    if len(archives) != 32 or archives != {r['archive'] for r in records}:
        raise ValueError('Archive inventory does not agree with image_manifest.csv')
    n_images = 0
    for name in sorted(archives & wanted):
        selected = [r for r in records if r['archive'] == name]
        n_images += check_archive(root / name, selected, members, pixels)
    print(f'Checked {len(wanted)} file hashes and {n_images} TIFF entries. '
          f'Member hashes: {members or pixels}; decoded pixels: {pixels}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--case', help='Check one ZIP using manifest.csv and 01_Images/image_manifest.csv.')
    parser.add_argument('--members', action='store_true', help='Also hash every file inside each specimen ZIP.')
    parser.add_argument('--pixels', action='store_true', help='Also check member hashes and decoded TIFF pixels.')
    args = parser.parse_args()
    verify(args.data, args.pixels, args.members, args.case)
