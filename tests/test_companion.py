"""Small synthetic examples only. No model parameter file or download required."""
import csv
import io
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
import tifffile

from companion import atlas, measure, sampling, tiles, verify_release


class CompanionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.case = "P" + "999"

    def test_external_params_and_mapping(self):
        params = self.root / "toy.npz"
        centers = np.arange(18)[:, None] * np.ones((1, 8))
        np.savez(params, centers=centers, precisions=np.tile(np.eye(8), (18, 1, 1)),
                 labels=np.arange(18) // 3, median=np.zeros(8), mean=np.zeros(8),
                 scale=np.ones(8))
        inputs = centers[::3].copy()
        inputs[0, 2] = np.nan
        source, display, weights = atlas.assign(inputs, params, chunk=2)
        np.testing.assert_array_equal(source, np.arange(6))
        np.testing.assert_array_equal(display, [2, 1, 1, 3, 4, 5])
        self.assertTrue(np.allclose(weights, 1))
        with self.assertRaises(ValueError):
            atlas.assign(inputs, params, chunk=0)

    def test_cross_tile_instance_and_unsigned_promotion(self):
        parent = self.root / "01_Images"
        parent.mkdir()
        index = io.StringIO()
        columns = ["x0_px", "y0_px", "x1_exclusive_px", "y1_exclusive_px",
                   *tiles.LAYERS, "Mito_tiff_dtype"]
        writer = csv.DictWriter(index, fieldnames=columns)
        writer.writeheader()
        with zipfile.ZipFile(parent / (self.case + ".zip"), "w") as z:
            for j, dtype in enumerate(["uint16", "uint32"]):
                data = np.full((4, 4), 1, dtype=dtype)
                if j:
                    data[:, -1] = 70000
                stream = io.BytesIO()
                tifffile.imwrite(stream, data, photometric="minisblack")
                name = f"layer/{j}.tif"
                z.writestr(f"{self.case}/{name}", stream.getvalue())
                writer.writerow(dict(x0_px=4*j, y0_px=0, x1_exclusive_px=4*(j+1),
                                     y1_exclusive_px=4, Mito_tiff_dtype=dtype,
                                     **{k: name for k in tiles.LAYERS}))
            z.writestr(f"{self.case}/tile_pairs.csv", index.getvalue())
        crop = tiles.read_window(self.root, self.case, "Mito", (2, 1, 8, 3))
        self.assertEqual(crop.shape, (2, 6))
        self.assertEqual(crop.dtype, np.dtype("uint32"))
        self.assertEqual(int(crop.max()), 70000)
        n, area = measure.from_labels(self.root, self.case, "Mito", np.ones((4, 8)), 1)
        self.assertEqual(int(n.sum()), 2)
        self.assertEqual(int(area.sum()), 32)
        with self.assertRaises(ValueError):
            tiles.read_window(self.root, self.case, "Mito", (0, 0, 10, 2))

    def test_density_and_sampling(self):
        area = np.array([[50000, 100000], [10000, 0]])
        s = measure.summarize(np.array([[2, 4], [1, 0]]), area)
        self.assertEqual(s["retained"], 7)
        self.assertAlmostEqual(s["density"], 7 / 16)
        self.assertAlmostEqual(s["local_p95"], 0.4)
        grid = np.full((4, 4), 500000)
        blocks = sampling.windows(np.ones((4, 4)), grid, 2, grid.shape)
        self.assertEqual(len(blocks), 4)
        self.assertIsNone(sampling.draw(blocks, 5, sampling.stream(3), 1))
        n, valid = sampling.draw(blocks, 4, sampling.stream(3), 3)
        np.testing.assert_array_equal(n, [16, 16, 16])
        np.testing.assert_array_equal(valid, [800, 800, 800])
        self.assertFalse(sampling.windows(np.ones((4, 4)), grid-1, 2, grid.shape))

    def test_manifest_boundary(self):
        for bad in ["../outside", "absolute:/name", r"..\outside"]:
            with self.assertRaises(ValueError):
                verify_release.local_path(self.root.resolve(), bad)
        with self.assertRaises(ValueError):
            verify_release.check_hash(io.BytesIO(b"test"), "0"*64, "toy")
