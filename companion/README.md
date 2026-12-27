# ScienceDB companion for the PitNET SEM dataset (v1.0)

This folder contains code only. Keep the dataset and all outputs outside
the repository. The data, fitted atlas parameters and segmentation checkpoints
are separate from this repository. Viewing, density, field sampling and file
verification work without fitted parameters.

Use a separate Python 3.10 environment. From this directory:

```sh
python -m pip install -r requirements.txt
```

In the examples below replace DATA with the download root, SPECIMEN with an
ID from specimens.csv and OUTPUT with an existing directory outside the checkout
and the dataset. Keep the original file names and directory structure.
A partial download is sufficient for most tasks.

| Task | Required files relative to DATA |
| --- | --- |
| Inspect a section or assemble one layer | 01_Images/SPECIMEN.zip |
| Locate a measured granule | The specimen ZIP and 05_SG_profiles/SPECIMEN.npz |
| Summarize density | 02_Quantitative.zip |
| Repeat field sampling | 02_Quantitative.zip and specimens.csv |
| Verify one specimen | manifest.csv, 01_Images/image_manifest.csv and its specimen ZIP |
| Replay prototype voting | 05_SG_profiles/SPECIMEN.npz and an external atlas parameter file |

## Look up profiles and images

```sh
python tiles.py --data DATA --case SPECIMEN --box 4000 4000 5024 5024 --out OUTPUT/overlay.png
python tiles.py --data DATA --case SPECIMEN --stitch SEM --out OUTPUT/section.tif
```

Coordinates are zero-based pixels in the mosaic, ordered left, top, right,
bottom, with the last two bounds excluded. The overlay shows predicted
granule, mitochondrial and nuclear boundaries in orange, teal and purple.
The reader opens only intersecting tiles and accepts extracted specimen
directories as a fallback. It prefers the ZIP if both are present. Stitching
writes an uncompressed disk-backed BigTIFF. Allow at least 16 GB free for a
label layer. Mixed integer widths are promoted without rounding. Use the
specimen, layer and instance ID together; a cross-tile profile has one ID.

For an interactive example, install JupyterLab separately and open
[walkthrough.ipynb](walkthrough.ipynb). Set DATA before running the cells.

## Measure density and repeat virtual-field sampling

```sh
python measure.py --data DATA
python sampling.py --data DATA --repeats 1000
```

Density uses the sum of tissue-valid counts divided by the sum of valid areas.
The local 95th percentile uses unsmoothed cells with at least 5 square
micrometres of tissue. The optional command below recomputes densities with
a user-supplied registered tissue mask (nonzero means valid). Use step 1
for 10 nm or step 8 for 80 nm.

```sh
python measure.py --data DATA --case SPECIMEN --layer SG --mask /path/to/mask.tif --step 8
```

The sampling script reports specimen-weighted summaries for the density
and composition experiments in Figures 4D and 5D-F. Each sampling grid
contains disjoint fields. Density uses measured area, including eligible
edge fields. Composition uses full windows so nominal areas are constant.
A draw with no eligible granules counts as absence and under-calling,
fails the stability criterion and contributes no total variation distance.
Random streams use the distributed IDs. Repeating a run with the same inputs
and dependencies is deterministic; the original pre-de-identification draws
use different streams. See the manuscript for the study analysis.

## Optional: replay the frozen atlas

```sh
python atlas.py DATA/05_SG_profiles/SPECIMEN.npz --parameters /path/to/atlas_parameters.npz
```

Use the matching parameter file supplied separately by the authors. It
contains features, median, mean, scale, centers, precisions and labels.
The eight named features are imputed and standardized with the frozen
statistics. Five nearest centers vote for their source clusters by inverse
Mahalanobis distance. The vote share is recorded before remapping source
labels 1 and 2 to C1, 0 to C2, and 3-5 to C3-C5. Composition uses C1-C4.
The input profile tables already contain class assignments and vote shares.

## Check files

```sh
python verify_release.py --data DATA --case SPECIMEN
python verify_release.py --data DATA
python verify_release.py --data DATA --members
python verify_release.py --data DATA --pixels
```

The first command checks the requested ZIP and image manifest against
the root manifest. The second checks the full distribution, including
member names and sizes. Use --members for the contents of each ZIP, or
--pixels for member and decoded TIFF hashes. Both flags support --case.

This companion works with the distributed labels. The binary-mask routines
at the repository root are earlier methods; the production probability-based
watershed is described in Supplementary Methods S6. Data access and reuse
follow the dataset record.
