# Dataset facts

Measured from the files.

| | LM (ts_016) | MM (ts_014) | HM (001 to 013, 015) |
|---|---|---|---|
| Volume (x, y, z voxels) | 1004 × 1004 × 982 | 1122 × 1122 × 150 | 552 × 552 × 68 |
| Voxel size in the header | 140 Å | 40 Å | 11 Å |
| Physical size | 14.1 × 14.1 × 13.7 µm | 4.49 × 4.49 × 0.60 µm | 607 × 607 × 75 nm |
| Header origin | 0 | 0 | 0 |

The archives come from the Zenodo community [vcc01](https://zenodo.org/communities/vcc01/records). In the
IsoNet archives, the tomograms are in `{LowMag,MediumMag,HighMag}/warp_tiltseries/reconstruction/`:
`corrected_tomos/*_iter30.mrc` (final IsoNet result) and `deconv/` (before IsoNet).

## Acquisition metadata (MDOC, untilted image)

| | MM (ts_014) | LM (ts_016) |
|---|---|---|
| Raw pixel size | 10.95 Å | 34.34 Å |
| Stage position (µm) | 632.688, -180.939 | 632.688, -180.939 |
| Image shift (µm) | -1.553, 0.335 | -3.411, -0.935 |
| Tilt axis angle | 84.1° | 84.1° |
| Tilt range | -72° to 48° | -72° to 48° |

MM and LM share the stage position, so only the image shift and the calibration between
magnifications separate them. During a tilt series the image shift changes by up to 1.2 µm
because of tracking, so the untilted image is the reference.

## HM content is visible in MM

A first rough comparison searched every HM volume in MM without metadata, over 360° and
all depths. These are rough image matches, not
registrations.

- 12 of 14 volumes beat their mirrored control, and all 12 landed at 358 to 359°.
  So HM and MM share the same in-plane axes, without a mirror flip.
- By eye, the four clearest pairs (003, 010, 011, 012) are convincing.
- 006 and 008 score below their mirrored control. Both are noisy with few structures.

## Image shift predicts the HM positions

Every HM volume was predicted from its image shift with a calibration fitted to the other
volumes, and compared with the image search (`scripts/predict_positions.py`).

- 13 of 14 volumes agree to within 2 to 10 nm in x and y. This includes 007 and 010, which
  the search flags as unreliable.
- 001 is 60 nm off, entirely in x. It was the first HM volume recorded. In its later images
  the microscope's tracking moved it by about 40 nm in the same direction (median up to 30°,
  spread 28 nm), while the other volumes moved by less than 6 nm. So its first image was
  probably displaced, and the image-based placement is the better one. Why it was displaced
  is not known; 002, recorded 6 s later, is not affected.

![Found and predicted HM positions](figures/hm_positions.png)

## The supplied MM volume cuts the sample off in depth

All image matches sat near the bottom of the MM box, so MM was rebuilt from its tilt images
with WarpTools, with the supplied alignment and settings but twice the depth
(`ts_reconstruct` at 40 Å with `DimensionsZ` 1100 instead of 550).

- Inside the supplied range both volumes agree (correlation 0.98 to 0.99 per slice).
- Fine detail peaks about 20 nm above the bottom of the supplied volume and fades at about
  -150 nm and +200 nm. Roughly half of the sample lies outside the supplied volume. The
  IsoNet MM volume has the same box, so it is cut off too.

![Side view of the deeper volume](figures/mm_depth_cutoff.png)

The deeper volume is in `data/mm_deep/` (WARP, `deconv/` and `isonet/`).
It has 302 slices. Both boxes share their centre, so z(deep) = z(supplied) + 3011 Å, half of
the added depth (550 pixels of 10.95 Å). That is 75.3 slices: slice `k + 75` of the deeper
volume is the nearest one to slice `k` of the supplied volume. x and y are unchanged. Seven
HM placements that did not move confirm it (3008 to 3017 Å).

The IsoNet version was made with `isonet.py predict` and the dataset's own trained model
(iteration 30). On the supplied WARP volume
the same command reproduces the supplied IsoNet volume (correlation 1.000 in every compared
slice). The deep version agrees with it at 0.97 to 0.99 in the shared range.

Use the default `--crop_size 96` for predict. With 64-voxel cubes any value below 82 gives
unusable output without an error, including the 80 that was used for training.

## HM reconstructed like MM

Each HM tilt series was reconstructed at 40 Å with HM's own alignment (`DimensionsZ` 2700), and the
MM IsoNet model was applied. The results are in `data/hm_as_mm/`
(WARP, `deconv/` and `isonet/`), in the same frame as the supplied HM volumes.

- HM and MM have the same 41 tilt angles, so no tilts are left out.
- The box is 152 × 152 × 100 voxels. It is deeper than the supplied HM box (400 instead of
  74 nm) and shares its centre, because IsoNet needs context in depth.
- Every volume was compared with its supplied 11 Å volume before IsoNet was applied. All 14
  agree at 0.73 to 0.86, within 10 Å of the same position. In x and y the best match is
  always 4 Å away, a tenth of a voxel.
- HM images were recorded with about 8 times the dose of MM and a much smaller defocus. Only
  voxel size, angles and processing are matched, so these volumes are cleaner than real MM.
- The HM reconstructions use a pixel size of 1.48 Å, while the MDOC files say 1.545 Å.

## GPU throughput

`benchmarks/gpu_throughput.py` on random data of MM size (PyTorch 2.15.0).

| | RTX 5090 | RTX 4090 | A4000 | 8 CPU cores |
|---|---|---|---|---|
| 2D scan over 360 angles | 36 ms | 60 ms | 153 ms | 3011 ms |
| 3D correlation, one orientation | 37 ms | 65 ms | 199 ms | 2667 ms |
| Refinement step with gradient | 14 ms | 2.2 ms | 4.4 ms | 266 ms |

Peak GPU memory is 12.6 GB. The refinement step is slower on the RTX 5090 than on the
RTX 4090; the cause was not investigated. Only PyTorch was measured, no other library.
