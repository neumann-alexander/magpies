# Magpies

Magpies places high-magnification cryo-electron tomograms inside lower-magnification ones and
says how far each placement can be trusted. Tilt series recorded at several magnifications show
the same sample as context (low mag, LM), overview (medium mag, MM) and detail (high mag, HM),
but the reconstructed volumes do not share coordinates, and the microscope's own positions are
only roughly right. Magpies finds the shift, rotation and scale between them from the images alone.

Built by team Mag Pies for challenge 1.6, "Multiscale Registration for Electron Tomograms", of
the [ML4Microscopy Hackathon 3](https://github.com/rosalindfranklininstitute/ML4MicroscopyHackathon3).

![HM volumes placed in LM through MM](docs/figures/hm_in_lm.png)

## Method

1. **HM in MM.** Both volumes are brought to the same voxel size and range of detail. A search
   over 2D projections finds the best places, first within 10° of rotation, then over all
   rotations if no place stands out. The best few are refined in 3D from several depths:
   shift, rotation and one scale.
2. **Checks.** A placement counts as reliable only if
   - no other place and no other depth in MM matches nearly as well,
   - the 3D correlation is high enough, and the projections match at least as well as the volume,
   - the depth is known to within 80 Å,
   - the upper and the lower half of HM agree on the depth.

   The limits were set with mirrored volumes, which have no true match, and with synthetic ones.
3. **Error estimate.** The parts of HM are compared: the more they disagree about the best
   placement, the larger the estimated error in xy and depth.
4. **MM in LM** uses the same search with all lengths scaled to the larger voxels.
5. **Chain.** HM is placed in LM through MM, and the errors of both steps are combined into 90 % bounds.

Details: [search](docs/search-log.md), [error estimate](docs/uncertainty.md),
[chain](docs/hierarchy.md), [coordinates](docs/conventions.md).

## Install

Needs Python 3.12 or 3.13. A GPU with 24 GB (CUDA) is recommended for volumes of the size used here;
small volumes also work on a CPU.

```bash
git clone https://github.com/neumann-alexander/magpies && cd magpies
pip install -e .              # the registration
pip install -e '.[viewer]'    # with the napari viewer
pip install -e '.[dev]'       # with the test tools
pip install -e '.[scores]'    # with scikit-image, for the organisers' scores (see below)
```

With [uv](https://docs.astral.sh/uv/), `uv sync` installs the exact versions from `uv.lock`.

## Quickstart

```bash
# Place HM volumes in MM: about 10 seconds each on an RTX 4090
magpies register-hm-mm --mm mm.mrc --hm hm_1.mrc hm_2.mrc --out hm_in_mm.json

# Place MM in LM. LM is mostly empty in depth, so name the slices that hold the sample (see below)
magpies register-mm-lm --lm lm.mrc --mm mm.mrc --slices 390 590 --out mm_in_lm.json

# Place HM in LM through MM
magpies chain --hm-in-mm hm_in_mm.json --mm-in-lm mm_in_lm.json --out hm_in_lm.json

# Table of positions, errors and failed checks, and the same as a page with pictures
magpies report --results hm_in_mm.json mm_in_lm.json hm_in_lm.json --html report.html

# One file per placement with its transform, for other programs
magpies export --results hm_in_lm.json --format organiser --out transforms

# Look at everything in napari; volumes are converted into the folder first
magpies view --results hm_in_mm.json mm_in_lm.json --folder view
```

- `magpies COMMAND --help` lists all options. They can also come from a TOML file:
  `magpies register-hm-mm --config examples/magpies.toml`, see [the example](examples/magpies.toml).
- Voxel sizes are read from the MRC headers. `--hm-voxel`, `--mm-voxel` and `--lm-voxel` (in Å)
  replace them.
- Every call starts with a magpie fact. `--quiet` or `MAGPIES_QUIET=1` turns it off.

### Choosing the slices of LM

In LM the sample is a thin layer inside a much thicker box; most slices hold only noise.
`--slices FIRST END` limits the search for MM to the slices with the sample. They are counted from 0, and END is not
included. For our data we use `--slices 390 590` out of 982.

**How to choose them**

1. Open LM in napari or IMOD and scroll through the slices, or look at it from the side (xz).
2. Note the first and the last slice in which you see structure, such as membranes or the edges of the lamella.
3. Add 20 to 50 slices on each side.
4. Check that all of MM fits in. It covers MM slices × MM voxel size / LM voxel size, here 302 × 40 Å / 140 Å = 86 slices of LM.

As a cross-check, the slices with the sample usually vary more in brightness. In our LM the spread rises by about 30 %
between slices 460 and 510:

```python
from magpies.io.mrc import read_volume

for k, image in enumerate(read_volume("lm.mrc").data):
    print(k, image.std())
```

**What happens with other ranges.** Tested with our MM, which covers LM slices 471 to 556, on a GPU with 32 GB:

| Range | Slices | Result | GPU memory |
|---|---|---|---|
| Left out | all 982 | stops, because the memory is not enough | more than 32 GB |
| Wide | 240 to 740 | same place, no slower | 27 GB |
| As used | 390 to 590 | 40 seconds | 14 GB |
| Narrow, MM fits | 440 to 570 | same place | 11 GB |
| Cuts off part of MM | 480 to 540 | same place, reliable, but flagged `edge` | 9 GB |
| | 390 to 500 | same place, unreliable, flagged `edge` | 11 GB |
| | 515 to 560 | 40 nm off in depth, unreliable, flagged `edge` | 8 GB |
| Holds less than a third of MM | 530 to 630 and three others | wrong depth, unreliable, 2 to 4 times slower | 10 to 14 GB |

- **Too wide** mainly costs memory. More empty slices also add noise in which a wrong match could turn up, but that did
  not happen here.
- **Too narrow** can give a wrong depth. The [flag](#flags) `edge` then says that MM reaches past the searched slices. If
  the range misses MM almost entirely, the wrong place can lie fully inside it and gets no `edge` flag. The normal checks
  marked every wrong depth in these tests as unreliable, but that is one volume and no guarantee.

`register-hm-mm` has the same option for MM. We did not need it, because our MM box has only 302 slices.

### Flags

Besides the checks, `magpies report` names known problems and says what to do about them: a volume that reaches past the
larger one or the searched slices (`edge`), is too thin to fix its depth (`thin`), has an uncertain depth (`depth`), or
whose parts disagree (`distortion`). Flags do not change whether a placement counts as reliable.

One more flag, `closure`, compares two independent ways from HM to LM. It needs the HM volumes placed in LM directly:

```bash
magpies register-hm-mm --mm lm.mrc --hm hm_1.mrc hm_2.mrc --slices 390 590 --out direct.json
magpies chain --hm-in-mm hm_in_mm.json --mm-in-lm mm_in_lm.json --direct direct.json --out hm_in_lm.json
```

An example from our data, volume 008:

> `closure`: the direct match differs by 59 nm in depth, expected at most 48 nm. What to do: Trust the place only as far as the
> difference. Compare both in the viewer. [...]

Without `--errors`, as above, the expected difference is too small and `closure` comes up too easily; the example used
measured errors. If most direct matches are off in the same direction, it points to a misplaced tilt axis. All flags, their limits and how
they did on our data: [docs/flags.md](docs/flags.md).

### Output

`report.html` shows every placement on the larger volume, the table with failed checks in plain words, and
each volume next to the place where it was put. It is a single file for any browser; print it to get
a PDF. The pictures need the volumes at the paths stored in the JSON files; without them only the table is shown.

Two examples from our data, each with HM in MM, MM in LM and HM in LM:

- [Our final result](examples/reports/report_axis_corrected.html): rebuilt volumes with the corrected tilt axis.
  All 14 HM volumes are placed reliably.
- [The volumes as supplied](examples/reports/report_as_supplied.html): 11 of 14 are reliable, and the flags name the
  causes, such as thin HM volumes and an MM volume that cuts off the sample.

GitHub shows only their source, so download them and open them in a browser.

The JSON files hold one entry per volume:

| Field | Meaning |
|---|---|
| `hm` | file of the volume that was placed (for MM in LM, this is the MM volume) |
| `transform` | 4x4 matrix from positions (x, y, z) in Å in that volume to Å in the larger one |
| `centre_mm_voxels` | where its centre lands, in voxels of the larger volume |
| `spread` | estimated error in Å that 90 % of placements stay below, as `in_plane` (xy) and `depth` |
| `reliable`, `failed_checks` | whether all checks passed, and which did not |
| `flags` | known problems, each with `id`, `message` and `advice` |

`magpies export` writes the transforms for other programs, one file per placement, such as `hm_1_in_LM.txt`.
Both formats map the smaller volume to the larger one:

- `json4x4`: the matrix from the table above, on positions (x, y, z) in Å, with file names, voxel sizes and reliability.
- `organiser` (or `rfi`): text for the hackathon's `check_correlations_3d`. The matrix works on array indices
  [z, y, x] instead of Å, so it contains the voxel sizes and only fits the volumes it was made for. SciPy can
  use it directly to cut the matching place out of the larger volume:
  `affine_transform(lm, np.loadtxt("hm_1_in_LM.txt"), output_shape=hm.shape)`.

A chained file has `centre_lm_voxels` and `bound90_angstrom` (x, y, z) instead. Without further input
`chain` uses `spread` for both steps, which makes the bounds too small.
`scripts/measure_link_errors.py` measures better ones from a second registration, for `--errors`.

## Results

**Real data.** 14 HM volumes, one MM and one LM volume from the Zenodo community
[vcc01](https://zenodo.org/communities/vcc01/records) (CC BY 4.0).

These are the results after correcting the tilt axis of LM, MM and HM 006. Comparing the magnifications had
shown that it was misplaced in their reconstructions, by 500 nm in LM and 97 nm the other way in MM,
which bends every structure into an arc ([how we found it](docs/hierarchy.md#cause-a-misplaced-tilt-axis)).

| | Result |
|---|---|
| HM in MM | all 14 placed, and all 14 pass the automatic checks |
| Estimated error, HM in MM | 2 to 7 Å in xy, 3 to 14 Å in depth |
| Independent check in xy | 13 of 14 agree within 8 nm with the positions predicted from the microscope's image shift; 001 is 63 nm off, probably because its first image was displaced |
| 90 % bounds of HM in LM | 6 to 7 nm in x, 7 nm in y, 15 to 23 nm in depth (one LM voxel is 14 nm) |
| HM matched with LM directly, without MM | 13 of 14 within 10 nm of the chained position in xy; in depth 3 nm apart on average, 42 nm RMS |

- **With the supplied tilt axis,** 12 of 14 were reliable (10 by the automatic checks alone). The bounds in LM were 9 to 10 nm
  in x, 4 to 7 nm in y and 33 to 40 nm in depth, and the direct matches lay 143 nm higher on average.
- False-match control, also with the supplied axis: 0 of 14 mirrored HM volumes were accepted.
- Both use volumes we rebuilt from the tilt images: MM with twice the depth, because the supplied one cuts off about
  half of the sample, and thicker HM volumes, because 75 nm thin ones often fit several depths. With the
  volumes as supplied, expect more wrong or uncertain depths.

**Synthetic data** with known answers. On target means within 40 Å in xy and 80 Å in depth.

| Benchmark | On target | Wrong but accepted |
|---|---|---|
| HM pieces in an artificial MM built from separate reconstructions, five conditions | 349 of 350 | 0 |
| Pieces cut from the real MM, with noise added | 135 of 140 | 0 |
| The same with fainter structures | 65 of 140 | 4 |
| HM and artificial MM from alternating tilts, 300 nm pieces | 64 of 70 | 0 |

In the first row the median error is 2 to 7 Å in xy and 3 to 15 Å in depth, and the one miss was flagged.
Methods and all conditions: [tilt-series benchmark](docs/tiltstack-benchmark.md), [error
estimate](docs/uncertainty.md).

### Scores from the organisers' check

We also scored our placements with `check_correlations_3d` of the hackathon: [docs/organisers-check.md](docs/organisers-check.md).
Two things needed to repeat this are not in this repository:

- **The organisers' code.** Get it from
  [their repository](https://github.com/rosalindfranklininstitute/ML4MicroscopyHackathon3) and install scikit-image with the
  `scores` extra:

  ```bash
  pip install -e '.[scores]'
  git clone https://github.com/rosalindfranklininstitute/ML4MicroscopyHackathon3
  git -C ML4MicroscopyHackathon3 checkout 07daee4
  PYTHONPATH=ML4MicroscopyHackathon3/src python scripts/score_with_organisers.py hm_in_mm.json --out scored.json
  ```

- **The rebuilt volumes.** They are too large for this repository. The scores belong to LM, MM and HM 006 with the corrected tilt
  axis, so the volumes as supplied give other scores. To rebuild them, use the tilt series from Zenodo,
  `scripts/data/correct_tilt_axis.py` and WARP, which is a separate program: [steps](docs/hierarchy.md#repeat-it).

## Limitations

- **Depth in LM is the weakest direction.** Most direct matches agree with the chain in depth, but 006, 008 and 015
  differ by 59 to 100 nm. Direct matching is coarse in depth, so it cannot say which is right.
- **Tilt axes are not corrected automatically.** If structures look like arcs from the side, measure the axis with
  `scripts/data/correct_tilt_axis.py` and rebuild the volume with WARP first.
- **The error estimate cannot detect a wrong depth.** It describes the surroundings of the place that was
  found. It is also somewhat too small, usually within a factor of two.
- **Faint structures** are risky: about 1 in 10 accepted placements was off in depth in synthetic tests.
- Only shift, rotation and one scale are fitted. Local distortions of the sample are not corrected.
- The limits of the checks were set for HM in MM. Do not rely on them for HM matched with LM directly.
- The synthetic benchmarks are easier than the real data, above all in depth.

## Development

```bash
uv sync
uv run pre-commit install
uv run pytest          # about a minute on a CPU
uv run pytest -m ''    # with the slow tests
```

- `scripts/`, `benchmarks/` and `examples/` hold the experiments behind the results.
- What we tried and why: [docs/search-log.md](docs/search-log.md). Facts about the dataset:
  [docs/data.md](docs/data.md). More about the viewer: [docs/viewer.md](docs/viewer.md).

## License

Released under the [MIT license](LICENSE). The tomograms have their own license, see Results.
