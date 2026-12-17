# Flags: known problems and what to do about them

Flags name problems that we ran into ourselves. Every flag has an id, the numbers behind it and advice. They are
stored per placement as `flags` in the result files and shown by `magpies report`, as text and on the HTML page.
They do not change `reliable` or the failed checks: a placement can pass every check in a volume that cuts off the sample.

| Flag | Raised when | Advice in short |
|---|---|---|
| `edge` | the volume ends less than 5 voxels from a face of the larger volume, or past it | deeper box for the larger volume, or more `--slices` |
| `thin` | the volume is thinner than 150 nm, even if all checks pass | rebuild it thicker, for example 256 nm |
| `depth` | another depth fits almost as well, the halves disagree, or the depth error is above the target | compare the depths in the viewer, rebuild thicker |
| `closure` (one volume) | direct and chained place differ by more than three standard deviations of both errors combined | compare both in the viewer |
| `closure` (all volumes) | the direct matches share an offset in depth of more than one voxel of the largest volume | check the tilt axis, rebuild, register again |
| `distortion` | the quarters of a volume disagree by more than 1.5 voxels sideways or 5 in depth (of the larger volume) | check the tilt-series alignment |

Closure needs the same volumes registered directly in low mag: `magpies register-hm-mm` with the low-mag volume as
`--mm`, then `magpies chain --direct` with that result. If most direct matches fail, the report says that closure could
not be checked.

**Bent features (arcs) are not detected automatically.** They show a misplaced tilt axis in a side view. The shared
closure offset is the automatic sign of it, and `scripts/data/correct_tilt_axis.py` measures the axis.

Without `--errors`, the bounds hold only the precision of each registration, so `closure` is raised too easily.

## Test on our data

| Data | Flags |
|---|---|
| Supplied HM (75 nm) in supplied MM (600 nm) | `edge` 8 of 14, `thin` 14 of 14, `depth` 006, 008, 010, `distortion` 011, 013 |
| Supplied, through MM and directly | `closure` 001, 003, 005, 012, 015: 39 to 320 nm in depth; 6 of the 14 direct matches landed elsewhere, none is reliable |
| Thick HM, deep MM, before the tilt axis was corrected | shared `closure`: direct matches 136 nm higher (median of 13); also 9 single volumes |
| Corrected HM in corrected MM | none |
| Corrected, through MM and directly | `closure` for 006, 008 and 015: 100, 59 and 87 nm in depth |

- The three closure flags on the corrected data are real differences, not mistakes of the check. Direct matches in LM
  are coarse in depth, and their own error estimate is too small. The flag does not say which of the two is wrong.
- `distortion` on 011 and 013 is most likely uncertain depth in a thin volume: it is gone with the thick volumes.
- The distortion limits were chosen on these volumes. Quarters of good placements agree to 2 nm sideways and 8 nm in
  depth. The limits have not been tested on other data.
- 010, whose upper and lower half disagreed earlier, gets no `distortion` flag: its quarters agree.
