# HM in LM through MM

Every HM volume is placed in LM by chaining two registrations, HM in MM and MM in LM, and gets
a 90 % error bound in x, y and z. LM and MM are rebuilt with a [corrected tilt axis](#cause-a-misplaced-tilt-axis),
and so is HM 006.
These volumes give the main result.

**Result:** all 14 HM volumes have a reliable place in MM and so a place in LM, with 90 % bounds of
6 to 7 nm in x, 7 nm in y and 15 to 23 nm in depth. An LM voxel is 14 nm. MM in LM causes more of the
error than HM in MM, in every volume and direction. Matching HM in LM directly confirms 13 of 14 volumes
within 10 nm sideways. In depth these 13 agree on average (3 nm apart), but single volumes differ by up to 100 nm.

![HM volumes on LM, with the closure check and the depths](figures/hm_in_lm.png)

## Error model

`magpies.chain` takes both links as independent and adds their errors in quadrature:

- **HM in MM:** the error of the HM centre, turned and scaled into LM.
- **MM in LM:** the error of the MM centre, plus errors of rotation and scale times the distance
  of the HM volume from the MM centre (up to about 2.4 µm).

Bounds are 1.645 standard deviations, so they assume normally distributed errors. The MM in LM
error is shared: it would move all HM volumes together, so distances between them are known better.

Standard deviations used, from the registration (`spread`, see [uncertainty.md](uncertainty.md)) and from
`scripts/measure_link_errors.py`:

| Link | x | y | depth | Source |
|---|---|---|---|---|
| HM in MM | `spread` | `spread` | 21 Å | x, y: `spread.in_plane` of each placement. Depth: difference to a second registration of the IsoNet volumes, all 14 |
| MM in LM | 37 Å | 38 Å | 82 Å (199 Å before the correction) | shifts left in 38 of 49 patches as large as an HM volume, combined with the difference to the registration of the IsoNet volumes |

Rotation and scale of MM in LM: 0.29°, 0.24° and 0.05° about x, y and z, and 0.02 %. They combine the
rotation and scale common to the patch shifts with the difference to the IsoNet registration.

- `spread.in_plane` is the length that 90 % of the errors in xy stay below. It is split equally between
  x and y (divided by 2.146). It is usually somewhat too small and leaves out local distortions, but
  MM in LM dominates anyway.
- A placement without a finite `spread` would fall back to the distance from the image shift. No volume needs that now.
  The comparison itself still holds: 13 of 14 volumes lie within 8 nm of the place predicted from image shift, 006 within 5 nm.
  001 is 63 nm off, for a known reason (see [data.md](data.md)).
- The IsoNet volumes come from the same tilt images, so that comparison misses errors both share,
  such as an error left in the tilt axis.
- The automatic depth uncertainty is not used. It only covers the surroundings of the depth that was found.

## Placements

Centre of the HM volume in LM voxels (006: of its rebuild with the corrected axis), 90 % bound in nm. "Direct" is the
centre found by registering HM in LM minus the chained one, in nm.

| HM | x | y | z | ± x | ± y | ± z | Direct x, y | Direct z | Flag |
|---|---|---|---|---|---|---|---|---|---|
| 001 | 518.4 | 713.9 | 499.1 | 6 | 7 | 16 | 2, 0 | -8 |  |
| 002 | 511.9 | 633.8 | 491.9 | 6 | 7 | 15 | -3, -1 | -16 |  |
| 003 | 522.9 | 587.4 | 494.2 | 6 | 7 | 17 | -3, 3 | -14 |  |
| 004 | 437.3 | 665.9 | 497.3 | 6 | 7 | 14 | 3, -3 | -24 |  |
| 005 | 453.2 | 752.4 | 496.9 | 7 | 7 | 18 | 3, -3 | -3 |  |
| 006 | 368.9 | 769.7 | 492.0 | 7 | 7 | 22 | -8, -6 | -100 | direct match unreliable, x just outside, depth outside |
| 007 | 364.1 | 703.4 | 492.8 | 6 | 7 | 19 | 0, -5 | 18 | direct match unreliable |
| 008 | 357.5 | 575.0 | 488.2 | 7 | 7 | 20 | -4, 0 | 59 | direct depth outside |
| 009 | 446.2 | 618.6 | 496.2 | 6 | 7 | 15 | -2, -2 | -6 |  |
| 010 | 600.8 | 615.6 | 496.2 | 6 | 7 | 19 | – | – | not found directly |
| 011 | 601.5 | 680.3 | 495.4 | 6 | 7 | 19 | 5, 4 | -12 |  |
| 012 | 531.4 | 782.2 | 497.5 | 7 | 7 | 21 | 7, 1 | -8 |  |
| 013 | 604.6 | 744.7 | 498.0 | 6 | 7 | 22 | 7, 4 | -11 | direct match unreliable, x just outside |
| 015 | 365.1 | 526.2 | 491.0 | 7 | 7 | 23 | -2, 3 | 87 | direct depth outside |

- **LM voxels here are those of the rebuilt LM.** Moving the axis shifted the whole box in x, so do not compare x with
  the supplied LM.
- **001 and 010** no longer have a second possible depth. 001 settled on the one it had 56 nm higher, 010 on
  its stored one.
- **006 is the weakest placement.** It is accepted in MM only with its own axis corrected, with a score of 0.251 (0.206 before).
  The IsoNet repeat finds the same place but is marked unreliable, and the direct match in LM is 100 nm lower.
- MM in LM dominates in x, y and depth.

## Closure: HM registered in LM directly

`register_volumes.py` with LM slices 390 to 590 and the HM volumes rebuilt at 40 Å, which are 400 nm deep.
The error of the direct match itself (12 Å in x and y, 309 Å in depth) comes from repeating it with the
supplied HM volumes; 9 volumes land in the same place both times.

- **x and y:** 13 of 14 volumes are found within 10 nm of the chained place, with no hint from MM. 11 of these 13 are
  inside the combined 90 % bound; 006 and 013 are just outside in x. 010 is found elsewhere and correctly
  marked unreliable.
- **Depth:** the direct match is 3 nm lower on average, with differences of 42 nm (RMS). Without 006, which is marked
  unreliable, it is 5 nm higher and 33 nm. 10 of 13 are inside the combined bound; 006, 008 and 015 are not. The error of the direct
  match makes up most of that bound (about 53 nm), so this is a weak test of single depths.
- **Reliability:** the rule accepts 10 of 14 direct matches. Two of them, 008 and 015, are 59 and 87 nm off in depth,
  so do not trust it for the depth of HM in LM.
- The IsoNet volumes did not work for this: 8 of the first 10 landed elsewhere or were unclear, so the run was stopped.

## Cause: a misplaced tilt axis

If all images of a tilt series are off by the same distance across the tilt axis, every point is rebuilt
as an arc of a circle with that radius. `scripts/data/correct_tilt_axis.py` rebuilds part of a volume with
the axis moved step by step and takes the position where the sample is sharpest.

| Volume | Axis off by | Quarters of the area | Every second tilt |
|---|---|---|---|
| LM | 500 nm | 424 to 523 nm | 504 and 498 nm |
| MM | -97 nm | -84 to -106 nm | -93 and -135 nm |
| HM 006 | -244 nm | -187 to -202 nm | -205 and -210 nm |
| HM 012 | 73 nm | 40 to 70 nm | 58 and 84 nm |
| other HM | -32 to 15 nm | | mostly as large as their scatter |

Ruled out before: both series have the same tilt angles, tilt axis angle and handedness setting in WARP.
MM turned by 180° about y does not match at all (score 0.006 instead of 0.214), and MM upside down matches
worse (0.099). In both alignments the shift near zero tilt is exactly 0, so AreTomo seems to have taken the axis to pass
through the middle of the image.

LM and MM were rebuilt with WARP, with only the axis changed, and everything was
registered again:

| | As supplied | Axis corrected |
|---|---|---|
| MM in LM, score | 0.214 | 0.332 |
| MM in LM, second-best depth relative to the best | 0.76 | 0.03 |
| HM in LM directly, accepted by the reliability rule | 4 of 14 | 11 of 14 |
| Direct minus chained, depth | 143 nm on average, 168 nm RMS | 5 nm on average, 31 nm RMS |
| Direct minus chained, x and y | 13 and 5 nm RMS | 4 and 3 nm RMS |

![Low mag before and after, and the match at every depth](figures/tilt_axis.png)

- This table was made before the axis of 006 was corrected. The
  last two rows are for the 13 volumes found directly: without 013 before, without 010 after.
- **005** also moved up by about 60 nm compared with the other volumes in the corrected MM.
- Moving the axis also moves the images in the box. For LM and MM this is small, but for 006 it would leave 40 % of the box
  empty, so it is rebuilt in a wider box and cut out around its images (`crop_to_images.py`).
- Correcting 012 did not improve its score, so its axis error is not confirmed and it is used as supplied.

## Before the correction

These results are for volumes with the supplied tilt axis. They led to the cause.

- The 90 % bounds were 9 to 10 nm in x, 4 to 7 nm in y and 33 to 40 nm in depth, and the depth bound was too small.
- 13 of 14 direct matches were within 23 nm in x and y, but 6 to 321 nm higher in depth, 143 nm on average.

### Why the depth did not fit

In the viewer MM looked too low in LM. What we checked:

- **No mix-up of volumes.** Both links use the deep MM volume (302 slices), and the viewer shows the same
  volumes at the same slices. MM covers LM slices 465 to 550, well inside the searched 390 to 590, and
  searching 340 to 640 changes nothing.
- **The score supports the stored depth.** From -400 to +400 nm, the whole MM and its upper and lower
  halves fit best at 0 (before IsoNet). With IsoNet the whole is best at -10 nm, but -50 and +40 nm score almost as well.
- **The sample does not line up.** Structures are strongest around LM slice 500 in LM and 486 in MM,
  about 190 nm lower.

![LM and MM from the side, drift of features, match at every depth](figures/arcs_in_lm.png)

Seen from the side, features are arcs: they drift in x from slice to slice, to opposite sides in LM
and MM, and hardly in y. Two such arcs touch at one depth only, and there the fine detail matches best. This
depth need not be the true one. Other signs point higher:

| Sign | MM should move up by |
|---|---|
| Fine structures | 0 nm |
| Large structures, MM free to move in x | -14 nm before IsoNet, 70 nm with IsoNet; flat from -14 to 98 nm in both |
| Turning points of the arcs | about 130 to 180 nm |
| Where structures are strongest | about 190 nm |
| HM registered in LM directly, mean | 143 nm |

- **Trial with MM 150 nm higher** (and 28 nm in x, the best match at that depth): compared by eye in the
  viewer, the trial was worse. The scores agree: HM with LM fell from 0.249 to 0.232 on
  average (better in 4 of 14 volumes), fine structures of MM from 0.22 to 0.11. So the placements stay.
- A shift in depth goes with one in x: 70 nm up needs about 28 nm in x. So the x bound may be too small as well.
- Arcs like these are typical of an error in the tilt alignment across the tilt axis. This was
  tested afterwards and is the cause, see above.
- The turning points assume that both tilt series are symmetric about the same direction.
- HM in MM is not affected: its depth profile has a single clear peak at the stored depth.

**Weak link per volume:** MM in LM for all; in addition the depth of 006 in MM.

## Overlap between HM volumes

No two HM footprints overlap in x and y, so relative placements cannot be checked against each
other. The closest pair is 002 and 003, about 18 nm apart.

## Checking with hand-picked landmarks

Not done yet: this needs features picked by hand. 001, 005 and 006 are the most useful volumes, because
their depth changed most. It uses napari and a scene as described in
[viewer.md](viewer.md), in which the HM volumes are named `HM_001` and so on:

```bash
python scripts/pick_landmarks.py scene.json result.json 003 landmarks.csv
python scripts/landmark_error.py landmarks.csv hm_in_mm.json --volume 003
```

The first command opens HM and MM in two windows. Point n in one belongs to point n in the other;
"Save" in the MM window writes the CSV. MM starts near the registered place, so the picks are
not blind to it. The second command compares them with the placement.

A CSV made another way needs one line per feature:
`feature,hm_x,hm_y,hm_z,mm_x,mm_y,mm_z` and optionally `note`.

- Coordinates are voxel indices counted from 0 in the supplied HM volume (11 Å) and in the corrected MM
  volume (40 Å), not in the supplied MM volume.
- `--zyx` reads every triple in the order z, y, x, as napari exports points. Pick in each volume opened
  on its own without a scale; the Magpies viewer shows Å in the reference volume instead.
- "placement" is the distance between the registered HM feature and the one in MM. "landmarks
  alone" predicts each feature from a fit to the others, which shows the clicking error. The
  placement is in doubt if its distances are clearly larger. Four features are the minimum;
  with few of them the second number is too large, because the fit itself is uncertain.

## Repeat it

1. `scripts/data/correct_tilt_axis.py` measures the axis and writes a corrected alignment for WARP, which rebuilds
   the volumes. `scripts/data/crop_to_images.py` cuts a volume that was rebuilt in a wider box.
2. `scripts/register_volumes.py` registers MM in LM, and HM in MM and in LM.
3. `scripts/measure_link_errors.py` gives the errors, and `scripts/chain_to_low_mag.py` writes the table, the
   figure and the result for the viewer.
