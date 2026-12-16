# HM in LM through MM

Every HM volume is placed in LM by chaining two registrations, HM in MM and MM in LM, and gets
a 90 % error bound in x, y and z.

**Result:** all 14 HM volumes have a place in LM, with 90 % bounds of about 9 to 10 nm in x, 4 to
7 nm in y and 33 to 40 nm in depth. An LM voxel is 14 nm. MM in LM causes more of the error than HM
in MM, in every volume and direction. Matching HM in LM directly confirms x and y for 13 of 14
volumes, but not the depth.

**The depth bound is too small.** It covers random errors only. LM and MM bend features into arcs, and
HM registered in LM directly lands 143 nm higher on average, which is unexplained. A trial with MM
150 nm higher was worse, by score and by eye ([details](#why-the-depth-in-lm-is-uncertain)).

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
| HM in MM | 2 to 6 Å | 2 to 6 Å | 34 Å | x, y: `spread.in_plane` of each placement. Depth: difference to a second registration of IsoNet volumes (without 010) |
| HM in MM, second depths of 001 and 010 | 49 Å | 20 Å | 34 Å | these have no `spread`; x, y: distance to the positions predicted from image shift (without 001) |
| MM in LM | 53 Å | 24 Å | 199 Å | shifts left in 41 of 49 patches as large as an HM volume, combined with the difference to the registration of the IsoNet volumes |

Rotation and scale of MM in LM: 0.30°, 0.36° and 0.05° about x, y and z, and 0.12 %. They combine the
rotation and scale common to the patch shifts with the difference to the IsoNet registration.

- `spread.in_plane` is the length that 90 % of the errors in xy stay below. It is split equally between
  x and y (divided by 2.146). It is usually somewhat too small and leaves out local distortions, but
  even twice the value would hardly change the bounds, because MM in LM dominates.
- A placement without a finite `spread` falls back to the distance from the image shift. That is an upper
  estimate, since it contains the error of the image shift. The column `hm_in_mm_xy_error` in
  `placements.csv` says which one was used.
- The IsoNet volumes come from the same tilt images, so that comparison misses errors both share.
- The automatic depth uncertainty (8 to 27 Å, 90 %) is not used. It only covers the surroundings
  of the depth that was found.

## Placements

Centre of the supplied HM volume in LM voxels, 90 % bound in nm. "Direct" is the centre found by
registering HM in LM minus the chained one, in nm. The full table, also in Å, is `placements.csv`.

| HM | x | y | z | ± x | ± y | ± z | Direct x, y | Direct z | Flag |
|---|---|---|---|---|---|---|---|---|---|
| 001 | 553.8 | 714.2 | 485.7 | 9 | 5 | 34 | -3, -8 | 321 | two depths, y just outside |
| 001, second depth | 553.8 | 714.3 | 489.6 | 12 | 6 | 34 |  |  |  |
| 002 | 546.9 | 634.1 | 484.8 | 9 | 5 | 33 | 23, -5 | 112 |  |
| 003 | 558.0 | 587.9 | 488.2 | 9 | 5 | 35 | 3, -7 | 197 |  |
| 004 | 472.9 | 666.2 | 491.0 | 9 | 4 | 34 | 3, -2 | 6 |  |
| 005 | 488.5 | 752.6 | 482.4 | 10 | 6 | 35 | 6, -2 | 96 |  |
| 006 | 404.0 | 769.6 | 477.9 | 10 | 7 | 40 | 7, 0 | 36 |  |
| 007 | 399.3 | 703.4 | 484.9 | 10 | 6 | 38 | 18, -6 | 165 |  |
| 008 | 392.7 | 575.0 | 483.5 | 10 | 6 | 39 | 13, -1 | 138 |  |
| 009 | 481.3 | 619.0 | 489.8 | 9 | 5 | 34 | 2, -9 | 209 | y just outside |
| 010 | 635.8 | 616.2 | 489.2 | 10 | 5 | 38 | 12, -6 | 190 | two depths |
| 010, second depth | 636.2 | 616.1 | 485.7 | 13 | 6 | 38 |  |  |  |
| 011 | 636.8 | 680.7 | 487.5 | 10 | 5 | 38 | 14, -2 | 52 |  |
| 012 | 566.1 | 782.5 | 486.0 | 10 | 6 | 37 | 16, -7 | 263 |  |
| 013 | 639.2 | 745.2 | 486.8 | 10 | 6 | 39 | – | – | not found directly |
| 015 | 400.4 | 526.4 | 487.9 | 10 | 6 | 40 | 18, 2 | 70 |  |

- **001 and 010** fit two depths in MM. Both are listed; the difference (55 and 49 nm) is larger than
  the bound, which holds only if the depth is the right one. For 001 the second depth is a shift of the stored
  placement, for 010 it is the placement found with the IsoNet volumes.
- MM in LM dominates in x, y and depth.

## Closure: HM registered in LM directly

`register_volumes.py` with LM slices 390 to 590 and the HM volumes rebuilt at 40 Å, which are 400 nm
deep (`data/hm_as_mm/deconv`). This version was chosen before the runs. The error of the direct match
itself (126 Å in x, 30 Å in y) comes from repeating it with the supplied HM volumes; 8 volumes land
in the same place both times.

- **x and y:** 13 of 14 volumes are found within 23 nm of the chained place, with no hint from MM.
  11 of these 13 are inside the combined 90 % bound; 001 and 009 are just outside in y.
  013 is found elsewhere and correctly marked unreliable.
- 12 of the 13 lie at higher x than chained, by 10 nm on average, and 12 at lower y. The cause is not known.
- **Reliability:** the rule accepts only 4 of 14 direct matches (001, 004, 008, 012), and 001, 008 and 012
  of these are 138 to 321 nm away from the chained depth. Its limits were set for HM in MM, so do not
  trust it for the depth of HM in LM.
- **Depth does not close.** The direct depths are 6 to 321 nm higher than the chained ones, and two
  direct runs of the same volume differ by 106 nm (RMS). So LM alone does not determine the depth of
  an HM volume.

`scripts/closure_in_low_mag.py` then looks only within 60 nm of the chained depth. HM still prefers a
higher place in 12 of 14 volumes, often at the edge of that range. Two controls narrow this down:

- The same boxes cut from MM stay within 21 nm in depth, and 8 of 14 do not move. So a box of this size
  can be enough, and MM in LM holds at these places.
- HM compared with MM the same way stays at the stored depth in 12 of 14 volumes (001 and 010 move).
  With only the coarse detail that LM shows, 7 of 14 move, by 10 to 41 nm and to lower places, so
  coarse detail is a weak guide to depth, but the direction is the opposite one.

Averaged over all 14 volumes, HM fits LM best about 50 nm above the chained depth (score 0.27, 0.25 at
the chained depth), and the 13 direct matches lie 143 nm above it on average.

## Why the depth in LM is uncertain

In the viewer MM looks too low in LM. What we checked:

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
- Still open: why HM registered directly lands higher, and how far the depth can be off.
- A shift in depth goes with one in x: 70 nm up needs about 28 nm in x. So the x bound may be too small as well.
- Arcs like these are typical of an error in the tilt alignment across the tilt axis. This is an
  interpretation, not tested. If it holds, LM and MM need a corrected alignment and a new reconstruction.
- The turning points assume that both tilt series are symmetric about the same direction.
- HM in MM is not affected: its depth profile has a single clear peak at the stored depth.

**Weak link per volume:** depth of MM in LM for all; in addition the depth in MM for 001 and 010.

## Overlap between HM volumes

No two HM footprints overlap in x and y, so relative placements cannot be checked against each
other. The closest pair is 002 and 003, about 18 nm apart.

## Checking with hand-picked landmarks

Not done yet: this needs features picked by hand. It uses napari and a scene as described in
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

- Coordinates are voxel indices counted from 0 in the supplied HM volume (11 Å) and in the deep MM
  volume (40 Å, 302 slices), not in the supplied MM volume.
- `--zyx` reads every triple in the order z, y, x, as napari exports points. Pick in each volume opened
  on its own without a scale; the Magpies viewer shows Å in the reference volume instead.
- "placement" is the distance between the registered HM feature and the one in MM. "landmarks
  alone" predicts each feature from a fit to the others, which shows the clicking error. The
  placement is in doubt if its distances are clearly larger. Four features are the minimum;
  with few of them the second number is too large, because the fit itself is uncertain.
