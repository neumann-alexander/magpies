# Search log: what we tried, why, and what came out

The search and refinement of high mag (HM) in medium mag (MM) and of MM in low mag (LM).
Usage is in the [README](../README.md), the second benchmark in
[tiltstack-benchmark.md](tiltstack-benchmark.md), the data in [data.md](data.md).

Targets: at most 40 Å error in xy and 80 Å in depth, under one minute per volume, and
failures must be flagged.

## Where things stand

These results are for volumes with the supplied tilt axis. With the corrected axis all 14 HM volumes pass the
automatic checks, see [hierarchy.md](hierarchy.md).

- All 14 HM volumes and MM in LM are placed from the images alone.
- 12 of 14 HM placements are marked reliable. 001 and 010 are not, because of their depth.
  These flags were set by hand from the depth check below. The automatic rule also flags 004
  and 005, where a second depth fits almost as well.

## Steps

| Step | Why | Result |
|---|---|---|
| Search in 2D projections, then refine in 3D | A full 3D search over position and rotation is too slow | All 14 volumes placed, fitted scale 1.03 to 1.04 |
| Mirrored volumes as a control | A mirrored volume has no right place, so any accepted one is a false match | 0 of 14 accepted |
| Search in the deeper MM | The supplied MM cuts off part of the sample | 005, 006 and 007 moved by 52 to 87 nm |
| Compare with the recorded image shift | It is independent of the images, so the search does not use it | 13 of 14 agree within 10 nm in xy; says nothing about depth |
| Redo a fit if its projections match worse than the volume | 001 had slid along a slanted membrane | 001 corrected in xy |
| Place MM in LM | Connects the last two magnifications | Accepted, mirrored control rejected; about 14 to 18 nm left at one edge, unexplained |
| Try ±10° first, all rotations only if no place stands out | 80 s per volume missed the target | About 9 s, same 14 placements; volumes turned by 90° are still found |
| Error bar for the depth | Some accepted synthetic volumes had a wrong depth | Catches 3 of 5 wrong ones, too optimistic on real data |
| Use HM rebuilt 256 nm thick | The supplied HM is only 75 nm thick | Solves most depth problems, see below |
| Compare the upper and lower half of HM | 001 and 010 passed every other check although their depth was unclear | Flags both, see below |

## Accuracy on synthetic volumes

Volumes cut from the MM tomogram at known places, with added noise. On target means within
both error targets. "Fainter" keeps less of the structure.

| Test | On target | Median error xy | Median error depth |
|---|---|---|---|
| Supplied MM, 70 cases | 67 | 3 Å | 9 Å |
| Supplied MM, fainter, 70 cases | 37 | 15 Å | 67 Å |
| Deep MM, HM 75 nm thick, 56 cases | 56 | 2 Å | 8 Å |
| Deep MM, HM 256 nm thick, 56 cases | 56 | 2 Å | 3 Å |
| Deep MM, HM 75 nm thick, fainter, 56 cases | 47 | 5 Å | 18 Å |
| Deep MM, HM 256 nm thick, fainter, 56 cases | 56 | 3 Å | 6 Å |

The volumes have no defocus,
radiation damage or reconstruction artefacts, so errors on real data may be larger. The
degree of fading differs between the two MM volumes, so their fainter rows don't compare.

## Depth

**Cause of the wrong depths.** The supplied HM volumes are 75 nm thick. Moving one up or
down barely changes how well it matches.

**Effect of the thick volumes.** They moved 007 by 85 nm, 010 by 48 nm, 001 by 30 nm and 009
by 17 nm. The other ten moved by less than 10 nm.

**Check.** We let parts of each thick volume find their own depth: upper and lower half, left
and right half, and nine parts sideways.

![Match at every depth](figures/depth_profiles.png)

| Volume | Depth (MM slice) | Finding |
|---|---|---|
| 007 | 83 | All nine parts agree. Hard to judge by eye. |
| 009 | 95 | All nine parts agree, no sign of a tilt. By eye, neither the old nor the new placement looks good. Unexplained. |
| 001 | 87 or 100 | The halves disagree. By eye, the new placement (87) is better. |
| 010 | 94 or 82 | The halves disagree. See below. |

**Automatic check.** Each half is matched at all depths. A placement is flagged if it reaches
less than 95 % of the best match of either half.

- Real volumes: 001 (94.9 %, only just) and 010 (92.3 %) are flagged. We knew these values
  when we set the limit, so they don't confirm it.
- 112 new synthetic volumes: no correct placement was rejected, but the one
  wrong placement that was accepted was not caught. The check misses errors that affect both
  halves alike.

## 010 may be distorted

- In the nine-part check, two of the three left parts fit about 40 nm lower than the rest. The
  viewer shows the same: the left membrane fits the old depth, the bottom right the new one.
- Allowing more tilt in the fit changed nothing.
- By eye, the sample looks distorted there in the lower magnification.
- This would explain why no single placement fits, since the registration only allows shift,
  rotation and one scale. It is not proven.
- 010 stays flagged. A next step would be to check whether the match on
  the left side is strong enough to measure a local shift.

## Tried and dropped

| Idea | Why dropped |
|---|---|
| Counting the projections in every refinement | Worsened the depth at one synthetic site. Now only used to redo suspicious fits. |
| Finer detail to choose between two depths | Barely helped on synthetic volumes. It favoured slice 82 for 010, which the thick volumes don't confirm. |
| Comparing separate levels of detail to find wrong depths | Did not reveal them. |

## Mistakes worth remembering

- The first synthetic volumes for the depth tests were far too faint, so those tests said
  nothing. We repeated them.
- Random noise differs between GPU models. Only compare benchmark runs from the same one.

## Open questions

- Why does 009 look poor although all its parts agree?
- Is 001 at slice 87 or 100?
- Is 010 distorted?
- Why is MM in LM off by 14 to 18 nm at high x and high y?
