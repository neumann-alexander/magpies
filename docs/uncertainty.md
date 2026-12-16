# How precise a placement is

`placement_uncertainty` in `src/magpies/uncertainty.py` gives every placement two values in Å:
the mean error over the HM volume in xy and in depth that 90 % of such placements should stay
below. They are stored as `spread` in the result files.

## How it works

At the best placement, the pulls of the separate parts of HM on position, rotation and scale
cancel out. HM is divided into blocks 50 nm wide, and the scatter of their pulls is compared
with how sharply the match is peaked (the sandwich estimator). Nothing in it was fitted to
benchmark results.

It describes one maximum only. A placement at a wrong depth can still look precise, so it does
not replace the reliability rule, and the rule does not use it.

MM within 80 Å of its faces is left out, because filtering distorts it there.

## Test against true errors

14 volumes × 5 movements per row. Seed 300, and for the
first benchmark also seed 301. The ratio is the 90th percentile of true error divided by estimate,
for the cases on target with a finite estimate. 1 is ideal, and our target is a factor of at most 2.

| Benchmark | On target | Accepted | Accepted but off | No finite estimate | xy ratio | depth ratio |
|---|---|---|---|---|---|---|
| First, standard, seed 300 | 68 of 70 | 61 | 0 | 4 | 1.1 | 1.6 |
| First, standard, seed 301 | 67 of 70 | 63 | 0 | 5 | 1.3 | 1.7 |
| First, faint structures, seed 300 | 31 of 70 | 24 | 1 | 5 | 1.4 | 1.4 |
| First, faint structures, seed 301 | 34 of 70 | 29 | 3 | 7 | 1.5 | 1.9 |
| Rebuilt volumes, 400 nm | 70 of 70 | 70 | 0 | 0 | 1.1 | 1.0 |
| Rebuilt volumes, 300 nm | 70 of 70 | 70 | 0 | 0 | 1.2 | 1.2 |
| Rebuilt volumes, 200 nm | 70 of 70 | 62 | 0 | 0 | 1.2 | 1.3 |
| Alternating tilts, 400 nm | 70 of 70 | 65 | 0 | 0 | 1.2 | 1.4 |
| Alternating tilts, 300 nm | 64 of 70 | 46 | 0 | 0 | 1.0 | 1.4 |
| Alternating tilts, 200 nm | 44 of 70 | 6 | 0 | 0 | 1.3 | 1.2 |
| Alternating tilts, 300 nm, double noise | 27 of 70 | 1 | 0 | 0 | 1.1 | 2.2 |
| Alternating tilts, 300 nm, 256 nm thick | 65 of 70 | 50 | 0 | 0 | 3.8 | 2.6 |

The estimate is usually too small: in most rows 70 to 85 % of the xy errors stay below it, and
50 to 75 % of the depth errors, instead of 90 %.

The other rows ran before MM near its faces was left out. Their pieces lie well inside the
artificial MM, so this should not change them, but they were not rerun. An earlier run of the
faint cases with seed 300 (`first-faint`) had 38 on target and 28 accepted, 2 of them off. Only the
error estimate changed in between, so differences of this size can come from the run alone.

## Not a replacement for the reliability rule

In `first-faint`, a limit on this estimate (40 Å in xy, 80 Å in depth) would have caught both wrong
matches. In the two later runs it caught none of the four, and it rejected 22 good matches over all
four runs. It was therefore not added to the rule. With faint structures, about one in ten accepted
matches can be off in depth (3 of 29 on the fresh cases).
All six were 83 to 186 Å off and scored 0.14 or less.

## Alternating tilts

`--hm thin-half` and `--hm thick-half` build the HM piece from every second tilt and the
artificial MM from the other tilts. They
share no image and no noise.

- Finding the depth is harder than with shared images: for 300 nm pieces the second-best depth
  reaches 28 % of the best one instead of 13 %. For the same pieces in the real MM it was 75 %, so
  the real data still looks more ambiguous.
- Each volume holds only half the images, which makes these cases noisier than real HM.
- 256 nm thick pieces come out turned about the tilt axis, by up to 2° and similarly in all five
  movements of a volume. Their xy errors (median 21 Å) are up to four times the estimate. Streaks
  from the sparser tilts, which run in different directions in the two volumes, may be the cause.
  This has not been tested. The current real placements also use thick volumes, but with all tilts.

## Real placements

Estimates for the current placements, at the depth they have:

| HM | xy (Å) | depth (Å) | HM | xy (Å) | depth (Å) |
|---|---|---|---|---|---|
| 001 | 6 | 24 | 008 | 3 | 6 |
| 002 | 6 | 16 | 009 | 5 | 11 |
| 003 | 5 | 12 | 010 | 9 | 22 |
| 004 | 5 | 12 | 011 | 13 | 43 |
| 005 | 5 | 14 | 012 | 5 | 17 |
| 006 | 4 | 5 | 013 | 5 | 8 |
| 007 | 3 | 7 | 015 | 3 | 6 |

The depths of 001 and 010 are still undecided, and these values do not settle them. Local
distortions between HM and MM are not included either.
