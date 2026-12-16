# Benchmark on HM volumes rebuilt like MM

The first benchmark (`benchmarks/synthetic_accuracy.py`) derives HM from MM itself. This one
uses two separate reconstructions of each HM tilt series: the supplied HM volume (11 Å) and
the version rebuilt at the MM voxel size (40 Å, `data/hm_as_mm/deconv`, see `data.md`).

## How a case is made

1. The 14 rebuilt volumes and their mirrored copies (in x and in y) are laid out as 42 tiles
   in a 3.5 × 4.0 × 0.6 µm volume. The weak outer edges fade out.
2. The tile that belongs to the HM volume is turned (up to 3° tilt, 5° in plane), scaled (up
   to 4 %) and shifted. Every tile has its own random place and depth.
3. Detail is weakened and independent noise added, both as measured at the 10 reliably
   registered places in the real MM. Whatever the real MM shows beyond a weakened copy of the
   rebuilt volume counts as noise. Real MM keeps much less detail in depth than in xy.
4. An off-centre piece of the HM volume, 200 to 400 nm wide and 75 nm deep, is searched with
   the unchanged pipeline.

The supplied and the rebuilt volumes share the middle of their boxes up to a constant offset of
(-4.6, -4.6, 5.5) Å and have the same scale. Two methods agree on this within 1 Å in xy and
3 Å in depth, so the known answers are exact to about that level.

## Results

14 volumes × 5 movements per condition, seed 200.
On target means at most 40 Å off in xy and 80 Å in depth.

| Condition | On target | Accepted | Accepted but off | xy median / 95 % | depth median / 95 % |
|---|---|---|---|---|---|
| 400 nm pieces | 70 of 70 | 70 | 0 | 2.7 / 4.4 Å | 5.6 / 9.2 Å |
| 300 nm pieces | 70 of 70 | 70 | 0 | 3.9 / 6.2 Å | 7.1 / 12.0 Å |
| 200 nm pieces | 70 of 70 | 61 | 0 | 6.5 / 10.5 Å | 9.9 / 19.3 Å |
| No added noise | 70 of 70 | 70 | 0 | 1.7 / 3.0 Å | 2.5 / 6.7 Å |
| Double the noise | 69 of 70 | 22 | 0 | 7.3 / 12.1 Å | 14.8 / 29.5 Å |

![Errors per condition](figures/tiltstack_benchmark.png)

With `--absent`, every copy of the searched volume is left out, so no true match exists.
None of these 70 pieces was accepted. That run used the rule
before the depth uncertainty was added, which can only reject more.

## Depth uncertainty

The pipeline gives a depth uncertainty that 90 % of the true errors should stay below. Here 90 %
stay below about 0.3 times that value, in every condition (0.25 to 0.32). So it follows the
difficulty of a condition but is about three times too large for these volumes. Within one
condition it hardly predicts which case has the larger error (rank correlation -0.13 to 0.36).

## What it does not show

- **Choosing the right depth is easier than in the real data.** The same pieces searched in the
  real MM reach similar correlations (median 0.32 here, 0.31 real), but the second-best depth
  reaches 75 % of the best one there and only 15 % here. So these errors describe the precision
  around the correct depth, not how often the search picks a wrong depth in real data.
- HM and its rebuilt version come from the same tilt images and share their noise and
  artefacts, which is part of the reason: with volumes from alternating tilts, finding the depth
  is harder, but still easier than in the real data (see `uncertainty.md`).
- The depth uncertainty above should not be tightened on these results, as long as depth is
  easier here than in the real data. `uncertainty.md` describes the estimate for xy.
- Only the volumes before IsoNet were tested.
