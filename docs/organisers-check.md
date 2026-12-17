# Scores from the organisers' check

Scores from `check_correlations_3d` of ML4MicroscopyHackathon3 (commit 07daee4), run with its code unchanged.
1 means identical, about 0 means nothing in common.

## High mag in medium mag (G04_L15_ts_014)

| High-mag volume | Image 1 | Image 2 | Image 3 | SSIM |
|---|---|---|---|---|
| G04_L15_ts_001 | 0.172 | 0.179 | 0.186 | **0.179** |
| G04_L15_ts_002 | 0.227 | 0.181 | 0.196 | **0.201** |
| G04_L15_ts_003 | 0.191 | 0.200 | 0.211 | **0.201** |
| G04_L15_ts_004 | 0.172 | 0.186 | 0.196 | **0.185** |
| G04_L15_ts_005 | 0.165 | 0.161 | 0.170 | **0.165** |
| G04_L15_ts_006 | 0.138 | 0.130 | 0.125 | **0.131** |
| G04_L15_ts_007 | 0.189 | 0.181 | 0.180 | **0.183** |
| G04_L15_ts_008 | 0.175 | 0.199 | 0.189 | **0.188** |
| G04_L15_ts_009 | 0.226 | 0.223 | 0.190 | **0.213** |
| G04_L15_ts_010 | 0.196 | 0.193 | 0.193 | **0.194** |
| G04_L15_ts_011 | 0.171 | 0.161 | 0.163 | **0.165** |
| G04_L15_ts_012 | 0.200 | 0.202 | 0.205 | **0.202** |
| G04_L15_ts_013 | 0.161 | 0.163 | 0.169 | **0.164** |
| G04_L15_ts_015 | 0.213 | 0.204 | 0.205 | **0.208** |
| **Average of 14** | | | | **0.184** |

## Medium mag in low mag (G04_L15_ts_016)

| Medium-mag volume | Image 1 | Image 2 | Image 3 | SSIM |
|---|---|---|---|---|
| G04_L15_ts_014 | 0.157 | 0.150 | 0.117 | **0.141** |

## How to read them

- **Comparison with a wrong answer:** with mirrored volumes in the same place, high mag in medium mag averages 0.035, and medium mag in
  low mag scores 0.128.
- **Images:** the function compares three images per volume, each the sum of about 10 slices, and returns their mean. We
  wrote down the three values while it ran.
- **Volumes:** WARP reconstructions, not IsoNet. We rebuilt low mag and medium mag from the supplied tilt series, with a
  corrected tilt axis, and medium mag also in a deeper box. High mag is as supplied, except ts_006, which we rebuilt with a
  corrected tilt axis. The scores are therefore not those of the supplied low-mag and medium-mag files.
- **Transforms:** similarity transforms (shift, rotation, one scale), converted to voxel indices in z, y, x order.
- **The larger volume** was cut to the surroundings of the smaller one before scoring, to save time.
- **Effect of the corrected tilt axis:** the average over all 14 volumes rose from 0.160 to 0.184. It rose for 11 volumes, stayed
  the same for 006 and 008, and fell for 015 (from 0.239).

To repeat this, you need their code and the rebuilt volumes, which are not in this repository. The
[README](../README.md#scores-from-the-organisers-check) says how to get both. `magpies report` lists the scores that
`scripts/score_with_organisers.py` adds.
