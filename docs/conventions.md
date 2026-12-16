# Coordinate conventions

**Positions** are (x, y, z) in Å, in a right-handed system. A positive rotation
about z turns x towards y.

**Arrays** are indexed `[z, y, x]`, as MRC files store them. The centre of voxel
`[0, 0, 0]` is the position (0, 0, 0), so voxel `[k, j, i]` sits at
(i, j, k) × voxel size.

**Transforms** are 4×4 matrices acting on column vectors. `a @ b` applies `b` first.
A registration HM→MM maps positions in the HM volume to positions in the MM volume.

**MRC header origin:** it is read but not used in positions. It is zero in all
supplied MM, HM and LM volumes.

**WARP and IsoNet volumes** share the same axes in MM, LM and all 14 HM volumes: their slices
match directly, and not when one of them is mirrored in x or y. Whether the supplied volumes have the true handedness of
the cell is unknown.

**Tilt:** all levels were reconstructed with the same tilt offset (-16°) and nearly the same
tilt axis (84.0° for HM, 84.1° for MM and LM). HM volumes therefore lie almost parallel to
MM, and the search only has to cover small tilts.

## From image shift to MM position

Stage position is the same for all levels, so image shift alone separates the HM volumes.
Image shift is in µm as in the MDOC file, taken from the untilted image:

    (x, y) in Å = matrix @ image shift + offset

    matrix = [[-4680, 9132], [8494, 4334]] Å/µm     offset = (11378, 34626) Å

- The determinant is negative, so the shift axes are mirrored relative to the volume. They
  are rotated and 3.5° away from perpendicular, so a rotation and a scale are not enough.
- The MDOC files do not contain this matrix. `magpies.image_shift` fits it to at least three
  trusted placements. The values above are for this dataset.
- It gives x and y only. Depth comes from the image search.
