# Viewer

Shows LM, MM and HM volumes together in one coordinate system in napari. `magpies view` converts
registered volumes and opens them (see the [README](../README.md)). It prints which device
draws; `llvmpipe` means slow software rendering.

In the panel on the right:

- **Result** switches between registrations, for example metadata prediction and
  final result.
- **Reconstruction** switches between WARP and IsoNet.
- **Go to** centres on a volume at its mid-depth.
- **Colour overlay** shows HM in green on top of the rest in magenta. Where both
  match, the image is grey; green and magenta fringes mean HM is misplaced.
- **Checkerboard** alternates tiles of the volume chosen under **Go to** and the one chosen under
  **Compare with**: the volume it is registered to (HM with MM, MM with LM), or the reference volume
  of the scene (HM with LM, through the chained placement). The four corner tiles come from the
  **Go to** volume. Both are filtered to the same detail and averaged in depth over 20 nm in MM or
  70 nm in LM. If a membrane makes a step at a tile edge, the volume is misplaced there. Switch
  **Result** to compare placements. HM is only about 43 LM voxels wide, so HM with LM shows just the
  largest structures, such as the ice in 002 and 006.
- **Detail** sets how the checkerboard is filtered. "matched" filters both volumes to the same detail
  and is the one to judge a placement with. "full" keeps the fine detail of the **Go to** volume, which
  shows what it adds. It takes about 6 s with MM and 35 s with LM. MM in LM is too large for that and keeps half its sampling in x and y.

To compare results, use **Go to** first and then switch **Result**: choosing
**Go to** again centres on the moved box, which hides the jump.

The slider keeps its depth when you switch **Result**. If a volume moved in depth, choose
another volume under **Go to** and come back, or you may see little of it.

The slider below the image moves through depth. The eye icons hide layers: hiding an
HM volume shows the MM data underneath, which is the quickest check of a placement.

`python examples/make_demo_scene.py mm.mrc folder` builds a demo. Open it with
`magpies view --scene folder/scene.json --results folder/exact.json folder/shifted.json`. Its HM
volumes are cut from MM itself, so "exact" blends in and "shifted" is wrong on purpose by 72 nm.

## Show other data

1. Convert each tomogram: `python -m magpies.pyramid volume.mrc volume.zarr`
2. List the volumes in a scene file. Paths are relative to that file.

   ```json
   {
     "reference": "MM",
     "volumes": {
       "MM": {"level": "MM", "images": {"IsoNet": "MM.zarr"}},
       "HM_01": {"level": "HM", "images": {"IsoNet": "HM_01.zarr"}}
     }
   }
   ```

3. Write each registration result with `magpies.scene.Result(...).save(path)`. It
   holds one 4x4 matrix per pair, following [conventions.md](conventions.md).
   Chains such as HM→MM→LM are combined automatically.
4. Draw the map of all outlines:
   `python -m magpies.overview scene.json result.json map.png`

## How it works

- Tilted volumes are cut exactly along the MM slice. napari alone would show a
  slightly wrong plane for them.
- Zooming out uses coarser copies in x and y. Depth always keeps full resolution.
- Up to 16 GB of recently viewed data stays in memory.
- The 3D view works but shows only the coarsest copy.
