"""Add scores of the organisers' check_correlations_3d to a registration result.

Every record gets "ssim" for its placement and for the mirrored volume in the same place
as a control, which `magpies report` lists, and "ssim_images" with the three images
behind the score. Needs their package, see magpies.similarity, and scikit-image.

Usage: python scripts/score_with_organisers.py hm_in_mm.json --out scored.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from magpies.geometry import Similarity
from magpies.io.mrc import read_volume
from magpies.records import fixed_path, fixed_voxel_size
from magpies.similarity import organiser_scores


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(arguments)
    run = json.loads(args.results.read_text())
    fixed, fixed_voxel = read_volume(fixed_path(run)).data, fixed_voxel_size(run)
    for record in run["results"]:
        stored = record.get("voxel_size")
        moving = read_volume(record["hm"], stored and stored[0])
        placement = Similarity(np.array(record["transform"]))
        record["ssim"], record["ssim_images"] = {}, {}
        for name, data in (
            ("This placement", moving.data),
            ("Mirrored", moving.data[:, :, ::-1]),
        ):
            mean, images = organiser_scores(
                data, moving.voxel_size, fixed, fixed_voxel, placement
            )
            record["ssim"][name], record["ssim_images"][name] = mean, images
        print(Path(record["hm"]).stem, record["ssim"], flush=True)
    args.out.write_text(json.dumps(run, indent=1) + "\n")


if __name__ == "__main__":
    main()
