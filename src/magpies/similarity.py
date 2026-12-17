"""Score placements with check_correlations_3d of the hackathon organisers.

Their package is not a dependency. Get https://github.com/rosalindfranklininstitute/
ML4MicroscopyHackathon3, put its src folder on the PYTHONPATH and install the extra
"scores", which adds scikit-image.
"""

from importlib import import_module

import numpy as np
from numpy.typing import ArrayLike

from magpies.export import to_organiser_transform
from magpies.geometry import Similarity

MARGIN = 25  # voxels of the fixed volume to keep around the moving one


def organiser_scores(
    moving: np.ndarray,
    moving_voxel: ArrayLike,
    fixed: np.ndarray,
    fixed_voxel: ArrayLike,
    placement: Similarity,
) -> tuple[float, list[float]]:
    """Mean structural similarity, and that of each image the mean is made of.

    Their function returns only the mean, so the images are noted while it runs.
    """
    compare = import_module("hackathon_alignment.compare")

    matrix = to_organiser_transform(placement, moving_voxel, fixed_voxel)
    # Only the surroundings of the placement: their function copies what it gets.
    corners = np.array(np.meshgrid(*[(0, n - 1) for n in moving.shape])).reshape(3, -1)
    reached = matrix[:3, :3] @ corners + matrix[:3, 3:]
    first = np.maximum(np.floor(reached.min(1)).astype(int) - MARGIN, 0)
    end = np.maximum(np.ceil(reached.max(1)).astype(int) + MARGIN, first + 1)
    part = fixed[tuple(slice(a, b) for a, b in zip(first, end, strict=True))]
    matrix[:3, 3] -= first

    original = compare.compare_structural_similarity_2d
    images = []

    def noted(*pair):
        images.append(float(original(*pair)))
        return images[-1]

    compare.compare_structural_similarity_2d = noted
    try:
        # Their function changes its input, so it gets copies.
        mean, _ = compare.check_correlations_3d(
            np.array(part, dtype=np.float64),
            (np.array(moving, dtype=np.float64), matrix),
        )
    finally:
        compare.compare_structural_similarity_2d = original
    return float(mean), images
