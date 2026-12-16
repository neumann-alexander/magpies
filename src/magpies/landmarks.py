"""Check a placement with features picked by hand in both volumes."""

import csv
from dataclasses import dataclass
from os import PathLike

import numpy as np
from numpy.typing import ArrayLike

from magpies.geometry import Similarity

COLUMNS = [f"{level}_{axis}" for level in ("hm", "mm") for axis in "xyz"]


@dataclass(frozen=True)
class Landmarks:
    """The same features in both volumes, as (n, 3) positions (x, y, z) in Å."""

    names: list[str]
    hm: np.ndarray
    mm: np.ndarray

    @classmethod
    def read(
        cls,
        path: str | PathLike[str],
        hm_voxel: ArrayLike,
        mm_voxel: ArrayLike,
        zyx: bool = False,
    ) -> "Landmarks":
        """Read voxel indices. zyx: every column triple is in the order z, y, x."""
        with open(path, newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            rows = list(reader)
        missing = {"feature", *COLUMNS} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} has no column {', '.join(sorted(missing))}")
        index = np.array([[float(r[c]) for c in COLUMNS] for r in rows])
        hm, mm = index.reshape(-1, 2, 3).transpose(1, 0, 2)
        if zyx:
            hm, mm = hm[:, ::-1], mm[:, ::-1]
        return cls([r["feature"] for r in rows], hm * hm_voxel, mm * mm_voxel)


def write_picked(path: str | PathLike[str], hm: ArrayLike, mm: ArrayLike) -> None:
    """Save voxel indices [z, y, x], as napari gives them; point n in HM is n in MM."""
    if len(hm) != len(mm):
        raise ValueError(f"{len(hm)} points in HM but {len(mm)} in MM")
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["feature", *COLUMNS])
        for number, (a, b) in enumerate(zip(hm, mm, strict=True), start=1):
            writer.writerow([number, *a[::-1], *b[::-1]])


def fit_similarity(moving: np.ndarray, fixed: np.ndarray) -> Similarity:
    """Least-squares rotation, scale and shift between (n, 3) points (Umeyama 1991)."""
    if len(moving) < 3:
        raise ValueError("the fit needs at least three landmarks")
    middle, target = moving.mean(0), fixed.mean(0)
    a, b = moving - middle, fixed - target
    if np.linalg.matrix_rank(a, tol=1e-6 * np.abs(a).max()) < 2:
        raise ValueError("the landmarks lie on a line")
    u, strength, vt = np.linalg.svd(b.T @ a)
    sign = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    scale = (strength * sign).sum() / (a**2).sum()
    matrix = np.eye(4)
    matrix[:3, :3] = scale * (u * sign) @ vt
    matrix[:3, 3] = target - matrix[:3, :3] @ middle
    return Similarity(matrix)


def leave_one_out(moving: np.ndarray, fixed: np.ndarray) -> np.ndarray:
    """Error (n, 3) of every landmark under the fit to all the others."""
    errors = []
    for i in range(len(moving)):
        others = np.arange(len(moving)) != i
        fit = fit_similarity(moving[others], fixed[others])
        errors.append(fit.apply(moving[i : i + 1])[0] - fixed[i])
    return np.array(errors)


@dataclass(frozen=True)
class Distances:
    """Sideways and depth distance of every landmark, and their RMS, in Å."""

    xy: np.ndarray
    z: np.ndarray
    rms_xy: float
    rms_z: float


def summary(errors: np.ndarray) -> Distances:
    xy, z = np.hypot(errors[:, 0], errors[:, 1]), np.abs(errors[:, 2])
    return Distances(
        xy, z, float(np.sqrt((xy**2).mean())), float(np.sqrt((z**2).mean()))
    )
