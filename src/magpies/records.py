"""Chain, summarise and show the records that registration.py describes."""

import json
import shutil
from os import PathLike
from pathlib import Path

import numpy as np

from magpies.chain import RADIUS_90, Z_90, Link, bound_90, chain, with_in_plane
from magpies.geometry import Similarity
from magpies.io.mrc import read_volume
from magpies.pyramid import write_pyramid
from magpies.resample import volume_centre
from magpies.scene import Result


def _geometry(record: dict) -> tuple[list[int], list[float]]:
    """Shape and voxel size; older records lack them, so ask the volume itself."""
    if "shape" in record:
        return record["shape"], record["voxel_size"]
    volume = read_volume(record["hm"])
    return volume.data.shape, volume.voxel_size


def _link(record: dict, errors: dict | None, own_xy: bool) -> Link | None:
    """One placement with its error, None if there is no estimate of it.

    Without measured errors, the spread of the placement serves for depth as well. It
    then covers neither a wrong depth nor errors of rotation and scale.
    own_xy: take xy from the spread even if there are measured errors.
    """
    spread = record.get("spread") or {}
    in_plane, depth = spread.get("in_plane"), spread.get("depth")
    if errors:
        covariance = np.array(errors["covariance"])
        if own_xy:
            covariance = with_in_plane(covariance, in_plane)
    elif in_plane is None or depth is None:
        return None
    else:
        sideways = (in_plane / RADIUS_90) ** 2
        covariance = np.diag([sideways, sideways, (depth / Z_90) ** 2])
    return Link(
        Similarity(np.array(record["transform"])),
        volume_centre(*_geometry(record)),
        covariance,
        errors.get("rotation_sd_deg", (0.0,) * 3) if errors else (0.0,) * 3,
        errors.get("scale_sd", 0.0) if errors else 0.0,
    )


def chain_records(hm_in_mm: dict, mm_in_lm: dict, errors: dict | None = None) -> dict:
    """Place every HM volume in LM through MM, with 90 % bounds in x, y and z.

    errors: output of scripts/measure_link_errors.py.
    """
    if len(mm_in_lm["results"]) != 1:
        raise ValueError("MM in LM: expected exactly one placement")
    (to_lm,) = mm_in_lm["results"]
    errors = errors or {}
    lm_voxel = mm_in_lm.get("mm_voxel_size")
    if lm_voxel is None:
        lm_voxel = read_volume(mm_in_lm["mm"]).voxel_size
    second = _link(to_lm, errors.get("MM in LM"), own_xy=False)
    second_transform = Similarity(np.array(to_lm["transform"]))
    results = []
    for record in hm_in_mm["results"]:
        first = _link(record, errors.get("HM in MM"), own_xy=True)
        transform = second_transform @ Similarity(np.array(record["transform"]))
        centre = transform.apply([volume_centre(*_geometry(record))])[0]
        known = first is not None and second is not None
        bound = bound_90(chain(first, second).covariance).tolist() if known else None
        checks = [
            f"{link}: {check}"
            for link, r in (("HM in MM", record), ("MM in LM", to_lm))
            for check in r.get("failed_checks", [])
        ]
        results.append(
            {
                "hm": record["hm"],
                "transform": transform.matrix.tolist(),
                "centre_angstrom": centre.tolist(),
                "centre_lm_voxels": (centre / lm_voxel).tolist(),
                "scale": transform.scale,
                "bound90_angstrom": bound,
                "reliable": record["reliable"] and to_lm["reliable"],
                "failed_checks": checks,
            }
        )
    return {
        "moving": "HM",
        "fixed": "LM",
        "through": hm_in_mm["mm"],
        "lm": mm_in_lm["mm"],
        "measured_errors": bool(errors),
        "results": results,
    }


def summary(runs: list[dict]) -> str:
    """One line per placement: position, 90 % errors and whether to trust it."""

    def text(values):
        return " / ".join(f"{v:.1f}" for v in values)

    def error(values):
        return " / ".join(
            "?" if v is None else "<1" if v < 1 else f"{v:.0f}" for v in values
        )

    rows = [
        (
            "volume",
            "placed in",
            "centre x / y / z (voxels)",
            "± xy (Å)",
            "± depth (Å)",
            "reliable",
            "failed checks",
        )
    ]
    for run in runs:
        for r in run["results"]:
            if "bound90_angstrom" in r:
                *sideways, depth = r["bound90_angstrom"] or (None, None)
                centre = r["centre_lm_voxels"]
            else:
                spread = r.get("spread") or {}
                sideways, depth = [spread.get("in_plane")], spread.get("depth")
                centre = r["centre_mm_voxels"]
            rows.append(
                (
                    Path(r["hm"]).stem,
                    f"{run.get('moving', '?')} in {run.get('fixed', '?')}",
                    text(centre),
                    error(sideways),
                    error([depth]),
                    "yes" if r["reliable"] else "NO",
                    ", ".join(r.get("failed_checks", [])),
                )
            )
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    rows.insert(1, tuple("-" * width for width in widths))
    return "\n".join(
        "  ".join(f"{cell:<{width}}" for cell, width in zip(row, widths, strict=True))
        for row in rows
    )


def scene_from_records(
    runs: list[dict], folder: str | PathLike[str]
) -> tuple[Path, Path]:
    """Write the scene and result files for the viewer, and convert the volumes.

    Volumes that the folder already holds are not converted again.
    """
    folder = Path(folder)
    volumes, transforms, doubtful = {}, {}, []

    def add(level, path, name):
        volumes[name] = {"level": level, "images": {"supplied": f"{name}.zarr"}}
        target = folder / f"{name}.zarr"
        if not target.exists():
            volume = read_volume(path)
            # An interrupted conversion must not pass for a finished one.
            partial = folder / f"{name}.partial.zarr"
            shutil.rmtree(partial, ignore_errors=True)
            write_pyramid(volume.data, volume.voxel_size, partial)
            partial.rename(target)

    folder.mkdir(parents=True, exist_ok=True)
    for run in runs:
        if not {"moving", "fixed"} <= run.keys():
            raise ValueError(
                'a registration does not say what is "moving" and "fixed"; '
                "was it written by magpies register-...?"
            )
        add(run["fixed"], run["mm"], run["fixed"])
        for record in run["results"]:
            level = run["moving"]
            name = Path(record["hm"]).stem if level == "HM" else level
            add(level, record["hm"], name)
            transform = Similarity(np.array(record["transform"]))
            transforms[name, run["fixed"]] = transform
            if not record["reliable"]:
                doubtful.append(name)
    levels = {v["level"] for v in volumes.values()}
    reference = "LM" if "LM" in levels else "MM"
    scene = folder / "scene.json"
    content = {"reference": reference, "volumes": volumes}
    scene.write_text(json.dumps(content, indent=2) + "\n")
    label = "registered"
    if doubtful:
        label += f" (unreliable: {', '.join(doubtful)})"
    result = folder / "result.json"
    Result(label, transforms).save(result)
    return scene, result
