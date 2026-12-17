"""Chain, summarise and show the records that registration.py describes."""

import json
import re
import shutil
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import numpy as np

from magpies.chain import RADIUS_90, Z_90, Link, bound_90, chain, with_in_plane
from magpies.flags import closure_flags, group_flags, placement_flags
from magpies.geometry import Similarity
from magpies.io.mrc import read_volume
from magpies.pipeline import failed_checks
from magpies.pyramid import write_pyramid
from magpies.registration import TUNED_VOXEL
from magpies.resample import volume_centre
from magpies.scene import Result

LEGEND = (
    "± is the estimated error: about 90 % of placements should be closer than this.\n"
    "It assumes that the right place and depth were found, which the checks test."
)
NOT_RECORDED = "not recorded"
ALL = "all volumes"


@dataclass(frozen=True)
class Placement:
    """What a report says about one volume; errors in Å, None if there is no estimate.

    centre: in voxels of the larger volume.
    sideways: the error in xy as one distance, or separately for x and y.
    """

    name: str
    pair: str
    centre: list[float]
    sideways: list[float | None]
    depth: float | None
    reliable: bool
    failed_checks: list[str]
    flags: list[dict]


def fixed_path(run: dict) -> str:
    """File of the larger volume."""
    return run["lm"] if "lm" in run else run["mm"]


def fixed_voxel_size(run: dict) -> list[float]:
    """In Å; older files lack it, so ask the volume itself."""
    stored = run.get("lm_voxel_size" if "lm" in run else "mm_voxel_size")
    return list(stored or read_volume(fixed_path(run)).voxel_size)


def pair(run: dict) -> str:
    """For example "HM in MM"; older files lack it, then folder names may tell."""

    def level(key, path):
        named = re.findall(r"(high|medium|low)[ _-]?mag", str(path).lower())
        guess = {"high": "HM", "medium": "MM", "low": "LM"}[named[-1]] if named else "?"
        return run.get(key, guess)

    first = run["results"][0]["hm"] if run["results"] else ""
    return f"{level('moving', first)} in {level('fixed', fixed_path(run))}"


def _failed_checks(run: dict, record: dict) -> list[str]:
    """The recorded checks; for older files they are repeated from the scores."""
    if record["reliable"] or "failed_checks" in record:
        return record.get("failed_checks", [])
    evidence = [
        record.get(key)
        for key in (
            "runner_up",
            "score",
            "depth_rival",
            "projection_score",
            "depth_uncertainty",
            "halves_agreement",
        )
    ]
    try:
        voxel = fixed_voxel_size(run)
    except (OSError, ValueError):
        return [NOT_RECORDED]
    uncertainty = evidence[4]
    evidence[4] = (
        np.inf if uncertainty is None else uncertainty / voxel[0] * TUNED_VOXEL
    )
    if None in evidence:
        return [NOT_RECORDED]
    return failed_checks(*evidence) or [NOT_RECORDED]


def flags_of(run: dict, record: dict) -> list[dict]:
    """The recorded flags; for older files they are found from what they hold."""
    if "flags" in record or "through" in run:
        return record.get("flags", [])
    try:
        shape, voxel_size = geometry(record)
        voxel = run.get("mm_voxel_size") or read_volume(run["mm"]).voxel_size
        return placement_flags(
            {**run, "mm_voxel_size": voxel},
            {**record, "shape": shape, "voxel_size": voxel_size},
            _failed_checks(run, record),
        )
    except (OSError, ValueError):  # the volumes are elsewhere
        return placement_flags({}, {}, _failed_checks(run, record))


def placements(run: dict) -> list[Placement]:
    found = []
    for r in run["results"]:
        if "bound90_angstrom" in r:
            *sideways, depth = r["bound90_angstrom"] or (None, None)
            centre = r["centre_lm_voxels"]
        else:
            spread = r.get("spread") or {}
            sideways, depth = [spread.get("in_plane")], spread.get("depth")
            centre = r["centre_mm_voxels"]
        found.append(
            Placement(
                Path(r["hm"]).stem,
                pair(run),
                centre,
                sideways,
                depth,
                r["reliable"],
                _failed_checks(run, r),
                flags_of(run, r),
            )
        )
    return found


def position_text(values: list[float]) -> str:
    return " / ".join(f"{v:.1f}" for v in values)


def error_text(values: list[float | None]) -> str:
    return " / ".join(
        "?" if v is None else "<1" if v < 1 else f"{v:.0f}" for v in values
    )


def geometry(record: dict) -> tuple[list[int], list[float]]:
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
        volume_centre(*geometry(record)),
        covariance,
        errors.get("rotation_sd_deg", (0.0,) * 3) if errors else (0.0,) * 3,
        errors.get("scale_sd", 0.0) if errors else 0.0,
    )


def chain_records(
    hm_in_mm: dict,
    mm_in_lm: dict,
    errors: dict | None = None,
    direct: dict | None = None,
) -> dict:
    """Place every HM volume in LM through MM, with 90 % bounds in x, y and z.

    errors: output of scripts/measure_link_errors.py.
    direct: the same HM volumes registered in LM without MM, to compare with.
    """
    if len(mm_in_lm["results"]) != 1:
        raise ValueError("MM in LM: expected exactly one placement")
    (to_lm,) = mm_in_lm["results"]
    errors = errors or {}
    lm_voxel = fixed_voxel_size(mm_in_lm)
    second = _link(to_lm, errors.get("MM in LM"), own_xy=False)
    second_transform = Similarity(np.array(to_lm["transform"]))
    results = []
    for record in hm_in_mm["results"]:
        first = _link(record, errors.get("HM in MM"), own_xy=True)
        transform = second_transform @ Similarity(np.array(record["transform"]))
        shape, voxel_size = geometry(record)
        centre = transform.apply([volume_centre(shape, voxel_size)])[0]
        known = first is not None and second is not None
        bound = bound_90(chain(first, second).covariance).tolist() if known else None
        checks = [
            f"{link}: {check}"
            for link, r in (("HM in MM", record), ("MM in LM", to_lm))
            for check in r.get("failed_checks", [])
        ]
        flags = [
            {**flag, "message": f"{link}: {flag['message']}"}
            for link, run, r in (
                ("HM in MM", hm_in_mm, record),
                ("MM in LM", mm_in_lm, to_lm),
            )
            for flag in flags_of(run, r)
        ]
        results.append(
            {
                "hm": record["hm"],
                "shape": list(shape),
                "voxel_size": list(voxel_size),
                "transform": transform.matrix.tolist(),
                "centre_angstrom": centre.tolist(),
                "centre_lm_voxels": (centre / lm_voxel).tolist(),
                "scale": transform.scale,
                "bound90_angstrom": bound,
                "reliable": record["reliable"] and to_lm["reliable"],
                "failed_checks": checks,
                "flags": flags,
            }
        )
    common = []
    if direct:
        found = [
            {**r, "shape": shape, "voxel_size": voxel_size}
            for r in direct["results"]
            for shape, voxel_size in [geometry(r)]
        ]
        single, common = closure_flags(results, found, lm_voxel[0])
        for record, flags in zip(results, single, strict=True):
            record["flags"] += flags
    return {
        "moving": "HM",
        "fixed": "LM",
        "through": hm_in_mm["mm"],
        "lm": mm_in_lm["mm"],
        "lm_voxel_size": lm_voxel,
        "measured_errors": bool(errors),
        "flags": common,
        "results": results,
    }


def summary(runs: list[dict]) -> str:
    """One line per placement: position, 90 % errors and whether to trust it."""
    rows = [
        (
            "volume",
            "placed in",
            "centre x / y / z (voxels)",
            "± xy (Å)",
            "± depth (Å)",
            "reliable",
            "failed checks",
            "flags",
        )
    ]
    rows += [
        (
            p.name,
            p.pair,
            position_text(p.centre),
            error_text(p.sideways),
            error_text([p.depth]),
            "yes" if p.reliable else "NO",
            ", ".join(p.failed_checks),
            ", ".join(dict.fromkeys(f["id"] for f in p.flags)),
        )
        for run in runs
        for p in placements(run)
    ]
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    rows.insert(1, tuple("-" * width for width in widths))
    table = "\n".join(
        "  ".join(f"{cell:<{width}}" for cell, width in zip(row, widths, strict=True))
        for row in rows
    )
    return "\n\n".join([f"{table}\n\n{LEGEND}", *map(_advice_text, runs)]).rstrip()


def advice(run: dict) -> list[tuple[str, str, list]]:
    """Every flag of a run as (id, advice, [(message, volumes)])."""
    named = [(p.name, p.flags) for p in placements(run)]
    return group_flags([(ALL, run.get("flags", [])), *named])


def _advice_text(run: dict) -> str:
    """What was noticed and what to do, or nothing."""
    lines = []
    for name, text, messages in advice(run):
        lines.append(f"[{name}] in {pair(run)}")
        lines += [f"  {', '.join(who)}: {message}" for message, who in messages]
        lines.append(f"  What to do: {text}")
    return "\n".join(lines)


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
