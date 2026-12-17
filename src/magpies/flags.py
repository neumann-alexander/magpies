"""Flag known problems of a placement, each with the evidence and what to do next.

Flags add to the reliability checks and do not change them: a placement can pass every
check and still sit at the edge of a volume that cuts off the sample. A flag is a dict
with id, message and advice, as it is stored in the result files.
"""

from pathlib import Path

import numpy as np

from magpies.geometry import Similarity
from magpies.io.mrc import read_volume
from magpies.resample import volume_corners

EDGE_MARGIN = 5  # voxels of the larger volume
THIN = 1500.0  # Å
# Parts of good placements agree to 0.5 voxels sideways and 2 in depth (docs/flags.md).
PART_SIDEWAYS, PART_DEPTH = 1.5, 5.0  # voxels of the larger volume
MIN_PARTS = 3
DEPTH_CHECKS = ("depth_rival", "depth_uncertainty", "halves_agreement")
ELSEWHERE = 1000.0  # Å in x or y; further apart are two different places
CERTAIN = 3 / 1.645  # from a 90 % bound to three standard deviations
MIN_VOLUMES = 3  # to tell a shift that all share from errors of single volumes

DEEPER = (
    "The sample may be cut off. Rebuild the larger volume from its tilt series with a "
    "deeper box and register again (in WarpTools, raise DimensionsZ in the settings)."
)
MORE_SLICES = "Search more slices of the larger volume with --slices."
BESIDE = (
    "Only the part inside the larger volume was compared. Check in the viewer that it "
    "holds enough structure, and do not trust the depth without that."
)
THICKER = (
    "Several depths can match a thin volume almost equally well, even if all checks "
    "pass. Rebuild it thicker, for example 256 nm, with the same alignment and "
    "register again."
)
SETTLE_DEPTH = (
    "Do not use the depth yet. Compare the second-best depth in the viewer. Register "
    "again with other reconstructions, and rebuild this volume thicker if it is "
    "thinner than about 250 nm."
)
CHECK_ALIGNMENT = (
    "One of the two volumes is probably deformed or badly aligned in places. Check its "
    "tilt-series alignment, for example with local (patch) alignment, and do not rely "
    "on the ± errors there. In a thin volume it can also be an uncertain depth."
)
CHECK_AXIS = (
    "All volumes are off in the same direction, so the larger volumes are suspect, not "
    "the single matches. Look at them from the side: features bent into arcs mean a "
    "misplaced tilt axis. Measure it with scripts/data/correct_tilt_axis.py, rebuild "
    "with the corrected axis and register again."
)
NOT_CHECKED = (
    "Errors that all volumes share, such as a misplaced tilt axis, would go unnoticed. "
    "Rebuild the volumes thicker and register them directly once more."
)
CHECK_BOTH = (
    "Trust the place only as far as the difference. Compare both in the viewer. The "
    "direct match is coarse in depth; if many volumes disagree, check the tilt axis "
    "and the alignment of the larger volumes."
)


def flag(name: str, message: str, advice: str) -> dict:
    return {"id": name, "message": message, "advice": advice}


def _nm(angstrom: float) -> str:
    return f"{angstrom / 10:.0f} nm"


def _edge(run: dict, record: dict) -> list[dict]:
    """Whether the volume reaches past the larger one, or almost."""
    shape = run.get("mm_shape")
    try:
        shape = shape or read_volume(run["mm"]).data.shape
    except (OSError, ValueError):
        return []
    voxel = np.array(run["mm_voxel_size"])
    low, high = np.zeros(3), (np.array(shape)[::-1] - 1) * voxel
    slices = run.get("slices")
    if slices:
        low[2], high[2] = slices[0] * voxel[2], (slices[1] - 1) * voxel[2]
    transform = Similarity(np.array(record["transform"]))
    corners = transform.apply(volume_corners(record["shape"], record["voxel_size"]))
    room = np.stack([corners.min(0) - low, high - corners.max(0)])
    found = []
    deep = room[:, 2]
    beside = room[:, :2]
    for name, space in (
        ("bottom", deep[0]),
        ("top", deep[1]),
        ("side", beside.min()),
    ):
        if space >= EDGE_MARGIN * voxel[0]:
            continue
        larger = Path(run["mm"]).name
        part = "the searched slices of " if slices and name != "side" else ""
        where = f"the {name} of {part}{larger}"
        message = (
            f"reaches {_nm(-space)} past {where}"
            if space < 0
            else f"ends only {_nm(space)} from {where}"
        )
        advice = BESIDE if name == "side" else MORE_SLICES if slices else DEEPER
        found.append(flag("edge", message, advice))
    return found


def _distortion(run: dict, record: dict) -> list[dict]:
    """Whether the quarters of the volume would each fit better somewhere else."""
    parts = np.array(record.get("part_shifts") or [])
    if len(parts) < MIN_PARTS:
        return []
    off = np.abs(parts - np.median(parts, axis=0))
    sideways, depth = np.hypot(off[:, 0], off[:, 1]).max(), off[:, 2].max()
    voxel = run["mm_voxel_size"][0]
    words = [
        f"{_nm(value)} {name}"
        for value, limit, name in (
            (sideways, PART_SIDEWAYS, "sideways"),
            (depth, PART_DEPTH, "in depth"),
        )
        if value > limit * voxel
    ]
    if not words:
        return []
    message = f"its quarters disagree by {' and '.join(words)}"
    return [flag("distortion", message, CHECK_ALIGNMENT)]


def placement_flags(run: dict, record: dict, checks: list[str] | None = None) -> list:
    """Flags of one placement in a run of register_files."""
    found = []
    if "mm_voxel_size" in run and "shape" in record:
        found += _edge(run, record)
    shape, voxel_size = record.get("shape"), record.get("voxel_size")
    if "registered_with" in record:  # a thicker rebuild stood in for this volume
        rebuilt = read_volume(record["registered_with"])
        shape, voxel_size = rebuilt.data.shape, rebuilt.voxel_size
    if shape:
        thickness = shape[0] * voxel_size[2]
        if thickness < THIN:
            found.append(flag("thin", f"only {_nm(thickness)} thick", THICKER))
    failed = record.get("failed_checks", []) if checks is None else checks
    words = {
        "depth_rival": "another depth matches almost as well",
        "depth_uncertainty": "the depth error is above the target",
        "halves_agreement": "upper and lower half prefer different depths",
    }
    unsure = [words[c] for c in DEPTH_CHECKS if c in failed]
    if unsure:
        found.append(flag("depth", "; ".join(unsure), SETTLE_DEPTH))
    return found + _distortion(run, record)


def closure_flags(
    chained: list[dict], direct: list[dict], voxel: float
) -> tuple[list[list[dict]], list[dict]]:
    """Compare placements through the middle volume with direct ones, by file name.

    direct: records of register_files for the same volumes, searched in the largest
    volume. voxel: voxel size of that volume in Å. Returns the flags of every chained
    record, and flags for what all volumes share.
    """
    found = {Path(r["hm"]).name: r for r in direct}
    if chained and not found.keys() & {Path(r["hm"]).name for r in chained}:
        raise ValueError(
            "no direct placement has the file name of a chained one, so there is "
            "nothing to compare; use the same volumes for both"
        )
    single, depths = [], []
    for record in chained:
        flags = []
        single.append(flags)
        other = found.get(Path(record["hm"]).name)
        if other is None:
            continue
        transform = Similarity(np.array(other["transform"]))
        corners = volume_corners(other["shape"], other["voxel_size"])
        centre = transform.apply(corners).mean(0)
        difference = centre - np.array(record["centre_angstrom"])
        if np.abs(difference[:2]).max() > ELSEWHERE:
            if other["reliable"]:
                message = f"{_nm(np.hypot(*difference[:2]))} from the direct match"
                flags.append(flag("closure", message, CHECK_BOTH))
            continue
        depths.append(difference[2])
        if record["bound90_angstrom"] is None:
            continue
        # The spread covers only the surroundings of the depth that was found.
        spread = other.get("spread", {"in_plane": 0.0, "depth": 0.0})
        depth = (spread["depth"], other.get("depth_uncertainty"))
        errors = [
            spread["in_plane"],
            spread["in_plane"],
            None if None in depth else max(depth),
        ]
        bounds = [
            np.inf if e is None else CERTAIN * np.hypot(max(e, voxel / 4), b)
            for e, b in zip(errors, record["bound90_angstrom"], strict=True)
        ]
        outside = np.abs(difference) > bounds
        for axis, name in ((slice(0, 2), "sideways"), (slice(2, 3), "in depth")):
            if outside[axis].any():
                off = np.abs(difference[axis])
                worst = int(np.argmax(off / np.array(bounds)[axis]))
                message = (
                    f"the direct match differs by {_nm(off[worst])} {name}, "
                    f"expected at most {_nm(bounds[axis.start + worst])}"
                )
                if not other["reliable"]:
                    message += "; the direct match is not reliable itself"
                flags.append(flag("closure", message, CHECK_BOTH))
    common = []
    if 2 * len(depths) < len(chained):
        message = (
            "the two ways could not be checked against each other: only "
            f"{len(depths)} of {len(chained)} direct matches are near the chained place"
        )
        common.append(flag("closure", message, NOT_CHECKED))
    if len(depths) >= MIN_VOLUMES:
        middle = float(np.median(depths))
        scatter = 1.4826 * np.median(np.abs(np.array(depths) - middle))
        limit = max(voxel, 1.645 * 1.2533 * scatter / np.sqrt(len(depths)))
        if abs(middle) > limit:
            message = (
                f"direct matches of {len(depths)} volumes lie {_nm(abs(middle))} "
                f"{'higher' if middle > 0 else 'lower'} (median) than through the "
                "middle volume"
            )
            common.append(flag("closure", message, CHECK_AXIS))
    return single, common


def group_flags(named: list[tuple[str, list[dict]]]) -> list[tuple[str, str, list]]:
    """Gather (volume, flags) into (id, advice, [(message, volumes)]) to show once."""
    groups: dict = {}
    for name, flags in named:
        for f in flags:
            messages = groups.setdefault((f["id"], f["advice"]), {})
            messages.setdefault(f["message"], []).append(name)
    return [
        (name, advice, list(messages.items()))
        for (name, advice), messages in groups.items()
    ]
