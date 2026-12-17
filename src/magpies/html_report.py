"""One self-contained HTML page that shows every placement and how far to trust it."""

import base64
import io
import re
from html import escape
from importlib.resources import files
from pathlib import Path

import numpy as np
from matplotlib.image import imsave
from scipy.ndimage import gaussian_filter

from magpies.geometry import Similarity
from magpies.io.mrc import read_volume
from magpies.pictures import TILES, checkerboard, detailed_pictures, matched_pictures
from magpies.records import (
    LEGEND,
    NOT_RECORDED,
    Placement,
    advice,
    error_text,
    fixed_path,
    fixed_voxel_size,
    geometry,
    pair,
    placements,
    position_text,
)
from magpies.resample import volume_corners
from magpies.reslice import outline

CHECKS = {
    "runner_up": "another place matches almost as well",
    "score": "the match in 3D is too weak",
    "depth_rival": "another depth matches almost as well",
    "projection_score": "the projections match worse than the volumes, "
    "so the fit may have slid sideways",
    "depth_uncertainty": "the depth is too uncertain",
    "halves_agreement": "the upper and the lower half disagree about the depth",
    NOT_RECORDED: "the reason was not recorded",
}

MAP_WIDTH = 720  # pixels
FEW_VOXELS = 80  # across; pictures with fewer show only the largest structures

STYLE = """
:root { color-scheme: light; --page: #fff; --card: #fff; --ink: #191919;
  --soft: #666; --line: #e2e2e0; --good: #00760f; --bad: #b3261e;
  --warn: #8f4a00; }
* { box-sizing: border-box; }
body { margin: 0 auto; max-width: 1080px; padding: 32px 20px; background: var(--page);
  color: var(--ink); font: 15px/1.5 system-ui, sans-serif; }
header { display: flex; align-items: center; gap: 18px; }
.logo { width: 96px; height: auto; flex: none; }
h1 { font-size: 26px; margin: 0 0 4px; } h2 { font-size: 20px; margin: 40px 0 4px; }
h3 { font-size: 15px; margin: 0; overflow-wrap: anywhere; }
p { margin: 4px 0 12px; max-width: 75ch; } .soft { color: var(--soft); }
.scroll { overflow-x: auto; background: var(--card); border: 1px solid var(--line);
  border-radius: 8px; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { padding: 7px 12px; text-align: left; border-bottom: 1px solid var(--line); }
th { font-weight: 600; color: var(--soft); white-space: nowrap; }
tr:last-child td { border-bottom: 0; } a { color: inherit; }
td.number { white-space: nowrap; }
.good { color: var(--good); } .bad { color: var(--bad); }
.good, .bad { font-weight: 600; white-space: nowrap; }
.map { position: relative; max-width: 720px; margin: 16px 0; }
.map img, .map svg { display: block; width: 100%; }
.map svg { position: absolute; inset: 0; height: 100%; }
.map polygon { fill: transparent; stroke: #58b4ff; vector-effect: non-scaling-stroke;
  stroke-width: 2; }
.map .doubtful polygon { stroke: #ffa600; stroke-dasharray: 6 4; }
.map a:hover polygon { fill: #ffffff40; }
.map text { fill: #fff; stroke: #000; paint-order: stroke; text-anchor: middle;
  dominant-baseline: middle; font-weight: 600; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 8px;
  padding: 14px 16px; margin: 12px 0; break-inside: avoid; }
.pictures { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px;
  margin-top: 10px; }
figure { margin: 0; } figure img { width: 100%; display: block; }
.tiles { position: relative; }
.tiles::after { content: ""; position: absolute; inset: 0; --edge: #ffa600b0;
  background: linear-gradient(var(--edge) 1px, #0000 0) 0 0 / 100% TILE,
    linear-gradient(90deg, var(--edge) 1px, #0000 0) 0 0 / TILE 100%; }
.flag b { color: var(--warn); } .advice ul { margin: 6px 0; padding-left: 20px; }
figcaption { font-size: 13px; color: var(--soft); }
@media print { :root { --page: #fff; --card: #fff; --ink: #000; --soft: #444;
  --line: #ccc; --good: #00600c; --bad: #9c1c15; } body { max-width: none; padding: 0; }
  * { print-color-adjust: exact; } .map { max-width: 520px; } }
""".replace("TILE", f"{100 / TILES}%").replace("720px", f"{MAP_WIDTH}px")


def _image(picture: np.ndarray, low: float, high: float, alt: str) -> str:
    """An image tag that contains the picture, with y pointing up."""
    file = io.BytesIO()
    quality = {"quality": 88}
    imsave(
        file,
        picture,
        vmin=low,
        vmax=high,
        cmap="gray",
        origin="lower",
        format="jpg",
        pil_kwargs=quality,
    )
    data = base64.b64encode(file.getvalue()).decode()
    return f'<img alt="{escape(alt)}" src="data:image/jpeg;base64,{data}">'


def _short_names(names: list[str]) -> list[str]:
    """Only the parts that differ between file names, if they are built alike."""
    parts = [re.findall(r"[A-Za-z0-9]+", name) for name in names]
    if len(names) < 2 or len({len(p) for p in parts}) > 1:
        return names
    differing = [len(set(column)) > 1 for column in zip(*parts, strict=True)]
    short = [
        "_".join(x for x, keep in zip(p, differing, strict=True) if keep) for p in parts
    ]
    return short if len(set(short)) == len(names) else names


def _verdict(placement: Placement) -> str:
    if placement.reliable:
        return '<span class="good">✓ yes</span>'
    return '<span class="bad">✗ no</span>'


def _reasons(placement: Placement) -> str:
    """Failed checks in plain words; chained ones name the step before a colon."""
    words = []
    for check in placement.failed_checks:
        *step, name = check.split(": ")
        words.append(": ".join([*step, CHECKS.get(name, name)]))
    return escape("; ".join(words))


def _flags(placement: Placement) -> str:
    """What was noticed about one volume; the advice is given once per table."""
    return "".join(
        f'<div class="flag"><b>{escape(f["id"])}</b> {escape(f["message"])}</div>'
        for f in placement.flags
    )


def _similarities(run: dict, names: list[str]) -> str:
    """Scores of check_correlations_3d, if they were added to the records as ssim."""
    scored = [
        (name, r["ssim"])
        for name, r in zip(names, run["results"], strict=True)
        if "ssim" in r
    ]
    if not scored:
        return ""
    heads = list(dict.fromkeys(label for _, scores in scored for label in scores))
    rows = "".join(
        f"<tr><td>{escape(name)}</td>"
        + "".join(
            f'<td class="number">{scores[h]:.3f}</td>' if h in scores else "<td></td>"
            for h in heads
        )
        + "</tr>"
        for name, scores in scored
    )
    return (
        "<h3>Structural similarity at this and at wrong places</h3>"
        '<p class="soft">From check_correlations_3d of the hackathon organisers, '
        "averaged over three images per volume. 1 means identical, about 0 nothing in "
        "common. Fine detail that only the smaller volume has keeps it well below 1, "
        "so compare within a row.</p>"
        '<div class="scroll"><table><thead><tr><th>Volume</th>'
        f"{''.join(f'<th>{escape(h)}</th>' for h in heads)}</tr></thead>"
        f"<tbody>{rows}</tbody></table></div>"
    )


def _advice(run: dict) -> str:
    """Every kind of flag with the volumes it concerns and what to do about it."""
    parts = []
    for name, text, messages in advice(run):
        found = "".join(
            f"<li>{escape(message)}: {escape(', '.join(who))}</li>"
            for message, who in messages
        )
        parts.append(
            f'<div class="card advice"><h3><span class="flag"><b>{escape(name)}</b>'
            f"</span></h3><ul>{found}</ul>"
            f"<p><b>What to do:</b> {escape(text)}</p></div>"
        )
    return f"<h3>What to look into</h3>{''.join(parts)}" if parts else ""


def _overview(run: dict, found: list[Placement], names: list[str], key: str) -> str:
    """The larger volume from above, with the outline of every placed volume."""
    path = fixed_path(run)
    fixed = read_volume(path, fixed_voxel_size(run)[0])
    depths, outlines = [], []
    for record in run["results"]:
        shape, voxel = geometry(record)
        transform = Similarity(np.array(record["transform"]))
        depths += list(transform.apply(volume_corners(shape, voxel))[:, 2])
        outlines.append(outline(shape, voxel, transform)[:, :2] / fixed.voxel_size[:2])
    # Only the depths that hold placed volumes; the rest may be empty.
    slices, height, width = fixed.data.shape
    first = int(np.clip(min(depths) / fixed.voxel_size[2], 0, slices - 1))
    end = int(np.clip(np.ceil(max(depths) / fixed.voxel_size[2]), first + 1, slices))
    projection = np.mean(fixed.data[first:end], axis=0, dtype=np.float32)
    # Average away the noise that the page is too small to show.
    projection = gaussian_filter(projection, width / MAP_WIDTH)
    image = _image(
        projection,
        *np.percentile(projection, (1, 99)),
        f"{Path(path).name} seen from above",
    )
    size = width / 45
    shapes = []
    for index, (p, name, corners) in enumerate(
        zip(found, names, outlines, strict=True)
    ):
        corners = corners * (1, -1) + (0.5, height - 0.5)
        points = " ".join(f"{x:.1f},{y:.1f}" for x, y in corners)
        x, y = corners.mean(0)
        state = "reliable" if p.reliable else "doubtful"
        shapes.append(
            f'<a href="#{key}-{index}" class="{state}"><title>{escape(p.name)}: '
            f"± {error_text(p.sideways)} Å in xy, "
            f"± {error_text([p.depth])} Å in depth, "
            f"{'reliable' if p.reliable else 'not reliable'}</title>"
            f'<polygon points="{points}"/><text x="{x:.1f}" y="{y:.1f}" '
            f'font-size="{size:.1f}" stroke-width="{size / 5:.1f}">'
            f"{escape(name)}</text></a>"
        )
    extent = width * fixed.voxel_size[0] / 1e4, height * fixed.voxel_size[1] / 1e4
    return (
        f'<div class="map">{image}<svg viewBox="0 0 {width} {height}">'
        f"{''.join(shapes)}</svg></div>"
        f'<p class="soft">Average of slices {first} to {end - 1} of '
        f"{escape(Path(path).name)}, {extent[0]:.1f} × {extent[1]:.1f} µm. Solid blue: "
        "reliable. Dashed orange: not reliable. Click a volume to see its pictures.</p>"
    )


def _pictures(run: dict, record: dict, larger: str) -> str:
    placed = (
        record["hm"],
        fixed_path(run),
        Similarity(np.array(record["transform"])),
        geometry(record)[1][0],
        fixed_voxel_size(run)[0],
    )
    moving, fixed = matched_pictures(*placed)
    shown = (
        (moving, "This volume", "plain"),
        (fixed, f"The same place in {larger}", "plain"),
        (checkerboard(moving, fixed), "Alternating tiles, same detail", "tiles"),
        (
            checkerboard(*detailed_pictures(*placed)),
            "Alternating tiles, this volume in full detail",
            "tiles",
        ),
    )
    pictures = "".join(
        f'<figure><div class="{kind}">{_image(picture, -3, 3, text)}</div>'
        f"<figcaption>{escape(text)}</figcaption></figure>"
        for picture, text, kind in shown
    )
    across = moving.shape[1]
    note = (
        f'<p class="soft">Only {across} voxels of {escape(larger)} across, so these '
        "pictures show just the largest structures.</p>"
        if across < FEW_VOXELS
        else ""
    )
    return f'<div class="pictures">{pictures}</div>{note}'


def _headline(found: list[Placement]) -> str:
    reliable = sum(p.reliable for p in found)
    text = f"<b>{reliable} of {len(found)}</b> placed reliably."
    sideways = [max(p.sideways) for p in found if None not in p.sideways]
    depth = [p.depth for p in found if p.depth is not None]
    if sideways and depth:
        text += (
            f" Median estimated error: {error_text([np.median(sideways)])} Å in "
            f"{'x or y' if len(found[0].sideways) > 1 else 'xy'}, "
            f"{error_text([np.median(depth)])} Å in depth."
        )
    return text


def _section(run: dict, key: str, problems: list[str]) -> str:
    found, title = placements(run), pair(run)
    names = _short_names([p.name for p in found])
    larger = title.split(" in ")[1].replace("?", "the larger volume")
    parts = [f"<h2>{escape(title)}</h2><p>{_headline(found)}</p>"]
    if run.get("measured_errors") is False:
        parts.append(
            "<p>These errors only include the precision of each registration, "
            "so they are too small.</p>"
        )
    try:
        parts.append(_overview(run, found, names, key))
    except (OSError, ValueError) as error:
        problems.append(f"overview of {title}: {error}")

    cards = []
    for index, (p, record) in enumerate(zip(found, run["results"], strict=True)):
        try:
            pictures = _pictures(run, record, larger)
        except (OSError, ValueError) as error:
            problems.append(f"{p.name} in {larger}: {error}")
            continue
        reasons = f" {_reasons(p)}" if p.failed_checks else ""
        cards.append(
            (
                index,
                f'<div class="card" id="{key}-{index}"><h3>{escape(p.name)}</h3>'
                f"<div>Reliable: {_verdict(p)}{reasons}</div>{_flags(p)}"
                f"{pictures}</div>",
            )
        )
    shown = {index for index, _ in cards}
    if not cards:  # the full names appear nowhere else
        names = [p.name for p in found]
    rows = []
    for index, (p, name) in enumerate(zip(found, names, strict=True)):
        name = f'<span title="{escape(p.name)}">{escape(name)}</span>'
        if index in shown:
            name = f'<a href="#{key}-{index}">{name}</a>'
        rows.append(
            f'<tr><td>{name}</td><td class="number">{position_text(p.centre)}</td>'
            f'<td class="number">{error_text(p.sideways)}</td>'
            f'<td class="number">{error_text([p.depth])}</td>'
            f"<td>{_verdict(p)}</td><td>{_reasons(p)}</td><td>{_flags(p)}</td></tr>"
        )
    split = " (x / y)" if any(len(p.sideways) > 1 for p in found) else ""
    parts.append(
        '<div class="scroll"><table><thead><tr><th>Volume</th>'
        "<th>Centre x / y / z (voxels)</th>"
        f"<th>± xy{split} (Å)</th><th>± depth (Å)</th>"
        f"<th>Reliable</th><th>What failed</th>"
        f"<th>Flags</th></tr></thead><tbody>{''.join(rows)}"
        "</tbody></table></div>"
        f'<p class="soft">{escape(LEGEND)} The centre is given in voxels of '
        f"{escape(Path(fixed_path(run)).name)}. Flags name known problems. They do not "
        "change the verdict.</p>"
    )
    parts.append(_advice(run))
    parts.append(_similarities(run, names))
    if cards:
        parts.append(
            "<p>The first three pictures are averages over depth, filtered to the same "
            "detail. The last one keeps every voxel of the smaller volume and averages "
            "only a thin layer around its middle. Where a placement is right, "
            "structures continue across the tile edges.</p>"
        )
        parts += [card for _, card in cards]
    if len(cards) < len(found):
        parts.append(
            f'<p class="soft">Pictures are missing for {len(found) - len(cards)} of '
            f"{len(found)} volumes, because their files could not be read.</p>"
        )
    return "".join(parts)


def html_report(runs: list[dict]) -> tuple[str, list[str]]:
    """The page, and why pictures are missing. It names files without their folders."""
    problems = []
    sections = "".join(
        _section(run, f"run{index}", problems) for index, run in enumerate(runs)
    )
    logo = base64.b64encode(files("magpies").joinpath("logo.png").read_bytes())
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Magpies report</title><style>{STYLE}</style></head><body>"
        '<header><img class="logo" alt="Magpies logo" '
        f'src="data:image/png;base64,{logo.decode()}"><div><h1>Magpies report</h1>'
        '<p class="soft">Where each tomogram sits in the larger one, and how far to '
        f"trust it.</p></div></header>{sections}</body></html>\n",
        problems,
    )
