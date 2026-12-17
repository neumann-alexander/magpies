"""Command line: register tomograms, chain and summarise the results, view them."""

import argparse
import json
import os
import sys
import tomllib
from glob import glob
from pathlib import Path

from magpies.facts import random_fact


def register_hm_mm(args) -> None:
    _register(args, "HM", "MM", args.mm, args.hm, args.mm_voxel, args.hm_voxel)


def register_mm_lm(args) -> None:
    _register(args, "MM", "LM", args.lm, [args.mm], args.lm_voxel, args.mm_voxel)


def _register(args, level, fixed_level, fixed, moving, fixed_voxel, moving_voxel):
    import torch  # here and below: slow imports, not needed for --help

    from magpies.pipeline import Settings
    from magpies.records import summary
    from magpies.registration import register_files

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    found = register_files(
        fixed,
        moving,
        device,
        slices=args.slices,
        settings=Settings(angle_range=args.angle_range),
        fixed_voxel=fixed_voxel,
        moving_voxel=moving_voxel,
        report=lambda r: print(f"{Path(r['hm']).name} done", file=sys.stderr),
    )
    run = {"moving": level, "fixed": fixed_level} | found
    _save(run, args.out)
    print(summary([run]))


def chain(args) -> None:
    from magpies.records import chain_records, summary

    hm_in_mm, mm_in_lm = _load(args.hm_in_mm), _load(args.mm_in_lm)
    chained = chain_records(
        hm_in_mm,
        mm_in_lm,
        _load(args.errors) if args.errors else None,
        _load(args.direct) if args.direct else None,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    _save(chained, args.out)
    print(summary([chained]))
    used = mm_in_lm["results"][0]["hm"]
    if Path(used).resolve() != Path(hm_in_mm["mm"]).resolve():
        print(
            f"Warning: HM was placed in {hm_in_mm['mm']}, but {used} was placed in LM. "
            "The chain is only right if both MM volumes have the same box.",
            file=sys.stderr,
        )


def report(args) -> None:
    from magpies.records import summary

    runs = [_load(path) for path in args.results]
    print(summary(runs))
    if args.html:
        from magpies.html_report import html_report

        page, problems = html_report(runs)
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(page, encoding="utf-8")
        for problem in problems:
            print(f"No picture: {problem}", file=sys.stderr)
        print(f"Wrote {args.html}", file=sys.stderr)


def export(args) -> None:
    from magpies.export import export_placements

    runs = [_load(path) for path in args.results]
    organiser = args.format in ("organiser", "rfi")
    for path in export_placements(runs, args.out, organiser):
        print(path)
    doubtful = [
        Path(r["hm"]).name for run in runs for r in run["results"] if not r["reliable"]
    ]
    if doubtful:
        print(f"Warning: not reliable: {', '.join(doubtful)}", file=sys.stderr)


def view(args) -> None:
    scene, results = args.scene, args.results
    if not scene:
        from magpies.records import scene_from_records

        scene, result = scene_from_records([_load(p) for p in results], args.folder)
        results = [result]
        print(f"Wrote {scene} and {result}")
    if args.prepare_only:
        return
    try:
        from magpies.viewer import show
    except ImportError as error:
        raise ValueError(
            f"the viewer needs napari ({error}). "
            "Install it from the repository folder: pip install -e '.[viewer]'"
        ) from error
    show(scene, results)


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _save(content: dict, path: Path) -> None:
    path.write_text(json.dumps(content, indent=1) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="magpies", description="Register cryo-ET tomograms across magnifications."
    )
    commands = parser.add_subparsers(metavar="command", required=True)

    def command(name, run, text):
        added = commands.add_parser(
            name, help=text, description=text, allow_abbrev=False
        )
        added.set_defaults(run=run)
        added.add_argument(
            "--config",
            type=Path,
            metavar="TOML",
            help=f"read options from the table [{name}] of this file; "
            "options on the command line win",
        )
        added.add_argument(
            "--quiet",
            action="store_true",
            help="no magpie fact (or set MAGPIES_QUIET=1)",
        )
        return added

    def registration(name, run, text, moving, fixed):
        added = command(name, run, text)
        for level in (moving, fixed):
            added.add_argument(
                f"--{level}-voxel",
                type=float,
                metavar="Å",
                help=f"{level.upper()} voxel size, if the MRC header is wrong",
            )
        added.add_argument(
            "--slices",
            type=int,
            nargs=2,
            metavar=("FIRST", "END"),
            help=f"search only these slices of {fixed.upper()}, counted from 0 and "
            "without END. Choose those that hold the sample, plus 20 to 50 on each "
            "side (default: all, which can need more GPU memory than there is)",
        )
        added.add_argument(
            "--angle-range",
            type=float,
            default=10.0,
            metavar="DEGREES",
            help="largest rotation to try first (default: 10); all rotations "
            "are tried if no place stands out",
        )
        added.add_argument(
            "--device", help="cuda or cpu (default: cuda if there is one)"
        )
        added.add_argument("--out", type=Path, required=True, metavar="JSON")
        return added

    added = registration(
        "register-hm-mm",
        register_hm_mm,
        "Place high-mag volumes in a medium-mag volume.",
        "hm",
        "mm",
    )
    added.add_argument("--mm", type=Path, required=True, metavar="MRC")
    added.add_argument("--hm", type=Path, required=True, nargs="+", metavar="MRC")

    added = registration(
        "register-mm-lm",
        register_mm_lm,
        "Place a medium-mag volume in a low-mag volume.",
        "mm",
        "lm",
    )
    added.add_argument("--lm", type=Path, required=True, metavar="MRC")
    added.add_argument("--mm", type=Path, required=True, metavar="MRC")

    added = command(
        "chain", chain, "Place high-mag volumes in low mag through medium mag."
    )
    added.add_argument(
        "--hm-in-mm",
        type=Path,
        required=True,
        metavar="JSON",
        help="from register-hm-mm",
    )
    added.add_argument(
        "--mm-in-lm",
        type=Path,
        required=True,
        metavar="JSON",
        help="from register-mm-lm",
    )
    added.add_argument(
        "--errors",
        type=Path,
        metavar="JSON",
        help="errors measured by scripts/measure_link_errors.py; without them the "
        "bounds use the precision of each registration, which is too small",
    )
    added.add_argument(
        "--direct",
        type=Path,
        metavar="JSON",
        help="the same high-mag volumes placed in low mag directly (register-hm-mm "
        "with the low-mag volume as --mm); flags where the two ways disagree",
    )
    added.add_argument("--out", type=Path, required=True, metavar="JSON")

    added = command("report", report, "Show errors and reliability of every placement.")
    added.add_argument(
        "--results",
        type=Path,
        nargs="+",
        required=True,
        metavar="JSON",
        help="from any of the other commands",
    )
    added.add_argument(
        "--html",
        type=Path,
        metavar="FILE",
        help="also write a page with the table and pictures of every placement, "
        "which any browser opens; pictures need the volumes at their recorded paths",
    )

    added = command(
        "export", export, "Write the transforms for other programs, one file each."
    )
    added.add_argument(
        "--results",
        type=Path,
        nargs="+",
        required=True,
        metavar="JSON",
        help="from register-hm-mm, register-mm-lm or chain",
    )
    added.add_argument(
        "--format",
        choices=["json4x4", "organiser", "rfi"],
        default="json4x4",
        help="json4x4: matrix on positions (x, y, z) in Å. organiser, or rfi: text "
        "for check_correlations_3d of the hackathon, a matrix on voxel indices "
        "[z, y, x] as scipy's affine_transform takes it. Both map the smaller "
        "volume to the larger one (default: json4x4)",
    )
    added.add_argument("--out", type=Path, required=True, metavar="FOLDER")

    added = command("view", view, "Look at the registered volumes in napari.")
    added.add_argument(
        "--results",
        type=Path,
        nargs="+",
        required=True,
        metavar="JSON",
        help="from register-hm-mm and register-mm-lm; with --scene, viewer results",
    )
    target = added.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--folder", type=Path, help="where to keep the converted volumes"
    )
    target.add_argument("--scene", type=Path, help="an existing scene.json")
    added.add_argument(
        "--prepare-only",
        action="store_true",
        help="convert the volumes but do not open napari",
    )
    return parser


def _options(path: Path, command: str) -> list[str]:
    """The table of a command as command line options; file patterns are expanded."""
    tables = tomllib.loads(path.read_text())
    if command not in tables:
        raise ValueError(f"{path}: no table [{command}]")
    options = []
    for key, value in tables[command].items():
        if value is False:
            continue
        options.append(f"--{key}")
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, str) and "*" in item:
                files = sorted(glob(item))
                if not files:
                    raise ValueError(f"{path}: no files match {item}")
                options += files
            elif item is not True:
                options.append(str(item))
    return options


def parse(arguments: list[str]) -> argparse.Namespace:
    config = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    config.add_argument("--config", type=Path)
    known, rest = config.parse_known_args(arguments)
    if known.config and rest and not {"-h", "--help"} & set(rest):
        rest = [rest[0], *_options(known.config, rest[0]), *rest[1:]]
    return build_parser().parse_args(rest)


def main(arguments: list[str] | None = None) -> None:
    try:
        args = parse(sys.argv[1:] if arguments is None else arguments)
        if not (args.quiet or os.environ.get("MAGPIES_QUIET")):
            print(random_fact(), file=sys.stderr)
        args.run(args)
    except (OSError, ValueError) as error:
        print(f"magpies: {error}", file=sys.stderr)
        sys.exit(1)
