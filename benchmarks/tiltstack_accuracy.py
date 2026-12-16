"""Register HM pieces in an artificial MM rebuilt from the HM tilt series.

The artificial MM is a mosaic of the 14 HM volumes as reconstructed at the MM voxel
size, with mirrored copies as additional wrong places. Its detail is weakened and
independent noise is added, both as measured between these volumes and the real MM.
Every case moves one tile by a known amount and searches a smaller, off-centre piece of
the matching HM volume. Writes one JSON line per case to the output folder.

By default the piece comes from the supplied HM volume, which shares its tilt images
with the artificial MM. With --hm thin-half or thick-half, the two are reconstructed
from alternating tilts and share no image.
"""

import argparse
import json
import subprocess
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from synthetic_accuracy import timed_registration

from magpies.geometry import Similarity
from magpies.io.mrc import read_volume
from magpies.mosaic import add_tile
from magpies.pipeline import Settings
from magpies.resample import resample
from magpies.synthetic import Degradation, measure_degradation

MM_VOXEL = (40.0, 40.0, 40.0)
# HM and its rebuilt version share the middle of their boxes (voxel n // 2) up to this
# constant offset in Å. It is the mean of two measurements on all 14 pairs, correlating
# patches and fitting whole volumes, which differ by at most 1 Å in xy and 3 Å in depth.
FRAME_OFFSET = (-4.6, -4.6, 5.5)
MIDDLE = (slice(18, 82), slice(12, 140), slice(12, 140))  # weak outer edges left out
TILE = (80, 144, 144)
RAMP = 8
GRID = (6, 7)  # 14 volumes, each also mirrored in x and in y
CANVAS = (150, GRID[0] * TILE[1], GRID[1] * TILE[2])  # as deep as the supplied MM


SUPPLIED_SHAPE, SUPPLIED_VOXEL = (68, 552, 552), (11.0, 11.0, 11.0)
REBUILT_SHAPE = (100, 152, 152)


def supplied_to_rebuilt() -> Similarity:
    """From positions in a supplied HM volume to positions in its rebuilt version."""
    supplied, rebuilt = (
        np.array([n // 2 for n in shape[::-1]]) * voxel
        for shape, voxel in (
            (SUPPLIED_SHAPE, SUPPLIED_VOXEL),
            (REBUILT_SHAPE, MM_VOXEL),
        )
    )
    return Similarity.from_parameters(translation=rebuilt - supplied + FRAME_OFFSET)


@dataclass(frozen=True)
class Pair:
    """An HM volume and its rebuilt version at the MM voxel size."""

    name: str
    hm: torch.Tensor
    hm_voxel: np.ndarray
    rebuilt: torch.Tensor
    hm_to_rebuilt: Similarity


def load(path, device):
    volume = read_volume(path)
    data = torch.as_tensor(np.array(volume.data, dtype=np.float32), device=device)
    return data, np.asarray(volume.voxel_size)


def load_pair(name: str, data: Path, kind: str, device: str) -> Pair:
    supplied = data / "isonet/HighMag/warp_tiltseries/reconstruction/deconv"
    hm_path, rebuilt_path = {
        "supplied": (
            supplied / f"{name}_11__00Apx.mrc",
            data / f"hm_as_mm/deconv/{name}_40.00Apx.mrc",
        ),
        "thin-half": (
            data / f"hm_halves/even/{name}_11.00Apx.mrc",
            data / f"hm_halves/odd/{name}_40.00Apx.mrc",
        ),
        "thick-half": (
            data / f"hm_halves/even/{name}_40.00Apx.mrc",
            data / f"hm_halves/odd/{name}_40.00Apx.mrc",
        ),
    }[kind]
    hm, hm_voxel = load(hm_path, device)
    rebuilt, _ = load(rebuilt_path, device)
    rebuilt = (rebuilt - rebuilt[MIDDLE].mean()) / rebuilt[MIDDLE].std()
    hm_to_rebuilt = supplied_to_rebuilt()
    if kind == "thick-half":
        hm = hm[MIDDLE[0]]
        hm_to_rebuilt = Similarity.from_parameters(
            translation=(0, 0, MIDDLE[0].start * MM_VOXEL[2])
        )
    return Pair(name, hm, hm_voxel, rebuilt, hm_to_rebuilt)


def compare_with_real(pairs, mm_path, placements, device) -> Degradation:
    """Measure the degradation at the places of the reliably registered HM volumes."""
    mm, mm_voxel = load(mm_path, device)
    corner = np.array([s.start for s in MIDDLE][::-1]) * MM_VOXEL
    to_middle = Similarity.from_parameters(translation=corner)
    shape = tuple(s.stop - s.start for s in MIDDLE)
    by_name = {pair.name: pair for pair in pairs}
    compared = []
    for found in json.loads(placements.read_text())["results"]:
        if not found["reliable"]:
            continue
        pair = by_name[Path(found["hm"]).name[:14]]
        to_mm = (
            Similarity(np.array(found["transform"]))
            @ supplied_to_rebuilt().inverse()
            @ to_middle
        )
        compared.append(
            (pair.rebuilt[MIDDLE], resample(mm, mm_voxel, shape, MM_VOXEL, to_mm))
        )
    print(f"degradation measured at {len(compared)} places")
    return measure_degradation(compared, MM_VOXEL)


def lay_out(pairs, target, movement, depth, absent, rng):
    """The noise-free mosaic, and the transform from the target's HM to it.

    absent: leave out every copy of the target, so that no true match exists.
    """
    canvas = torch.zeros(CANVAS, device=pairs[0].rebuilt.device)
    slots = rng.permutation(GRID[0] * GRID[1])
    truth = None
    for slot, (index, flip) in zip(slots, np.ndindex(len(pairs), 3), strict=True):
        pair, is_target = pairs[index], index == target and flip == 0
        if absent and index == target:
            continue
        volume = pair.rebuilt.flip(-flip) if flip else pair.rebuilt
        row, column = divmod(int(slot), GRID[1])
        top = depth if is_target else int(rng.integers(0, CANVAS[0] - TILE[0] + 1))
        placed = add_tile(
            canvas,
            volume,
            MM_VOXEL,
            movement if is_target else Similarity.identity(),
            (top, row * TILE[1], column * TILE[2]),
            TILE,
            RAMP,
        )
        if is_target:
            truth = placed @ pair.hm_to_rebuilt
    return canvas, truth


def cut_piece(pair, width, movement, rng):
    """A square HM piece at a random place that stays inside the tile after moving.

    Returns the piece and the transform from piece to HM positions.
    """
    size = 2 * round(width / pair.hm_voxel[0] / 2)
    turn = np.abs(movement.matrix[:2, :2]).sum(1).max()
    shift = np.abs(movement.matrix[:2, 3]).max()
    room = ((TILE[1] / 2 - RAMP) * MM_VOXEL[0] - shift) / turn - width / 2
    room = int(max(room, 0) / pair.hm_voxel[0])
    x, y = np.array(pair.hm.shape[:0:-1]) // 2 - size // 2
    x, y = (int(v) for v in (x, y) + rng.integers(-room, room + 1, 2))
    piece = pair.hm[:, y : y + size, x : x + size]
    corner = np.array([x, y, 0]) * pair.hm_voxel
    piece = (piece - piece.mean()) / piece.std()
    return piece, Similarity.from_parameters(translation=corner)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, required=True, help="project data folder")
    parser.add_argument("--placements", type=Path, required=True)
    parser.add_argument(
        "--hm", choices=["supplied", "thin-half", "thick-half"], default="supplied"
    )
    parser.add_argument("--width", type=float, default=3000.0, help="of the piece in Å")
    parser.add_argument("--movements", type=int, default=5)
    parser.add_argument(
        "--noise", type=float, default=1.0, help="relative to the real MM; 0 for none"
    )
    parser.add_argument(
        "--absent", action="store_true", help="search pieces that MM does not contain"
    )
    parser.add_argument("--angle-range", type=float, default=Settings.angle_range)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    settings = Settings(angle_range=args.angle_range)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    config = {**vars(args), "settings": asdict(settings), "commit": commit}
    (args.output / "config.json").write_text(json.dumps(config, default=str, indent=1))

    rebuilt = sorted((args.data / "hm_as_mm/deconv").glob("*.mrc"))
    pairs = [
        load_pair(path.name[:14], args.data, args.hm, args.device) for path in rebuilt
    ]
    (mm_path,) = (args.data / "mm_deep/deconv").glob("*.mrc")
    degradation = compare_with_real(pairs, mm_path, args.placements, args.device)
    # Weakened one by one: in the whole mosaic, the filter would leave a faint copy of
    # every tile in the empty space above and below it.
    pairs = [replace(p, rebuilt=degradation.weaken(p.rebuilt)) for p in pairs]

    rng = np.random.default_rng(args.seed)
    generator = torch.Generator(args.device).manual_seed(args.seed)
    with open(args.output / "cases.jsonl", "w") as out:
        for target, movement in np.ndindex(len(pairs), args.movements):
            pair = pairs[target]
            moved = Similarity.from_parameters(
                scale=rng.uniform(0.96, 1.04),
                rotation_deg=(*rng.uniform(-3, 3, 2), rng.uniform(-5, 5)),
                translation=rng.uniform(-200, 200, 3),
            )
            piece, to_hm = cut_piece(pair, args.width, moved, rng)
            top = int(rng.integers(0, CANVAS[0] - TILE[0] + 1))
            mm, to_mm = lay_out(pairs, target, moved, top, args.absent, rng)
            signal = mm.std()
            if args.noise:
                noise = degradation.noise.sample(CANVAS, MM_VOXEL, generator)
                mm = mm + args.noise * noise
            # Without a true match the errors mean nothing.
            truth = (to_mm or Similarity.identity()) @ to_hm
            case = timed_registration(
                piece, pair.hm_voxel, mm, np.array(MM_VOXEL), truth, settings=settings
            )
            case["signal"] = float(signal / mm.std())
            out.write(
                json.dumps({"volume": pair.name, "movement": movement, **case}) + "\n"
            )
            out.flush()
            error = case["error"]
            print(
                f"{pair.name} move {movement}: in-plane {error['in_plane']:.1f} Å, "
                f"depth {error['depth']:.1f} Å, score {case['score']:.2f}, "
                f"runner-up {case['runner_up']:.2f}, "
                f"depth rival {case['depth_rival']:.2f}, "
                f"{'reliable' if case['reliable'] else 'UNRELIABLE'}, "
                f"{case['seconds']:.1f} s",
                flush=True,
            )


if __name__ == "__main__":
    main()
