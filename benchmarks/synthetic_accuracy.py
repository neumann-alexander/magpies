"""Register synthetic HM stand-ins with known answers and record the errors.

Writes one JSON line per case to the output folder; figures are made separately.
"""

import argparse
import json
import subprocess
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from magpies.evaluation import registration_error
from magpies.geometry import Similarity
from magpies.io.mrc import read_volume
from magpies.pipeline import Settings, register
from magpies.preprocess import coverage_mask
from magpies.refine import Expectation
from magpies.resample import volume_centre
from magpies.search import Prior
from magpies.synthetic import (
    NoiseModel,
    cut_stand_in,
    extract_structure,
    scramble_phases,
    wedge_mask,
)

HM_SHAPE = (68, 552, 552)  # the real HM volumes: 75 x 607 x 607 nm
HM_VOXEL = (11.0, 11.0, 11.0)
TILT_RANGE = (-56.0, 64.0)  # measured from the empty wedge in the MM spectrum
# MM voxels (x, y, z) at the centres of the 14 real HM volumes, as registered from the
# reconstructions before IsoNet.
MEASURED_SITES = (
    (685.0, 784.0, 10.3),
    (671.3, 498.3, 4.9),
    (715.9, 335.6, 13.1),
    (404.2, 602.1, 27.8),
    (448.2, 911.0, 21.2),
    (145.4, 960.9, 3.6),
    (138.2, 724.9, 8.2),
    (132.0, 268.4, -2.7),
    (441.2, 435.7, 24.1),
    (989.7, 446.1, 7.5),
    (984.0, 675.3, 18.6),
    (719.9, 1027.3, 17.8),
    (983.8, 904.5, 18.0),
    (165.0, 96.9, 7.9),
)


@dataclass(frozen=True)
class Scene:
    """Noise-free structure, its noise model and one noisy MM volume."""

    structure: torch.Tensor
    noise: NoiseModel
    noise_by_depth: torch.Tensor
    mm: torch.Tensor
    covered: torch.Tensor
    voxel: np.ndarray


def build_scene(path: Path, device: str, seed: int, strictness: float) -> Scene:
    source = read_volume(path)
    volume = torch.as_tensor(np.array(source.data, dtype=np.float32), device=device)
    covered = coverage_mask(volume)
    volume = volume / volume[:, covered].std()
    structure = extract_structure(volume, strictness=strictness)
    residual = volume - structure
    noise = NoiseModel.from_background(
        residual[:, 150:950, 100:1000], source.voxel_size
    )
    strength = residual[:, covered].std(1)[:, None, None]
    generator = torch.Generator(device).manual_seed(seed)
    drawn = noise.sample(volume.shape, source.voxel_size, generator)
    area = covered.to(volume.dtype)
    mm = (structure + drawn / drawn.std() * strength) * area
    return Scene(structure, noise, strength, mm, covered, source.voxel_size)


def random_site(scene: Scene, rng: np.random.Generator) -> np.ndarray:
    """A covered place in MM, at the depths where the real HM volumes lie."""
    extent = np.array(scene.mm.shape[::-1]) * scene.voxel
    covered = scene.covered.cpu().numpy()
    while True:
        x, y = rng.uniform(3500, extent[:2] - 3500)
        corners = [
            covered[int((y + b) / scene.voxel[1]), int((x + a) / scene.voxel[0])]
            for a in (-3300, 3300)
            for b in (-3300, 3300)
        ]
        if all(corners):
            return np.array([x, y, rng.uniform(400, 840)])


def known_answers(
    scene: Scene, random_sites: int | None, movements: int, seed: int
) -> Iterator[tuple[int, int, Similarity, np.ndarray]]:
    """Yield site, movement, true transform and the error of the position prior."""
    rng = np.random.default_rng(seed)
    centre = volume_centre(HM_SHAPE, HM_VOXEL)
    if random_sites is None:
        sites = np.array(MEASURED_SITES) * scene.voxel
    else:
        sites = []
        while len(sites) < random_sites:
            site = random_site(scene, rng)
            shift = Similarity.from_parameters(translation=site - centre)
            if structure_strength(scene, shift) > 0.25:
                sites.append(site)
    for site, middle in enumerate(sites):
        for movement in range(movements):
            truth = Similarity.from_parameters(
                scale=rng.uniform(0.96, 1.04),
                rotation_deg=(*rng.uniform(-3, 3, 2), rng.uniform(-5, 5)),
                centre=centre,
                translation=middle + rng.uniform(-200, 200, 3) - centre,
            )
            yield site, movement, truth, rng.uniform(-5000, 5000, 2)


def make_hm(scene, truth, noise_level, generator):
    """HM as its own tilt series would show it: own missing wedge, own noise.

    Built in a box three times as deep and then cut, because the missing wedge
    smears in structure from above and below.
    """
    depth = HM_SHAPE[0]
    deep = (3 * depth, *HM_SHAPE[1:])
    lower = Similarity.from_parameters(translation=(0, 0, -depth * HM_VOXEL[2]))
    clean = cut_stand_in(scene.structure, scene.voxel, truth @ lower, deep, HM_VOXEL)
    wedge = wedge_mask(deep, HM_VOXEL, TILT_RANGE, clean.device)
    clean = torch.fft.irfftn(torch.fft.rfftn(clean) * wedge, s=deep)
    drawn = scene.noise.sample(deep, HM_VOXEL, generator)
    strength = scene.noise_by_depth.mean() * noise_level
    return (clean + drawn / drawn.std() * strength)[depth : 2 * depth]


def structure_strength(scene, truth):
    """Spread of the noise-free depth projection relative to that of the noise."""
    clean = cut_stand_in(scene.structure, scene.voxel, truth, HM_SHAPE, HM_VOXEL)
    noise = (scene.mm - scene.structure)[2:21, scene.covered].mean(0).std()
    return float(clean.mean(0).std() / noise)


def new_ice(scene, generator):
    """Three crystals of 120 to 200 nm that only exist in HM, as bright shells."""
    device = scene.mm.device
    draws = torch.rand(3, 4, generator=generator, device=device).tolist()
    z, y, x = torch.meshgrid(
        *(torch.arange(n, device=device) * HM_VOXEL[0] for n in HM_SHAPE), indexing="ij"
    )
    ice = torch.zeros(HM_SHAPE, device=device)
    for a, b, c, d in draws:
        centre = (a * 750, b * 6000, c * 6000)
        distance = sum((p - q) ** 2 for p, q in zip((z, y, x), centre, strict=True))
        shell = (distance.sqrt() - (600 + 400 * d)) / 60
        ice += 6 * (1 - shell**2) * torch.exp(-(shell**2) / 2)
    return ice * scene.noise_by_depth.mean()


def timed_registration(hm, hm_voxel, mm, mm_voxel, truth, **options):
    """Register HM in MM and describe the result next to the known answer."""
    start = time.perf_counter()
    result = register(hm, hm_voxel, mm, mm_voxel, **options)
    seconds = time.perf_counter() - start

    def error(transform):
        return asdict(registration_error(transform, truth, hm.shape, hm_voxel))

    return {
        "seconds": seconds,
        "z_score": result.search.z_score,
        "widened": result.widened,
        "runner_up": result.search.runner_up,
        "depth_rival": result.depth_rival,
        "projection_score": result.projection_score,
        "reliable": bool(result.reliable),
        "depth_uncertainty": result.depth_uncertainty,
        "spread": asdict(result.spread),
        "halves_agreement": result.halves_agreement,
        "agrees_with_prior": result.search.agrees_with_prior,
        "score_2d": result.search.candidates[0].score,
        "score": result.score,
        "error_2d": error(result.search.candidates[0].transform),
        "error": error(result.transform),
        "scale_error": result.transform.scale / truth.scale - 1,
        "found": result.transform.matrix.tolist(),
        "truth": truth.matrix.tolist(),
    }


def run_case(scene, truth, prior_offset, hm, settings):
    centre = volume_centre(HM_SHAPE, HM_VOXEL)
    prior = None
    if prior_offset is not None:
        expected = truth.apply([centre])[0][:2] + prior_offset
        prior = Prior(tuple(expected), radius=10_000.0, angle_deg=0.0, angle_range=10.0)
    return {
        **timed_registration(
            hm, HM_VOXEL, scene.mm, scene.voxel, truth, prior=prior, settings=settings
        ),
        "structure": structure_strength(scene, truth),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mm", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--random-sites",
        type=int,
        help="random places with visible structure instead of the real HM sites",
    )
    parser.add_argument("--movements", type=int, default=5)
    parser.add_argument("--hm-noise", type=float, default=0.5)
    parser.add_argument(
        "--strictness",
        type=float,
        default=2.5,
        help="how far structure must stand out from noise to enter the stand-ins",
    )
    parser.add_argument("--slab", type=float)
    parser.add_argument("--border", type=float, default=Settings.border)
    parser.add_argument("--no-expectation", action="store_true")
    parser.add_argument("--clip-projections", type=float, default=3.0)
    parser.add_argument(
        "--projection-weight", type=float, default=Settings.projection_weight
    )
    parser.add_argument(
        "--angle-range",
        type=float,
        help="search the whole MM image without prior, but only these angles",
    )
    parser.add_argument("--mask-ice", action="store_true")
    parser.add_argument("--no-whiten", action="store_true")
    parser.add_argument("--new-ice", action="store_true", help="add ice only to HM")
    parser.add_argument("--null", action="store_true", help="scramble HM structure")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        slab=args.slab,
        mask_ice=args.mask_ice,
        border=args.border,
        clip_projections=args.clip_projections,
        expectation=None if args.no_expectation else Expectation(),
        whiten=not args.no_whiten,
        projection_weight=args.projection_weight,
        angle_range=args.angle_range or 180.0,
    )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    config = {**vars(args), "settings": asdict(settings), "commit": commit}
    (args.output / "config.json").write_text(json.dumps(config, default=str, indent=1))

    scene = build_scene(args.mm, args.device, args.seed, args.strictness)
    generator = torch.Generator(args.device).manual_seed(args.seed + 1)
    cases = known_answers(scene, args.random_sites, args.movements, args.seed)
    with open(args.output / "cases.jsonl", "w") as out:
        for site, movement, truth, prior_offset in cases:
            hm = make_hm(scene, truth, args.hm_noise, generator)
            if args.new_ice:
                hm = hm + new_ice(scene, generator)
            if args.null:
                hm = scramble_phases(hm, generator)
            offset = None if args.angle_range else prior_offset
            case = run_case(scene, truth, offset, hm, settings)
            out.write(json.dumps({"site": site, "movement": movement, **case}) + "\n")
            out.flush()
            error = case["error"]
            print(
                f"site {site} move {movement}: in-plane {error['in_plane']:.1f} Å, "
                f"depth {error['depth']:.1f} Å, z {case['z_score']:.1f}, "
                f"score {case['score']:.2f}, {case['seconds']:.1f} s",
                flush=True,
            )


if __name__ == "__main__":
    main()
