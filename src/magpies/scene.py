"""What to show together: the volumes of a dataset and the transforms between them."""

import json
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import numpy as np

from magpies.geometry import Similarity


@dataclass(frozen=True)
class SceneVolume:
    """level is LM, MM or HM; images maps a reconstruction name to its OME-Zarr."""

    level: str
    images: dict[str, Path]

    def available(self, reconstruction: str) -> str:
        """The wanted reconstruction, or the first other one if it does not exist."""
        return reconstruction if reconstruction in self.images else min(self.images)


@dataclass(frozen=True)
class Scene:
    """All positions are shown in the coordinates of the volume named reference."""

    reference: str
    volumes: dict[str, SceneVolume]

    @classmethod
    def load(cls, path: str | PathLike[str]) -> "Scene":
        content = json.loads(Path(path).read_text())
        folder = Path(path).resolve().parent
        volumes = {
            name: SceneVolume(
                entry["level"], {k: folder / p for k, p in entry["images"].items()}
            )
            for name, entry in content["volumes"].items()
        }
        return cls(content["reference"], volumes)

    @property
    def reconstructions(self) -> list[str]:
        return sorted({kind for v in self.volumes.values() for kind in v.images})


@dataclass(frozen=True)
class Result:
    """One set of registrations; transforms[moving, fixed] maps moving to fixed."""

    name: str
    transforms: dict[tuple[str, str], Similarity]

    @classmethod
    def load(cls, path: str | PathLike[str]) -> "Result":
        content = json.loads(Path(path).read_text())
        transforms = {
            (t["moving"], t["fixed"]): Similarity(np.array(t["matrix"], dtype=float))
            for t in content["transforms"]
        }
        return cls(content["name"], transforms)

    def save(self, path: str | PathLike[str]) -> None:
        transforms = [
            {"moving": moving, "fixed": fixed, "matrix": t.matrix.tolist()}
            for (moving, fixed), t in self.transforms.items()
        ]
        content = {"name": self.name, "transforms": transforms}
        Path(path).write_text(json.dumps(content, indent=2) + "\n")

    def to_reference(self, name: str, reference: str) -> Similarity | None:
        """Chain transforms from a volume up to the reference, None if there is none."""
        if name == reference:
            return Similarity.identity()
        for (moving, fixed), transform in self.transforms.items():
            if moving == name:
                onward = self.to_reference(fixed, reference)
                if onward is not None:
                    return onward @ transform
        return None

    def partner(self, name: str, reference: str | None = None) -> str | None:
        """The volume to compare with: the one it is registered to, or the reference.

        None if the volume has no transform to it.
        """
        if reference is not None:
            linked = self.to_reference(name, reference) is not None
            return reference if linked and name != reference else None
        return next((f for m, f in self.transforms if m == name), None)
