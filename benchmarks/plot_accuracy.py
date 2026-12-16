"""Plot the accuracy benchmark: errors per condition, and true against false matches."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullLocator

from magpies.pipeline import MAX_RUNNER_UP, MIN_SCORE, is_reliable

INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
CONDITIONS = {
    "main": "Standard",
    "noise-0.25": "Half the noise",
    "noise-1.0": "Double the noise",
    "new-ice": "Extra ice in HM",
    "faint": "Faint structures",
}
TARGETS = {"in_plane": (40, "Error in xy (Å)"), "depth": (80, "Error in depth (Å)")}


def load(folder):
    return [json.loads(line) for line in (folder / "cases.jsonl").open()]


def passes(case):
    return is_reliable(
        case["runner_up"],
        case["score"],
        case["depth_rival"],
        case["projection_score"],
        case["depth_uncertainty"],
        case["halves_agreement"],
    )


def tidy(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(GRID)
    axis.tick_params(colors=MUTED, length=0)
    axis.grid(color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def plot_errors(runs, out, title):
    """One row per condition; runs maps its label to its cases."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    jitter = np.random.default_rng(0)
    for axis, (key, (target, label)) in zip(axes, TARGETS.items(), strict=True):
        tidy(axis)
        axis.grid(visible=False, axis="y")
        axis.axvline(target, color=MUTED, linewidth=1, linestyle="--")
        axis.text(target * 1.1, -0.62, f"target {target} Å", color=MUTED, fontsize=9)
        for row, cases in enumerate(runs.values()):
            error = np.array([case["error"][key] for case in cases])
            passed = np.array([passes(case) for case in cases])
            height = row + jitter.uniform(-0.25, 0.25, len(cases))
            for chosen, colour, marker, name in (
                (passed, BLUE, "o", "accepted"),
                (~passed, ORANGE, "X", "flagged as unreliable"),
            ):
                axis.scatter(
                    error[chosen],
                    height[chosen],
                    s=34,
                    color=colour,
                    marker=marker,
                    edgecolor="white",
                    linewidth=0.6,
                    label=name if row == 0 else None,
                )
        axis.set_xscale("log")
        axis.xaxis.set_major_formatter("{x:,g}")
        axis.set_xlabel(label, color=INK)
    axes[0].set_yticks(
        range(len(runs)),
        [f"{label} ({len(cases)})" for label, cases in runs.items()],
        color=INK,
    )
    axes[0].set_ylim(len(runs) - 0.5, -0.8)
    figure.suptitle(
        title,
        color=INK,
        x=0.02,
        ha="left",
    )
    figure.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        ncols=2,
        frameon=False,
    )
    figure.tight_layout()
    figure.savefig(out, dpi=200)


def plot_confidence(groups, out):
    figure, axis = plt.subplots(figsize=(8.5, 5.6))
    tidy(axis)
    axis.axvline(MAX_RUNNER_UP, color=MUTED, linewidth=1, linestyle="--")
    axis.axhline(MIN_SCORE, color=MUTED, linewidth=1, linestyle="--")
    for (name, cases), colour, marker in zip(
        groups.items(), (BLUE, AQUA, ORANGE, INK), ("o", "D", "X", "P"), strict=True
    ):
        axis.scatter(
            [case["runner_up"] for case in cases],
            [case["score"] for case in cases],
            s=38,
            color=colour,
            marker=marker,
            edgecolor="white",
            linewidth=0.6,
            label=f"{name} ({len(cases)})",
        )
    axis.set_yscale("log")
    axis.yaxis.set_major_locator(FixedLocator([0.03, 0.1, 0.3]))
    axis.yaxis.set_major_formatter("{x:g}")
    axis.yaxis.set_minor_locator(NullLocator())
    axis.text(
        MAX_RUNNER_UP - 0.01,
        0.6,
        "accepted",
        color=MUTED,
        ha="right",
    )
    axis.set_xlabel("Best match elsewhere, relative to the chosen one", color=INK)
    axis.set_ylabel("3D correlation after refinement", color=INK)
    axis.set_title("True and false matches", color=INK, loc="left")
    axis.legend(frameon=False, loc="lower left")
    figure.tight_layout()
    figure.savefig(out, dpi=200)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "benchmark", type=Path, help="folder with one run per condition"
    )
    parser.add_argument("--real", type=Path, nargs="+", required=True)
    parser.add_argument("--mirrored", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = {label: load(args.benchmark / name) for name, label in CONDITIONS.items()}

    def registered(paths):
        return [r for path in paths for r in json.loads(path.read_text())["results"]]

    args.out.mkdir(parents=True, exist_ok=True)
    plot_errors(
        runs,
        args.out / "errors.png",
        "Registration error on synthetic HM volumes with known positions",
    )
    synthetic = [case for cases in runs.values() for case in cases]
    groups = {
        "Synthetic, true position known": synthetic,
        "Real HM volumes": registered(args.real),
        "Synthetic without structure": load(args.benchmark / "null"),
        "Real HM volumes, mirrored": registered(args.mirrored),
    }
    plot_confidence(groups, args.out / "confidence.png")


if __name__ == "__main__":
    main()
