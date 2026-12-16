"""Plot and summarise the benchmark on HM volumes rebuilt like MM."""

import argparse
from pathlib import Path

import numpy as np
from plot_accuracy import TARGETS, load, plot_errors

CONDITIONS = {
    "large": "400 nm pieces",
    "standard": "300 nm pieces",
    "small": "200 nm pieces",
    "no-noise": "No added noise",
    "double-noise": "Double the noise",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path, help="folder with one run per name")
    args = parser.parse_args()
    runs = {label: load(args.benchmark / name) for name, label in CONDITIONS.items()}
    print("condition: on target, accepted, accepted but off target; errors in Å")
    for label, cases in runs.items():
        accepted = np.array([case["reliable"] for case in cases])
        errors = {
            key: np.array([case["error"][key] for case in cases]) for key in TARGETS
        }
        good = np.all([errors[key] <= TARGETS[key][0] for key in TARGETS], axis=0)
        spread = ", ".join(
            f"{key} median {np.median(e):.1f}, 95 % {np.percentile(e, 95):.1f}"
            for key, e in errors.items()
        )
        print(
            f"{label}: {good.sum()} of {len(cases)}, {accepted.sum()}, "
            f"{(accepted & ~good).sum()}; {spread}"
        )
    absent = load(args.benchmark / "absent")
    wrong = sum(case["reliable"] for case in absent)
    print(f"pieces that MM does not contain: {wrong} of {len(absent)} accepted")
    plot_errors(
        runs,
        args.benchmark / "errors.png",
        "Registration error on HM pieces in volumes rebuilt like MM",
    )


if __name__ == "__main__":
    main()
