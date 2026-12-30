"""
Figure 3.11 — Distribution of Patient-Level Dice Scores

Place this script in the same directory as patient_metrics.csv, then run:
    python plot_patient_dice.py

Optional:
    python plot_patient_dice.py --csv patient_metrics.csv --column Dice
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


EXPECTED_MEAN = 0.8736
EXPECTED_MEDIAN = 0.9171
EXPECTED_COUNT = 151


def find_dice_column(df: pd.DataFrame, requested: str | None = None) -> str:
    """Find the patient-level Dice column, or validate an explicitly named column."""
    if requested:
        if requested not in df.columns:
            raise ValueError(
                f"Column '{requested}' was not found. Available columns: "
                f"{', '.join(map(str, df.columns))}"
            )
        return requested

    # Prefer exact/common Dice column names.
    preferred = [
        "patient_dice", "patient_level_dice", "dice_score",
        "dice", "mean_dice", "Dice", "Patient_Dice",
    ]
    normalized = {str(col).strip().lower(): col for col in df.columns}

    for name in preferred:
        if name.lower() in normalized:
            return normalized[name.lower()]

    # Otherwise, choose a column whose name contains "dice".
    candidates = [col for col in df.columns if "dice" in str(col).lower()]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise ValueError(
            "More than one Dice column was found: "
            f"{candidates}. Specify the intended one with --column."
        )

    raise ValueError(
        "Could not identify a Dice column. Specify its name with --column."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Plot the distribution of patient-level Dice scores."
    )
    parser.add_argument(
        "--csv",
        default="patient_metrics.csv",
        help="CSV filename or path (default: patient_metrics.csv)",
    )
    parser.add_argument(
        "--column",
        default=None,
        help="Name of the patient-level Dice column (optional)",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.is_absolute():
        csv_path = Path(__file__).resolve().parent / csv_path

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Could not find '{csv_path}'. Put patient_metrics.csv in the "
            "same directory as this script, or pass its path using --csv."
        )

    df = pd.read_csv(csv_path)
    dice_column = find_dice_column(df, args.column)

    scores = pd.to_numeric(df[dice_column], errors="coerce").dropna()
    scores = scores[(scores >= 0) & (scores <= 1)]

    if scores.empty:
        raise ValueError(
            f"No valid Dice scores in column '{dice_column}'. "
            "Expected numeric values between 0 and 1."
        )

    actual_mean = scores.mean()
    actual_median = scores.median()

    # Create the histogram.
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(
        scores,
        bins=15,
        range=(0, 1),
        edgecolor="black",
        linewidth=0.8,
        alpha=0.8,
    )

    ax.axvline(
        EXPECTED_MEAN,
        linestyle="--",
        linewidth=2,
        label=f"Mean = {EXPECTED_MEAN:.4f}",
    )
    ax.axvline(
        EXPECTED_MEDIAN,
        linestyle="-.",
        linewidth=2,
        label=f"Median = {EXPECTED_MEDIAN:.4f}",
    )

    ax.set_title("Distribution of Patient-Level Dice Scores", fontsize=14)
    ax.set_xlabel("Patient-Level Dice Score", fontsize=12)
    ax.set_ylabel("Number of Patients", fontsize=12)
    ax.set_xlim(0, 1)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=True)
    fig.tight_layout()

    output_path = csv_path.parent / "Figure_3_11_Patient_Level_Dice_Distribution.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Loaded {len(scores)} valid Dice scores from: {csv_path}")
    print(f"Dice column: {dice_column}")
    print(f"Actual mean:   {actual_mean:.4f} (reference: {EXPECTED_MEAN:.4f})")
    print(f"Actual median: {actual_median:.4f} (reference: {EXPECTED_MEDIAN:.4f})")
    if len(scores) != EXPECTED_COUNT:
        print(
            f"WARNING: expected {EXPECTED_COUNT} patient values, "
            f"but found {len(scores)} valid values."
        )
    if abs(actual_mean - EXPECTED_MEAN) > 0.0001:
        print("WARNING: calculated mean differs from the supplied reference mean.")
    if abs(actual_median - EXPECTED_MEDIAN) > 0.0001:
        print("WARNING: calculated median differs from the supplied reference median.")

    print(f"Figure saved to: {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
