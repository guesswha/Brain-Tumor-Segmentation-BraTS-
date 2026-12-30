"""
Figure 3.12 — Distribution of Patient-Level HD95 Values

Expected input:
    patient_metrics.csv (in the same directory as this script)

Run:
    python plot_patient_hd95.py

The supplied patient_metrics.csv uses the column name "hd95_mm".
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "patient_metrics.csv"
OUTPUT_PATH = BASE_DIR / "Figure_3_12_Patient_Level_HD95_Distribution.png"

# Load patient-level metrics
if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"Cannot find {CSV_PATH.name}. Put it in the same folder as this script."
    )

df = pd.read_csv(CSV_PATH)

# Actual column name in the supplied patient_metrics.csv
HD95_COLUMN = "hd95_mm"

if HD95_COLUMN not in df.columns:
    raise ValueError(
        f"Column '{HD95_COLUMN}' was not found.\n"
        f"Available columns: {', '.join(map(str, df.columns))}"
    )

# Convert to numeric and retain valid, non-negative HD95 observations
hd95 = pd.to_numeric(df[HD95_COLUMN], errors="coerce").dropna()
hd95 = hd95[hd95 >= 0]

print(f"Valid HD95 observations: {len(hd95)}")

if len(hd95) != 151:
    print(
        f"WARNING: Expected 151 valid observations, but found {len(hd95)}."
    )

if hd95.empty:
    raise ValueError("No valid non-negative HD95 values were found.")

# Descriptive statistics
q1 = hd95.quantile(0.25)
median = hd95.median()
q3 = hd95.quantile(0.75)
iqr = q3 - q1

# Tukey outlier fences (1.5 × IQR)
lower_fence = q1 - 1.5 * iqr
upper_fence = q3 + 1.5 * iqr
outliers = hd95[(hd95 < lower_fence) | (hd95 > upper_fence)]

print(f"Q1: {q1:.4f} mm")
print(f"Median: {median:.4f} mm")
print(f"Q3: {q3:.4f} mm")
print(f"IQR: {iqr:.4f} mm")
print(f"Outliers: {len(outliers)}")

# Box plot
fig, ax = plt.subplots(figsize=(8, 6))

ax.boxplot(
    hd95,
    vert=True,
    patch_artist=True,
    widths=0.38,
    whis=1.5,
    showfliers=True,
    boxprops=dict(
        facecolor="lightblue",
        edgecolor="black",
        linewidth=1.4,
    ),
    medianprops=dict(
        color="red",
        linewidth=2,
    ),
    whiskerprops=dict(
        color="black",
        linewidth=1.3,
    ),
    capprops=dict(
        color="black",
        linewidth=1.3,
    ),
    flierprops=dict(
        marker="o",
        markerfacecolor="orange",
        markeredgecolor="black",
        markersize=5,
        alpha=0.7,
    ),
)

ax.set_title(
    "Distribution of Patient-Level HD95 Values",
    fontsize=14,
    pad=12,
)
ax.set_ylabel("HD95 (mm)", fontsize=12)
ax.set_xticks([1])
ax.set_xticklabels(["All Patients"])
ax.grid(axis="y", linestyle=":", alpha=0.5)

fig.tight_layout()
fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")

print(f"\nFigure saved to: {OUTPUT_PATH}")
plt.show()
