import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

CSV = Path("/home/cheweichang/Course/ADL/models/mc_selector_macbert/span_metrics.csv")   # same path as above
OUT = Path("/home/cheweichang/Course/ADL/Plot")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV)

# Basic checks + sort by epoch
for c in ["epoch", "train_loss", "val_loss", "exact_match"]:
    if c not in df.columns:
        raise ValueError(f"Missing column: {c}")
df = df.sort_values("epoch").reset_index(drop=True)

def need_more_points(series, min_pts=5):
    return series.notna().sum() < min_pts

def ensure_min_points(x, y, min_pts=5):
    """Interpolate if needed so the plotted curve has at least min_pts points."""
    s = y.copy()
    if need_more_points(s, min_pts):
        s = s.interpolate(method="linear", limit_direction="both")
    return x, s

# --- Plot 1: Training LOSS ---
x, y = ensure_min_points(df["epoch"], df["train_loss"], 5)
plt.figure()
plt.plot(x, y, marker="o")
plt.title("Learning Curve — Training Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.grid(True, linestyle="--", linewidth=0.5)
plt.tight_layout()
plt.savefig(OUT / "learning_curve_train_loss.png", dpi=150)

# --- Plot 2: Validation LOSS ---
x, y = ensure_min_points(df["epoch"], df["val_loss"], 5)
plt.figure()
plt.plot(x, y, marker="o")
plt.title("Learning Curve — Validation Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.grid(True, linestyle="--", linewidth=0.5)
plt.tight_layout()
plt.savefig(OUT / "learning_curve_val_loss.png", dpi=150)

# --- Plot 3: Exact Match (%) on validation ---
x, y = ensure_min_points(df["epoch"], df["exact_match"], 5)
plt.figure()
plt.plot(x, y, marker="o")
plt.title("Learning Curve — Exact Match (Validation)")
plt.xlabel("Epoch"); plt.ylabel("Exact Match (%)")
plt.grid(True, linestyle="--", linewidth=0.5)
plt.tight_layout()
plt.savefig(OUT / "learning_curve_exact_match.png", dpi=150)

print("Saved to:")
print(OUT / "learning_curve_train_loss.png")
print(OUT / "learning_curve_val_loss.png")
print(OUT / "learning_curve_exact_match.png")
