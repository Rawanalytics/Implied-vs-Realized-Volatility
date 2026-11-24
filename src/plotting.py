"""Shared figure style and color palette, so every notebook's plots look the same.

Usage in a notebook setup cell:
    from src import plotting
    plotting.apply_style()
    C = plotting.COLORS
"""

import matplotlib.pyplot as plt

# One color per kind of series, reused across notebooks so a reader can recognise a
# series by color alone. Plain matplotlib defaults only; a transformed series (log,
# shifted) keeps the color of the series it came from
COLORS = {
    "rv": "tab:blue",          # realized volatility, including log(rv)
    "vix": "tab:red",          # implied volatility (VIX)
    "ret": "tab:gray",         # daily returns
    "log": "tab:blue",         # log-transformed realized volatility (same series, same color)
    "forecast": "tab:orange",  # model forecast paths and their bands
    "alt": "tab:green",        # a second model drawn on the same axes
    "resid": "tab:gray",       # residuals
    # Naive benchmarks, keyed by their column names in notebook 02's `bench` table, so a
    # loop can use C[col]. Distinct from the target (blue), the VIX (red) and the model
    # colors (orange, green), so benchmarks and models can share one axis in notebook 06
    "random_walk": "tab:brown",  # random walk (no drift) benchmark
    "hist_mean": "tab:olive",    # expanding historical mean benchmark
    "ewma": "tab:cyan",          # EWMA / RiskMetrics benchmark
}


def apply_style():
    """Set matplotlib defaults for the whole notebook (size, grid, spines, fonts, lines)."""
    plt.rcParams.update({
        "figure.figsize": (12, 5),
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "axes.xmargin": 0,             # x-axis ends where the data end
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "lines.linewidth": 0.9,        # daily series have ~8,000 points; thin lines stay readable
        "legend.frameon": False,
        "legend.fontsize": 10,
    })
