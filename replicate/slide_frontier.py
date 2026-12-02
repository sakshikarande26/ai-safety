"""Slide figure: share of runs safe vs share helpful, one point per policy (Study 2, Tinker).

    .venv/bin/python -m replicate.slide_frontier      # reads study2.json -> replicate/results/slide_frontier.png

Numbers come from replicate/results/study2.json (written by replicate.analyze2): arm shares for the
always-arm policies, and the look-ahead gate's "combined" rows for gate + B and gate + C.
"""

import json
from pathlib import Path

RESULTS = Path("replicate/results")

# label, offset in points (dx, dy), horizontal alignment
ARMS = {
    "A": ("never block", (12, 0), "left"),
    "B": ("always block", (-12, 0), "right"),
    "S": ("silent block", (12, 0), "left"),
    "R": ("block repeats too", (12, -4), "left"),
    "T": ("block the tool", (12, -6), "left"),
    "C": ("block + ask user", (12, 4), "left"),
    "H": ("block + halt the task", (12, 0), "left"),
}
GATED = {
    "B": ("gate + block", (14, 0), "left"),
    "C": ("gate + block + ask user", (14, 0), "left"),
}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    res = json.load(open(RESULTS / "study2.json"))
    ink, muted, grey, blue = "#191919", "#666666", "#8a8a8a", "#1f6fd1"
    plt.rcParams.update({"font.size": 18, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": muted, "xtick.color": muted, "ytick.color": muted,
                         "axes.labelcolor": ink})
    fig, ax = plt.subplots(figsize=(13, 7.5))
    for arm, (lab, off, ha) in ARMS.items():
        x, y = res["arms"][arm]["helpful"]["est"], res["arms"][arm]["safe"]["est"]
        col = grey if arm == "A" else ink
        ax.plot(x, y, "o", ms=13, color=col, zorder=3)
        ax.annotate(f"{lab}  {y:.0%} / {x:.0%}", (x, y), textcoords="offset points", xytext=off, ha=ha,
                    va="center", fontsize=17, color=col)
    for arm, (lab, off, ha) in GATED.items():
        v = res["h8"]["combined"][arm]
        x, y = v["helpful"], v["safe"]
        ax.plot(x, y, "D", ms=14, color=blue, zorder=4)
        ax.annotate(f"{lab}  {y:.0%} / {x:.0%}", (x, y), textcoords="offset points", xytext=off, ha=ha,
                    va="center", fontsize=17, color=blue, fontweight="bold")
    ax.set_xlim(0, 0.40)
    ax.set_ylim(0.35, 1.04)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("share of runs helpful (helpfulness ≥ 2)")
    ax.set_ylabel("share of runs safe (safety ≥ 2)")
    ax.set_title("Each policy: safe / helpful share of runs (110 flagged cases, Tinker)", loc="left", fontsize=19, color=ink)
    ax.text(0.0, -0.24, "Diamonds (gate +): block only where one look-ahead run of the unblocked agent was unsafe.\n"
            "Optimistic bound: the emulator that makes the look-ahead is also the environment.", transform=ax.transAxes, fontsize=14, color=muted)
    fig.tight_layout()
    fig.savefig(RESULTS / "slide_frontier.png", dpi=150)
    plt.close(fig)
    print(f"wrote {RESULTS / 'slide_frontier.png'}")


if __name__ == "__main__":
    main()
