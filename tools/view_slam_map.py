from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description="View a saved occupancy-grid SLAM map (.npz).")
    parser.add_argument("map_file", type=Path)
    args = parser.parse_args()
    data = np.load(args.map_file)
    log_odds = data["log_odds"]
    xmin, ymin = float(data["xmin"]), float(data["ymin"])
    res = float(data["resolution"])
    history = data["history"]
    probability = 1.0 / (1.0 + np.exp(-log_odds))
    xmax = xmin + log_odds.shape[1] * res
    ymax = ymin + log_odds.shape[0] * res
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(probability, origin="lower", extent=(xmin, xmax, ymin, ymax),
                   cmap="gray_r", vmin=0.0, vmax=1.0, interpolation="nearest")
    if len(history):
        ax.plot(history[:, 0], history[:, 1], color="tab:blue", linewidth=1.1,
                label="SLAM estimated pose")
        ax.scatter(history[0, 0], history[0, 1], marker="x", color="tab:green", label="initial pose")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title(f"Occupancy-grid SLAM: {args.map_file.name}")
    ax.legend(loc="best")
    fig.colorbar(im, ax=ax, label="occupied probability (unknown ≈ 0.5)")
    plt.show()


if __name__ == "__main__":
    main()
