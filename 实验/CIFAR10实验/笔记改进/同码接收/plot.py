"""Plot accuracy and reconstruction error of the three paired readouts."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=HERE)
    out = parser.parse_args().dir
    with (out / "receivers.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False}):
        fig, axes = plt.subplots(2, 2, figsize=(9.7, 6.4), sharex=True, sharey="row")
        styles = [
            ("direct", "Direct MLP / received code", "#64748b", "o"),
            ("same_capacity_ce", "Capacity control (CE)", "#ce7121", "^"),
            ("feature_restore", "Feature restoration (CE + MSE)", "#006b74", "s"),
        ]
        for col, (training, title) in enumerate((("clean", "Trained on clean features"),
                                                  ("matched", "Trained on matched channel"))):
            axes[0, col].set_title(title, fontsize=13)
            for name, label, color, marker in styles:
                group = sorted([r for r in rows if r["training"] == training and r["receiver"] == name],
                               key=lambda r: int(r["snr_db"]))
                snr = [int(r["snr_db"]) for r in group]
                for row, (metric, scale) in enumerate((("accuracy", 100), ("feature_mse", 1))):
                    axes[row, col].plot(snr, [float(r[metric])*scale for r in group],
                                        color=color, marker=marker, label=label, linewidth=1.8)
            for ax in axes[:, col]:
                ax.grid(axis="y", linewidth=.6, alpha=.28)
                ax.set_xticks((0, 5, 10, 20))
            axes[1, col].set_xlabel("Test channel SNR (dB)")
        axes[0, 0].set_ylabel("Test accuracy (%)")
        axes[1, 0].set_ylabel("MSE to clean feature")
        axes[1, 0].set_yscale("log")
        fig.suptitle("CIFAR-10  /  Same received code, three readouts", fontsize=16, y=.975)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", frameon=False, ncol=3, fontsize=9)
        fig.tight_layout(rect=(0, .055, 1, .945))
        fig.savefig(out / "同码接收.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
