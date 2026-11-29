#!/usr/bin/env python3
"""Regenerate the README figures in results/ from files in this repository.

Every value plotted is read from a committed file (metrics JSON, golden HLS
samples, Vitis HLS and Vivado reports); nothing is typed in by hand.

    python scripts/make_readme_figures.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
HLS = ROOT / "6_hardware" / "hls" / "radar_cnn_hls_accel"
VIVADO = ROOT / "6_hardware" / "vivado"
CV = ROOT / "outputs" / "recordwise_topk3_stride32_cv5_capped8"
CLASSES = ["Drone", "Bird", "Human", "Corner Reflector"]

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # categorical slots 1-3
BLUES = LinearSegmentedColormap.from_list("seq", ["#f3f6fb", "#2a78d6", "#0f3b73"])

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_2,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)


def save(fig, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", (OUT / name).relative_to(ROOT))


def bar_labels(ax, bars, fmt="{:.1f}") -> None:
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=TEXT_2)


# ----------------------------------------------------------------------------
def spectrograms() -> None:
    """One golden input spectrogram per class (HLS testbench samples)."""
    tokens = (HLS / "golden" / "input_samples.txt").read_text().split()
    count, pos, samples = int(tokens[0]), 1, []
    for _ in range(count):
        idx, label = int(tokens[pos]), int(tokens[pos + 1])
        img = np.array(tokens[pos + 2 : pos + 2 + 10000], dtype=float).reshape(100, 100)
        samples.append((idx, label, img))
        pos += 2 + 10000
    first = {}
    for idx, label, img in samples:
        first.setdefault(label, img)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    for c, ax in enumerate(axes):
        ax.imshow(first[c], cmap="magma", aspect="auto", origin="lower")
        ax.set_title(CLASSES[c])
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Doppler")
    for ax in axes:
        ax.set_xlabel("time")
    save(fig, "spectrograms.png")


def cv_folds() -> None:
    data = json.loads((CV / "cross_validation_metrics.json").read_text())
    folds = data["folds"]
    keys = [("window_accuracy", "Window accuracy"), ("window_macro_f1", "Window macro-F1"),
            ("recording_accuracy", "Recording accuracy")]
    x = np.arange(len(folds))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, (k, name) in enumerate(keys):
        vals = [f[k] * 100 for f in folds]
        ax.bar(x + (i - 1) * w, vals, w - 0.03, color=SERIES[i], label=name)
        mean = data["summary"][k]["mean"] * 100
        ax.axhline(mean, color=SERIES[i], lw=1, ls="--", alpha=0.6)
    ax.set_xticks(x, [f"Fold {f['fold']}" for f in folds])
    ax.set_ylabel("%")
    ax.set_ylim(0, 105)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Grouped 5-fold cross-validation (dashed = mean)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    save(fig, "cv_folds.png")


def confusion() -> None:
    cm = sum(np.array(json.loads((CV / f"fold_{i}" / "test_metrics.json").read_text())["confusion_matrix"])
             for i in range(1, 6))
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(norm, cmap=BLUES, vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{norm[i, j] * 100:.0f}%\n({cm[i, j]})", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.55 else TEXT)
    short = ["Drone", "Bird", "Human", "CR"]
    ax.set_xticks(range(4), short)
    ax.set_yticks(range(4), short)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Window-level confusion, 5 folds summed")
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "confusion_cv.png")


def split_comparison() -> None:
    rw = (ROOT / "outputs" / "recordwise" / "comparison.md").read_text()
    imb = (ROOT / "outputs" / "imbalance_strategy_comparison" / "comparison.md").read_text()
    cv = json.loads((CV / "cross_validation_metrics.json").read_text())["summary"]

    def row(text, start):
        line = next(l for l in text.splitlines() if l.startswith("| " + start))
        nums = re.findall(r"([\d.]+)%", line)
        return float(nums[0]), float(nums[1])

    rows = [
        ("Window-level split\n(Radar2DCNN)", *row(rw, "Window-level")),
        ("Row-disjoint split\n(Radar2DCNN)", *row(rw, "Record-wise")),
        ("Grouped single split\n(DS-CNN)", *row(imb, "Capped weights (8)")),
        ("Grouped 5-fold mean\n(DS-CNN)", cv["window_accuracy"]["mean"] * 100, cv["window_macro_f1"]["mean"] * 100),
    ]
    x = np.arange(len(rows))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    b1 = ax.bar(x - w / 2, [r[1] for r in rows], w - 0.03, color=SERIES[0], label="Accuracy")
    b2 = ax.bar(x + w / 2, [r[2] for r in rows], w - 0.03, color=SERIES[1], label="Macro-F1")
    bar_labels(ax, b1)
    bar_labels(ax, b2)
    ax.set_xticks(x, [r[0] for r in rows], fontsize=9)
    ax.set_ylabel("%")
    ax.set_ylim(0, 110)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Window-level test metrics by split strategy")
    ax.legend(ncol=2, loc="upper right")
    save(fig, "split_comparison.png")


def hls_builds() -> None:
    def csynth(folder):
        line = next(l for l in (HLS / "reports" / folder / "csynth.rpt").read_text().splitlines()
                    if re.match(r"\s*\|\+ radar_cnn", l))
        cells = [c.strip() for c in line.split("|")]
        latency = int(cells[4])
        bram_pct = int(re.search(r"\((\d+)%\)", cells[10]).group(1))
        return latency, bram_pct

    def cosim(folder):
        line = next(l for l in (HLS / "reports" / folder / "cosim.rpt").read_text().splitlines() if "Verilog" in l)
        return int(line.split("|")[3])

    names = ["Frame-buffered", "Streaming\nbaseline", "Streaming\noptimized"]
    folders = ["frame_buffered_vitis2025_1", "baseline_vitis2025_1", "optimized_vitis2022_2"]
    syn = [csynth(f) for f in folders]
    co = [None, cosim(folders[1]), cosim(folders[2])]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    b = a1.bar(names, [s[1] for s in syn], 0.55, color=SERIES[0])
    a1.axhline(100, color=TEXT_2, lw=1, ls="--")
    a1.text(2.3, 103, "device capacity", ha="right", fontsize=8, color=TEXT_2)
    bar_labels(a1, b, "{:.0f}%")
    a1.set_ylabel("BRAM_18K, % of K26")
    a1.set_title("C-synthesis BRAM estimate")
    a1.yaxis.grid(True, color=GRID, lw=0.6)
    a1.set_axisbelow(True)

    b = a2.bar(names[1:], [c / 1000 for c in co[1:]], 0.45, color=SERIES[0])
    bar_labels(a2, b, "{:.0f}k")
    a2.set_ylabel("cycles per frame (thousands)")
    a2.set_title("C/RTL co-simulation latency")
    a2.yaxis.grid(True, color=GRID, lw=0.6)
    a2.set_axisbelow(True)
    a2.set_ylim(0, max(co[1:]) / 1000 * 1.18)
    save(fig, "hls_builds.png")


def vivado_resources() -> None:
    rows = {"LUT": r"CLB LUTs", "FF": r"CLB Registers", "BRAM": r"Block RAM Tile", "DSP": r"DSPs"}

    def util(build):
        text = (VIVADO / build / "utilization_placed.rpt").read_text()
        out = {}
        for k, pat in rows.items():
            m = re.search(r"^\|\s*" + pat + r"\s*\|\s*[\d.]+\s*\|.*?\|\s*([\d.]+)\s*\|\s*$", text, re.M)
            out[k] = float(m.group(1))
        return out

    base, opt = util("baseline_100mhz"), util("optimized")
    x = np.arange(len(rows))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    b1 = ax.bar(x - w / 2, [base[k] for k in rows], w - 0.03, color=SERIES[0], label="Baseline build")
    b2 = ax.bar(x + w / 2, [opt[k] for k in rows], w - 0.03, color=SERIES[1], label="Optimized build")
    bar_labels(ax, b1)
    bar_labels(ax, b2)
    ax.set_xticks(x, list(rows))
    ax.set_ylabel("% of K26")
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Post-placement utilization, integrated system")
    ax.legend(ncol=2, loc="upper right")
    save(fig, "vivado_resources.png")


if __name__ == "__main__":
    spectrograms()
    cv_folds()
    confusion()
    split_comparison()
    hls_builds()
    vivado_resources()
