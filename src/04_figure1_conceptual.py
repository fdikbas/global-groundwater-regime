# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = Path(r"D:/PythonCodes/GlobalGWDrought")
if not BASE_DIR.exists():
    BASE_DIR = Path(__file__).resolve().parent

OUT_DIR = BASE_DIR / "out_paper3_figure_designs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FIG_STEM = "Figure_1_conceptual_trend_vs_regime"

def metric_text(y):
    y = np.asarray(y, dtype=float)

    runs = []
    cur = 0
    for v in y:
        if v < 0:
            cur += 1
        else:
            if cur > 0:
                runs.append(cur)
                cur = 0
    if cur > 0:
        runs.append(cur)

    max_neg_run = max(runs) if runs else 0
    frac_neg = np.mean(y < 0)

    vals = y[y != 0]
    if len(vals) > 1:
        scf = np.sum(np.sign(vals[1:]) != np.sign(vals[:-1])) / (len(vals) - 1)
    else:
        scf = np.nan

    neg_abs = np.abs(y[y < 0]).sum()
    pos_sum = y[y > 0].sum()
    denom = neg_abs + pos_sum
    nar = neg_abs / denom if denom > 0 else np.nan

    slope = np.polyfit(np.arange(len(y)), y, 1)[0]

    return (
        f"slope={slope:.02f}\n"
        f"max_neg_run={max_neg_run}\n"
        f"frac_neg={frac_neg:.2f}\n"
        f"sign_change={scf:.2f}\n"
        f"neg_asym={nar:.2f}"
    )

def build_series():
    x = np.arange(1, 21)

    y1 = np.array([0.2, 0.1, 0.0, -0.1, -0.2, -0.3, -0.5, -0.6, -0.6, -0.7,
                   -0.8, -0.9, -1.0, -1.0, -1.1, -1.2, -1.3, -1.4, -1.5, -1.6])

    y2 = np.array([0.4, 0.3, 0.2, 0.1, -0.1, -0.2, -0.2, -0.3, -0.4, -0.4,
                   -0.5, -0.5, -0.4, -0.3, -0.2, -0.2, -0.1, 0.0, 0.1, 0.2])

    y3 = np.array([0.7, -0.4, 0.6, -0.5, 0.5, -0.3, 0.4, -0.2, 0.3, -0.2,
                   0.3, -0.1, 0.2, -0.2, 0.2, -0.1, 0.1, -0.1, 0.1, -0.1])

    y4 = np.array([0.2, 0.1, -0.1, -0.2, -0.3, -0.4, -0.4, -0.3, -0.2, -0.1,
                   0.0, 0.1, 0.2, 0.3, 0.3, 0.2, 0.2, 0.1, 0.1, 0.0])

    return x, y1, y2, y3, y4

def main():
    x, y1, y2, y3, y4 = build_series()

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8), constrained_layout=True)
    panels = [
        ("(a) Strong trend, high persistence", y1),
        ("(b) Weak trend, high persistence", y2),
        ("(c) Low persistence, episodic variability", y3),
        ("(d) Recovery-prone behavior", y4),
    ]

    for ax, (title, y) in zip(axes.flat, panels):
        ax.plot(x, y, linewidth=2.0, marker="o", markersize=3.5)
        ax.axhline(0, linewidth=1.0, linestyle="--")
        ax.set_title(title, fontsize=11)
        ax.set_xlim(x.min(), x.max())
        ax.set_ylim(-1.9, 1.0)
        ax.set_xlabel("Time")
        ax.set_ylabel("Annual anomaly")
        ax.grid(True, linewidth=0.5, alpha=0.35)

        ax.text(
            0.98, 0.96, metric_text(y),
            transform=ax.transAxes,
            ha="right", va="top",
            fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black", linewidth=0.8)
        )

    fig.suptitle(
        "Conceptual contrast between monotonic trend and anomaly-regime behavior",
        fontsize=14
    )

    png_path = OUT_DIR / f"{FIG_STEM}.png"
    tif_path = OUT_DIR / f"{FIG_STEM}.tif"
    pdf_path = OUT_DIR / f"{FIG_STEM}.pdf"
    svg_path = OUT_DIR / f"{FIG_STEM}.svg"
    caption_path = OUT_DIR / "Figure_1_caption.txt"

    fig.savefig(png_path, dpi=400, bbox_inches="tight")
    fig.savefig(tif_path, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)

    caption = (
        "Fig. 1 Conceptual contrast between trend and anomaly-regime behavior. "
        "Illustrative annual anomaly sequences show that groundwater systems may differ markedly in persistence, "
        "sign variability, and negative anomaly dominance even when overall slope strength is similar. "
        "Panel (a) represents strong monotonic deterioration with high persistence; panel (b) shows weak overall trend "
        "but sustained negative-anomaly behavior; panel (c) shows frequent sign reversals and episodic variability; "
        "panel (d) shows recovery-prone behavior with lower long-term negative dominance. "
        "Metric boxes report illustrative values for slope, maximum consecutive negative run length, negative-year fraction, "
        "sign-change frequency, and negative asymmetry ratio."
    )
    caption_path.write_text(caption, encoding="utf-8")

    print("Saved:")
    print(png_path)
    print(tif_path)
    print(pdf_path)
    print(svg_path)
    print(caption_path)

if __name__ == "__main__":
    main()
