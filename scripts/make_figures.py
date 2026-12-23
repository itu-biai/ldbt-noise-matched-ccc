"""Draw the paper's data figures from results/ (CPU, seconds).

rankings.pdf, noise_validation.pdf and tau_by_feature.pdf need only results/. With --crops (and
--benchmark-set for its top row), matched_crops.pdf is drawn from the images as well.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from nmccc.data import scored_rois
from nmccc.names import FULL_DOSE, NOISE_FREE, ROI_SIZE
from nmccc.recon_torchtomo import smooth_image

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GREEN = "#2a6fd6", "#eb6834", "#2aa87a"
TITLES = {"mass": "Mass context", "background": "Breast background"}
RULE = "nm_calibrated_s1_K8"
ZOOM = 128  # pixels, 43.5 mm
STYLE = {"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}


def rankings(results: Path) -> plt.Figure:
    """Rank of each candidate with plain and noise-matched CCC against its benchmark rank."""
    ranks = pd.read_csv(results / "benchmark" / "rankings.csv")
    tau = pd.read_csv(results / "benchmark" / "tau.csv")
    tau = tau[(tau["a"] == RULE) & (tau["b"] == "plain") & (tau["weights"] == "family-balanced") & (tau["levels"] == 32)]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.3), sharey=True)
    for ax, (population, title) in zip(axes, TITLES.items()):
        table = ranks[(ranks["levels"] == 32) & (ranks["population"] == population)]
        row = tau[tau["population"] == population].iloc[0]
        x, plain, matched = (table[f"rank_{k}"] for k in ("benchmark", "plain", RULE))
        ax.plot([1, 13], [1, 13], color="0.8", lw=0.8, zorder=0)
        ax.vlines(x, plain, matched, color="0.8", lw=0.8, zorder=1)
        ax.plot(x, plain, "o", mfc="white", mec=ORANGE, mew=1.4, ms=5.5, label="Plain CCC vs full dose")
        ax.plot(x, matched, "o", color=BLUE, ms=4, label="Noise-matched CCC (calibrated, K = 8)")
        text = f"$\\tau_b$ vs benchmark\nplain {row['tau_b']:.2f}\nnoise-matched {row['tau_a']:.2f}"
        ax.text(0.04, 0.05, text, transform=ax.transAxes, fontsize=7)
        ax.set(xticks=[1, 4, 7, 10, 13], yticks=[1, 4, 7, 10, 13], xlabel="Rank by CCC vs noise-free (benchmark)")
        ax.set_title(f"{title} ({row['phantoms']} phantoms, {row['rois']} ROIs)", fontsize=8)
    axes[0].set_ylabel("Rank using the full-dose reference")
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def noise_validation(results: Path) -> plt.Figure:
    """Simulated-to-reference ratios of the three noise models per quartile."""
    table = pd.read_csv(results / "noise_models" / "validation_by_quartile.csv")
    panels = {
        "variance_ratio": "Variance ratio",
        "low_band_ratio": "Low band",
        "mid_band_ratio": "Mid band",
        "high_band_ratio": "High band",
        "variance_map_corr": "Variance-map $r$",
    }
    models = {"calibrated": ("Calibrated", BLUE), "adjusted": ("Spectrally adjusted", ORANGE), "initial": ("Initial", GREEN)}
    fig, axes = plt.subplots(1, 5, figsize=(6.8, 2.6))
    for ax, (column, title) in zip(axes, panels.items()):
        for model, (label, color) in models.items():
            part = table[table["model"] == model]
            ax.plot(part["quartile"], part[column], "o-", ms=3, lw=1.2, color=color, label=label)
        if column == "variance_map_corr":
            ax.set_ylim(0.5, 1.0)
        else:
            ax.axhspan(0.9, 1.1, color="0.93", zorder=0)
            ax.set_ylim(0.5, 1.15)
        ax.set_title(title, fontsize=8)
    axes[0].set_ylabel("Simulated / reference")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    return fig


def tau_by_feature(results: Path) -> plt.Figure:
    """Change in agreement with noise matching per family and feature."""
    table = pd.read_csv(results / "benchmark" / "tau_by_feature.csv")
    macro = pd.read_csv(results / "benchmark" / "tau.csv")
    macro = macro[(macro["a"] == RULE) & (macro["b"] == "plain") & (macro["weights"] == "family-balanced")]
    macro = macro.assign(unit="macro CCC", delta_tau=macro["difference"])
    columns = ["levels", "population", "unit", "delta_tau", "ci_low", "ci_high"]
    table = pd.concat([macro[columns], table[columns]])
    table = table[(table["levels"] == 32) & (table["unit"] != "family ngtdm")]  # that family has one feature
    units = list(dict.fromkeys(table["unit"]))
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    for offset, (population, title), color in zip((-0.16, 0.16), TITLES.items(), (BLUE, ORANGE)):
        part = table[table["population"] == population].set_index("unit").loc[units]
        y = np.arange(len(units)) + offset
        ax.hlines(y, part["ci_low"], part["ci_high"], color=color, lw=1.3)
        ax.plot(part["delta_tau"], y, "o", ms=3.5, color=color, label=title)
    ax.axvline(0, color="0.2", lw=0.8)
    labels = [re.sub("glcm|glrlm|ngtdm", lambda m: m[0].upper(), u).replace("_", " ") for u in units]
    labels = [
        u.replace("feature ", "").replace("family", "Family:").replace("macro CCC", "Macro (all families)") for u in labels
    ]
    ax.set_yticks(np.arange(len(units)), labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Change in Kendall $\\tau_b$ with noise matching (95% paired bootstrap CI)")
    fig.legend(loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def _slice_row(row: Sequence[plt.Axes], benchmark: Path, volumes: Path, phantom: str) -> None:
    """Zooms around the mass from whole slices, and the full-dose slice they come from."""
    roi = scored_rois(phantom).set_index("population").loc["mass"]
    z, top, left = int(roi["z"]), int(roi["top"]), int(roi["left"])
    path = benchmark / "evaluation" / f"{phantom}.npz"
    with np.load(path) as d, np.load(volumes / f"{phantom}_unfiltered.npz") as low:
        full, clean, breast, unfiltered = d["sart_full"][z], d["noise_free"][z], d["breast_mask"][z] > 0, low["volume"]
    smooth = smooth_image(unfiltered, 0.75)[z]
    zoom_top, zoom_left = (int(np.clip(o + 16 - ZOOM // 2, 0, n - ZOOM)) for o, n in zip((top, left), breast.shape))
    window = dict(zip(("vmin", "vmax"), np.percentile(full[breast], [1, 99])), cmap="gray", interpolation="nearest")
    zooms = {"Noise-free": clean, "Full dose": full, "Unfiltered 25%": unfiltered[z], "Gaussian 0.75 px": smooth}
    for ax, (name, image) in zip(row, zooms.items()):
        ax.imshow(image[zoom_top : zoom_top + ZOOM, zoom_left : zoom_left + ZOOM], **window)
        corner = (left - zoom_left - 0.5, top - zoom_top - 0.5)
        ax.add_patch(Rectangle(corner, ROI_SIZE, ROI_SIZE, fill=False, ec=ORANGE, lw=0.9))
        ax.set_title(name)
    rows, columns = np.where(breast)
    first, last = max(rows.min() - 5, 0), rows.max() + 6
    row[4].imshow(full[first:last, : columns.max() + 6], **window)
    row[4].add_patch(Rectangle((zoom_left - 0.5, zoom_top - first - 0.5), ZOOM, ZOOM, fill=False, ec=BLUE, lw=0.8, ls="--"))
    row[4].set_title("Full-dose slice")
    row[0].set_ylabel("Mass region")


def matched_crops(results: Path, crops: Path, benchmark: Path | None = None, phantom: str = "010204") -> plt.Figure:
    """Matched ROI crops of one phantom, with zooms of whole slices if the benchmark set is given."""
    unet, gaussian = "unet_l1_softglcm_seed123", "image_gauss_0.75"
    ranks = pd.read_csv(results / "benchmark" / "rankings.csv")
    ranks = ranks[ranks["levels"] == 32].set_index(["population", "candidate"])
    count = 3 if benchmark else 2
    with plt.rc_context({"font.size": 7, "axes.titlesize": 7}):
        fig, axes = plt.subplots(count, 5, figsize=(6.0, 1.3 * count), gridspec_kw={"hspace": 0.35, "wspace": 0.06})
        if benchmark:
            _slice_row(axes[0], benchmark, crops.parent / "volumes", phantom)
        with (
            np.load(crops / f"{phantom}_images.npz") as images,
            np.load(crops / f"{phantom}_unets.npz") as unets,
            np.load(crops / f"{phantom}_noise_calibrated.npz") as noise,
        ):
            ids = images["roi_ids"].tolist()
            for row, (population, title) in zip(axes[-2:], {"mass": "Mass ROI", "background": "Background ROI"}.items()):
                i = next(k for k, roi in enumerate(ids) if ("mass" in roi) == (population == "mass"))
                panels = {
                    "Noise-free": images[NOISE_FREE][i],
                    "Full dose": images[FULL_DOSE][i],
                    "U-Net + SoftGLCM": unets[unet][i],
                    "Gaussian 0.75": images[gaussian][i],
                    "Gaussian 0.75 + $\\epsilon$": images[gaussian][i] + noise["noise"][0, i],
                }
                low, high = np.percentile(panels["Full dose"], [1, 99])
                for ax, (name, patch) in zip(row, panels.items()):
                    ax.imshow(patch, cmap="gray", vmin=low, vmax=high, interpolation="nearest")
                    if population == "mass":
                        ax.set_title(name)
                for ax, candidate in ((row[2], unet), (row[3], gaussian)):
                    rank = ranks.loc[(population, candidate)]
                    numbers = [rank[f"rank_{k}"] for k in ("benchmark", "plain", RULE)]
                    text = " / ".join("–" if pd.isna(n) else str(int(n)) for n in numbers)
                    ax.set_xlabel(text, labelpad=2)
                row[0].set_ylabel(title)
        for ax in axes.ravel():
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(True)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--crops", type=Path, help="crops folder of the pipeline, e.g. scripts/pipeline/work/crops")
    parser.add_argument("--benchmark-set", type=Path, help="adds the top row of matched_crops.pdf")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    plt.rcParams.update(STYLE)
    args.out.mkdir(parents=True, exist_ok=True)
    figures = {f.__name__: f(args.results) for f in (rankings, noise_validation, tau_by_feature)}
    if args.crops:
        figures["matched_crops"] = matched_crops(args.results, args.crops, args.benchmark_set)
    for name, figure in figures.items():
        for suffix in ("pdf", "png"):
            figure.savefig(
                args.out / f"{name}.{suffix}", dpi=200, metadata={"CreationDate": None} if suffix == "pdf" else None
            )
    print("figures in", args.out)
