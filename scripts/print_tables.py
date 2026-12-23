"""Print the paper's four tables from results/ as Markdown."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
POPULATION = {"mass": "Around masses", "background": "Background", "lesion_free": "Lesion-free"}
MODELS = {f"nm_{m}_s1_K8": f"NM, {m}" for m in ("initial", "adjusted", "calibrated")}


def with_interval(row: Mapping, value: str) -> str:
    """Point estimate with its interval, rounded to two decimals."""
    point, low, high = (round(float(row[k]), 2) + 0.0 for k in (value, "ci_low", "ci_high"))  # + 0.0: no "-0.00"
    return f"{point:.2f} [{low:.2f}, {high:.2f}]"


def show(title: str, header: list[str], rows: list[list]) -> None:
    """Print one Markdown table."""
    print(f"\n### {title}\n")
    for line in (header, ["---"] * len(header), *rows):
        print("| " + " | ".join(map(str, line)) + " |")


def main(results: Path) -> None:
    """Run this step."""
    tau = pd.read_csv(results / "benchmark" / "tau.csv")
    tau = tau[(tau["b"] == "plain") & (tau["weights"] == "family-balanced")].set_index(["levels", "population", "a"])
    rows = []
    for levels in (32, 16):
        for population in ("mass", "background"):
            cells = [tau.loc[(levels, population, model)] for model in MODELS]
            size = f"{cells[0]['rois']} / {cells[0]['phantoms']}"
            values = [f"{cells[0]['tau_b']:.2f}", *(f"{c['tau_a']:.2f}" for c in cells)]
            rows.append([levels, POPULATION[population], size, *values, with_interval(cells[-1], "difference")])
    header = ["Levels", "ROI group", "ROIs / phantoms", "Plain", *MODELS.values(), "Δτ_b [95% CI]"]
    show("Table: agreement with the noise-free ranking (Kendall's τ_b)", header, rows)

    contrasts = pd.read_csv(results / "benchmark" / "contrasts.csv")
    contrasts = contrasts[contrasts["levels"] == 32].set_index(["score", "contrast", "population"])
    paper_rows = {k: v for k, v in MODELS.items() if k != "nm_adjusted_s1_K8"}  # the adjusted model is in contrasts.csv
    names = {"benchmark": "Benchmark", "plain": "Plain CCC", **paper_rows}
    columns = [(c, p) for c in ("L1+SoftGLCM minus L1", "image Gaussian 1.0 minus L1") for p in ("mass", "background")]
    rows = [
        [label, *(with_interval(contrasts.loc[(score, *c)], "difference") for c in columns)]
        for score, label in names.items()
    ]
    show("Table: differences in macro CCC", ["Score", *(f"{c}, {POPULATION[p].lower()}" for c, p in columns)], rows)

    pixel = pd.read_csv(results / "benchmark" / "pixel_metrics_tau.csv").set_index(["metric", "population"])
    rows = [[m, *(with_interval(pixel.loc[(m, p)], "tau") for p in ("mass", "background"))] for m in ("PSNR", "SSIM", "MSE")]
    show("Table: pixel metrics, full-dose vs noise-free ranking (τ_b)", ["Metric", "Around masses", "Background"], rows)

    summary = pd.read_csv(results / "application" / "summary.csv")
    summary = summary[summary["levels"] == 32].set_index(["population", "quantity"])
    gain, order = "image Gaussian 1.0 minus unfiltered, ", "tau_b between rankings, "
    calibrated, rows = "nm_calibrated_s1_K8", []
    for population in ("mass", "lesion_free", "background"):
        part = summary.loc[population]
        size = part.iloc[0]
        rows.append(
            [POPULATION[population], f"{int(size['rois'])} / {int(size['phantoms'])}"]
            + [with_interval(part.loc[gain + rule], "value") for rule in ("plain", calibrated)]
            + [f"{part.loc[f'{order}{a} vs {calibrated}', 'value']:.2f}" for a in ("plain", "nm_adjusted_s1_K8")]
        )
    header = ["ROI group", "ROIs / phantoms", "Plain", "NM, calibrated", "τ_b plain vs NM", "τ_b adjusted vs calibrated"]
    show("Table: application without noise-free images", header, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    main(parser.parse_args().results)
