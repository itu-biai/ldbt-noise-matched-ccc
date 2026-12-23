"""Score and rank the candidates: every number in the paper's tables and results text.

Reads the feature tables in results/ and writes the CSV files next to them. CPU only, a few minutes.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from nmccc.names import (
    CANDIDATES,
    FAMILIES,
    FULL_DOSE,
    LEVELS,
    NOISE_FREE,
    NOISE_MODELS,
    PANEL,
    POPULATIONS,
    UNETS_L1,
    UNETS_SOFTGLCM,
    noise_matched_name,
)
from nmccc.ranking import compare_agreement, contrast, interval, score_rankings, tau_b

RESULTS = Path(__file__).resolve().parents[1] / "results"
APPLICATION_CANDIDATES = ("unfiltered", "image_gauss_0.50", "image_gauss_1.00", "projection_gauss_0.50")


def rules(
    candidates: Sequence[str], reference: str, variants: list[tuple[str, float, int]]
) -> dict[str, tuple[str, list[str]]]:
    """Plain scoring plus one noise-matched rule per (model, scale, draws)."""
    out = {"plain": (reference, list(candidates))}
    for model, scale, draws in variants:
        out[noise_matched_name(model, "", scale, draws).rstrip("_")] = (
            reference,
            [noise_matched_name(model, c, scale, draws) for c in candidates],
        )
    return out


def read_features(path: Path) -> pd.DataFrame:
    """Read a feature table and keep the phantom IDs as text."""
    return pd.read_csv(path, dtype={"phantom": str})


def benchmark(folder: Path, resamples: int) -> None:
    """Scores, rankings, comparisons and intervals on the 24 phantoms with noise-free images."""
    features = read_features(folder / "features.csv.gz")
    full = {model: f"nm_{model}_s1_K8" for model in NOISE_MODELS}
    variants = [(m, 1, 8) for m in NOISE_MODELS] + [("calibrated", 1, k) for k in (2, 4)]
    variants += [("calibrated", s, 8) for s in (0.5, 2)]
    comparisons = [(rule, "plain") for rule in rules(CANDIDATES, FULL_DOSE, variants) if rule != "plain"]
    comparisons += [(full["calibrated"], full["adjusted"]), (full["calibrated"], full["initial"])]
    index = {c: i for i, c in enumerate(CANDIDATES)}
    groups = {
        "L1+SoftGLCM minus L1": ([index[c] for c in UNETS_SOFTGLCM], [index[c] for c in UNETS_L1]),
        "image Gaussian 1.0 minus L1": ([index["image_gauss_1.00"]], [index[c] for c in UNETS_L1]),
    }
    families, panel = np.array(FAMILIES), np.array(PANEL)
    subsets = {f"family {f}": families == f for f in dict.fromkeys(FAMILIES)} | {f"feature {p}": panel == p for p in PANEL}

    tau, ranking, contrasts, by_feature = [], [], [], []
    for levels in LEVELS:
        for population in POPULATIONS:
            key = {"levels": levels, "population": population}
            specs = {"benchmark": (NOISE_FREE, list(CANDIDATES)), **rules(CANDIDATES, FULL_DOSE, variants)}
            scores, rois, phantoms = score_rankings(features, population, levels, specs, resamples=resamples)
            size = {"rois": rois, "phantoms": phantoms}
            for a, b in comparisons:
                tau.append({**key, "weights": "family-balanced", "a": a, "b": b, **size, **compare_agreement(scores, a, b)})
            tau.append(  # post hoc: all 12 features with equal weight
                {**key, "weights": "equal", "a": full["calibrated"], "b": "plain", **size}
                | compare_agreement(scores, full["calibrated"], "plain", reduce=lambda x: x.mean(-1))
            )
            table = pd.DataFrame({rule: s.macro for rule, s in scores.items()}, index=pd.Index(CANDIDATES, name="candidate"))
            ranks = table.rank(ascending=False, method="min").astype("Int64").add_prefix("rank_")
            ranking.append(pd.concat([table, ranks], axis=1).reset_index().assign(**key))
            for rule in ("benchmark", "plain", *full.values()):
                for name, (a, b) in groups.items():
                    contrasts.append({**key, "contrast": name, "score": rule, **contrast(scores[rule], a, b)})
            for name, chosen in subsets.items():
                row = compare_agreement(scores, full["calibrated"], "plain", reduce=lambda x, s=chosen: x[..., s].mean(-1))
                by_feature.append({**key, "unit": name, **row})
            print(f"{levels} levels, {population}: {rois} ROIs, {phantoms} phantoms", flush=True)
    names = {"tau_a": "tau_noise_matched", "tau_b": "tau_plain", "difference": "delta_tau"}
    ranking = pd.concat(ranking, ignore_index=True)
    pd.DataFrame(tau).to_csv(folder / "tau.csv", index=False)
    ranking.to_csv(folder / "rankings.csv", index=False)
    pd.DataFrame(contrasts).to_csv(folder / "contrasts.csv", index=False)
    pd.DataFrame(by_feature).rename(columns=names).to_csv(folder / "tau_by_feature.csv", index=False)
    selection(ranking[ranking["levels"] == LEVELS[0]]).to_csv(folder / "selected_candidates.csv", index=False)
    pixel_metrics(folder, resamples).to_csv(folder / "pixel_metrics_tau.csv", index=False)


def selection(ranking: pd.DataFrame) -> pd.DataFrame:
    """The candidate each full-dose score picks, and how far its benchmark CCC is below the best one."""
    rows = []
    for population, table in ranking.groupby("population", sort=False):
        table = table.set_index("candidate")
        for rule in ("plain", *(f"nm_{m}_s1_K8" for m in NOISE_MODELS)):
            pick = table[rule].idxmax()
            rows.append(
                {
                    "population": population,
                    "score": rule,
                    "selected": pick,
                    "benchmark_rank": table["rank_benchmark"].loc[pick],
                    "benchmark_ccc_below_best": float(table["benchmark"].max() - table.loc[pick, "benchmark"]),
                }
            )
    return pd.DataFrame(rows)


def pixel_metrics(folder: Path, resamples: int) -> pd.DataFrame:
    """Agreement of each pixel metric's full-dose ranking with its own noise-free ranking."""
    values = pd.read_csv(folder / "pixel_metrics_per_roi.csv.gz", dtype={"phantom": str})
    rng, rows = np.random.default_rng(42), []
    for population in POPULATIONS:
        part = values[values["population"] == population]
        means = part.groupby(["reference", "candidate", "phantom"])[["PSNR", "SSIM", "MSE"]].mean()
        phantoms = sorted(part["phantom"].unique())
        draws = [rng.integers(0, len(phantoms), len(phantoms)) for _ in range(resamples)]
        for metric, sign in (("PSNR", 1), ("SSIM", 1), ("MSE", -1)):
            full, free = (
                sign * means.loc[ref][metric].unstack("phantom").loc[list(CANDIDATES), phantoms].to_numpy()
                for ref in (FULL_DOSE, NOISE_FREE)
            )
            low, high = interval([tau_b(full[:, d].mean(1), free[:, d].mean(1)) for d in draws])
            point = tau_b(full.mean(1), free.mean(1))
            rows.append({"population": population, "metric": metric, "tau": point, "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def application(folder: Path, resamples: int) -> None:
    """32 phantoms without a noise-free image: how noise matching changes the scores and the ranking."""
    features = read_features(folder / "features.csv.gz")
    names = list(APPLICATION_CANDIDATES)
    filtered, unfiltered = names.index("image_gauss_1.00"), names.index("unfiltered")
    calibrated, adjusted = "nm_calibrated_s1_K8", "nm_adjusted_s1_K8"
    ccc, summary = [], []
    for levels in LEVELS:
        for population in ("mass", "lesion_free", "background"):
            key = {"levels": levels, "population": population}
            specs = rules(names, FULL_DOSE, [("calibrated", 1, 8), ("adjusted", 1, 8)])
            scores, rois, phantoms = score_rankings(features, population, levels, specs, resamples=resamples)
            for rule, s in scores.items():
                bounds = [interval(column) for column in s.macro_samples.T]
                ccc += [
                    {**key, "score": rule, "candidate": c, "macro_ccc": float(p), "ci_low": lo, "ci_high": hi}
                    for c, p, (lo, hi) in zip(names, s.macro, bounds)
                ]
                summary.append(
                    {**key, "rois": rois, "phantoms": phantoms, "quantity": f"image Gaussian 1.0 minus unfiltered, {rule}"}
                    | {("value" if k == "difference" else k): v for k, v in contrast(s, [filtered], [unfiltered]).items()}
                )
            for a, b in (("plain", calibrated), (adjusted, calibrated)):
                low, high = interval([tau_b(x, y) for x, y in zip(scores[a].macro_samples, scores[b].macro_samples)])
                value = tau_b(scores[a].macro, scores[b].macro)
                row = {"quantity": f"tau_b between rankings, {a} vs {b}", "value": value, "ci_low": low, "ci_high": high}
                summary.append({**key, "rois": rois, "phantoms": phantoms, **row})
    pd.DataFrame(ccc).to_csv(folder / "macro_ccc.csv", index=False)
    pd.DataFrame(summary).to_csv(folder / "summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--only", choices=("benchmark", "application"))
    args = parser.parse_args()
    if args.only != "application":
        benchmark(args.results / "benchmark", args.resamples)
    if args.only != "benchmark":
        application(args.results / "application", args.resamples)
