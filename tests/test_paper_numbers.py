"""The files in results/ give the numbers printed in the paper."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"
NM = "nm_calibrated_s1_K8"


def rounded(row: Mapping, value: str) -> tuple[float, ...]:
    """The value and its interval as printed in the paper."""
    return tuple(round(float(row[k]), 2) for k in (value, "ci_low", "ci_high"))


def read(name: str, **where: object) -> pd.DataFrame:
    """Rows of a results file that match the given column values."""
    table = pd.read_csv(RESULTS / name)
    for column, value in where.items():
        table = table[table[column] == value]
    return table


# levels, ROI group: plain, initial, adjusted, calibrated, difference with interval
AGREEMENT = {
    (32, "mass"): (0.28, 0.64, 0.74, 0.85, (0.56, 0.28, 0.74)),
    (32, "background"): (0.28, 0.67, 0.82, 0.82, (0.54, 0.33, 0.67)),
    (16, "mass"): (0.41, 0.64, 0.77, 0.79, (0.38, 0.15, 0.59)),
    (16, "background"): (0.05, 0.56, 0.79, 0.74, (0.69, 0.49, 0.77)),
}


@pytest.mark.parametrize("levels, population", AGREEMENT)
def test_agreement_table(levels: int, population: str) -> None:
    """Agreement with the noise-free ranking."""
    plain, initial, adjusted, calibrated, difference = AGREEMENT[levels, population]
    table = read("benchmark/tau.csv", levels=levels, population=population, b="plain", weights="family-balanced")
    table = table.set_index("a")
    for model, expected in (("initial", initial), ("adjusted", adjusted), ("calibrated", calibrated)):
        assert round(table.loc[f"nm_{model}_s1_K8", "tau_a"], 2) == expected
    assert round(table.loc[NM, "tau_b"], 2) == plain
    assert rounded(table.loc[NM], "difference") == difference


@pytest.mark.parametrize(
    "population, amplitudes, draws, equal_weights, calibrated_minus_initial",
    [
        ("mass", (0.31, 0.67), (0.85, 0.85), (0.56, 0.31, 0.69), (0.21, 0.00, 0.33)),
        ("background", (0.44, 0.56), (0.85, 0.85), (0.56, 0.36, 0.64), (0.15, 0.00, 0.23)),
    ],
)
def test_noise_amplitude_draws_and_weights(
    population: str, amplitudes: tuple, draws: tuple, equal_weights: tuple, calibrated_minus_initial: tuple
) -> None:
    """Noise amplitude, number of realizations and equal weights."""
    table = read("benchmark/tau.csv", levels=32, population=population)
    macro = table[table["weights"] == "family-balanced"]
    plain = macro[macro["b"] == "plain"].set_index("a")["tau_a"].round(2)
    assert (plain["nm_calibrated_s0.5_K8"], plain["nm_calibrated_s2_K8"]) == amplitudes
    assert (plain["nm_calibrated_s1_K2"], plain["nm_calibrated_s1_K4"]) == draws
    assert rounded(table[table["weights"] == "equal"].iloc[0], "difference") == equal_weights
    assert rounded(macro[macro["b"] == "nm_initial_s1_K8"].iloc[0], "difference") == calibrated_minus_initial


CONTRASTS = {
    ("benchmark", "L1+SoftGLCM minus L1"): ((-0.01, -0.10, 0.10), (-0.02, -0.08, 0.05)),
    ("plain", "L1+SoftGLCM minus L1"): ((0.13, 0.05, 0.19), (0.10, 0.06, 0.13)),
    ("nm_initial_s1_K8", "L1+SoftGLCM minus L1"): ((0.11, 0.06, 0.17), (0.05, 0.00, 0.09)),
    ("nm_adjusted_s1_K8", "L1+SoftGLCM minus L1"): ((0.03, -0.02, 0.10), (-0.03, -0.08, 0.02)),
    (NM, "L1+SoftGLCM minus L1"): ((0.03, -0.02, 0.08), (-0.02, -0.07, 0.04)),
    ("benchmark", "image Gaussian 1.0 minus L1"): ((0.09, -0.01, 0.18), (0.04, -0.03, 0.10)),
    ("plain", "image Gaussian 1.0 minus L1"): ((-0.13, -0.17, -0.07), (-0.12, -0.15, -0.09)),
    ("nm_initial_s1_K8", "image Gaussian 1.0 minus L1"): ((-0.07, -0.14, 0.02), (-0.07, -0.12, -0.01)),
    ("nm_adjusted_s1_K8", "image Gaussian 1.0 minus L1"): ((0.08, 0.00, 0.16), (0.07, 0.01, 0.12)),
    (NM, "image Gaussian 1.0 minus L1"): ((0.10, 0.00, 0.19), (0.05, -0.01, 0.11)),
}


@pytest.mark.parametrize("score, contrast", CONTRASTS)
def test_contrast_table(score: str, contrast: str) -> None:
    """Differences in macro CCC."""
    table = read("benchmark/contrasts.csv", levels=32, score=score, contrast=contrast).set_index("population")
    assert tuple(rounded(table.loc[p], "difference") for p in ("mass", "background")) == CONTRASTS[score, contrast]


def test_selected_candidates() -> None:
    """Candidate selected by each score."""
    table = read("benchmark/selected_candidates.csv").set_index(["population", "score"])
    unet, gaussian = "unet_l1_softglcm_seed123", "image_gauss_0.75"
    for population, below_plain, rank, below in (("mass", 0.31, 2, 0.04), ("background", 0.22, 1, 0.00)):
        plain, matched = table.loc[(population, "plain")], table.loc[(population, NM)]
        assert (plain["selected"], plain["benchmark_rank"]) == (unet, 9)
        assert round(plain["benchmark_ccc_below_best"], 2) == below_plain
        assert (matched["selected"], matched["benchmark_rank"]) == (gaussian, rank)
        assert round(matched["benchmark_ccc_below_best"], 2) == below


def test_pixel_metric_table() -> None:
    """Agreement of the pixel metrics."""
    expected = {
        ("mass", "PSNR"): (0.77, 0.74, 0.92),
        ("mass", "SSIM"): (0.72, 0.64, 0.85),
        ("mass", "MSE"): (0.85, 0.79, 0.92),
        ("background", "PSNR"): (0.90, 0.87, 0.92),
        ("background", "SSIM"): (0.82, 0.72, 0.87),
        ("background", "MSE"): (0.87, 0.85, 0.95),
    }
    table = read("benchmark/pixel_metrics_tau.csv").set_index(["population", "metric"])
    assert {key: rounded(row, "tau") for key, row in table.iterrows()} == expected


def test_application_table() -> None:
    """Application without noise-free images."""
    expected = {
        "mass": ((0.12, 0.08, 0.16), (0.63, 0.54, 0.69), 0.33, 1.00),
        "lesion_free": ((-0.03, -0.07, 0.03), (0.31, 0.24, 0.42), 0.00, 1.00),
        "background": ((0.02, -0.05, 0.17), (0.36, 0.26, 0.59), 0.33, 1.00),
    }
    for population, (plain, matched, tau_plain, tau_adjusted) in expected.items():
        table = read("application/summary.csv", levels=32, population=population).set_index("quantity")
        assert rounded(table.loc["image Gaussian 1.0 minus unfiltered, plain"], "value") == plain
        assert rounded(table.loc[f"image Gaussian 1.0 minus unfiltered, {NM}"], "value") == matched
        assert round(table.loc[f"tau_b between rankings, plain vs {NM}", "value"], 2) == tau_plain
        assert round(table.loc[f"tau_b between rankings, nm_adjusted_s1_K8 vs {NM}", "value"], 2) == tau_adjusted


def test_noise_model_validation() -> None:
    """Validation of the noise models."""
    table = read("noise_models/validation_by_quartile.csv")
    calibrated, initial = (table[table["model"] == m] for m in ("calibrated", "initial"))
    bands = ["low_band_ratio", "mid_band_ratio", "high_band_ratio"]
    assert calibrated["meets_criterion"].all() and not initial["meets_criterion"].any()
    assert (calibrated["variance_ratio"].min().round(2), calibrated["variance_ratio"].max().round(2)) == (0.98, 1.00)
    assert (calibrated[bands].min().min().round(2), calibrated[bands].max().max().round(2)) == (0.97, 1.05)
    assert (initial["variance_ratio"].min().round(2), initial["variance_ratio"].max().round(2)) == (0.66, 0.72)
    assert (initial["high_band_ratio"].min().round(2), initial["high_band_ratio"].max().round(2)) == (0.56, 0.62)
    correlation = calibrated["variance_map_corr"].round(2)
    assert (correlation.min(), correlation.max()) == (0.78, 0.81)


def test_reconstruction_checks() -> None:
    """Difference from the stored full-dose reconstructions."""
    phantoms = read("noise_models/validation_per_phantom.csv", model="calibrated")
    assert len(phantoms) == 24
    assert round(100 * phantoms["reconstruction_difference_over_noise"].max(), 3) == 0.072
    assert (read("noise_models/reconstructor_check.csv")["difference_over_noise"] < 0.001).all()
    application = 100 * read("application/reconstruction_check.csv")["reconstruction_difference_over_simulated_noise"]
    assert (len(application), round(application.min(), 1), round(application.max(), 1)) == (32, 3.8, 4.8)


def test_noise_free_bias_and_eligible_features() -> None:
    """Bias of the noise-free images and eligible features."""
    bias = 100 * read("noise_models/bias_fraction.csv")[["interior", "edge"]]
    assert bias["interior"].min().round(1) == 1.0 and bias["interior"].max().round(1) == 2.3
    assert bias["edge"].min().round() == 9 and bias["edge"].max().round() == 12
    eligible = read("noise_models/feature_eligibility.csv")
    assert len(eligible) == 24 and eligible["eligible"].all()


def test_texture_weight() -> None:
    """The gradient check gives the SoftGLCM weight of the training runs."""
    check = read("unet_training/texture_weight_check.csv")
    exact = 0.10 / check["softglcm_over_l1"].median()
    assert len(check) == 12 and 10 ** round(math.log10(exact)) == 100
    assert (read("unet_training/runs.csv", objective="l1_softglcm")["texture_weight"] == 100).all()
