"""Names shared by the scripts, the result files and the paper."""

from __future__ import annotations

# 12 texture features: 6 GLCM, 5 GLRLM, 1 NGTDM.
PANEL = (
    "glcm_JointEnergy",
    "glcm_Contrast",
    "glcm_DifferenceAverage",
    "glcm_Idm",
    "glcm_JointEntropy",
    "glcm_SumEntropy",
    "glrlm_ShortRunEmphasis",
    "glrlm_LongRunEmphasis",
    "glrlm_GrayLevelNonUniformityNormalized",
    "glrlm_RunLengthNonUniformityNormalized",
    "glrlm_RunPercentage",
    "ngtdm_Contrast",
)
FAMILIES = tuple(name.split("_", 1)[0] for name in PANEL)

FULL_DOSE = "full_dose"  # noisy full-dose reference r
NOISE_FREE = "noise_free"  # noise-free benchmark r0

IMAGE_SIGMAS = {
    "unfiltered": 0.0,
    "image_gauss_0.25": 0.25,
    "image_gauss_0.50": 0.5,
    "image_gauss_0.75": 0.75,
    "image_gauss_1.00": 1.0,
    "image_gauss_1.50": 1.5,
}
PROJECTION_GAUSS = "projection_gauss_0.50"
BASELINES = (*IMAGE_SIGMAS, PROJECTION_GAUSS)

SEEDS = (42, 123, 456)
UNETS_L1 = tuple(f"unet_l1_seed{s}" for s in SEEDS)
UNETS_SOFTGLCM = tuple(f"unet_l1_softglcm_seed{s}" for s in SEEDS)
UNETS = (*UNETS_L1, *UNETS_SOFTGLCM)
CANDIDATES = (*BASELINES, *UNETS)

LABELS = {
    "unfiltered": "Unfiltered",
    **{k: f"Image Gaussian {s:g}" for k, s in IMAGE_SIGMAS.items() if s},
    PROJECTION_GAUSS: "Projection Gaussian 0.5",
    **{n: f"U-Net L1 (seed {n.split('seed')[1]})" for n in UNETS_L1},
    **{n: f"U-Net L1+SoftGLCM (seed {n.split('seed')[1]})" for n in UNETS_SOFTGLCM},
}

NOISE_MODELS = ("initial", "adjusted", "calibrated")
POPULATIONS = ("mass", "background")
LEVELS = (32, 16)  # primary, sensitivity
ROI_SIZE = 32


def noise_matched_name(model: str, candidate: str, scale: float = 1.0, draws: int = 8) -> str:
    """Image name of features averaged over `draws` noise realizations, e.g. nm_calibrated_s1_K8__unfiltered."""
    return f"nm_{model}_s{scale:g}_K{draws}__{candidate}"
