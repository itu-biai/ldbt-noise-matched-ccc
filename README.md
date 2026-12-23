# Noise-matched CCC for low-dose digital breast tomosynthesis

Code and results for the paper **Reference Noise Can Mislead Radiomic Model Selection in Low-Dose Digital Breast
Tomosynthesis** by Belinay Kargi, Mehmet Ozan Unal, Metin Ertas and Isa Yildirim
([Biomedical Imaging and AI Laboratory](https://biailab.com), Istanbul Technical University). Submitted to MIDL 2027.

Denoisers for low-dose DBT are often ranked by how well their texture features agree with a full-dose reconstruction,
using Lin's concordance correlation coefficient (CCC). The full-dose image is noisy too, and that noise can change the
ranking. **Noise-matched CCC** adds simulated full-dose noise to each candidate before the features are measured:

1. simulate K = 8 noise realizations with the noise level and spectrum of the full-dose reference;
2. add each one to a copy of the candidate image and average every texture feature over the copies;
3. compute the CCC between these averages and the full-dose features.

On 24 simulated phantoms with a noise-free benchmark, Kendall's τ_b between the ranking of 13 candidates and the
noise-free ranking rose from 0.28 to 0.85 around masses and from 0.28 to 0.82 in breast background.

![Ranks of the 13 candidates with plain and noise-matched CCC against the noise-free benchmark](figures/rankings.png)

## Reproduce the paper's numbers

This needs no images and no GPU. The repository contains the texture features of every ROI, and the scripts compute the
scores, rankings and bootstrap intervals from them.

```bash
git clone https://github.com/itu-biai/ldbt-noise-matched-ccc.git
cd ldbt-noise-matched-ccc
python -m pip install -r requirements.txt

python scripts/evaluate.py       # about 2 minutes, rewrites the CSV files in results/
python scripts/print_tables.py   # the paper's four tables
python scripts/make_figures.py   # the data figures, in figures/
make ci                          # tests, including the numbers printed in the paper, and Ruff
```

| In the paper | File |
| --- | --- |
| Agreement with the benchmark, noise amplitude, number of realizations, equal feature weights | [`results/benchmark/tau.csv`](results/benchmark/tau.csv) |
| Scores and ranks of the 13 candidates | [`results/benchmark/rankings.csv`](results/benchmark/rankings.csv) |
| SoftGLCM vs L1 and Gaussian vs L1 | [`results/benchmark/contrasts.csv`](results/benchmark/contrasts.csv) |
| Selected candidate under each score | [`results/benchmark/selected_candidates.csv`](results/benchmark/selected_candidates.csv) |
| Results by feature and family | [`results/benchmark/tau_by_feature.csv`](results/benchmark/tau_by_feature.csv) |
| PSNR, SSIM and MSE | [`results/benchmark/pixel_metrics_tau.csv`](results/benchmark/pixel_metrics_tau.csv) |
| Validation of the three noise models, reconstructor check, bias of the noise-free images, eligible features | [`results/noise_models/`](results/noise_models) |
| SoftGLCM weight and the six training runs | [`results/unet_training/`](results/unet_training) |
| Application without noise-free images | [`results/application/summary.csv`](results/application/summary.csv) |

Score names in these files: `benchmark` is the CCC against the noise-free image, `plain` the CCC against full dose, and
`nm_calibrated_s1_K8` the noise-matched CCC with the calibrated noise model, amplitude 1 and 8 realizations.

## Use the score on your own features

```python
from nmccc.concordance import paired_bootstrap
from nmccc.noise import simulate  # R(p + delta_k) - R(p) for your reconstruction operator R
from nmccc.ranking import tau_b

# reference: (ROI, feature) from the full-dose images
# matched:   (candidate, ROI, feature), averaged over the K noisy copies of each candidate
scores = paired_bootstrap(reference, matched, phantoms)
scores.macro  # one value per candidate, higher is better
```

`macro` expects the 12 features in the order of `nmccc.names.PANEL`. The noise model needs the full-dose projections and,
for its calibration, repeated scans.

## Run the full pipeline

> **Before you start:** these commands need an NVIDIA GPU and two prepared datasets that are **not in this repository**:
> a benchmark set and a training set, one `.npz` file per phantom with projections, reconstructions, masks and geometry
> (arrays listed below). The links give only the sources: the [phantoms](https://doi.org/10.5281/zenodo.18617629) of the
> benchmark set on Zenodo and the [VICTRE trial](https://doi.org/10.7937/TCIA.2019.ho23nxaw) on TCIA. The simulated
> `.npz` files are not there. Without them, all reported rankings can still be checked from the ROI features as above.

```bash
uv venv -p 3.11 && source .venv/bin/activate
uv pip install "numpy<2" setuptools wheel versioneer
uv pip install --no-build-isolation "pyradiomics @ git+https://github.com/AIM-Harvard/pyradiomics@v3.1.0"
uv pip install -e ".[pipeline,test]"

cd scripts/pipeline
python 01_calibrate.py --benchmark-set BENCHMARK              # optional, checks configs/
python 02_fit_adjusted_model.py --benchmark-set BENCHMARK     # optional, checks configs/
python 03_reconstruct_candidates.py --benchmark-set BENCHMARK
python 04_train_unets.py --training-set TRAINING
python 05_apply_unets.py
python 06_simulate_noise.py --benchmark-set BENCHMARK
python 07_extract_features.py
python 08_application.py --training-set TRAINING
python ../evaluate.py --results work/results
python ../print_tables.py --results work/results
python ../make_figures.py --results work/results --crops work/crops --benchmark-set BENCHMARK --out work/figures
```

New results go to `scripts/pipeline/work/results/`, with the same layout as the archived `results/`, which stay unchanged.
Finished phantoms are cached in `work/` and skipped when a script is started again.

Each phantom is one `.npz` file, in `calibration/` or `evaluation/` for the benchmark set and in `train/` or `val/` for
the training set. The scripts read these arrays:

| Array | Shape | Content |
| --- | --- | --- |
| `proj_full`, `proj_25` | view, row, column | full-dose and 25%-dose log projections, 0 outside the breast |
| `proj_full_repeat` | view, row, column | second full-dose scan (benchmark calibration phantoms) |
| `proj_noise_free` | view, row, column | noise-free log projections (benchmark set) |
| `proj_valid` | view, row, column | valid detector pixels |
| `sart_full`, `noise_free` | slice, row, column | full-dose and noise-free OS-SART reconstruction in mm⁻¹ |
| `sart_full_repeat` | slice, row, column | reconstruction of the second scan (benchmark calibration phantoms) |
| `breast_mask`, `lesion_roi` | slice, row, column | breast mask; mass voxels have label 2 |
| `geometry_vectors`, `volume_box_mm` | 25 × 12; 6 | ASTRA `cone_vec` geometry; x, y, z limits of the volume |
| `photons_per_pixel`, `electronic_sigma` | scalar | incident photons N0 and electronic noise per detector pixel |

## Where each step of the paper is

| Step | Code |
| --- | --- |
| Plain and noise-matched CCC, family weights, bootstrap | `concordance.py`, `ranking.py`, `scripts/evaluate.py` |
| Feature eligibility check | `ranking.py`, `01_calibrate.py` |
| Projection noise, variance scale, noise realizations | `noise.py`, `noise_models.py`, `01_calibrate.py`, `06_simulate_noise.py` |
| Full-dose reconstructor and its check on a calibration phantom | `recon_astra.py`, `06_simulate_noise.py` |
| Noise model validation | `noise.py`, `06_simulate_noise.py` |
| Bias of the noise-free images | `noise.py`, `01_calibrate.py` |
| ROIs, support of the mass ROIs | `rois.py`, `01_calibrate.py`, `03_reconstruct_candidates.py` |
| Intensity window, texture features with a fixed bin origin | `features.py`, `01_calibrate.py`, `07_extract_features.py` |
| Unfiltered and Gaussian candidates | `recon_torchtomo.py`, `03_reconstruct_candidates.py` |
| U-Net, SoftGLCM, gradient check for λ, training | `unet.py`, `training.py`, `04_train_unets.py`, `05_apply_unets.py` |
| Initial and spectrally adjusted noise models | `noise_models.py`, `spectral_gain.py`, `02_fit_adjusted_model.py` |
| Amplitudes, realizations, pixel metrics, model selection | `07_extract_features.py`, `scripts/evaluate.py` |
| Results by feature and family | `scripts/evaluate.py`, `scripts/make_figures.py` |
| Application without noise-free images | `08_application.py`, `scripts/evaluate.py` |

Modules are in `src/nmccc/` and numbered scripts in `scripts/pipeline/`.

**Not included:** the code that built the two simulated datasets (MC-GPU simulation, 25%-dose projections, noise-free
projections), the images themselves, the trained U-Net weights and the overview drawing. The statement that
the noise-free images keep about 1–2% of the reference noise variance comes from the dataset's documentation. The
top row of the matched-crops figure needs the benchmark images; `figures/matched_crops.png` shows the two ROI rows.

## Repository layout

| Folder | Content |
| --- | --- |
| `src/nmccc/` | CCC and bootstrap, rankings, texture features, noise models, reconstruction, U-Net and SoftGLCM loss |
| `scripts/` | evaluation, tables and figures; `scripts/pipeline/` holds the steps above |
| `configs/` | frozen settings of the study: phantom subsets, ROI positions, intensity windows, noise model parameters |
| `results/` | ROI features and every table derived from them |
| `tests/` | unit tests and the comparison with the paper |

## Notes

- The study was run in notebooks, and this repository is a cleaned-up version of that code. From the ROI crops of the
  study onwards (steps 7 and evaluation) it gives the stored features, scores and intervals of the study exactly. The
  earlier steps were compared with the original functions one by one on identical inputs and run from start to end on
  small synthetic data, with TorchTomo in place of ASTRA; they have not been rerun on the full datasets.
- The application without noise-free images uses its own intensity window, [0, 0.0596] mm⁻¹ instead of
  [0, 0.0488] mm⁻¹, and ROIs with at least 90% breast coverage. Both come from an earlier study on that dataset and are
  frozen in `configs/`.
- GPU reconstruction and training are not bitwise reproducible across hardware, so new runs can differ slightly.
- The initial noise model failed its validation. The calibrated model was fitted afterwards on the eight calibration
  phantoms and evaluated on the same 24 evaluation phantoms. The paper discusses this limitation.

## Citation

The paper is under review. Until it is published, please cite this repository with the entry in
[`CITATION.cff`](CITATION.cff) or:

```bibtex
@misc{kargi2027noisematched,
  author = {Kargi, Belinay and Unal, Mehmet Ozan and Ertas, Metin and Yildirim, Isa},
  title  = {Reference Noise Can Mislead Radiomic Model Selection in Low-Dose Digital Breast Tomosynthesis},
  year   = {2027},
  note   = {Under review at MIDL 2027},
  url    = {https://github.com/itu-biai/ldbt-noise-matched-ccc}
}
```

## License

[CC BY-NC 4.0](LICENSE): free for non-commercial research and education with attribution.
