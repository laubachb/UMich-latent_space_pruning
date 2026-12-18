# Representative Sampling Outperforms Diversity-Seeking Sampling for Pruning Small Single-Element MLIP Training Sets

Code and data for the manuscript by B. Sundberg, B. R. Laubach, S. A. Almohri and R. K. Lindsey
(University of Michigan). The study asks two questions about pruning the training set of a
machine-learned interatomic potential (MLIP) by sampling in a latent space:

1. Which sampler gives the most accurate models, representative (k-medoids) or diversity-seeking
   (farthest-point sampling, leverage sampling)?
2. Does selecting frames in the model's own descriptor space (the *matched* latent space) make the
   model more accurate?

The six single-element benchmark datasets of Zuo et al. (*J. Phys. Chem. A* **124**, 731 (2020);
Ni, Cu, Li, Mo, Si, Ge) are used with their original training/test splits. Every subset is fit
with four MLIPs (GAP, NNP, SNAP, ChIMES) at the hyperparameters tuned on the full training set,
so the training frames are the only thing that changes between fits.

## Findings and where they come from

| Result | Manuscript | Script / data |
|---|---|---|
| FPS and leverage sampling select against low-temperature frames (2 % of FPS subsets of Si at 5 % retention vs 17 % of the training set); the classes selected also depend on the latent space | Fig. 2, Figs. S7–S18 | `rev15_figures.py composition distances histogram` |
| k-medoids beats random selection in 59 of 72 model × latent space × metric combinations (FPS 20, leverage 8); FPS and leverage raise the elastic-constant error everywhere | Fig. 3, Figs. S19–S24 | `rev15_figures.py heatmap` |
| The matched latent space is more than 25 % better than every other space in only 3 of 36 combinations, all NNP with ACSF and driven by Li and Ge (near-zero symmetry functions) | Fig. 3 | `relative_to_random.csv`, `nnp_sf_near_zero.csv`, `nnp_sf_check_Li.csv` |
| The frame mean fill distance tracks model error in all six latent spaces (pooled Spearman ρ = 0.76–0.81 for energy and elastic constants) | Fig. 4, Figs. S38–S42, Table S4 | `rev15_figures.py fill_grid`, `frame_fill_rho.py` |
| k-medoids subsets are within 1–29 % of the smallest mean fill distance possible at 1–25 % retention | Fig. 5, Section S6.1 | `rev15_figures.py fill_retention`, `optimal_fill.py` |
| Errors of all samplers approach the full-set errors well before 100 % retention | Figs. S25–S37 | `rev15_figures.py retention_abs retention_rel` |

## Study design

**Latent spaces used in the manuscript** (features standardized to zero mean and unit variance
before selection):

| id | descriptor | matched model | frame vector |
|---|---|---|---|
| `soap_mean` | SOAP power spectrum (dscribe) | GAP | per-atom mean |
| `behler_mean` | Behler–Parrinello radial + angular symmetry functions (ACSF) | NNP | per-atom mean |
| `bispectrum_mean` | bispectrum components (LAMMPS `sna/atom`) | SNAP | per-atom mean |
| `chimes` | ChIMES A-matrix energy row / N | ChIMES | per-atom mean |
| `chimes_fingerprint` | ChIMES cluster-graph fingerprint, α = 1 (Laubach et al.) | ChIMES | full frame, 3 × 100-bin histograms |
| `euler` | Euler characteristic curve χ(r)/N of the Rips filtration (0–6 Å, 64 radii) | none | full frame |

The pipeline also computes spaces that the manuscript does not use: the mean + std concatenation of
each atom-centred descriptor (`soap`, `behler`, `bispectrum`, the original Si study) and the
moment-tensor basis (`mtp`, `mtp_mean`).

**Samplers**, applied identically in every latent space: `fps` (farthest-point sampling,
nested cuts), `kmedoids` (k-means with the frame nearest each centroid kept), `leverage`
(sampling by statistical leverage in the 90 % variance subspace) and the descriptor-free `random`
baseline.

**Subsets.** Composition analyses use 25 replicates at 1–9 % and 10–90 % retention
(`results/<ds>/selection/`). Model fits use the first 10 of the replicates in
`results/<ds>/selection_export/` at 1, 2, 5, 10, 25, 50 and 75 % retention:
6 elements × 19 selection methods × 7 retentions × 10 replicates ≈ 8,000 subsets and about
32,000 fitted models. Fitting is described in [`models/README.md`](models/README.md).

**Metrics.** Test energy MAE (meV/atom), test force MAE (eV/Å) and the elastic-constant error
(mean of |ΔC11|, |ΔC12|, |ΔC44| relative to DFT, clamped ions). Errors are reported relative to
random selection: median over replicates divided by the random median at the same retention,
averaged as geometric means over 1–25 % retention.

**Mean fill distance.** For a subset S, the mean over all training frames of the distance to the
nearest frame in S, in the standardized frame vectors of one latent space, divided by the mean
pairwise frame distance in that space. It is computed in all six spaces for every fitted subset
(`analysis/exploratory_predictors/frame_fill.py`, `frame_scales.py`). The smallest value possible
at each subset size is the optimum of the discrete k-median problem, solved exactly with HiGHS
(`analysis/fill_optimal/optimal_fill.py`).

## Reproducing the manuscript figures and tables

Inputs are the exported results tables in `analysis/rev12_work/export/export_v2/csv/`
(`subset_results.csv` holds every fitted model; `relative_to_random.csv`, `composition.csv`,
`class_distances.csv`, `distance_histograms.csv`, `fullset_models.csv`, `hyperparameters.csv`,
`dft_elastic_refs.csv`, NNP symmetry-function checks) and the frame fill-distance tables in
`analysis/exploratory_predictors/out/`.

```bash
CSV=analysis/rev12_work/export/export_v2/csv
FILL=analysis/exploratory_predictors/out/frame_fill_per_cut.csv

# all main and SI figures at printed size (JCIM text width), PDFs in figures/rev15/{main,si}
.venv/bin/python plotting/rev15_figures.py $CSV $FILL figures/rev15
#   or a subset: ... figures/rev15 heatmap composition retention_abs retention_rel distances
#                                   histogram umap fill_grid fill_retention
.venv/bin/python plotting/fig_overview.py --width 6.98 figures/rev15/main    # Figure 1

# Table S4 (Spearman correlations of fill distance and error)
.venv/bin/python analysis/exploratory_predictors/frame_fill_rho.py $CSV \
    analysis/exploratory_predictors/out/frame_fill_rho_table.csv

# regenerating the fill-distance inputs (needs the descriptor caches in results/<ds>/descriptors/)
.venv/bin/python analysis/exploratory_predictors/frame_fill.py $CSV analysis/exploratory_predictors/out
.venv/bin/python analysis/exploratory_predictors/frame_scales.py analysis/exploratory_predictors/out/frame_fill_scales.csv
.venv/bin/python analysis/fill_optimal/optimal_fill.py --curve analysis/fill_optimal/optimal_fill_curve.csv
```

| Manuscript item | Output file | `rev15_figures.py` name |
|---|---|---|
| Fig. 1 overview | `fig_overview.pdf` | `plotting/fig_overview.py` |
| Fig. 2 composition (Si); Figs. S7–S11 | `fig_composition_Si.pdf`, `fig_si_composition_<El>.pdf` | `composition` |
| Fig. 3 error relative to random; Figs. S19–S24 | `fig_relative_error.pdf`, `fig_si_relative_error_<El>.pdf` | `heatmap` |
| Fig. 4 error vs fill distance (Si); Figs. S38–S42 | `fig_mean_fill_distance_Si.pdf`, `fig_si_mean_fill_distance_<El>.pdf` | `fill_grid` |
| Fig. 5 fill distance vs retention | `fig_fill_vs_retention.pdf` | `fill_retention` |
| Figs. S1–S6 UMAP of each latent space | `fig_si_umap_<El>.pdf` | `umap` |
| Fig. S12 distance histograms (Si); Figs. S13–S18 class distances | `fig_si_distance_histogram_Si.pdf`, `fig_si_distances_<El>.pdf` | `histogram`, `distances` |
| Figs. S25–S30 absolute error vs retention | `fig_si_retention_absolute_<El>.pdf` | `retention_abs` |
| Figs. S31–S37 error relative to random vs retention | `fig_si_retention_relative[_<El>].pdf` | `retention_rel` |
| Table S1 hyperparameters; Table S3 full-set accuracy | from `hyperparameters.csv`, `fullset_models.csv` | |
| Table S2 ChIMES hyperparameters | from `external/chimes/<El>/params.txt` | |
| Table S4 Spearman correlations | `frame_fill_rho_table.csv` | `frame_fill_rho.py` |

The UMAP figures read the descriptor caches (`results/<ds>/descriptors/*.npy`, untracked) and use
n_neighbors = 15, min_dist = 0.1, random_state = 0 on the standardized descriptors.

## Repository layout

```
lsp/                      the package
  config.py data.py paths.py selection.py
  descriptors/            one module per latent space + registry/caching (__init__.py)
  analysis/               composition, quests, distance, embeddings, dimensionality,
                          crossspace, labels, export
  mtp_levels/             MLIP-2 untrained MTP definitions (contraction tables), BSD-2
configs/<ds>.json         per-dataset hyperparameters (Si, Cu, Ge, Li, Mo, Ni, si_legacy)
configs/local_paths.json  machine-specific executables (gitignored; see .example)
scripts/                  run_pipeline.py (+ run_dataset.sbatch, rerun_analysis.sbatch),
                          fetch_mlearn_data.py, summarize.py, export_cuts.py,
                          export_training_subsets.py (+ export_subsets.sbatch), verify_subsets_archive.py,
                          build_results_page.py / artifact_data.py (results web page)
plotting/                 rev15_figures.py (all manuscript and SI figures), fig_overview.py (Fig. 1),
                          earlier per-figure scripts, gnuplot pipeline figures + make_figures.sh
analysis/
  rev12_work/export/export_v2/csv/   exported model results and analysis tables (manuscript inputs)
  exploratory_predictors/            frame mean fill distance, distance scales, Table S4 (frame_fill_rho.py)
  fill_optimal/                      exact minimum mean fill distance (k-median MILP)
  umap/                              unsupervised UMAP study of the Si latent spaces (see below)
tests/                    test_legacy_si.py (exact reproduction of the original Si study),
                          test_quests_frame_kernel.py (fast QUESTS scoring vs direct evaluation)
models/                   notes on the potential fits
external/                 UNTRACKED inputs: mlearn/<El>/training.json, chimes/<El>/{A.txt,...}
results/<ds>/             descriptors/ (npy caches, ignored), selection/ (tracked),
                          selection_export/ (tracked), analysis/ (small csv tracked)
results/summary/          cross-element summary tables per sampler (tracked)
plotting/data/<tag>/      exported .dat files per (dataset, aggregation, sampler) — tracked
figures/<tag>/fig_*.png   pipeline figures — tracked
```

## Selection and analysis pipeline

The `lsp` package computes the latent spaces, runs the samplers and produces the
composition, distance and embedding analyses for one dataset at a time. It also computes
exploratory analyses that are not part of the manuscript (QUESTS information metrics,
effective dimensionality, cross-space comparison, label-space coverage).

### Quick start

```bash
uv sync                                        # exact environment from uv.lock (Python 3.13)
python scripts/fetch_mlearn_data.py            # external/mlearn/<El>/training.json
cp configs/local_paths.example.json configs/local_paths.json   # edit: LAMMPS + fingerprint tool
# ChIMES inputs: external/chimes/<El>/{A.txt, b-labeled.txt, dim.txt, train.xyzf, params.txt}
#   (chimes_lsq outputs of T. Sundberg's per-element fits; never committed)

python scripts/run_pipeline.py Cu              # descriptors -> selection -> analysis -> export
cd plotting && ./make_figures.sh Cu Cu_mean Cu_kmedoids Cu_leverage
```

On Dane: `sbatch --export=DS=Cu scripts/run_dataset.sbatch` (pdebug, 1 node; the
descriptor stage is the slow part, 10–20 min per dataset, and is cached). Selection,
analysis and export for all cached datasets take about a minute each:
`sbatch --export=DATASETS="Si Ge Li" scripts/rerun_analysis.sbatch`. QUESTS scores every cut
from one precomputed (atoms × frames) kernel matrix, which is exact because cuts are sets
of whole frames (checked against the direct evaluation by `tests/test_quests_frame_kernel.py`). `STAGES="analysis export"`
and `EXTRA="--sampler fps"` can be exported to restrict a job.

Per-cut JSON files for model fitting (one file per retention × replicate, same
format as `training.json`) are not stored; generate them from the selections:

```bash
python scripts/export_cuts.py Cu fps-chimes fps-soap random --out /scratch/cuts/Cu
```

## Descriptor hyperparameters

`configs/<El>.json` carries, for each element, the settings of the published
models of Zuo et al. (read from `mlearn/mvl_models`: `gap.xml`, n2p2 `input.nn`,
`SNAPotential.snapparam`; MTP from SI Table S10):

| | Ni | Cu | Li | Mo | Si | Ge |
|---|---|---|---|---|---|---|
| SOAP cutoff (n_max = l_max = 8, σ = 0.5 Å) | 3.9 | 4.1 | 4.8 | 5.2 | 5.4 | 5.4 |
| BP cutoff (η grid, r_s, ζ per input.nn) | 3.9 | 4.1 | 5.2 | 5.2 | 5.5 | 5.6 |
| SNAP rcutfac (twojmax) | 4.1 (8) | 4.1 (8) | 5.1 (8) | 4.6 (6) | 4.9 (8) | 5.5 (8) |
| MTP cutoff (level) | 4.0 (20) | 3.9 (20) | 5.1 (16) | 5.2 (20) | 4.7 (24) | 5.1 (24) |
| ChIMES orders 2b/3b/4b (Sundberg fits) | 8/14/3 | 18/10/3 | 6/6/0 | 22/10/4 | 6/10/4 | 4/10/4 |

Notes
* **Behler η units.** n2p2/RuNNer take Bohr; mlearn converted r_c and r_s to Bohr but
  wrote η unchanged, so the published NNPs (and SI Tables S1–S6) use
  η = 0.036, 0.071, 0.179 … Å⁻² (= 0.01, 0.02, 0.05 Bohr⁻²). The configs store the
  Å⁻² values. The original Si study used 0.01/0.02/0.05 Å⁻² (3.6× broader
  Gaussians) and SOAP 5.0 Å / n_max = l_max = 9 / σ = 1 Å; `configs/si_legacy.json`
  keeps those so `tests/test_legacy_si.py` reproduces it exactly.
* **MTP radial functions.** MLIP trains the radial functions; a descriptor must be
  model-free, so the basis functions are evaluated with the untrained Chebyshev
  radial basis (identity radial-coefficient matrix), i.e. the linear MTP of the
  original formulation. Contraction tables are MLIP-2's `untrained_mtps/<level>.mtp`.
* **ChIMES A matrix.** `chimes_lsq` with energies fitted: each frame is 3N force rows
  + 3 identical energy rows (`b-labeled.txt` labels, `dim.txt` sizes). Frames follow
  `train.xyzf` = `training.json` order; cells too small for the ChIMES cutoffs were
  replicated for the fit, which leaves energy_row / N unchanged (checked frame by frame).
  Force rows are never aggregated: their atom-mean is identically zero (Newton's 3rd law).
* **Bispectrum** uses per-atom rows (`pot_fit=False`); the SNAP *fitting* rows
  (`pot_fit=True`) carry 1/(3N+1) atom-count factors that made small surface cells
  outliers in an earlier version of the Si study.
* **ChIMES fingerprint** uses the dataset's own ChIMES `params.txt` (same cutoffs,
  S_MINIM and Morse λ as the A matrix), LAMMPS `pair_style chimesFF fingerprint 1`
  and the centrality-corrected `fingerprint_all_alphas` tool at α = 1.

## Structure categories

Parsed from the mlearn descriptions with one rule set: `Surface` (slabs),
`Strained` (strain modes + ground-state/relaxed crystal), `Vacancy <T> K`,
`Bulk <T> K` (AIMD; Li's shrunken/expanded volumes fold into their temperature,
the volume state is kept as metadata). Stacking/colour order: Surface, vacancies
cold→hot, bulk hot→cold, Strained.

## Outputs per dataset

* `results/<ds>/selection/<sampler>-<space>.json`, `random.json` — the selections behind
  the figures, 25 replicates × 18 retentions (FPS: 25 rankings, cuts are their prefixes;
  others: explicit cuts). Tracked.
* `results/<ds>/selection_export/` — the selections behind the training-subset archive,
  100 replicates × 7 retentions (1, 2, 5, 10, 25, 50, 75 %), per-atom-mean and structure-level
  spaces only. The same seed sequence is used everywhere, so replicate r is the same cut in
  both sets. Tracked; `scripts/export_training_subsets.py` turns them into a tar of
  ready-to-fit JSON files (with a README and manifest inside), `scripts/verify_subsets_archive.py`
  checks it.
* `results/<ds>/analysis/composition.csv`, `dimensionality.csv`, `distance_selection.csv`,
  `crossspace_geometry.csv`, `cut_overlap.csv` (tracked); `quests.csv`, `label_coverage.csv`,
  `distance_histograms.csv`, `embeddings.csv` (per cut / per frame, regenerable).
* `results/summary/<sampler>_summary.{csv,md}` — enrichment, ρ and QUESTS metrics per element
  and latent space at low retention.
* `plotting/data/<ds>[_mean][_<sampler>]/*.dat` + `meta.gp`; `figures/<same tag>/fig_*.png`:
  `fig_umap_latent_spaces`, `fig_dataset_composition`, `fig_dataset_information`,
  `fig_distance_analysis`, `fig_crossspace`, `fig_label_coverage`.

## Unsupervised UMAP study (`analysis/umap/`)

A visualization study contributed by @Yanjun-Lyu (pull request #18): UMAP embeddings of
the seven Si latent spaces coloured by structure category, by phase (strained /
unstrained diamond, liquid, vacancies, surface) and by energy per atom, with shared
labelling rules in `analysis/categorization.py`. It embeds the `lsp` latent spaces
(`results/Si/descriptors/`), i.e. the same per-atom-mean and structure-level
descriptors as the manuscript; its first version used the original Si pipeline's
descriptors and was updated on 2026-11-05. See `analysis/umap/unsupervised/README.md`.

## Provenance of the Si study

The original single-dataset Si pipeline (per-descriptor `compute_and_prune.py`
scripts, `clustering/`, `pruning/`, Si-only gnuplot scripts) is in the git history
up to commit `5075c14`. Its outputs (cuts used for the model fits, descriptor
caches, figures) are kept untracked in `legacy_si/` on the original machine.
