# Potential fits on the pruned training sets

Four MLIP families were fit to every training subset, in every latent space and with random
selection, so that each model is trained on subsets selected in its own (matched) latent space
and in the other latent spaces:

| Potential | Code | Descriptor | Matched latent space |
|---|---|---|---|
| **GAP** | `gap_fit` (QUIP) | SOAP | `soap_mean` |
| **NNP** (Behler–Parrinello) | n2p2 through MAML (Kalman filter) | ACSF | `behler_mean` |
| **SNAP** | weighted least squares (MAML / LAMMPS) | bispectrum | `bispectrum_mean` |
| **ChIMES** | ridge regression, α = 10⁻² | many-body Chebyshev polynomials | `chimes`, `chimes_fingerprint` |

Subsets: the first 10 replicates of `results/<ds>/selection_export/` at 1, 2, 5, 10, 25, 50
and 75 % retention, for 3 samplers × 6 latent spaces + random selection and 6 elements
(about 8,000 subsets and 32,000 fits).

Hyperparameters are fixed at the values tuned on the full training set and are the same for every
subset: those of Zuo et al. (*J. Phys. Chem. A* **124**, 731 (2020)) for SNAP, NNP and GAP, and those
of the full-set ChIMES fits (`external/chimes/<El>/params.txt`) for ChIMES. Together with the fixed
training/test splits, this makes the training frames the only quantity that changes between fits.

Each model is scored on the held-out test set (energy MAE in meV/atom, force MAE in eV/Å) and on
the elastic constants C11, C12 and C44 (clamped-ion energy curvature of the DFT ground-state
crystal). The fit drivers are not part of this repository; the results of every fit are in
`analysis/rev12_work/export/export_v2/csv/subset_results.csv` (one row per element, model,
sampler, latent space, retention and replicate), with the full-set models in `fullset_models.csv`.

The MTP descriptor computed by the pipeline was not used for model fits.

Cuts exported by `scripts/export_cuts.py` are named
`<dataset>_<sampler>-<descriptor>_<PERCENT>percent_replicate<NN>.json` (plus a
`*_info.json` with the frame indices and seed), so a fit for a given
retention/replicate maps 1:1 to the exact frames selected.

## Reproducibility — seeds are mandatory

**Every script in this repository must fix its random seeds**, and the model
generation scripts here are no exception. Any nondeterminism must be pinned:

- **Data selection** is already seeded upstream: `lsp/selection.py` sets
  `random.seed(42)` and derives one `random_state` per replicate, so every
  replicate cut is byte-for-byte reproducible.
- **Model fitting** must fix every seed it introduces — weight initialization and
  batch shuffling (NNP), sparse-point / active-set selection (GAP), any
  stochastic solver or regularization-path randomization (SNAP, ChIMES DLARS),
  and train/validation splitting. Record the seed in the output metrics file
  alongside the cut identifier so a run can be replayed exactly.
- **Convention:** default to seed `42` unless a script needs a documented seed
  sweep; when sweeping, log every seed used.

When adding a fit driver, state its seeds explicitly at the top of the script and
echo them into the run log, mirroring the upstream FPS scripts.
