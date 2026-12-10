# Neural-Exp

**Physics-Informed Test-Time Reinforcement Learning for Blind Single-Channel Speech Dereverberation**

Reference implementation and experiment scaffolding for the manuscript by Shahab Pasha and Christian Ritz.

> **Reproducibility status:** this repository is an implementation baseline built from the manuscript supplied with the project. It is not yet a verified reproduction of the authors' reported numerical results. The paper leaves several implementation-critical items unspecified. Those are made configurable and are listed in [`docs/REPRODUCIBILITY_GAPS.md`](docs/REPRODUCIBILITY_GAPS.md). In particular, the reported SRMR normalization constant, exact blind RT60 estimator implementation, policy output dimensionality, and actor--critic training details must be confirmed against the experiment code before using this repository to substantiate paper results.

## What is implemented

- Exponential-decay RIR initialization using the manuscript's RT60-to-decay-rate formula.
- Four fixed lag regions: `[0, 5) ms`, `[5, 50) ms`, `[50, 200) ms`, and `[200 ms, L/fs)`.
- Causal unit-$\ell_2$-norm projection with a zero-norm safeguard.
- Full-RIR-support frequency-domain regularized inverse filtering, with a per-frequency floor estimated from the lowest-energy 10% of short-time frames.
- Differentiable re-reverberation loss and an LPC residual-concentration term.
- Hybrid policy-plus-gradient update, episode carry-over, GAE actor--critic update, potential-based reward shaping, and episode-local SRMR iterate selection.
- TIMIT manifest builder, image-source RIR generation, RIR onset diagnostics, objective metrics, and a grid runner.
- Classical spectral-subtraction and decision-directed Wiener baselines; optional WPE adapter.

The current implementation resolves under-specified architecture details with explicit choices documented below. It does **not** claim those choices reproduce the unavailable original implementation exactly.

## Repository layout

```text
Neural-Exp/
├── .github/workflows/tests.yml
├── configs/
│   ├── paper.yaml              # manuscript defaults; requires SRMR_MAX
│   └── smoke.yaml              # quick software test; proxy reward only
├── data/
│   ├── README.md
│   └── timit_manifest.example.csv
├── docs/
│   ├── BASELINES.md
│   ├── EXPERIMENT_PROTOCOL.md
│   ├── METHOD_MAPPING.md
│   └── REPRODUCIBILITY_GAPS.md
├── outputs/                    # ignored run artifacts
├── paper/
│   ├── manuscript.tex
│   └── README.md
├── reports/
│   └── manuscript_reported_results.csv
├── scripts/
│   ├── build_timit_manifest.py
│   ├── check_rir_onset.py
│   ├── generate_room_grid.py
│   ├── run_benchmark.py
│   ├── run_dereverberation.py
│   └── run_smoke_test.py
├── src/neural_exp/
│   ├── audio.py
│   ├── baselines.py
│   ├── config.py
│   ├── dataset.py
│   ├── features.py
│   ├── metrics.py
│   ├── objectives.py
│   ├── optimizer.py
│   ├── policy.py
│   ├── rir.py
│   ├── rt60.py
│   └── simulation.py
└── tests/
```

## Installation

Python 3.10 or later is required. For a CUDA-enabled PyTorch build, use the installation selector at <https://pytorch.org/get-started/locally/> rather than assuming one CUDA wheel works on every machine.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -e ".[dev,simulation,evaluation]"
```

Install SRMRpy for the paper reward. The manuscript does not state the exact SRMR implementation or scaling constant; the repository uses the upstream SRMRpy interface and requires the normalization constant to be filled in by the authors:

```bash
python -m pip install git+https://github.com/jfsantos/SRMRpy
```

The TIMIT corpus is licensed by the Linguistic Data Consortium and is **not** included. Obtain it under the applicable licence and point the scripts to the local corpus directory.

## Quick software check

The smoke test runs on a synthetic signal. It uses a simple proxy score solely to test code paths; this proxy is **not SRMR** and must not be used for experiments or paper claims.

```bash
python scripts/run_smoke_test.py
pytest
```

Expected smoke-test message:

```text
Smoke test passed (proxy reward; not a paper result).
```

## Enhance one reverberant recording

First, edit `configs/paper.yaml` and set `reward.srmr_max` to the constant used in the reported experiments. Without that value, paper-mode training deliberately stops rather than silently choosing a scale.

```bash
python scripts/run_dereverberation.py \
  --input path/to/reverberant.wav \
  --config configs/paper.yaml \
  --filter-length 16384 \
  --output-dir outputs/example
```

The output directory contains:

- `enhanced.wav`: full-utterance inverse-filtered speech using the selected RIR;
- `estimated_rir.npy`: selected unit-norm RIR estimate;
- `history.json`: per-step reward and objective diagnostics;
- `run_metadata.json`: settings, selection result, RT60 estimate, and RTF.

The RT60 estimator called by default is a transparent energy-decay heuristic. It is not asserted to be the exact Ratnam et al. implementation cited in the manuscript. Pass `--rt60` only for controlled diagnostics; doing so bypasses the blind estimator.

## Build a TIMIT manifest

```bash
python scripts/build_timit_manifest.py \
  --timit-root /path/to/TIMIT \
  --output data/timit_manifest.csv \
  --speakers 20 \
  --utterances-per-speaker 5
```

This creates a deterministic selection of 20 speakers and five sorted utterances per speaker. The manuscript does not list the exact 100 file IDs, so this generated manifest is **not guaranteed to match the paper's sample**. Archive the actual manifest used in any new experiment.

## Generate simulated rooms and RIRs

```bash
python scripts/generate_room_grid.py \
  --config configs/paper.yaml \
  --output-dir data/generated_rooms \
  --rooms 50
```

The default generator saves one RIR per room index and seed, and records dimensions, absorption, source/microphone coordinates, measured Schroeder T60, and peak-versus-geometric delay. It uses the image-source model in `pyroomacoustics` and retains the generated delay by default. Exact room-class construction and the main-grid RIR truncation/alignment convention still require verification.

## Run the experiment grid

After preparing TIMIT and room data and setting `reward.srmr_max`:

```bash
python scripts/run_benchmark.py \
  --config configs/paper.yaml \
  --timit-root /path/to/TIMIT \
  --manifest data/timit_manifest.csv \
  --rooms-dir data/generated_rooms \
  --output reports/neural_exp_results.csv
```

For a short check, use `--max-utterances 1 --max-rooms 1 --filter-lengths 4096`. The manuscript-scale grid can be expensive: 20,000 utterance-room-length runs per seed set if all 100 utterances are crossed with 50 rooms and four lengths, and 60,000 runs across three seeds. Store machine, package versions, manifests, room metadata, checkpoints (if any), and the exact YAML alongside results.

## Reward and inverse filtering

The per-step reward is

\[
r_k = 0.60\,\Delta\widetilde{\mathrm{SRMR}}_k
+0.15\,\Delta S_{\mathrm{lpc},k}
-0.25\,\Delta\mathcal L_{\mathrm{rec},k},
\]

with potential shaping

\[
r'_k=r_k+0.1\left(0.99\Phi(s_{k+1})-\Phi(s_k)\right),
\quad \Phi(s)=\widetilde{\mathrm{SRMR}}(\hat{x}(s)).
\]

The TTO objective is

\[
\mathcal L_{\mathrm{TTO}} = \mathcal L_{\mathrm{rec}} - 0.15 S_{\mathrm{lpc}}.
\]

For inverse filtering, the implementation uses a zero-padded whole-utterance FFT of length at least `N + L - 1`, so that all L RIR taps are represented. The 512-point Hann STFT is used for state features and for estimating the low-energy spectral floor, which is interpolated to the full inverse-filter grid. This choice is explicit because the manuscript does not state the inverse-filter transform length.

**Implementation note:** the gradient in `optimizer.py` differentiates both the re-reverberation term and the LPC term through the STFT inverse filter. The manuscript's printed gradient expression shows only the re-reverberation derivative; the authors should confirm whether the LPC gradient was intended to be included or detached in the original experiments.

## Evaluation metrics

- RIR DRR uses a `±2.5 ms` window around the principal RIR peak.
- NPM is scale-adjusted using the least-squares projection scalar.
- PESQ and STOI are evaluation-only and require optional packages.
- SRMR is an optimization/selection quantity and is not presented as an independent outcome.
- The code includes an effective-response fitting utility for output-only methods, but does not use it in the Neural-Exp path.

See [`docs/METHOD_MAPPING.md`](docs/METHOD_MAPPING.md), [`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md), [`docs/BASELINES.md`](docs/BASELINES.md), and [`docs/VALIDATION.md`](docs/VALIDATION.md) before interpreting benchmark output.

## Baseline status

Spectral subtraction and decision-directed Wiener filtering are implemented as transparent conventional baselines, but their exact paper configuration needs to be checked. WPE is an optional `nara-wpe` adapter. LMS is intentionally not implemented as a blind adaptive baseline because the manuscript does not define its desired response, regressor, or output mapping. RemixIT and BUDDy require pinned official checkpoints and inference repositories; the repository does not substitute unrelated pretrained models.

## Reported manuscript results

`reports/manuscript_reported_results.csv` records the aggregate table values printed in the manuscript. These are transcribed reference values, **not outputs produced by this repository**. Do not use them as an automated regression-test target until the exact data selection, RIRs, estimator, baseline checkpoints, and aggregation code have been verified.

## Paper source

`paper/manuscript.tex` is the manuscript text provided for this project. The supplied source did not include `references.bib`, `RIR_Revolution.png`, or `room_dimensions_comparison.png`; the LaTeX file therefore retains its missing-figure/bibliography safeguards. Add the authors' verified bibliography and figure assets before compiling a camera-ready version.

## Current limitations

The major implementation gaps are collected in [`docs/REPRODUCIBILITY_GAPS.md`](docs/REPRODUCIBILITY_GAPS.md). Do not describe this repository as an exact reproduction until those items have been checked against the original experiment code and the complete manuscript-scale benchmark has been rerun.

## Citation

```bibtex
@article{pasha_neural_exp,
  title   = {Physics-Informed Test-Time Reinforcement Learning for Blind Single-Channel Speech Dereverberation},
  author  = {Pasha, Shahab and Ritz, Christian},
  note    = {Manuscript; publication details to be added when available}
}
```

## Licence

No software licence has been selected in the supplied manuscript materials. Before making the repository public or accepting external contributions, the authors should choose and add an explicit licence. Until then, all rights remain with the copyright holders by default.

## Prepare a GitHub repository

The archive is a source snapshot; it has not been published to GitHub. After creating an empty repository under the authors’ GitHub account, run:

```bash
git init
git add .
git commit -m "Initial Neural-Exp reference implementation"
git branch -M main
git remote add origin https://github.com/OWNER/REPOSITORY.git
git push -u origin main
```

Replace `OWNER/REPOSITORY` with the destination. The authors should add a chosen software licence and resolve the release checklist in `docs/REPRODUCIBILITY_GAPS.md` before inviting external contributions or describing this as a full reproduction.
