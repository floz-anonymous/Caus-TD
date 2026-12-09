# Caus-TD

Reference implementation, evaluation protocol and duplicate audit for

> **Consistency-Regularized Causal Teacher–Student Learning with Diffusion Synthesis for Ultrasound-Based PCOS Assessment**

The task is **image-level recognition of polycystic ovarian morphology (PCOM)**, one of the
three Rotterdam criteria — *not* clinical diagnosis of PCOS, which additionally requires
evidence of ovulatory dysfunction or hyperandrogenism and the exclusion of related
disorders. None of the public datasets used here carries that information.

External performance of every method compared here, Caus-TD included, stays below the level
required for clinical use: at most 62 % AUC on the external test set when trained on PCOS-US
and at most 71.9 % when trained on PCOSGen. The code is released for research on evaluation
and learning under acquisition confounding, not for clinical decisions.

---

## What this repository contains

| Path | Contents |
|---|---|
| `caustd/` | Method implementation: ADiS diffusion synthesis, CaTS teacher–student network, data pipeline, cluster-weighted metrics |
| `scripts/` | The pipeline, stage by stage (see below), and the job-list generators |
| `baselines/` | The 14 literature baselines, run under the shared protocol by `scripts/07_train_baseline.py --method <name>` |
| `baselines/specs/` | Per-baseline implementation notes, including every deviation from the original paper |
| `analysis/` | Scripts that turn raw run records into the tables and figures of the paper |
| `docs/PROTOCOL.md` | The evaluation protocol as a checklist |
| `results/all_runs.csv` | Raw metrics for all 929 runs behind the tables and figures of the paper |
| `results/extra_tests_runs.csv` | The 60 seed-0 re-runs with acquisition probes and test-image harmonisation (Fig. 7, Tables S17–S18) |
| `results/ci_runlevel.md` | Paired cluster-bootstrap intervals (Table II, Table S6) |
| `results/splits/` | Split manifests: the duplicate cluster and test fold of every image, and the role of every image in every run |
| `results/acquisition_stats.csv` | File size, brightness and black-border fraction of every image (Fig. 1, `docs/PROTOCOL.md` §3) |
| `results/audit.txt` | Duplicate-audit output at each pHash threshold |
| `slurm/` | Example job scripts (cluster-specific values are placeholders) |
| `configs/data.yaml` | Dataset paths and protocol constants |
| `tests/` | CPU smoke test on synthetic data |

### Completeness

All 18 methods compared in the paper are in this repository and run under one protocol (same
frozen backbone, splits, labelled subset, budget and metrics):

* `scripts/04_train_cats.py --method {caustd,sup,mt,fixmatch}` — **Caus-TD and the three
  component-matched baselines** (supervised, Mean Teacher, FixMatch);
* `scripts/07_train_baseline.py --method <name>` — the **14 literature baselines**: `habit`,
  `hdpan`, `mcssal`, `ssmt`, `promptmatch`, `camil`, `capc`, `caima`, `stcem`, `bankcausal`,
  `diffaug`, `diffmicv2`, `cystnet`, `attrguide`. These are the implementations that produced
  the runs in `results/all_runs.csv`; their implementation notes are in `baselines/specs/`.
  See `baselines/README.md`.

The datasets, trained weights and per-image predictions are not included. The bootstrap
intervals in `results/ci_runlevel.md` need the per-image predictions of every run and are
therefore recomputed only by re-running the pipeline.

---

## Why the protocol matters

The two public development collections are web-sourced and carry no patient
identifiers, so a random image-level split is not a valid split. The audit in
`scripts/01_build_manifest.py` groups exact and near-duplicate images into clusters
(MD5 + 64-bit pHash, union–find, Hamming threshold τ = 6) and makes the **cluster**
the unit of splitting and of every metric.

| Dataset | Released | After label rule | After audit | Clusters | Near-duplicate rate* |
|---|---:|---:|---:|---:|---:|
| PCOS-US  | 1,924 | 1,924 | 1,913 | 1,233 | 39.6 % |
| PCOSGen  | 4,668 | 2,226 | 2,014 |   585 | 76.3 % |
| OvUS-301 |   301 |   301 |   301 |   294 | — |

\* share of test images that would have a near-duplicate in the training set under an
image-level 80/20 split. 47 clusters occur in both development collections and are
removed from every cross-dataset run. OvUS-301 is used **only** for external testing.

τ is calibrated on OvUS-301, which is patient-unique: up to τ = 6 it produces no
cluster with conflicting labels; at τ = 8 images of different classes begin to merge.

Every metric is **cluster-weighted**: each image is weighted by the inverse size of its
duplicate cluster within the evaluation set, so one scan with hundreds of augmented
copies cannot dominate the score.

---

## Pipeline

All commands run from the repository root. Set `CAUSTD_DATA` (downloaded datasets) and
`CAUSTD_OUT` (all outputs) first; `configs/data.yaml` reads both.

```bash
python scripts/00_extract_ovus.py      # unpack the external test set
python scripts/01_build_manifest.py    # duplicate audit -> clusters -> StratifiedGroupKFold splits
python scripts/02_adis.py              # train ADiS per fold, sample, filter by SSIM in [0.80, 0.97]
python scripts/04_train_cats.py        # train one run (--method caustd|sup|mt|fixmatch)
python scripts/05_make_jobs.py         # expand the full run grid
python scripts/06_aggregate.py         # metrics, Wilcoxon + Holm, paired cluster bootstrap
python scripts/07_train_baseline.py    # train one literature baseline (--method habit|...|attrguide)
```

There is no stage 03: synthesis and the SSIM filter are both done by `02_adis.py`, and the
numbering of the other stages is kept unchanged.

ADiS is trained **separately for every fold, on that fold's training clusters only**, so
no information flows from evaluation data into synthesis. Samples are kept only if
their SSIM to *their own source image* lies in [0.80, 0.97]: the lower bound removes
corrupted samples, the upper bound removes near-copies, so the filter cannot select a
memorised image.

The 929 runs of `results/all_runs.csv` come from four job lists, each run with
`scripts/gpu_pool.py <list> [--gpus ...] [--per-gpu K]`:

| Generator | Runs |
|---|---:|
| `scripts/05_make_jobs.py` — main grid of Caus-TD and the component-matched baselines, ablations, loss weights, cross-dataset, 100 %-label reference (plus the ADiS jobs) | 279 |
| `scripts/make_baseline_jobs.py habit,hdpan,mcssal,ssmt,promptmatch,camil,capc,caima,stcem,bankcausal,diffaug,diffmicv2,cystnet,attrguide runs/jobs_baselines.txt` | 504 |
| `scripts/make_study_jobs.py --config configs/data.yaml --adis-extra ""` — label budget, ADiS architecture variants | 110 |
| `scripts/make_extra_jobs.py` — validation-selected λ_CR = 0.1 (36 runs) and the 60 extra-test re-runs (written to `${CAUSTD_OUT}_extra`, records in `results/extra_tests_runs.csv`) | 36 + 60 |

`python scripts/export_splits.py` writes the split manifests of `results/splits/`.

### Protocol constants

* 5 cluster-level folds × 3 seeds (0, 1, 2) = **15 paired runs** per method and dataset
* Of the non-test clusters: 20 % validation, then 20 % of the rest labelled
  (≈ 13 % of a dataset's clusters are labelled in any run)
* Model selection on validation cluster-weighted balanced accuracy; test and external
  data are never used for selection or hyperparameter choice
* Balanced accuracy at a fixed threshold of 0.5 for every method, without tuning
* Significance: Wilcoxon signed-rank over the 15 paired runs, Holm-corrected within
  each dataset and evaluation set; plus a 95 % paired cluster-bootstrap interval
  (B = 2,000) computed at run level on the same quantity as the reported means

---

## Reproducing the tables and figures

`results/all_runs.csv` holds one row per run with all metrics, so the paper's tables and
figures can be regenerated without a GPU:

```bash
export CAUSTD_RESULTS=results/
python analysis/tables.py                  # Table II, Tables S2–S5, S7–S11, S13, S16–S18
python analysis/figs/fig_shortcut.py       # Fig. 1
python analysis/figs/fig_audit.py          # Fig. 5 (panel a needs the images: --manifest)
python analysis/figs/fig_external.py       # Fig. 6
python analysis/figs/fig_probes.py         # Fig. 7
python analysis/figs/fig_ablation.py       # Fig. 8
python analysis/figs/fig_cross.py          # Fig. 9
```

Figures are written to `runs/figures/`. Two results need the per-run outputs of the
pipeline rather than the run table: the bootstrap intervals (`analysis/paired_ci.py`, run by
`06_aggregate.py`; output in `results/ci_runlevel.md`) and the validation ranking of
Table S12 (`analysis/study_report.py`). The image-based supplementary figures (t-SNE,
attention maps, ADiS samples) are drawn from the files written by `analysis/make_figdata.py`.

---

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`scripts/00_extract_ovus.py` also needs an `unrar`, `unar` or `7z` executable on the `PATH`
to unpack the OvUS-301 RAR archive.

A CPU smoke test on synthetic data, which needs no real dataset and no GPU:

```bash
python tests/make_fake_data.py && bash tests/smoke_cpu.sh
```

## Datasets

| Dataset | Source |
|---|---|
| PCOS-US  | Kaggle, "PCOS detection using ultrasound images" |
| PCOSGen  | Auto-PCOS classification challenge (train + test releases) |
| OvUS-301 | Published ovarian ultrasound cohort, single Philips Affiniti 50 scanner |

Paths are set in `configs/data.yaml`. The datasets are not redistributed here.

## License

MIT — see `LICENSE`.
