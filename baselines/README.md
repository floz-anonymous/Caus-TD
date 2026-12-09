# Baselines

The paper compares Caus-TD with 17 other methods under one shared protocol: the same
frozen ResNet-101 backbone, the same cluster-level splits, the same labelled subset,
the same training budget and the same cluster-weighted metrics.

## Component-matched baselines

`scripts/04_train_cats.py --method {sup,mt,fixmatch}` — the three component-matched
baselines. They use the same backbone with a plain classification head, which isolates
the contribution of the causal module.

## Literature baselines

The remaining 14 are implemented in this folder, one module per method, and run through
one harness:

```bash
python scripts/07_train_baseline.py --config configs/data.yaml --method habit --dataset PCOSGen --fold 0 --seed 0
python scripts/make_baseline_jobs.py habit,hdpan,mcssal,ssmt,promptmatch,camil,capc,caima,stcem,bankcausal,diffaug,diffmicv2,cystnet,attrguide runs/jobs_baselines.txt
```

`base.py` defines the shared interface (`Method`) and encoder; the harness supplies the
splits, labelled subset, augmentations, iteration budget, validation-based model
selection and the cluster-weighted evaluation, and writes results in the same format as
`scripts/04_train_cats.py`, so `scripts/06_aggregate.py` treats all 18 methods alike.
Method-specific options can be set with `--opt key=value`. `ref_sup.py` (`--method refsup`)
is a check of the harness that should reproduce the supervised baseline; it is not one of
the compared methods.

`specs/` documents each of the following: the architecture, the loss, the
hyperparameters used, and **every deviation from the original paper** forced by the
shared protocol.

| Method | Family | `--method` | Code | Spec |
|---|---|---|---|---|
| HABIT | semi-supervised | `habit` | `habit.py` | `specs/HABIT_verification.md` |
| HD-PAN | semi-supervised | `hdpan` | `hdpan.py` | `specs/HDPAN.md` |
| MCSSAL | semi-supervised | `mcssal` | `mcssal.py` | `specs/MCSSAL_verification.md` |
| SSMT | semi-supervised | `ssmt` | `ssmt.py` | `specs/SSMT.md` |
| PromptMatch | semi-supervised | `promptmatch` | `promptmatch.py` | `specs/PromptMatch_verification.md` |
| CaMIL | causal | `camil` | `camil.py` | `specs/CaMIL.md` |
| CaPC | causal | `capc` | `capc.py` | `specs/CaPC_verification.md` |
| CaIMA | causal | `caima` | `caima.py` | `specs/CaIMA_verification.md` |
| ST-CEM | causal | `stcem` | `stcem.py` | `specs/STCEM_verification.md` |
| BankCausal | causal | `bankcausal` | `bankcausal.py` | `specs/BankCausal_verification.md` |
| DiffAug | diffusion | `diffaug` | `diffaug.py` | `specs/DiffAug.md` |
| DiffMIC-v2 | diffusion | `diffmicv2` | `diffmicv2.py` | `specs/DiffMICv2_verification.md` |
| CystNet | ultrasound-specific | `cystnet` | `cystnet.py` | `specs/CystNet.md` |
| AttrGuide | ultrasound-specific | `attrguide` | `attrguide.py` | `specs/AttrGuide.md` |

For the eight verified methods, `specs/<Method>.md` is the first implementation note and
`specs/<Method>_verification.md` records the item-by-item check and the changes it led to.

Eight of these (CaPC, CaIMA, HABIT, MCSSAL, ST-CEM, DiffMIC-v2, PromptMatch,
BankCausal) were additionally verified item by item against the original paper and,
where available, the official code.

The attribute table used by AttrGuide (`attrguide_attributes.json`) was drafted by the
authors and was **not** reviewed by a clinician; this is stated in the paper.

Three baselines load weights beyond the shared ImageNet ResNet-101: PromptMatch (an
ImageNet-22k Swin-B via `timm`), DiffMIC-v2 (ImageNet ResNet-18 guidance networks) and
AttrGuide (CLIP ViT-B/32 text embeddings of the attribute phrases via `open_clip`). They
are downloaded on first use.

## Run records

`../results/all_runs.csv` contains every run of every method — 929 rows, one per
(method, tag, dataset, fold, seed, protocol) — with in-domain and external metrics,
perturbation results and probe AUCs. The tables and figures of the paper are computed
from this file.
