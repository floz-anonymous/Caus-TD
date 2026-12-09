# MCSSAL: verification against the full paper

> **Status (release):** every full run of this method was repeated with the implementation verified below, after this check. The results in the paper and in `results/all_runs.csv` come from those repeated runs, i.e. from the code in this repository. Statements below about earlier code and interim numbers describe the state before the check.

Paper: Xie et al., "Multi-resolution consistency semi-supervised active learning framework for histopathology image classification", Expert Systems with Applications 259:125266, 2025 (page numbers = article pages 1–13 = PDF pages).
Code checked: `baselines/mcssal.py` before (pre-verification version: the "our code did" column) and after this revision (2026-11-21).

Status: **MATCH** = the old code already followed the paper; **FIXED** = changed to follow the paper; **DEVIATION-KEPT** = differs from the paper, with the reason given.

## 1. SSL part (MCSSL)

| # | Component | Paper says (eq. / page) | Our code did | Status |
|---|---|---|---|---|
| 1 | Base SSL algorithm | Built on FlexMatch (p.5, Sec. 3.3); implemented in the TorchSSL codebase (p.5–6) | FixMatch, fixed τ | FIXED: FlexMatch curriculum pseudo-labelling |
| 2 | Class-wise threshold | σ_t(c) = #unlabeled with max p_w ≥ τ and argmax = c (Eq. 3.3); β_t(c) = σ_t(c) / max_c σ_t (Eq. 3.4); T_t(c) = β_t(c)·τ (Eq. 3.5); "τ can be calculated from Eq. (3-5)" (p.5) | τ = 0.95 fixed | FIXED: per-sample learning status over the whole unlabeled pool, linear mapping exactly as Eq. 3.5. Added the TorchSSL FlexMatch threshold warm-up (denominator max(max σ, #unused)), without which Eq. 3.4 is 0/0 at t = 0. |
| 3 | Initial τ | 0.95 (p.6) | 0.95 | MATCH |
| 4 | Supervised loss | CE on the weak view of the labeled image (Eq. 3.1) | Same | MATCH |
| 5 | Resolutions | n = 3, size ratio 1 : 0.75 : 0.5, obtained by resizing the strongly perturbed images (p.5), same field of view | 256/192/128 px, antialiased in-image resize | MATCH |
| 6 | Strong views | "the strongly perturbed images are resized to get different-resolution images" (p.5, also p.10) | An independent strong augmentation per resolution | FIXED: one strong view per image, resized to the 3 resolutions |
| 7 | L_u | (1/B_u)(1/n) Σ_r Σ_u 1[max F(A_w u) ≥ T_t] H(F(A_w u), F(A_s u^r)) (Eq. 3.6), hard pseudo-label from the full-resolution weak view | Same form, but with the fixed τ | FIXED (threshold only, row 2) |
| 8 | L_ms | (1/B_u)(1/n) Σ_u Σ_a Σ_b ‖F(A_s u^a) − F(A_s u^b)‖² over all ordered pairs, no mask (Eq. 3.7) | Mean over the 3 unordered pairs of squared L2 | FIXED: exact Eq. 3.7 normalisation (= 2× the old value). The exponent vs subscript "2" on the norm is ambiguous in the PDF; squared L2 kept ("L2 regularization", p.5). |
| 9 | Loss weights | L = L_s + λ1 L_u + λ2 L_ms (Eq. 3.8); λ1 = 1 (p.6); λ2 best at 0.5 (HSUMC, Kather) or 0.4 (ACDC), "λ2 ≤ 0.5" (Sec. 4.6, p.10) | λ1 = 1; λ2 = 1 with a sigmoid ramp over 10% of iterations | FIXED: λ2 = 0.5, no ramp (none in the paper) |
| 10 | Backbone | ResNet-50, trained (p.6) | Frozen ResNet-101 + 1×1 reduction + linear head | DEVIATION-KEPT: shared protocol |
| 11 | Optimizer | SGD, momentum 0.9, wd 3e-4, lr 0.03, cosine decay (p.6) | AdamW 3e-4 + warm-up/cosine (harness default) | FIXED: SGD 0.03 / 0.9 / wd 3e-4, cos(7πt/16T) (TorchSSL's cosine), Nesterov and no wd on BN/bias as in TorchSSL |
| 12 | EMA | EMA of the weights, momentum 0.999 (p.6); TorchSSL evaluates the EMA model | None | FIXED: EMA (reduction + head; the body is frozen) used for evaluation and AL scoring. Warm-up min(0.999, 1 − 1/(t+1)) added (DEVIATION-KEPT, compressed schedule). |
| 13 | Weak perturbation | "such as horizontal flip, vertical flip" (p.4, p.10) | Shared weak: h-flip + reflect-pad crop | FIXED: h-flip + v-flip + reflect-pad crop (the crop is TorchSSL's weak transform) |
| 14 | Strong perturbation | "RandAugmentation in FlexMatch, which randomly selects transformations for each sample" (p.6) | Shared strong: RandAugment(2, 10) | FIXED: TorchSSL-style RandAugment (3 random ops, random magnitude) + Cutout (random size ≤ 0.5 side), then flips + crop |
| 15 | Batches | Labeled 16, unlabeled:labeled = 3:1 (p.6) | 16 / 32 | MATCH for labeled; DEVIATION-KEPT for unlabeled 32 (protocol) |
| 16 | Training length | 100 epochs (p.6) | 3,000 iterations | DEVIATION-KEPT: protocol |
| 17 | Inference | Single model (patch classifier) at full resolution | Student at full resolution | FIXED: EMA model at full resolution (row 12) |

## 2. Active-learning part (MIUAL, Sec. 3.4)

| # | Component | Paper says | Our code did | Status |
|---|---|---|---|---|
| 18 | Inconsistency | Inc(u) = Σ_a Σ_b KL(F(A_s u^a) ‖ F(A_s u^b)), over all resolution pairs of the strongly perturbed image (Eq. 3.9, p.5) | TV distance between clean 256 and 128 px predictions | FIXED |
| 19 | Uncertainty | Ent(u) = entropy of F(A_w(u)), the weak view (Eq. 3.10; the minus sign is missing in the print) | Normalised entropy of the mean multi-resolution prediction on the clean image | FIXED |
| 20 | Acquisition | Acq = Ent × Inc (Eq. 3.11, p.6) | minmax(I) + minmax(H) | FIXED |
| 21 | Selection unit | Top-K **samples** (p.6) | Whole near-duplicate clusters, greedy | FIXED: per-sample top-K. This is safe because every candidate lies inside our fixed labeled split, so all of them are revealed by the end anyway. |
| 22 | Schedule | Algorithm 1: alternate E SSL iterations and one query; 5 cycles; warm-started model (p.6) | 3 cycles (2 queries at 1,000/2,000) | FIXED: 5 cycles, 4 queries at 600/1,200/1,800/2,400 of 3,000 |
| 23 | Initial labeled set | 10% of the training set, "uniformly sampling from each class" for a balanced start (p.6) | Cluster-stratified 50% of the fixed split (proportional) | FIXED: class-balanced random 50% of the fixed split (≈ 10% of the training pool, as in the paper) |
| 24 | Query pool / budget | 5% of the unlabeled pool per cycle, from all unlabeled data | Restricted to the not-yet-revealed part of our fixed 20% split; equal shares, last query reveals the rest | DEVIATION-KEPT: required by the protocol (no labels outside the fixed split). AL therefore only orders the reveal of the fixed labels; disclose this. |
| 25 | Scoring model / views | Not stated beyond "the model"; Eq. 3.9/3.10 use the perturbed views | Student, clean image | Interpretation: EMA model (the evaluated model), one random weak + one random strong view per candidate |
| 26 | Validation in AL | n/a | Never used | MATCH (protocol) |

## 3. Remaining deviations (to declare)

Frozen ResNet-101 instead of a trained ResNet-50; ultrasound frames resampled in-image (no WSI pyramid); 3,000 iterations, unlabeled batch 32; EMA warm-up; AL restricted to the fixed 20% split, which reduces AL to choosing the reveal order; FlexMatch threshold warm-up (TorchSSL), whose necessity the paper does not discuss; squared-L2 reading of Eq. 3.7.

## 4. Materiality

**Material.** The old code was not FlexMatch, used the wrong optimizer and λ2, had no EMA, and used a different acquisition function (form, views and selection unit). **Any MCSSAL results produced with the old code must be rerun.** (When this was written, no MCSSAL run existed under `caustd_runs_x0`.)

## 5. Smoke test (PCOSGen fold 0, 300 iterations, eval every 50; queries at 60/120/180/240)

loss 0.277 → 0.103 → 0.140 → 0.037 → 0.055 → 0.020. Labeled set 180 → 225 → 270 → 314 → 359 (= the fixed split). FlexMatch thresholds: 0.95 for the dominant class, 0.71 → 0.89 for the other. val_bacc 0.81 → 0.76 → 0.83 → 0.83 → 0.84 → 0.82 (best 0.838 @ 250). ~0.9 min / 300 iterations.
