# HABIT: verification against the full paper

> **Status (release):** every full run of this method was repeated with the implementation verified below, after this check. The results in the paper and in `results/all_runs.csv` come from those repeated runs, i.e. from the code in this repository. Statements below about earlier code and interim numbers describe the state before the check.

Paper: Yang, Chen, Yuan, "Hierarchical Bias Mitigation for Semi-Supervised Medical Image Classification", IEEE TMI 42(8):2200–2210, 2023 (journal page p = PDF page + 2199).
Code checked: `baselines/habit.py` before (backup of the pre-verification version: the "our code did" column) and after this revision (2026-11-21).

Status: **MATCH** = the old code already followed the paper; **FIXED** = changed to follow the paper; **DEVIATION-KEPT** = differs from the paper, with the reason given.

## 1. Framework and losses

| # | Component | Paper says (eq. / page) | Our code did | Status |
|---|---|---|---|---|
| 1 | Pipeline | Weak view → prediction → threshold → one-hot pseudo-label q; student trained on its strong view; momentum teacher by EMA (Sec. III, p.2202–2203, Fig. 2) | Same | MATCH |
| 2 | Who generates pseudo-labels | Momentum teacher: "existing works regard the momentum models as the teacher networks to generate pseudo labels" (p.2200); CMH teacher "generate[s] more reliable pseudo labels" (p.2205); Fig. 2 has the teacher on top. Sec. III's first paragraph writes p_w = g_s(f_s(u, A_w)), which conflicts with this. | Teacher when CMH is on | MATCH (the paper is internally inconsistent; we follow Fig. 2 / p.2205) |
| 3 | Total loss | L = L_s + λ L_con (Eq. 10, p.2205), λ = 1.0 (p.2206; Table V) | L_x + λ_u L_u + λ_RFC (L_rec + L_comp), with an invented hinge-KL L_rec | FIXED: L_rec removed; RFC features now enter L_con (row 14) |
| 4 | L_con | (1/μB) Σ 1[max q ≥ τ] H(q̂, g_s(f_s(u, A_s))), hard pseudo-labels (Eq. 10) | Masked mean over the unlabeled batch | MATCH (normalisation by μB = U) |
| 5 | Threshold | τ = 0.95 (p.2206; Fig. 8, Sec. V-B) | 0.95 | MATCH |
| 6 | Distribution alignment | Not part of the method (Eq. 10 has none; ReMixMatch-style calibration is cited as an alternative, p.2202) | ON (from the TEAR predecessor code) | FIXED: off by default (`--opt da=1` re-enables it) |
| 7 | Branch outputs / inference | "outputs of two branches are projected by the classifier" (p.2205); inference uses only the momentum teacher and "ensembles the outputs from both CNN and permutator branches" (p.2205) | Teacher; mean of the two logits | FIXED (minor): mean of the two softmax outputs. The teacher is still used at inference (MATCH). |
| 8 | Per-branch supervision | Not stated. Table II reports the permutator branch on its own, so each branch has its own classifier. | CE per branch, averaged | MATCH (interpretation) |

## 2. MRNet (Sec. III-A, p.2203–2204, Fig. 3)

| # | Component | Paper says | Our code did | Status |
|---|---|---|---|---|
| 9 | CNN branch | DenseNet-121, four blocks (p.2203, p.2206) | Frozen ResNet-101 layer1–4 + 1×1 reduction | DEVIATION-KEPT: shared protocol (frozen ImageNet ResNet-101). Its four stages play the role of the four CNN blocks. |
| 10 | Permutator branch | Image split into 16×16 patches, linear projection to C-dim tokens, stack of MLP layers; backbone = MLP-Mixer (p.2203, p.2206) | Vision-Permutator blocks on frozen layer3 features | FIXED: trainable MLP-Mixer from pixels (16×16 patch projection → 256 tokens, C = 256, 2 Mixer layers per MR-block, 8 in total). This branch is trainable from scratch in the paper too, so it sits next to the frozen CNN as "trainable layers the method defines". C and depth are not given; the paper says channels were tuned for parameter parity (p.2206). |
| 11 | CNN-guided reconciliation | W_M = Reshape(f_m(z_c)); R_M = GELU(LN(f_RM(z_m, W_M))); z_m ← R_M + z_m (Eq. 1–2) | Zero-init 1×1 conv + BN exchange at the 8×8 level only | FIXED: implemented in every MR-block. f_m pools z_c to the 16×16 token grid, then a Linear layer; f_RM = Linear on [z_m, W_M]. |
| 12 | Permutator-guided reconciliation | W_C = Reshape(f_c(z_m^{i+1})); R_C = Conv(BN(f_RC(z_c, W_C))); z_c ← R_C + z_c (Eq. 3) | Same as row 11 | FIXED: implemented in every block. f_c = Linear, with tokens resized to the CNN map; f_RC = 1×1 conv on [z_c, W_C]; BN; Conv = 1×1, zero-initialised so the pretrained features are untouched at t = 0 (init not in the paper). z_c is passed to the next **frozen** stage, so gradients flow through the frozen layers. |
| 13 | Input size | 128×128 (p.2206) | 256 | DEVIATION-KEPT: protocol |

## 3. RFC (Sec. III-B, p.2204–2205)

| # | Component | Paper says | Our code did | Status |
|---|---|---|---|---|
| 14 | Distribution recalibration | Tukey ladder of powers on the features; per-class μ, Σ of weak features (Eq. 4) and of strong features; μ̂_s = (1−η1)μ_s + η1 ω_k μ_w, Σ̂_s = (1−η2)Σ_s + η2 ω_k Σ_w, η1 = 2[1−sigmoid(‖μ_s−μ_w‖₂)], η2 = 2[1−sigmoid(‖Σ_s−Σ_w‖²)] (Eq. 5) | Hinge on the KL between batch class marginals (invented) | FIXED: Eq. 4–5 implemented per branch on the pooled pre-classifier features. Interpretations: Tukey λ = 0.5 (the default of the cited method; signed power for signed Mixer features) with the inverse transform applied to the samples; ω_k = **mean** of max(q) over class-k samples (Eq. 5 writes a sum, which would scale μ by N_k); statistics from a FIFO memory of the last 256 samples per class (a batch of 32 cannot estimate a 512-d covariance); class = teacher pseudo-label over all unlabeled samples (D_k = "unlabeled samples belonging to category k"). |
| 15 | Feature compensation | N̂_k = max_j N_j − N_k (N = selected pseudo-labels per class) features sampled from N(μ̂_s, Σ̂_s) (Eq. 6) and used as training samples for the classifier inside L_con (p.2205, Sec. III-D) | Gaussian from EMA diagonal statistics of mixed labeled and unlabeled features; separate CE with λ_RFC = 1 | FIXED: full-covariance sampling from Eq. 5 (exact, via the centred memory matrices); added to the L_con sum with the pseudo-class as target; normalised by μB. Starts once each class memory holds ≥ 16 samples. |

## 4. CMH (Sec. III-C, p.2205)

| # | Component | Paper says | Our code did | Status |
|---|---|---|---|---|
| 16 | Feature-guided heredity | Block-wise m_b = m_b · σ((1/C_b) Σ_i √(‖γ^w_bi − γ^s_bi‖² + ‖β^w_bi − β^s_bi‖²)) using the final BN of block b (Eq. 7) | Single m_t = 1 − (1−m0)·(argmax agreement rate) | FIXED: block-wise, using the BN inside each block's R_C (the only trainable BN in each CNN block). "Weak path" vs "strong path" BN read as student vs teacher (p.2201: "consistency between student and teacher networks"), the only computable reading with one BN set per network. |
| 17 | Prediction-guided heredity | m̂_b = m_b · σ((1/μB) Σ 1[max q_w ≥ τ] H(q̂_w, q̂_s)) (Eq. 8) | (see row 16) | FIXED: implemented with the teacher's weak probabilities and the student's strong ensemble; factor = 1 when no sample passes τ |
| 18 | σ "normalization function" | Not defined | n/a | Interpretation: σ(x) = min(1, x / running mean of x). Momentum shrinks when the discrepancy is below its running level, i.e. reliable labels give a smaller momentum (p.2205), and it never exceeds m0. |
| 19 | Teacher update | θ_b ← m̂_b θ_b + (1−m̂_b) θ_b(student) (Eq. 9) | Global EMA | FIXED: per block. Parameters outside the blocks (patch embedding, reduction, heads) use m0 · (Eq. 8 factor); BN buffers are copied. |
| 20 | Base momentum m0 | Not given | 0.999 (TEAR) | MATCH with the authors' code; paper silent |
| 21 | EMA warm-up | Not mentioned | m ← min(m, 1 − 1/(t+1)) | DEVIATION-KEPT: so the teacher, which is also the pseudo-labeller, is usable within the 3,000-iteration budget |

## 5. Optimisation and data (Sec. IV-A.4, p.2206)

| # | Component | Paper says | Our code did | Status |
|---|---|---|---|---|
| 22 | Optimizer | SGD, lr 1e-3, momentum 0.9, wd 5e-4, except the permutator branch (no wd) | SGD-nesterov 1e-3/0.9; wd 5e-4 on all non-BN/LN/bias weights | FIXED: wd on every CNN-branch parameter (incl. BN/bias, R_C, f_c, reduction, CNN head); 0 on the permutator branch (patch embedding, Mixer layers, f_m, f_RM, LN, Mixer head). Nesterov kept from the authors' code (paper silent). |
| 23 | LR schedule | Not given | cos(7πt/16T), no warm-up (TEAR) | MATCH with the authors' code; paper silent |
| 24 | Grad clipping | Not given | Value clip 1.0 (TEAR) | MATCH with the authors' code; paper silent (the harness's norm clip at 5 also applies to every method) |
| 25 | Batch / μ / length | Batch 128, μ = 3 (Table IV), 200 epochs | Labeled 16 / unlabeled 32, 3,000 iterations | DEVIATION-KEPT: shared protocol |
| 26 | Weak aug | Resize, random rotation ±10°, translation 0.1 (p.2206) | Shared flip + reflect-pad crop **plus** rotation/translation | FIXED: rotation ±10° + translation 0.1 only |
| 27 | Strong aug | RandAugment (p.2206); the official repo loader adds pad-crop, flip and Cutout 16 px @128 | Shared strong (flip, 32-px pad crop, RA 2/10) + Cutout 32 | FIXED (minor): pad 8 px (= 4 @128) reflect crop + flip + RandAugment(2,10) + Cutout 32 px (= 16 @128) |
| 28 | Strong views | One strong view per sample (Eq. 10) | Two independent strong views, one per branch (TEAR `diff_aug`) | FIXED: one shared strong view |
| 29 | Model selection | Validation set (10% split) | Harness validation selection on the teacher | MATCH in spirit (protocol) |

## 6. Remaining deviations (to declare)

Frozen ResNet-101 as the CNN branch, with reconciliation modules between its frozen stages (row 9); 256-px inputs; 3,000 iterations, batch 16/32 (μ = 2); EMA warm-up; and the interpretations in rows 2, 14, 16, 18 (σ, ω, Tukey λ, feature memory), which the paper leaves unspecified.

## 7. Materiality

**Material.** The old code differed in RFC (invented loss), CMH (invented rule), MRNet (exchange at one level only, a Permutator instead of a Mixer on frozen features), DA (not in the paper) and the weak augmentation. **Any HABIT results produced with the old code must be rerun.** (When this was written, no HABIT run existed under `caustd_runs_x0`.)

## 8. Smoke test (PCOSGen fold 0, 300 iterations, eval every 50)

loss 0.28 → 0.16 → 0.10 → 0.23 → 0.09 → 0.18 (L_s 0.28 → 0.13; L_con becomes active at ~it 200 once teacher confidence crosses τ; RFC η1 ≈ 0.5, η2 ≈ 0.2, 6–10 compensated features per batch). val_bacc 0.56 → 0.80 → 0.79 → 0.80 → 0.83 → 0.83 (best 0.832 @ 250). ~1.4 min / 300 iterations.
