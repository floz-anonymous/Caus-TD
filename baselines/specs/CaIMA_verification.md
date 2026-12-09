# CaIMA: verification of the re-implementation against the full paper

> **Status (release):** every full run of this method was repeated with the implementation verified below, after this check. The results in the paper and in `results/all_runs.csv` come from those repeated runs, i.e. from the code in this repository. Statements below about earlier code and interim numbers describe the state before the check.

Paper: Huang, Wang, Liao, Liu, "Multi-attentional causal intervention networks for medical image diagnosis", Knowledge-Based Systems 299 (2024) 111993. Page numbers are journal pages.

Code before verification: `baselines/caima.py` as of 2026-11-21 (CAL/WS-DAN reconstruction from the abstract, spec `CaIMA.md`). Code after: current `baselines/caima.py`.

**Summary.** The overall design was right: multi-head attention, BAP, a U(0,2) counterfactual attention and the CE on Y_effect. These match CAL, which CaIMA cites as ref. [19]. Several CaIMA-specific choices were wrong:
- **M** was 32; the paper uses 4 for its binary dataset.
- **Training augmentation**: the old code used CAL crop+drop on top of random flip/crop. The paper uses attention **drop only**, with ς = 0.5, and explicitly **no** random augmentation.
- **Causal-effect loss**: the old code applied it to the augmented images too. The paper applies it to the originals only.
- **Loss weights**: the old code used CAL's 1/3, 1, 2/3 plus a centre loss. The paper uses L_S + 0.5 L_C + L_N.
- **Non-overlap loss**: the old code used an invented cosine-overlap form. The paper gives a margin-based per-attention centre loss (Eq. 4).
- **Test-time refinement**: the old code averaged original + crop. The paper's CRM averages original + crop + drop.

All of these are now fixed. **The 36 full CaIMA runs made before this check used the old recipe and had to be redone.**

Status legend: MATCH / FIXED / DEVIATION-KEPT (with reason) / UNSPECIFIED (paper gives no value; our choice stated).

| # | Component | Paper says (eq./page) | Old code | Status / now |
|---|---|---|---|---|
| 1 | Backbone | Standard ResNet-101 (or Inception v3), pre-trained, apparently fine-tuned (Sec. 3.1, p. 4; Sec. 4.1.3, p. 7) | Frozen ResNet-101 body + 1x1 reduction to 512 | **DEVIATION-KEPT**: shared protocol. Same ResNet-101 family; the body is frozen. |
| 2 | Attention module | 1x1 conv + BN + ReLU → M maps (Sec. 3.2, p. 4) | Same (BN eps 1e-3) | **MATCH** |
| 3 | Number of heads M | Searched over {1..8}; 5 Kvasir, 4 ISIC2018, 4 COVID-19 (Sec. 4.1.3, p. 7; Fig. 6) | 32 (CAL FGVC value) | **FIXED**: M = 4 (binary CT dataset setting) |
| 4 | BAP | S_m = (1/HW) Σ F_hw A_m,hw (Eq. 1, p. 4) | Same + signed-sqrt + L2 norm, ×100 before a bias-free FC | **MATCH** for Eq. 1. **DEVIATION-KEPT** for the normalisation: the paper is silent. We kept CAL's (ref. [19]) normalisation because Eq. 4's absolute margins (0.05 / 0.2) need a fixed feature scale. |
| 5 | Classifier C | Classifier on S (Eq. 6) | Linear(M·C → 2, no bias) on 100·S | **MATCH** (form unspecified; CAL form) |
| 6 | Training augmentation (ADDA) | Choose one map A_k at random, normalise, D_k = 0 where A#_k > ς, X_a = X ⊙ D_k; ς = 0.5 (Eq. 2, p. 4; Sec. 4.1.3) | CAL: 2 maps sampled ∝ sqrt(mass); crop (θ ~ U(.4,.6)) **and** drop (θ ~ U(.2,.5)) | **FIXED**: drop only. k is uniform per image; A# = A_k / max(A_k), upsampled bilinearly; ς = 0.5. |
| 7 | Random augmentation | ADDA is used "instead of the random image augmentation methods (e.g., rotation, cropping, flipping)" (Sec. 3.3, p. 4) | Harness weak flip + crop | **FIXED**: `labeled_dataset()` returns the un-augmented labeled set |
| 8 | Counterfactual attention | A* ~ U(0, 2) i.i.d. per position (Eq. 6, p. 6; best mode in Table 5, p. 10) | Same | **MATCH** |
| 9 | Causal effect | Y_effect = E[Y(A) − Y(A*)] (Eq. 7); one sample per step | logits − logits_cf | **MATCH** |
| 10 | Causal-effect loss | L_C = CE(Y, Y_effect) (Eq. 8); the augmented image does **not** go through the intervention module (Fig. 2 caption, p. 3) | CE over raw + crop + drop | **FIXED**: originals only |
| 11 | Classification loss | L_S = CE(Y, Y′) + CE(Y, Y′_a) (Eq. 10, p. 6) | (1/3) CE raw + (2/3) CE aug | **FIXED** |
| 12 | Non-overlap loss | L_N = Σ_b Σ_m max(‖S_m − c_m‖₂ − m_intra, 0) + Σ_{i≠j} max(m_inter − ‖c_i − c_j‖₂, 0); m_intra = 0.05, m_inter = 0.2 (Eq. 4, p. 5; Sec. 4.1.3) | Mean pairwise cosine overlap of the maps (invented), plus CAL class-centre loss | **FIXED**: Eq. 4 literally (sum over batch and heads). Centres are per attention head (M × C). The CAL class-centre loss is removed. |
| 13 | Centre update | c ← c − κ(c − mean_b F_b), κ = 0.05, every round (Eq. 5, p. 5; Sec. 4.1.3) | Class centres, β = 0.05 | **FIXED**: per-head centres, κ = 0.05, every step, initialised to the first batch mean. **DEVIATION-KEPT (interpretation)**: an EMA centre has no gradient of its own. The step's updated centre is kept differentiable in the current batch features so that the inter-centre term carries gradient. In the smoke test this term barely moved (≈1.3-1.4 of a maximum of 2.4) because its gradient is scaled by κ; we report that and did not change it. |
| 14 | Loss weights | L = ω1 L_S + ω2 L_C + ω3 L_N, "ω1 = ω3 = 1 and ω1 = 0.5" (Eq. 9, p. 6) | 1/3, 1, 2/3, 1 (CAL) + λ_no = 1 | **FIXED**: ω1 = ω3 = 1, ω2 = 0.5 (the paper's duplicated "ω1" can only be ω2) |
| 15 | Inference (CRM) | Final prediction = weighted average of original-image prediction and the augmented (attention-cropped: X ⊙ C_k, crop, upsample, C_k = A#_k > ϑ; attention-dropped: Eq. 2) predictions (Sec. 3.3, Eq. 3, Fig. 3, p. 4-5) | (original + CAL crop with padding) / 2 | **FIXED**: (original + crop + drop) / 3; crop = mask-multiplied, bounding box, bilinear upsample, no padding. **UNSPECIFIED**: weights (equal), A_k at test (mean of the M maps, deterministic), ϑ (0.1, CAL). |
| 16 | Optimiser | lr 1e-3 (Sec. 4.1.3); type not stated | SGD m 0.9, wd 1e-5, lr 1e-3 | **MATCH** for lr. Type and wd **UNSPECIFIED**: kept CAL's SGD. |
| 17 | LR schedule / epochs | Not stated; 40 epochs for COVID-19 (20-70 per dataset) (Sec. 4.1.3) | 0.9^(80·it/iters) (CAL 160 epochs) | **FIXED (mapping)**: CAL decay 0.9^(epoch/2) over the paper's 40 binary-dataset epochs → 0.9^(20·it/iters) (final factor 0.12) |
| 18 | Batch size | 32 (Sec. 4.1.3) | 16 | **DEVIATION-KEPT**: shared protocol |
| 19 | Input size | 224x224 (Sec. 4.1.3, p. 8) | 256x256 | **DEVIATION-KEPT**: shared protocol |
| 20 | Iterations | 20-70 epochs | 3,000 | **DEVIATION-KEPT**: shared protocol |
| 21 | Training data / selection | Fully supervised, 80/20 split | Labeled split, validation selection | **MATCH** / **DEVIATION-KEPT** (protocol) |

Optional knobs (`--opt`): `heads, w1, w2, w3, m_intra, m_inter, kappa, sigma, theta, lr`. Defaults = values above. Do not tune them on test data.

Materiality: high. M, augmentation, three loss terms and the test-time prediction all changed. The interim CaIMA numbers (e.g., PCOSGen→OvUS 60.6 bacc / 68.1 AUC, best in that column) come from the old recipe. All CaIMA runs must be re-run before they are reported.
