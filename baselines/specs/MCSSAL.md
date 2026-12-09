# MCSSAL: implementation spec

> **Superseded (2026-11-21):** the full paper has been read; see `MCSSAL_verification.md` for the verified, item-by-item specification. The INFERRED sections below are kept for the record only.

Mingjian Xie, Yiqun Geng, Weifeng Zhang, S. Li (indexed as "Shan Cang Li" by OpenAlex and "Shan-Shan Li" by Semantic Scholar), Yuejiao Dong, Yongjun Wu, Hongzhong Tang, Liangli Hong. "Multi-resolution consistency semi-supervised active learning framework for histopathology image classification." Expert Systems with Applications 259:125266, January 2025. DOI 10.1016/j.eswa.2024.125266 (ScienceDirect PII S095741742402133X).

## 0. Sources and verification status (read this first)

| Source | Status |
|---|---|
| Full text | **NOT obtained.** The paper is closed access (OpenAlex/Semantic Scholar: `CLOSED`, no repository copy, no arXiv/SSRN/Research Square preprint found). ScienceDirect returns HTTP 403 to automated fetches, and the Elsevier API needs an institutional key that I did not use. |
| Abstract | Only partially, via search-engine snippets of the ScienceDirect abstract page (https://www.sciencedirect.com/science/article/abs/pii/S095741742402133X). Verified statements are listed in §1. |
| Follow-up by the same first author (BMC Medical Imaging 2026, "A dual-consistency semi-supervised learning method for histopathology image segmentation", PMC13134167, read via Europe PMC) | Describes MCSSAL only in one sentence: "images at different resolutions are encouraged to generate similar predictions". It gives no further details. |
| Official code | **None found** (GitHub searches on the title, acronym and author names). |

**Bottom line:** only the abstract-level design is verified. **Everything quantitative (resolutions, loss weights, thresholds, optimizer, AL rounds/budget, score fusion) is INFERRED.** The INFERRED choices follow FixMatch (the paper's weak/strong wording is FixMatch's) and BoostMIS (Zhang et al., CVPR 2022, the closest published SSL+AL template that uses consistency-based selection). **Recommended next step:** obtain the PDF through an institutional login (ESWA) and replace the INFERRED parts. This baseline carries the highest fidelity risk of the four.

## 1. Verified design (from the abstract)

1. An SSL component with **two consistency regularizations**:
   - (C1) consistency **between a weakly perturbed image and strongly perturbed images at multiple resolutions**;
   - (C2) consistency **among the strongly perturbed images at various resolutions**.
2. A **multi-resolution inconsistency measure**: "the difference between model predictions on an image patch with two different resolutions".
3. An **active learning (AL) strategy** that selects **hard-to-learn** samples for manual labeling by **combining multi-resolution inconsistency and uncertainty**. The selection is "coherent with the training objective of SSL".
4. The AL selections enlarge the labeled set and improve the SSL model. This implies alternating SSL training and AL query rounds.
5. Domain: histopathology patch classification. "Resolution" refers to the **same image patch at different resolutions**. That can be produced by resampling the patch itself; WSI pyramid access is not required by the abstract's wording.

## 2. Architecture (INFERRED)

A single classifier f (backbone + GAP + linear head). Fully-convolutional + GAP backbones accept any input size, so one network handles every resolution. No extra modules. Backbone in the paper: unknown (INFERRED: an ImageNet-pretrained ResNet, which is typical for ESWA histopathology work).

## 3. Losses (INFERRED, constructed to match §1 exactly)

Resolution set ℛ = {r_1 = 1.0, r_2 = 0.75, r_3 = 0.5} (scale factors on the input side length). R_r(·) = bilinear (antialiased) resize of the image to r·S. With a GAP network, the downsized image is fed directly; no upsampling back.

For an unlabeled u: p_w = f(weak(u)) at full resolution (stop-grad). Pseudo-label ŷ = argmax p_w, mask m = 1[max p_w ≥ τ] with **τ = 0.95**. For each r ∈ ℛ, draw an *independent* strong augmentation and resize: p_s^r = f(R_r(strong_r(u))).

- **Supervised:** L_x = CE(f(weak(x_l)), y). Optionally also average CE over the resolutions ℛ of the labeled image. INFERRED: no; keep the labeled loss single-resolution as in FixMatch.
- **(C1) weak → multi-resolution strong** (FixMatch-style):
$$\mathcal L_{c1}=\frac{1}{|\mathcal R|}\sum_{r\in\mathcal R}\frac{1}{B_u}\sum_{u} m\cdot \mathrm{CE}(p_s^{r},\hat y)$$
- **(C2) cross-resolution strong–strong consistency.** Symmetric, every pair, all samples (no mask), MSE on probabilities (INFERRED; mean-teacher style; KL is an equally plausible alternative):
$$\mathcal L_{c2}=\frac{2}{|\mathcal R|(|\mathcal R|-1)}\sum_{r<r'}\frac{1}{B_u}\sum_u\big\|p_s^{r}-p_s^{r'}\big\|_2^2$$
  Both sides carry gradients. INFERRED alternative: stop-grad on the highest-resolution side.
- **Total:** L = L_x + λ_1 L_c1 + λ_2 L_c2 with **λ_1 = 1** and **λ_2 = 1**. λ_2 is ramped up over the first 10% of iterations with a sigmoid ramp (INFERRED).

## 4. Active-learning score (INFERRED, matching §1.2–1.3)

For every image u in the unlabeled pool, with the model in eval mode and no augmentation:
- **Multi-resolution inconsistency:** I(u) = ½(‖p^{1.0} − p^{0.5}‖_1), the total-variation distance between full and lowest resolution ("two different resolutions"). INFERRED alternative: symmetric KL.
- **Uncertainty:** H(u) = entropy of p̄ = mean_r p^r, normalised by log C.
- **Hardness:** s(u) = Î(u) + Ĥ(u), where ^ denotes min–max normalisation over the pool (INFERRED equal-weight sum).
- **Query:** the top-b pool images by s(u). An oracle labels them (in our setting, reveal the hidden ground truth), and they move from U to L.
- "Coherent with the SSL objective": I(u) is exactly the quantity C2 minimises, and H(u) is what the τ-threshold of C1 filters on. So the score targets the samples SSL cannot fix by itself.

## 5. Training procedure (INFERRED)

Alternating loop, BoostMIS-style:
```
L ← initial random labeled set; U ← remaining pool
for round t = 0..T:
    train SSL (L, U) for N_t iterations   # warm-start from the previous round (INFERRED)
    if t < T: score U, query b images, L ← L ∪ Q, U ← U \ Q
final model = model after the last training stage
```
FixMatch defaults (INFERRED): SGD-nesterov, momentum 0.9, lr 0.03, cosine decay, wd 5e-4. Labeled batch B and unlabeled 7B in the FixMatch default; we use our own batches (see §7). Weak = flip + crop. Strong = RandAugment + Cutout.

## 6. Inference

A single forward pass at **full resolution** (r = 1.0): softmax → argmax, P(PCOM+) for AUC. INFERRED alternative, not recommended for fairness: average over ℛ (test-time multi-resolution ensembling). Do not use it unless the paper is confirmed to do so.

## 7. Adaptation to our setting

### 7.1 Multi-resolution input (no WSIs)

We have no WSI pyramid, but none is needed (§1.5). Use **in-image resampling of the 256×256 ultrasound frame**: ℛ = {256, 192, 128} px, fed directly to the frozen ResNet-101 (GAP gives 8×8 / 6×6 / 4×4 maps at layer4). Antialias when downsampling. Ultrasound PCOM cues (follicle count/size, ovarian stroma) survive 128 px, but not much lower. **Do not go below 128 px.** This is the closest faithful analogue of "the same patch at two resolutions". Disclose it as such.

### 7.2 Backbone, batches, budget

Frozen ResNet-101 + trainable `Conv1x1(2048→512)+BN+ReLU` + GAP + linear head. **Labeled 16 / unlabeled 32** per iteration. Each unlabeled image costs 1 weak + 3 strong forward passes (body under `no_grad`, so the cost is small). **Total 3,000 iterations across all AL rounds** (fair iteration budget).

### 7.3 Active learning under our fixed 20% labeled budget: options and recommendation

The conflict: our protocol fixes *which* 20% of training images are labeled (cluster-level stratified split, `split_for_fold`), whereas AL chooses part of the labeled set itself.

- **Option A: budget-matched AL (recommended primary; faithful to the method).**
  - Final labeled count = the same number of training images as the fixed 20% split (|L_final| = |labeled split|).
  - **Initial labeled set L_0 = a random cluster-stratified 10% of the training pool**, drawn as a **nested subset of our fixed 20% split** (`_group_subset(labeled_split, 0.5, seed)`). It thus shares the same labeled images as the other methods' first half.
  - **T = 2 query rounds of b ≈ 5% of the training pool each.** b is counted in images: query whole clusters ranked by the cluster's mean s(u), until the image budget is met. The query pool = all training images not in L, i.e. the unlabeled split **plus** the not-yet-revealed half of the fixed labeled split.
  - **Iteration split: 1,000 + 1,000 + 1,000** (warm start, LR schedule continuous across rounds).
  - Labels for queried images come from our ground-truth table (simulated oracle). **Never query val, test or external images.**
  - **Query at the cluster level** (near-duplicate clusters from the pHash audit). This prevents AL from "buying" duplicates of already-labeled scans, and it matches how our fixed split was built.
  - Disclose: MCSSAL's labeled set differs from the other methods' fixed split by design (≤ 50% overlap). The label *budget* is identical.
- **Option B: SSL-only, split-matched (recommended secondary / ablation).**
  - Use the fixed 20% split, no AL, 3,000 iterations of the MCSSAL SSL losses (C1 + C2).
  - This isolates the multi-resolution SSL part under exactly the same labels as every other baseline, so it is the strict apples-to-apples row.
- **Option C (not recommended):** run AL only *within* the fixed 20% split, i.e. start from 10% and query from the other 10%. This preserves the split but makes AL nearly vacuous: it can only reorder labels that will all be revealed anyway, so it is not a faithful test of the method.

**Recommendation:** report **Option A as "MCSSAL"** and **Option B as "MCSSAL (SSL only, fixed split)"**, both with the cluster-weighted primary metrics. Pre-register this before running. If only one row fits the table, use Option A and footnote that its labeled set is AL-selected under the same budget.

### 7.4 Other details

- τ = 0.95, λ_1 = λ_2 = 1. Do not tune them (fairness with the other untuned baselines).
- Optimizer: if the paper's optimizer cannot be confirmed, use the **same optimizer as our FixMatch baseline** (AdamW 3e-4 in `scripts/04_train_cats.py`). MCSSAL's SSL core is FixMatch-derived, and matching the FixMatch row isolates the MCSSAL additions. Record it as INFERRED.
- Weak/strong transforms: our shared `make_transforms` (weak = flip + reflect-pad crop; strong = + RandAugment 2/10). Resize to r·256 **after** the strong augmentation.
- Model selection: our standard val (cluster-weighted balanced accuracy), evaluated only after the final round (round-wise selection could leak val into the AL choices; do not use val in the AL score).

## 8. Pitfalls / ambiguities

- **All numerical settings are unverified.** The order of the two consistency terms, mask usage in C2, the choice of the "two resolutions" for the inconsistency score, and the score fusion rule are all INFERRED.
- "Multi-resolution" in histopathology papers sometimes means **different magnifications from the WSI pyramid**, i.e. a wider field of view at lower magnification. The abstract's wording ("an image patch with two different resolutions") supports same-field resampling. If the full text shows a pyramid/field-of-view change, the ultrasound analogue would be **centre-crop-and-resize (zoom) vs full frame** instead of pure downsampling. Swap §7.1 accordingly.
- AL changes the labeled set, so the image-level and cluster-weighted class balance of L may differ from the fixed split. Report the final labeled class counts.
- Per-round retraining from scratch (another plausible reading) would triple compute at a fixed 3,000-iteration total only if the iterations were split. Warm start is the iteration-fair choice.
- With ~1,000–1,500 training images, scoring the whole pool once per round is trivial compute.
