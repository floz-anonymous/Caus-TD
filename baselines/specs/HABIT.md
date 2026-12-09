# HABIT: implementation spec

> **Superseded (2026-11-21):** the full paper has been read; see `HABIT_verification.md` for the verified, item-by-item specification. The INFERRED sections below are kept for the record only.

Qiushi Yang, Zhen Chen, Yixuan Yuan. "Hierarchical Bias Mitigation for Semi-Supervised Medical Image Classification." IEEE TMI 42(8):2200–2210, 2023. DOI 10.1109/TMI.2023.3247440 (IEEE doc 10049601; PMID 37027665).

## 0. Sources and verification status (read this first)

| Source | Status |
|---|---|
| Full paper text | **NOT obtained.** The paper is closed access (OpenAlex: `oa_status = closed`, no repository copy). There is no arXiv version (arXiv API title search returned nothing). The IEEE Xplore full text is paywalled. |
| First author's PhD thesis (CityU 2024, "Towards Efficient Learning from Mono-Modal to Multi-Modal Data for Medical Image Diagnosis"; Part 2 = HABIT) | Listed at https://scholars.cityu.edu.hk/en/studentTheses/towards-efficient-learning-from-mono-modal-to-multi-modal-data-fo/ with PDF link `http://lbms03.cityu.edu.hk/theses/ftt/phd-ee-241075636.pdf`. That link leads to a **copyright click-through that forbids automated access**, so I did not bypass it. **A human can open it in a browser and would get the full method.** This is the single best next step to remove the INFERRED parts below. |
| Abstract | CityU Scholars record + GitHub README (read) |
| Official code: https://github.com/CUHK-AIM-Group/HABIT (moved from `CityU-AIM-Group/HABIT`, which now returns 404) | **Incomplete.** It contains only `models/conv_mlp.py` (DenseNet-121, ResMLP and gMLP backbones, each with a `fusion=True` mode returning per-stage side features), `models/densenet.py`, `dataset/*` (ISIC-2018 loader, RandAugment, transforms, label split files for 350/600/800/1200/2000 labels), `utils.py` (WarmupCosine LR, logging). **The training script `Train_HABIT.py` named in the README is absent**, and so are the imported `models/g_mlp.py` and any MRNet fusion/MIT, RFC or CMH code. |
| Predecessor code by the same author, which the README says HABIT's baseline is adapted from: TEAR, https://github.com/QiushiYang/TEAR, `Train_TEAR.py` (read in full) | Gives the FixMatch-style training loop HABIT builds on: optimizer, LR schedule, EMA, distribution alignment, thresholds, augmentation. It also has hooks named `--diff_aug` (a separate strong view `ims_u_strong_mlp` for an MLP path), `--dynamic_ema` and `--ema_step`, plus class-prototype/std statistics code. These look like early versions of HABIT's MRNet and CMH. |

**Bottom line:** the overall structure, the three modules' purposes, the backbone family, the base SSL loop and all base hyperparameters are verified (abstract + README + code). **The exact equations of MIT (mutual information transfer), RFC and CMH are NOT verified and are INFERRED below.** Each one is designed to do exactly what the abstract says, using the simplest construction consistent with the TEAR code hooks. If the thesis is obtained, replace §2.2–2.4 with the published equations.

## 1. Method summary (verified from the abstract/README)

HABIT is a pseudo-labeling (FixMatch-style) SSL framework. It identifies three "hierarchical biases" and adds one module for each:
1. **Perception bias (feature extraction) → MRNet (Mutual Reconciliation Network).** Two parallel paths, a **convolution path** and a **permutator-based (MLP) path**, joined by a **mutual information transfer (MIT) module** that exchanges features between the paths, "to reconcile spatial perception bias for better representations".
2. **Selection bias (pseudo-label selection) → RFC (Recalibrated Feature Compensation).** It "adaptively recalibrates the strong and weak augmented distributions to be a rational discrepancy" and "augments features for minority categories to achieve balanced training".
3. **Confirmation bias (momentum optimization) → CMH (Consistency-aware Momentum Heredity).** It "models the consistency among different sample augmentations into the network updating process", i.e. the momentum (EMA) update is modulated by augmentation consistency.

Evaluated on three SSL medical classification datasets: ISIC-2018 (7 classes, 350–2000 labels; the README command uses 350) and two others not confirmed (the repo also contains a Kvasir-Capsule loader).

## 2. Architecture and losses

### 2.1 Base SSL loop (verified: TEAR code + README)

FixMatch with distribution alignment:
- Labeled: L_x = CE(f(weak(x_l)), y).
- Unlabeled: p = softmax(f(weak(u))). **DA** (on by default): p ← normalize(p / mean_{last 32 batches}(p)). Then ŷ = argmax p and mask = 1[max p ≥ τ] with **τ = 0.95**.
  L_u = mean( mask · CE(f(strong(u)), ŷ) ). This is a hard pseudo-label from the student's own weak view; the EMA model is used for evaluation.
- Total: L = L_x + λ_u L_u with **λ_u = 1**.
- `clip_grad_value_(1.0)` on all parameters.
- EMA model: θ_ema ← m θ_ema + (1−m) θ, with **m = 0.999** (buffers/BN copied directly), updated every `ema_step` iterations.

### 2.2 MRNet (INFERRED for the MIT details; path backbones verified)

- **Conv path:** DenseNet-121 (ImageNet-pretrained), 4 dense blocks. `fusion=True` returns the output of each block/transition as side features.
- **Permutator/MLP path:** an MLP-Mixer-family network on patch tokens. The repo provides `ssl_ResMLP(image_size, patch_size, dim, depth=4 when fusion, ...)` and `ssl_gMLPVision`; the README says "permutator" and `--backbone=ConvMLP`. Exact patch size and dim are unknown (INFERRED: patch 16 at 128² input, dim 384, depth 4, so one MLP block per DenseNet stage).
- **MIT (INFERRED):** after each of the 4 stages, exchange information between paths. Conv map F_c^s ∈ ℝ^{C_s×H_s×W_s}; token map F_m^s ∈ ℝ^{N×d}, reshaped to d×√N×√N:
  - resize F_m^s to H_s×W_s, project with a 1×1 conv to C_s, and add to F_c^s: F_c^s ← F_c^s + g_c(F_m^s);
  - pool F_c^s to √N×√N, project with a 1×1 conv to d, and add to F_m^s: F_m^s ← F_m^s + g_m(F_c^s).
  g_c and g_m are 1×1 conv + BN (zero-initialised last BN γ, so training starts from the unfused networks).
- **Heads:** each path has its own linear classifier (logits z_c, z_m). The prediction is softmax((z_c + z_m)/2) (INFERRED). TEAR's `diff_aug` hook suggests the MLP path gets its **own strong view** of each unlabeled image (`ims_u_strong_mlp`). INFERRED: each path is trained with CE on its own strong view against the shared pseudo-label from the fused weak prediction, so the two paths regularize each other ("mutual reconciliation").
- Input size: **128×128** (ISIC loader resizes to 128).

### 2.3 RFC (INFERRED)

Two parts, as the abstract describes:

(a) **Distribution recalibration (strong vs weak).** Make the strong-view prediction distribution match the weak-view one up to a "rational discrepancy", instead of letting strong views drift. INFERRED form: a margin-hinged batch-level KL between the class-marginal of strong predictions p̄_s and that of DA-aligned weak predictions p̄_w:
$$\mathcal L_{rec}=\max\big(0,\;\mathrm{KL}(\bar p_w\,\|\,\bar p_s)-\delta\big),\quad \delta=0.05$$
Also add per-sample confidence recalibration of pseudo-labels using DA (already in the base loop).

(b) **Minority feature compensation.** Keep per-class feature statistics (mean μ_k, diagonal std σ_k) from labeled features plus confident pseudo-labeled (mask = 1) features, as an EMA over iterations (TEAR computes exactly these per-class prototypes and std). For every class k whose count in the current (labeled + selected-unlabeled) batch is below the batch maximum, sample n_max − n_k synthetic features f̃ = μ_k + σ_k ⊙ ε with ε ~ N(0, I). Feed them through the classifier only, with CE loss to class k:
$$\mathcal L_{comp}=\frac{1}{|\tilde F|}\sum_{\tilde f}\mathrm{CE}(W\tilde f,\,k)$$
RFC loss: L_RFC = L_rec + L_comp, weight λ_RFC = 1 (INFERRED; TEAR used λ = 0.1 for its own distribution loss, `--lam-dist 0.1`, which is a plausible alternative).

### 2.4 CMH (INFERRED)

The EMA ("momentum heredity") rate is modulated by how consistent the student is across augmentations. INFERRED form: per iteration, compute the consistency c_t ∈ [0,1] as the fraction of unlabeled samples whose argmax agrees between the weak view and the strong view(s), or alternatively 1 − mean JS(p_w, p_s). Then
$$m_t = 1-(1-m_0)\,c_t,\qquad \theta_{ema}\leftarrow m_t\theta_{ema}+(1-m_t)\theta,\quad m_0=0.999$$
So an inconsistent student passes on less to the teacher. "Heredity" implies the **EMA teacher produces the pseudo-labels** (INFERRED): this is the only way an EMA rule can reduce *confirmation* bias, since in plain FixMatch the EMA model does not feed back into training. Therefore, when CMH is on, compute the weak-view pseudo-labels with the EMA teacher.

**Total loss (INFERRED composition):** L = L_x(both paths) + λ_u L_u(both paths) + λ_RFC L_RFC, with the CMH-modulated EMA update after each step.

## 3. Training procedure (verified from README + TEAR unless marked)

- README command: `--dataset isic2018 --n-classes 7 --backbone ConvMLP --n-labeled 350 --RFC True --CMH True --batchsize 12 --mu 3 --thr 0.95 --n-epoches 256`. So the labeled batch is **12** and the unlabeled batch is **36** (μ = 3).
- Iterations: `n_iters_per_epoch = n_imgs_per_epoch // batchsize` with default `n_imgs_per_epoch = 3560`, giving ≈ 296 iterations/epoch × 256 epochs ≈ 76k iterations. That 3560 default is from TEAR; HABIT's own value is unverified.
- Optimizer: **SGD, nesterov, momentum 0.9, lr 1e-3** (TEAR default; FixMatch's 0.03 appears only as a comment). Weight decay 5e-4 on non-BN parameters, 0 on BN.
- LR schedule: `WarmupCosineLrScheduler`, warmup_iter = 0, lr_t = lr_0 · cos(7π t / (16 T)).
- Augmentation (verified from `isic2018_dataLoader.py`), all at 128×128 with dataset mean/std normalisation:
  - **weak** (labeled and the unlabeled weak view): Resize 128, RandomRotation(±10°), RandomAffine(translate = 0.1);
  - **strong**: Resize 128, pad 4 + random crop, HFlip p = 0.5, RandAugment(N = 2, M = 10) where each sampled op fires with p = 0.5 from {Identity, AutoContrast, Equalize, Rotate, Solarize, Color, Contrast, Brightness, Sharpness, ShearX/Y, TranslateX/Y, Posterize}, then **Cutout 16 px** (always);
  - test: Resize 128 + normalise.
- Model selection: TEAR picks the best epoch by validation accuracy.

## 4. Inference

Single forward pass of the **EMA model** (TEAR evaluates both the student and the EMA model; `--eval-ema True` by default; INFERRED that the EMA model is reported). With MRNet, average the two path heads' logits. Softmax → argmax; P(PCOM+) for AUC.

## 5. Adaptation to our setting

1. **MRNet vs a frozen ResNet-101: the main conflict.** MRNet *is* a backbone (conv + MLP paths with stage-wise exchange). Our fairness rule is a frozen ImageNet ResNet-101 body + trainable 1×1 reduction + heads. A permutator path trained from raw pixels on ~200–300 labeled images would be unfair and unstable. **Recommendation (closest faithful adaptation):**
   - **Conv path** = frozen ResNet-101 `layer1–layer4`, then the trainable `Conv1x1(2048→512)+BN+ReLU` (our default reduction) on the 8×8 layer4 output.
   - **Permutator path** = tap the frozen **layer3** output (1024×16×16), apply a trainable `Conv1x1(1024→256)`, then **2 Vision-Permutator blocks** (Hou et al. 2021: Permute-MLP mixing along H, W and C + channel MLP, pre-LN) on the 16×16×256 tokens, then 2×2 avg-pool to 8×8.
   - **MIT** at the 8×8 level, both directions, using the INFERRED residual 1×1-conv exchange of §2.2 (zero-init).
   - Each path: GAP → linear head. Prediction = mean of the two logits.
   - This keeps "two heterogeneous spatial-perception paths + mutual exchange" using only trainable parameters on top of frozen features. Report it as "HABIT (MRNet adapted to a frozen ResNet-101)". Also report the parameter count; it will exceed the plain-head baselines.
2. **Iterations / batches.** 3,000 iterations; labeled 16, unlabeled 32 (μ = 2 vs the paper's 3). Use SGD-nesterov lr 1e-3 with the 7π/16 cosine over 3,000 iterations. If our other baselines all use AdamW 3e-4, keep HABIT on its own published optimizer; this is the more faithful choice. Note it.
3. **Augmentations.** Grayscale ultrasound replicated to 3 channels. Weak = our shared weak transform (flip + reflect-pad crop) **plus** HABIT's ±10° rotation and translate 0.1. Strong = our shared strong transform (RandAugment 2/10) **plus Cutout 16 px scaled to 256 input → 32 px**. Colour ops (Color, Solarize, Posterize) act on replicated gray as intensity ops, which is acceptable. Give the MLP path its own independent strong view (TEAR `diff_aug`).
4. **Threshold.** τ = 0.95. In the binary case DA reduces to rebalancing two class marginals. Keep the 32-batch DA queue.
5. **RFC minority classes.** Binary: at each iteration, the minority class is whichever of {PCOM−, PCOM+} has fewer samples among the labeled + mask-selected unlabeled samples. Compensate it up to the majority count with Gaussian features drawn from the EMA class statistics. Features = the 512-d GAP vector of each path, with separate stats per path. Start compensation only once each class has ≥ 16 accumulated samples (INFERRED guard).
6. **CMH.** m_0 = 0.999 is too slow for 3,000 iterations (teacher half-life ~700 iterations, fine), but with m_t ≥ 0.999 the teacher is still nearly frozen early on. Use the SRC-MT warm-up m_t ← min(m_t, 1 − 1/(t+1)). Use teacher pseudo-labels as in §2.4.
7. **Model selection.** Use our standard cluster-weighted val balanced accuracy for checkpoint selection, applied to the EMA model.
8. **Ablation hygiene.** Because §2.2–2.4 are reconstructions, also run "HABIT-base" (FixMatch + DA, same backbone adaptation). That way any gain or loss can be attributed, and the reconstruction can be disclosed honestly in the paper.

## 6. Pitfalls / ambiguities

- **The main risk is the INFERRED internals of MIT, RFC and CMH.** Disclose in the manuscript: "official code does not include the training script; modules re-implemented from the paper description." This wording is accurate only if someone reads the paper/thesis to confirm the equations. If no one can, say "from the published abstract and the authors' partial code".
- The official repo imports `models.g_mlp` (missing) and `datasets.*`, while the folder is named `dataset/`. The code will not run as released.
- The TEAR loop computes L_u with `.mean()` over all unlabeled samples (masked), not divided by the mask sum, i.e. the FixMatch convention. Keep it.
- In TEAR, EMA buffers (BN running stats) are copied, not averaged. With a frozen body, BN exists only in the trainable reduction/permutator; copy those buffers.
- ISIC input is 128²; ours is 256², so ResNet layer4 is 8×8. Scale Cutout and permutator token counts accordingly.
- "Permutator" (Vision Permutator) vs the repo's ResMLP/gMLP: the README's `ConvMLP` backbone string suggests the authors experimented with several MLP families. Any token-mixing MLP is faithful in spirit; Permutator matches the abstract's wording.
