# CaIMA: implementation spec (re-implementation baseline)

> **SUPERSEDED (2026-11-21):** the full paper was obtained and checked; see `CaIMA_verification.md`. The code now follows the paper, not this abstract-level reconstruction.

Huang, Wang, Liao, Liu, "Multi-attentional causal intervention networks for medical image diagnosis", Knowledge-Based Systems 299:111993, 2024. DOI 10.1016/j.knosys.2024.111993. CaIMA = "Causal Intervention-based Multi-head Attention network".

## 0. Sources and verification status (read this first)

| Item | Status |
|---|---|
| Full text | **NOT available.** Closed access (Elsevier; OpenAlex/Unpaywall: closed; no arXiv or preprint found; ScienceDirect returns 403 to automated access). We did **not** read the method section. |
| What could be verified | From the abstract and highlights as indexed by search engines (ScienceDirect listing https://www.sciencedirect.com/science/article/abs/pii/S0950705124006270), and from one citing review: (1) causality between **attention map, input image and diagnosis** is formalised as a causal graph; (2) a **multi-region (multi-head) attention causal intervention module** studies the link between learned attention maps and diagnosis by **maximising the causal effect, i.e. the difference between predictions with learned attention and with intervened attention maps**; (3) a **non-overlapping multiple attentional guidance loss**, introduced "to ease the training difficulty" of the causal intervention network, which pushes the attention maps onto distinct regions; (4) an **attention-driven data augmentation** module; (5) a **composite loss**; (6) datasets Kvasir, ISIC2018, COVID-19 (public) and CLC (private). |
| Official code | **None found** (GitHub search for CaIMA / title keywords / authors; no code statement in indexed abstract). |
| Method lineage | Points (1), (2) and (4) are the exact recipe of **Counterfactual Attention Learning (CAL)**, Rao et al., ICCV 2021 (arXiv 2108.08728), built on **WS-DAN** (Hu et al. 2019). CAL's paper (read in full) and official code (https://github.com/raoyongming/CAL, files `fgvc/models/cal.py` = attention + BAP + counterfactual; `fgvc/train_distributed.py` = losses, attention crop/drop, LR schedule; `fgvc/config_distributed.py` = hyper-parameters; `fgvc/utils.py` = CenterLoss) are used below as the concrete reference. |
| Marking | **[CAL-verified]** = taken from CAL paper/code. **[CaIMA-verified]** = stated in the CaIMA abstract. **INFERRED** = our reconstruction of what CaIMA adds (mainly the non-overlap loss form and loss weights). |

**Recommendation to the authors**: describe this baseline in the paper as "CaIMA (re-implemented following its published description, on the CAL/WS-DAN code base it extends)". If the KBS full text is available through a library, check Sections 3-4 against Sec. 3 and 4 below before final runs, especially the non-overlap loss formula and the loss weights.

## 1. Causal model

- Nodes: X (image / CNN feature map), A (multi-head attention maps), Y (diagnosis). Edges X -> A, (X, A) -> Y. [CaIMA-verified, CAL-identical]
- Intervention: do(A = A_bar) replaces the learned maps by counterfactual maps while X is held fixed, which cuts X -> A. [CAL-verified]
- Causal effect of attention: Y_effect = E_{A_bar ~ gamma}[ Y(A, X) - Y(do(A = A_bar), X) ]. One A_bar sample per step. [CAL-verified]
- There is **no confounder dictionary and no backdoor/front-door formula**. The "intervention" is a counterfactual attention replacement used as a training signal.

## 2. Architecture

```
x -> backbone -> X in R^{C x H x W}
A = ReLU(BN(Conv1x1(C -> M, bias=False)))   in R_+^{M x H x W}          [CAL-verified: BasicConv2d, BN eps=1e-3]
BAP: f_m = (1/HW) sum_{h,w} X[:,h,w] * A_m[h,w]   (C-dim each), F = concat_m f_m  (M*C)
     F = sign(F) * sqrt(|F| + 1e-6);  F = F / ||F||_2                     [CAL-verified]
logits      = W (100 * F)          W: Linear(M*C -> n_cls, bias=False)   [CAL-verified, scale 100]
Counterfactual (train): A_bar ~ U(0, 2) i.i.d. per location and map; (eval): A_bar = 1
F_bar = BAP(X, A_bar) (same sqrt + L2 normalisation)
logits_cf   = W (100 * F_bar)
y_effect    = logits - logits_cf                                          [CAL-verified]
```

- Backbone used by CAL for FGVC: **ResNet-101** (ImageNet), 448x448 input, M = **32** attention heads. The CaIMA backbone and M are **not verified**. The multi-head design is verified; M = 32 is INFERRED from CAL.
- Counterfactual type: CAL's default and best is random U(0, 2) (Table 4). Uniform, reversed and shuffle are alternatives.

## 3. Attention-driven data augmentation [CAL-verified = WS-DAN; CaIMA-verified that the module exists]

For each training image, pick 2 of the M maps by sampling with p_m ∝ sqrt(sum_{hw} A_m + 1e-6), L1-normalised (attention values detached):
- **Crop**: threshold θ_c ~ U(0.4, 0.6) x max(A_m1). Upsample the map to image size, take the bounding box of {A >= θ_c}, pad by 0.1 x H/W, crop, and resize back to the input size.
- **Drop**: θ_d ~ U(0.2, 0.5) x max(A_m2). Zero out pixels where the upsampled A_m2 >= θ_d.
- Both augmented batches are forwarded through the same network (crop and drop are made under no_grad).

## 4. Losses

### 4.1 CAL loss (exact, from `train_distributed.py`) [CAL-verified]
Let (logits, y_eff) be outputs on the raw batch, and (logits_aug, y_eff_aug) on the concatenated [crop; drop] batch.
```
L_CAL = (1/3) CE(logits, y)
      + 1.0  CE(concat[y_eff, y_eff_aug], concat[y, y, y])       # causal-effect loss on raw+crop+drop
      + (2/3) CE(logits_aug, concat[y, y])
      + CenterLoss(F, c_y)
CenterLoss(F, c) = sum((F - c)^2) / B          (MSELoss(reduction='sum') / batch)
centre update (no grad), before the loss: c_batch = normalize(center[y]); center[y] += beta * (F.detach() - c_batch), beta = 0.05
center initialised to zeros, shape (n_cls, M*C)
```
The centre loss uses c_batch (normalised **before** the update). Index-add semantics: duplicated labels in a batch overwrite rather than accumulate (PyTorch advanced-index `+=`). Copy this behaviour.

### 4.2 Non-overlapping multiple attention guidance loss (INFERRED form) [existence CaIMA-verified]
Purpose (verified): make the M attention maps cover **different** regions, to ease training of the intervention. Proposed formula: the mean pairwise cosine overlap of the flattened, L2-normalised maps:
```
a_m = vec(A_m) / (||vec(A_m)||_2 + 1e-6)          # per image, m = 1..M, length H*W
G   = [a_i . a_j]                                   # M x M Gram matrix (non-negative since A >= 0)
L_no = (1 / (M (M-1))) * sum_{i != j} G_ij        # 0 = disjoint supports, 1 = identical maps
```
Averaged over the batch. Weight λ_no = **1.0** (INFERRED). An alternative some re-implementations use is ||G - I||_F^2 / M^2. Choose one before running and report it. Do not tune λ_no on test data.

### 4.3 Total (INFERRED composition)
`L = L_CAL + λ_no * L_no`, with λ_no = 1.

## 5. Training procedure

CAL FGVC recipe [CAL-verified]: SGD, momentum 0.9, weight decay 1e-5, base lr 1e-3, lr = 1e-3 x 0.9^((epoch + it/iters_per_epoch)/2) (updated every iteration), batch 16 (paper) / 4 per GPU (released config), 160 epochs, input 448x448. The CaIMA medical settings are **not verified**.

## 6. Inference [CAL-verified]

```
logits_raw, _, _, A = net(x)                          # eval: A_bar = ones (unused for the prediction)
A_mean = mean over the M maps
x_crop = crop(x, A_mean, theta = 0.1, padding = 0.05) # deterministic
logits_crop = net(x_crop)[0]
p = softmax((logits_raw + logits_crop) / 2)
```
The prediction uses the **factual** logits, not y_effect. CAL's reported numbers also use multi-crop + flip TTA. **Do not use TTA** for our comparison, unless every method uses it.

## 7. Adaptation to our setting

- **Data**: fully supervised, so train on the **labeled 20% only**.
- **Backbone**: frozen ImageNet ResNet-101 body (eval-mode BN) + our default **1x1 reduction 2048 -> 512 (+BN+ReLU)**. This matches the backbone CAL itself used, so the method is natural here. Then X ∈ R^{512 x 8 x 8} at 256x256 input. Attention conv: 512 -> M=32. BAP feature: 32 x 512 = 16,384 -> Linear(16384, 2, bias=False).
  - 8x8 attention maps are coarse (CAL: 14x14 at 448). Keep 256 for parity. Crops are still computed on the 256x256 image via bilinear upsampling of the maps. With 8x8 maps and θ_c ∈ [0.4, 0.6], crops cover roughly 1/4 to 1/2 of the image. That is fine.
  - Each step costs 3 frozen-backbone forwards (raw, crop, drop) = 48 images at batch 16. The backbone is frozen, so gradients flow only into reduce/attention/fc. Crop/drop images are generated under no_grad, as in CAL.
- **Optimiser / schedule**: CAL's SGD (momentum 0.9, wd 1e-5, lr 1e-3) with its per-iteration exponential decay, defining an epoch = one pass over the labeled set. With about 250 labeled images at batch 16 that is about 16 it/epoch, so 3,000 iterations ≈ 190 epochs and the final LR is 1e-3 x 0.9^95 ≈ 4.6e-8. The LR is effectively zero after about 1,500 iterations. **Recommendation**: keep CAL's form but set the decay so the shape matches CAL's 160-epoch run: lr(it) = 1e-3 x 0.9^(80 * it / 3000). That gives a final factor 0.9^80 ≈ 2.2e-4, the same total decay CAL had on CUB. Report this mapping.
  - Alternative if the team prefers one optimiser for all baselines: our common optimiser with the same loss. State it.
- **Grayscale ultrasound**: drop-augmentation zero-fill is black, which looks like natural ultrasound background, so no change is needed. Input is replicated to 3 channels with ImageNet normalisation, the same as other methods.
- **Base augmentation**: the same light augmentation as other baselines, applied before the attention crop/drop.
- **Centre loss**: n_cls = 2; centre dim 16,384.
- **Model selection**: our validation protocol (cluster-weighted bacc). Never select on test.

## 8. Pitfalls / ambiguities

1. **The biggest risk: the CaIMA-specific parts are reconstructed** (form and weight of the non-overlap loss, and whether CaIMA re-weights the CAL loss terms). The CAL part is exact.
2. Feature scale ×100 before the bias-free FC, and signed-sqrt + L2 normalisation of BAP features, are needed for CAL to train. Do not drop them.
3. y_effect = logits - logits_cf is trained with CE directly, so the effect is a logit difference, not a probability difference.
4. At eval CAL uses A_bar = ones. This only matters if y_effect is logged; predictions use the factual logits.
5. Attention sampling uses np.random.choice with p ∝ sqrt(map mass). Guard against all-zero maps (ReLU) with eps. If the maps collapse to 0 early, the crop bounding box is empty: fall back to the full image.
6. Index-add centre update semantics (see 4.1).
7. M = 32 heads for a binary task with 8x8 maps is heavily over-parameterised. Keep it for faithfulness. Optionally ablate M = 8.
