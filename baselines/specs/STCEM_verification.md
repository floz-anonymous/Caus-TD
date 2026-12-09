# ST-CEM: verification against the full paper

> **Status (release):** every full run of this method was repeated with the implementation verified below, after this check. The results in the paper and in `results/all_runs.csv` come from those repeated runs, i.e. from the code in this repository. Statements below about earlier code and interim numbers describe the state before the check.

Paper: Q. Li, X. Li, H. Jiang, X. Qian, "A Spatial-Transformation-Based Causality-Enhanced Model for Glioblastoma Progression Diagnosis", IEEE TAI 6(6):1529-1539, 2025 (page numbers are journal pages, PDF page = journal page - 1528).
Official code: github.com/SJTUBME-QianLab/GBM-STCEM (`st_cem.py`, `torch_cnn.py`, `util.py`), as summarised in `STCEM.md`.
Implementation: `baselines/stcem.py` (previous version, built from the code only, is described in `STCEM.md`).

**Rule applied where paper and code disagree.** The released `.py` code differs from the paper in the optimiser (SGD vs Adam), the loss weights (1/1 vs 0.8/0.6), the epochs (120 vs 100) and the contrastive loss (NT-Xent vs supervised contrastive). It is therefore not clearly the code that produced the reported numbers (the repo also ships an uninspected compiled `torch_cnn.*.so`). We follow the **paper**, and use the code only where the paper is silent.

Status: MATCH = our implementation matches the paper; FIXED = changed in this revision to match the paper; DEVIATION-KEPT = intentionally different, with the reason.

| # | Component | Paper says | Official code | Our implementation (now) | Status |
|---|---|---|---|---|---|
| 1 | TDAS function | Surface v = sin(θ) + tanh(u), θ ∈ [0, kπ], u ∈ [−R, R] (Eq. 1, p. 1532); points mapped to the 3-D volume by Eq. 3 and sampled trilinearly | Only a visualisation `TDAS_f` (X ∈ [0, 2θπ]); generation not released | 2-D coordinate warp of the same family: u' = u + A_u sin(π(k/2)(v+1) + φ), v' = v + A_v tanh(R u)/tanh(R); sin argument spans [0, kπ] as in Eq. 1 | DEVIATION-KEPT: 2-D ultrasound has no volume to sample; the warp is the closest 2-D analogue |
| 2 | TDAS parameters | k = 2–8, R = 1–3, multiplicity 10, N_θ×N_u = 400×480 (Sec. IV-B, p. 1534); Fig. 8 uses non-integer k (2.1, 4.3, 5.2) | (θ = 1, β = 3 in the demo) | k ~ U(2, 8), R ~ U(1, 3) per image, generated on the fly (infinite multiplicity); output stays 256×256 | FIXED (was θ = k/2 ∈ {0.5, 1, 1.5, 2}, i.e. k ≤ 4). Output size: DEVIATION-KEPT (shared 256-px protocol) |
| 3 | Background (lesion-free) set | Lesion-free slices of other patients at the same anatomical position, S_u, processed by the same transformation (Sec. III-A, pp. 1531–1532) | Pre-built pickle `all_sin_back_dataset.pkl` | Labeled PCOM− images of the current fold (training labels only), excluding the image's own pHash duplicate cluster | DEVIATION-KEPT: in GBM both classes contain lesions and lesion-free slices exist as a third kind of image; in ovarian ultrasound the only "same anatomy without the finding" images are normal (PCOM−) ovaries. Excluding the own duplicate cluster prevents F_x − F_b ≈ 0 shortcuts |
| 4 | Pairing rule | X_u,max = argmax cos-sim(X_l, X_u) among lesion-free images at the same position **with the same transformation parameters** (Eq. 4, p. 1533) | Pixel cosine, `comput_similar_img` | Pixel cosine (64×64 area-downsampled, mean-centred) on un-warped images; nearest neighbour fixed per training image; at test the nearest bank image | MATCH (downsampling/centring for memory: minor) |
| 5 | Same warp for lesion and background | "compared images … have the same spatial transformation parameters" (p. 1533) | n/a (pre-built) | The identical random warp is applied to x and its b in every step | FIXED (background was previously un-warped) |
| 6 | Feature extractor | ResNet-18 (Eq. 5, p. 1533) | ResNet-18 with 1-channel conv1, all weights re-initialised | Shared frozen ImageNet ResNet-101 body + trainable 1×1 reduction (2048→512, BN, ReLU), 8×8 map | DEVIATION-KEPT (shared protocol) |
| 7 | Contrastive loss | **Supervised** contrastive loss (Khosla et al. [32]) over the B/2 lesion features: positives = same label, j ≠ i; denominator over k ≠ i; temperature τ (Eq. 6, p. 1533) | NT-Xent between TDAS views of the same subject (self-supervised), pairs i ≤ j, τ = 0.5 | SupCon over the lesion features of the batch (labels), averaged over anchors; τ = 0.5 (paper gives no value; code value); feature = L2-normalised flattened map (code choice) | FIXED (was NT-Xent between views) |
| 8 | Similarity (decoupling) loss | loss_sim = Σ_i cos(f_l,i, f_u,i) + δ, over **matched** lesion/background pairs, to be minimised ("maximize the distance", Eq. 7, p. 1533); δ is an additive constant | mean over **all** N×N pairs of \|cos − 0.5\| (`t_loss`) | mean_i cos(f_l,i, f_u,i) over matched pairs; δ omitted (no gradient) | FIXED (was code's \|cos − 0.5\| over all pairs; that pulls toward 0.5 rather than pushing apart) |
| 9 | Loss normalisation | Eqs. 6 and 7 are written as sums over the B/2 anchors | means | means over anchors / pairs | DEVIATION-KEPT: keeps λ1, λ2 independent of batch size (our 16 vs paper 20 lesion images); the paper's CE (Eq. 10) is a mean |
| 10 | CEM | F_force = MLP(f_l − f_u) + MLP(f_l) (Eq. 8, p. 1534) | shared `Linear(512, 2)` on GAP features | shared Linear(512, 2) on GAP of the reduced maps | MATCH (paper does not define the MLP; same symbol and the code's shared linear layer) |
| 11 | Output | ŷ = Softmax(F_force) (Eq. 9) | L2-normalised logits, then CE | raw F_force → softmax / CE | FIXED (L2 normalisation removed; it capped probabilities at ≈[0.2, 0.8]) |
| 12 | Classification loss | Binary CE (Eq. 10, p. 1534) | CE | 2-class CE (identical) | MATCH |
| 13 | Total loss | L = loss_c + λ1 loss_con + λ2 loss_sim, **λ1 = 0.8, λ2 = 0.6** (Eq. 11, p. 1534; Sec. IV-B) | weights 1, 1 | 0.8, 0.6 | FIXED (were 1, 1) |
| 14 | Optimiser | **Adam, lr 0.1** (Sec. IV-B, p. 1534) | SGD lr 0.1, momentum 0.9, wd 1e-4 | Adam lr 0.1, no weight decay | FIXED (was SGD) |
| 15 | LR schedule | none mentioned; 100 epochs | MultiStepLR milestones [100, 200] (never reached within the paper's 100 epochs) | constant | FIXED (was ×0.1 at 99/120 of training) |
| 16 | Batch | batch size 40 = B/2 = 20 lesion + 20 lesion-free images (Eqs. 6–7, Sec. IV-B) | 4 subjects × 10 views + 40 backgrounds | 16 labeled images, 1 TDAS view each, + their 16 backgrounds (class-balanced in expectation, as the code's sampler) | FIXED (was 4 views per image = 64 + 64) |
| 17 | Training length | 100 epochs (Sec. IV-B) | 120 × 30 iterations | 3,000 iterations | DEVIATION-KEPT (shared protocol) |
| 18 | Other augmentation | none besides TDAS | none | none | MATCH |
| 19 | Inference | softmax(F_force) for the test image with its most similar lesion-free image (Eqs. 8–9) | test views paired with NN background | un-warped test image + its nearest PCOM− bank image; p = softmax[1] | MATCH |
| 20 | Model selection | not stated | best **test** accuracy | best validation bacc (shared protocol); test never used | DEVIATION-KEPT (protocol; the code's choice is test-set selection) |
| 21 | Data | fully supervised, 4-fold CV | — | fully supervised on the labeled split only | MATCH (protocol) |

## Smoke test (PCOSGen fold 0, 200 iterations, eval every 50)

Paper setting (Adam lr 0.1): total loss 2.09 → 1.85 (L_con 2.40 → 2.26, L_sim 0.29 → 0.07, CE ≈ 0 from iteration 50); val bacc 0.69 / 0.75 / 0.73 / 0.74 (best 0.746). Sensitivity: lr 0.01 gives best val bacc 0.79 and lr 0.001 gives 0.75, so the paper's lr 0.1 is kept. The model fits the labeled split almost at once (CE ≈ 0) and predicts the positive class broadly on held-out data (test specificity ≈ 0.48 at threshold 0.5, AUC 0.98). This is the "difference from the nearest training normal" design (row 3); we do not tune it.

## Materiality

Rows 2, 5, 7, 8, 11, 13, 14, 15 and 16 change the training objective, optimiser and inputs. The previous X0 fold-0 run (val 0.745, test bacc 0.739, AUC 0.764) was produced by the old code. **The full ST-CEM runs must be redone.**
