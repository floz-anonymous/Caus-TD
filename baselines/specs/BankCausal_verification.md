# BankCausal: verification against the full paper (2026-11-21)

> **Status (release):** every full run of this method was repeated with the implementation verified below, after this check. The results in the paper and in `results/all_runs.csv` come from those repeated runs, i.e. from the code in this repository. Statements below about earlier code and interim numbers describe the state before the check.

Paper: J. Xie et al., "Beyond Correlation: Causal Intervention for Multi-Label Medical Image Diagnosis", *IEEE TMI* 45(8):4315–4326, Aug. 2026. Page numbers are the journal pages.
Official code: github.com/davelailai/BankCausal (`multi_label_Q2LBankcausal_head.py`, `swav_loss.py`, `multi_label_swav_neck.py`, `swav_hook.py`, `configs/ODIR/ODIR_BankCausal.py`, `FFA_bs512_100e_coslr_warmup.py`). The ASL defaults were checked in MMPreTrain `models/losses/asymmetric_loss.py` and `heads/multi_label_cls_head.py`.
Implementation: `baselines/bankcausal.py`.

**Rule for disagreements.** Follow the paper unless the code clearly produced the reported results. The release contains only the ODIR config, and that config uses a ConvNeXt-S backbone, whereas the paper's main tables use a SwAV-ResNet-50 (p. 4321). So the released code is not demonstrably the code behind the tables. Where the paper gives an explicit equation or value, the paper is followed. Where the paper is silent, the code is followed.

## Component table

| # | Component | Paper (eq. / page) | Official code | Ours (after this check) | Status |
|---|---|---|---|---|---|
| 1 | Backbone | ResNet-50 (p. 4317); "unified ResNet50 backbone initialised with SwAV" for all models (p. 4321); backbone-agnostic (Table VIII, p. 4325) | ConvNeXt-S IN-1k, fine-tuned | shared frozen ImageNet ResNet-101 body + trainable 1×1 reduce (BN+ReLU) to d = 512 | DEVIATION-KEPT (shared protocol; the paper says the method is backbone-agnostic) |
| 2 | Disease-specific decoupling | Transformer decoder with L learnable disease embeddings: self-attn, cross-attn, FFN (Eq. 3, pp. 4317–18); 1 encoder + 2 decoder layers (p. 4321) | Q2L transformer, d 512, 8 heads, FFN 2048, post-norm, DETR sine PE | Same | MATCH |
| 3 | **Number of queries L** | one embedding per disease; "each disease l … treated as a binary classification task" with its own classifier f_co^l (Eq. 4, p. 4318) | `num_classes` queries (ODIR: 7) | **L = 1** (PCOM is one disease; normal = PCOM absent) | **FIXED** (was 2 queries, normal + PCOM, with softmax) |
| 4 | Correlation head y_co | per-disease classifier (Eq. 4, p. 4318) | GroupWiseLinear `fc` | GroupWiseLinear(1, 512) | MATCH |
| 5 | **Classification loss** | all models trained with the asymmetric loss [25] (p. 4321); sigmoid per disease, threshold 0.5 (p. 4320) | `AsymmetricLoss(use_sigmoid=True)`: γ+ 0, γ− 4, clip 0.05; sum over labels / batch | ASL with γ+ 0, γ− 4, clip 0.05 on the single PCOM logit, both views; the logit is returned to the harness as [0, z], so softmax[:, 1] = sigmoid(z) | **FIXED** (was 2-way softmax CE) |
| 6 | Fusion | y = α·y_ca + (1−α)·y_co, α = 0.5 (Eq. 2, p. 4317; Fig. 7, p. 4325) | `global_ratio=0.5` | 0.5 / 0.5 | MATCH |
| 7 | **Number of prototypes K** | "K ≈ 2× the number of classes for smaller datasets with fewer classes, ≈ 3× for larger" (pp. 4320–21); Table V: 2× best for LID-FFA (5.4k) and Endo (3.9k), 3× for ODIR (10k) and CheXpert | ODIR config: `prototype_ratio = 3` | **K = 2 × L = 2**: our labeled set is about 360 images with one disease, which is far smaller than any paper dataset | **FIXED** (was 6 = 3 × 2 queries) |
| 8 | Prototypes | K learnable vectors S ∈ R^{K×C} (p. 4318) | orthogonal init, L2-normalised; EMA copy (momentum 0.1 → 0.9) used in the intervention; EMA updated only while the prototypes train | Same (EMA now stops at the prototype freeze) | MATCH (EMA stop: **FIXED** to the code; it previously kept updating after the freeze) |
| 9 | SwAV features | V views → shared encoder → average pooling (Sec. IV-C1, p. 4318) | GAP of the **detached** Q2L encoder memory, L2-normalised | Same | MATCH (the detach is not in the paper; the code is followed) |
| 10 | Scores | Scores_v = F_v Sᵀ (Eq. 5, p. 4318) | f·Pᵀ | Same | MATCH |
| 11 | Relaxed Sinkhorn–Knopp | Q ← Q / (r^{1−α} K^α), Q ← Q / (u^{1−β} B^β), 3 iterations, α = 0.1, β = 0.3 (Eq. 6–7, p. 4319) | Same, starting from exp(s/ε), ε = 0.05, with rescaling to ΣQ = B | Same as the code | MATCH (the paper's "starting from Scores" omits the standard SwAV exp(s/ε); the code is followed) |
| 12 | Prediction distribution | P_v = softmax(Scores_v / τ) (Eq. 8, p. 4319); τ value not given | τ = 0.1 | τ = 0.1 | MATCH |
| 13 | **SwAV loss normalisation** | L_CF = 1/(B(V−1)) Σ_i Σ_{v≠v′} [−Σ_k q log p] (Eq. 9, p. 4319) | Same, then also divided by V (`/= len(crops_for_assign)`) | Eq. 9 (no extra /V) | **FIXED** to the paper. This only scales the prototype gradient by 2; the SwAV input is detached, so nothing else is affected. |
| 14 | Memory queue | SwAV memory queue (p. 4319); size not given | `queue_length=5600` (= the ODIR training-set size, 80 % of 7,000); used once full | **one epoch of labeled features**: ⌊n_lab/16⌋·16 per view (fold 0: 352); used once full | **FIXED** (was a fixed 256). Same ratio to the training set as the official config. |
| 15 | **Prior π update** | π* = batch mean of the **view-1** codes Q_1 (Eq. 10); π ← 0.8π + 0.2π* **every iteration** (Eq. 11, p. 4319); initialised to 1/K | last assigning view, α* = 0.6·batch + 0.4·queue mean, only once the queue is full | Eq. 10–11: view-1 batch codes (Sinkhorn run with the queue once it is full), every iteration | **FIXED** to the paper |
| 16 | Causal intervention projections | Q_F = F W_Q, K_S = S W_K, V_S = S W_V (Eq. 12, p. 4319) | `confounder_norm=True`: F normalised along **dim = 1 (the class axis)**; S normalised along features; 8 heads | **No normalisation of F** (Eq. 12); S normalised; 8 heads × 64 | **FIXED** to the paper. With L = 1, the code's dim-1 normalisation reduces F to sign(F). The `xnorm=1` option restores the code behaviour. |
| 17 | Attention over confounders | A = softmax_K(Q Kᵀ/√d) (Eq. 13, p. 4319) | per head, /√64, softmax over prototypes | Same | MATCH |
| 18 | Confounder-conditioned features | V̂ = A·V_S; Q̂ = Q_F ⊕ V̂ (Eq. 14–16, p. 4320) | same, then LayerNorm + dropout 0.1 | Same as the code | MATCH (the LayerNorm and dropout are code details the paper does not describe) |
| 19 | Per-stratum classifier | f_l shared across confounder states (Eq. 17–18, p. 4320) | GroupWiseLinear `out_proj` | Same | MATCH |
| 20 | Backdoor marginalisation | y_ca = Σ_k π_k P(Y\|F,S=s_k) (Eq. 19, p. 4320; Eq. 1, p. 4317) | prior + 1e-8, normalised | Same | MATCH |
| 21 | Warm-up / blend / SwAV-weight decay / prototype freeze | not described | warm-up epoch 10 (no intervention), linear blend to 15, SwAV weight 1 → 0 over epochs 10–30, freeze at 30 | 300 / 450 / 300–900 / 900 of 3,000 it | MATCH (code; the paper is silent) |
| 22 | Diversity term | not described | −mean off-diag cos × 0.1, under no_grad (no gradient) | omitted | MATCH (no effect in the code) |
| 23 | Optimiser / LR | SGD, initial LR 0.005, one-cycle decay [47], 100 epochs, batch 32 (p. 4320) | SGD 5e-3, momentum 0.9, wd 1e-4; LinearLR warm-up (start 0.01) for 10 epochs, then cosine (OneCycle commented out) | SGD 5e-3, momentum 0.9, wd 1e-4, warm-up 300 it from 0.01, then cosine | MATCH (warm-up + anneal is the one-cycle shape the paper cites); batch 16 × 2 views = DEVIATION-KEPT (protocol) |
| 24 | Augmentation | resize 512, random crop 448, random grayscale, Gaussian blur, h-flip (p. 4320) | same; blur p 0.2, σ 0.1–1 | 256 input, shared weak aug (h-flip + reflect-pad crop) + blur p 0.2, σ 0.1–1; grayscale skipped (inputs are already grayscale); 2 views | DEVIATION-KEPT (shared protocol) |
| 25 | Inference | sigmoid, threshold 0.5 (p. 4320) | sigmoid | sigmoid(z) via [0, z] softmax; harness threshold 0.5 | MATCH |
| 26 | Data / selection | supervised, 100 % labels; validation split | — | 20 % labeled split only; validation-only selection; test never used | DEVIATION-KEPT (shared protocol) |

## Changes made
1. L = 1 disease query with one sigmoid logit, plus the ASL loss (γ+ 0, γ− 4, clip 0.05). This replaces 2 queries with softmax CE.
2. K = 2 prototypes (2 × L, the paper's small-dataset rule), replacing 6.
3. The queue length is the labeled-set size (one epoch), rounded down to whole batches, replacing 256.
4. Prior update per Eq. 10–11: view-1 batch codes, every iteration, momentum 0.8.
5. SwAV loss normalisation per Eq. 9.
6. No normalisation of the class features in the intervention (Eq. 12). The code quirk is kept as `--opt xnorm=1`.
7. EMA prototypes are frozen together with the prototypes (code).
8. Docstring updated.

## Materiality
Items 1, 2 and 5–6 change the loss, the output parameterisation and the number of confounder strata, so **all existing BankCausal full runs must be redone.**

## Smoke test (1 GPU; PCOSGen fold 0; 200 it, eval every 50; labeled 359, so the queue is 352)
| it | ASL (cls) | SwAV | w_swav | val bACC |
|---|---|---|---|---|
| 50 | 0.0127 | 1.172 | 0.275 | 0.572 |
| 100 | 0.0336 | 1.097 | 0 | 0.721 |
| 150 | 0.0070 | 0.804 | 0 | **0.812** |
| 200 | 0.0397 | 1.064 | 0 | 0.812 |

With 200 iterations the phases are compressed (warm-up 20, freeze 60), so the intervention was active from iteration 20. At initialisation ASL ≈ 0.3 (p = 0.5). Val bACC rises from 0.57 to 0.81. The run directory was deleted afterwards.
