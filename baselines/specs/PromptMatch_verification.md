# PromptMatch: verification against the full paper (2026-11-21)

> **Status (release):** every full run of this method was repeated with the implementation verified below, after this check. The results in the paper and in `results/all_runs.csv` come from those repeated runs, i.e. from the code in this repository. Statements below about earlier code and interim numbers describe the state before the check.

Paper: J. Xu et al., "PromptMatch: Semi-supervised visual prompt tuning for medical image classification", *Medical Image Analysis* 115 (2027) 104274, online 4 Sep 2026. Page numbers are the article pages (1–9+).
Official code: github.com/fdu-farm/PromptMatch. Files used: `tune_medical.py` (newly read; it was missing from the first spec), `sh/isic/isic.sh`, `src/engine/PromptMatchTrainer.py`, `src/models/vit_models.py`, `src/models/vit_prompt/swin_transformer.py`, `src/solver/optimizer.py`, `src/solver/lr_scheduler.py`, ISIC fold yaml files.
Implementation: `baselines/promptmatch.py`.

**Rule for disagreements.** Follow the paper, unless the code clearly produced the reported results. Here the released ISIC launcher (`isic.sh` + `tune_medical.py`) hard-codes exactly the paper's ISIC2018 hyper-parameters: lr 0.008, wd 0.01, λ1 0.01, λ2 → 0.05, α 0.02, n_p 5, T 8. So it is the reproduction code for Table 2, and where the paper text is looser or simplified (VAT radius, λ2 ramp, SupCon form), the code is followed.

## Component table

| # | Component | Paper (eq. / page) | Official code | Ours (after this check) | Status |
|---|---|---|---|---|---|
| 1 | Backbone | Swin-B, supervised ImageNet-21k, frozen (§4.2.1, p. 5; Fig. 2, p. 3) | `swinb_imagenet22k_224`, encoder forced to eval | timm `swin_base_patch4_window7_224.ms_in22k`, frozen, always eval | MATCH (backbone differs from the shared ResNet-101: declared protocol deviation) |
| 2 | Deep VPT prompts | Deep variant, prompts before every layer (Eq. 1, p. 3); n_p = 5 (p. 5; Fig. 6, p. 8) | NUM_TOKENS 5, DEEP, dropout 0.1, Xavier-uniform init | Same: 1 shallow + 1/2/18/2 deep sets, U(±√(6/(48+128))), dropout 0.1 | MATCH |
| 3 | Feature aggregation / head | GAP for Swin (Eq. 1, p. 3) | final LN, mean over all tokens, Linear | final LN, mean over all tokens, Linear(1024, 2) | MATCH |
| 4 | PAC objective | KL(f(u;P) ‖ f(u;P+P_adv)), P_adv maximises KL (Eq. 3, p. 4) | `F.kl_div(log q, p̂, 'batchmean')` | Same | MATCH |
| 5 | PAC search | P⁰_adv ~ N(0,I); d_t = ∇KL; P^{t+1}_adv ← ε d_t/‖d_t‖ (Eq. 4, p. 4); ε = 0.01, T = 8 (p. 5) | Gaussian init normalised per token row; 8 iterations evaluated at P + 0.01·d; **final perturbation P + d (radius 1 per row)** | Code version: ξ = 0.01 in the 8 power iterations, final radius 1 per token row | DEVIATION-KEPT (paper text vs code). The paper's single ε = 0.01 is the code's finite-difference step ξ. The code that produced Table 2 applies the final step at unit row norm. Followed the code. |
| 6 | PAC location | final-layer prompts; the last two Swin layers together (G12, p. 5 and §5.4.1, Eq. 12, p. 8) | `deep_prompt_embeddings_3[0..1]` | `self.deep[-1]` (both stage-4 blocks) | MATCH |
| 7 | p̂ in PAC | not specified | detached in the power iterations, not detached in the final KL | Same | MATCH (code quirk kept) |
| 8 | L_DPS (labeled) | CE(y, aux(GAP(S_i))) summed over all N = 24 layers (Eq. 5–6, p. 4); single linear aux head | one Linear per block, weight `DEEP_SUPERVISION.WEIGHT` | 24 Linear heads on window-averaged prompt outputs (last block: final-normed) | MATCH |
| 9 | λ1 (L_DPS weight) | ISIC 0.01, fixed (p. 6) | `DEEP_SUPERVISION_WEIGHT=0.01` | 0.01 | MATCH |
| 10 | U_DPS (unlabeled contrastive) | SupCon over confident unlabeled anchors only, indicator max p̃ > η, normalised by B_u (Eq. 7–8, p. 4); final-layer prompt embedding (p. 4) | SupCon (τ 0.07, contrast 'all') over **labeled + confident unlabeled** final-layer prompt averages, L2-normalised | Code version | DEVIATION-KEPT (paper text vs code). Followed the code that produced the results. |
| 11 | τ, η | τ = 0.07, η = 0.95 (p. 4) | 0.07, 0.95 | 0.07, 0.95 | MATCH |
| 12 | λ2 schedule | γ·exp[−(1 − t/t′)²], t′ = total training steps; ISIC γ = 0.05 (p. 6) | γ·exp[−5(1 − (e−20)/80)²] from epoch 20; γ = `UNLABEL_WEIGHT` 0.05 | 0.05·exp[−5(1 − r)²], r = (it − 600)/2,400 | DEVIATION-KEPT (paper text vs code). Code ramp kept: the paper's formula has no factor 5 and starts at 0.37γ. |
| 13 | ISP | P′_i = α·AAP(X_i) + (1−α)·P_i before every layer (Eq. 9–10, p. 4); α = 0.02 (p. 6) | `DYNAMIC_WEIGHT=0.02` | α = 0.02, `adaptive_avg_pool1d` to 5 tokens before every block | MATCH |
| 14 | Total loss | CE + λ1 L_DPS + L_PAC + λ2 U_DPS (Eq. 11, p. 4) | same; PAC weight 1 | same | MATCH |
| 15 | Supervised-only phase | first 20 of 100 epochs labeled only (p. 6) | `epoch < 20`: back-propagate sup only; PAC from epoch > 20, U_DPS from epoch ≥ 20 | first 20 % (600 of 3,000 it) supervised only; PAC and U_DPS both from 600 | MATCH (a one-epoch offset in the code is not reproduced) |
| 16 | Optimiser | SGD, momentum 0.9, **weight decay 0.01** (p. 6) | `tune_medical.py`: wd = 0.01 (overwrites yaml 1e-4); no decay on `last_layer.bias` | SGD momentum 0.9, **wd 0.01**, none on `head.bias` | **FIXED** (was 1e-4: the yaml value, which `tune_medical.py` overwrites) |
| 17 | Learning rate | **ISIC2018 0.008** (NCT/OCT 0.0625) (p. 6) | `tune_medical.py`: lr = 0.128/256 × batch 16 = 0.008 | **0.008** | **FIXED** (was 1e-3: the yaml value, which is overwritten) |
| 18 | Schedule | cosine, 10-epoch warm-up, 100 epochs (p. 6) | WarmupCosine, stepped per epoch | linear warm-up 10 % (300 it), then cosine to 3,000 it, stepped per iteration | MATCH (3,000-iteration protocol) |
| 19 | Gradient clipping | max norm 5.0 (p. 6) | `CLIP_GRAD 5.0` | 5.0 (harness) | MATCH |
| 20 | Batch | 16 labeled + 48 unlabeled (p. 6) | 16 × `UNLABEL_MULTIPLIER` 3 | 16 + 32 | DEVIATION-KEPT (shared protocol) |
| 21 | Augmentation | resize shorter side to 256, random crop 224, horizontal flip (p. 6); test pipeline not stated | (VPT data pipeline; no transform file in the release) | our weak aug at 256 (h-flip + reflect-pad random crop, full field of view), then bilinear resize to 224 inside the model; evaluation is the shared 256 input resized to 224; unlabeled data uses the same weak view (paper: one view) | DEVIATION-KEPT. Both are flip + random-translation crops. A paper-style 224 crop would need a matching centre crop at test time, which breaks the shared evaluation input (256, full view, resized internally) required by the protocol. |
| 22 | Input / classes | 224 RGB; 7–9 classes | — | 256 grayscale ×3 → 224; 2 classes | DEVIATION-KEPT (shared protocol) |
| 23 | Mixed precision | — | bf16 autocast | bf16 autocast (harness) | MATCH |
| 24 | Inference | DPS heads and PAC dropped; ISP active (Fig. 5, p. 5; §5.3, p. 8) | main head | main head, ISP active, unperturbed prompts | MATCH |
| 25 | Length / labels | 100 epochs; ISIC 20 % labels, 5-fold CV (pp. 5–6) | — | 3,000 it; 20 % labeled split; validation-only selection; test never used for selection | DEVIATION-KEPT (shared protocol) |

## Changes made
- `make_optimizer`: lr 1e-3 → **0.008**, weight decay 1e-4 → **0.01**, no weight decay on the main-head bias. The first spec read `BASE_LR`/`WEIGHT_DECAY` from the yaml, but `tune_medical.py` overwrites both (`lr = 0.128/256 × 16`, `wd = 0.01`), and the paper (p. 6) confirms 0.008 / 0.01 for ISIC2018.
- Module docstring updated.

## Materiality
The LR is now 8× higher and the weight decay 100× higher. That changes the optimisation trajectory of every trainable parameter, so **all existing PromptMatch full runs must be redone.**

## Smoke test (1 GPU; PCOSGen fold 0; 200 it, eval every 50)
| it | CE (labeled) | DPS | PAC | U_DPS | val bACC |
|---|---|---|---|---|---|
| 50 | 0.128 | 9.60 | 0.014 | 3.61 | 0.782 |
| 100 | 0.002 | 12.54 | 0.019 | 3.97 | 0.805 |
| 150 | 0.106 | 10.84 | 0.009 | 3.89 | 0.828 |
| 200 | 0.016 | 10.51 | 0.011 | 3.58 | **0.835** |

Training is stable at the new LR and val bACC rises monotonically. The run directory was deleted afterwards.
