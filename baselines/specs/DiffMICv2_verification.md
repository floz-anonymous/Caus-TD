# DiffMIC-v2: verification against the full paper

> **Status (release):** every full run of this method was repeated with the implementation verified below, after this check. The results in the paper and in `results/all_runs.csv` come from those repeated runs, i.e. from the code in this repository. Statements below about earlier code and interim numbers describe the state before the check.

Paper: Y. Yang, H. Fu, A. I. Aviles-Rivero, Z. Xing, L. Zhu, "DiffMIC-v2: Medical Image Classification via Improved Diffusion Network", IEEE TMI 44(5):2244-2255, 2025 (page numbers are journal pages, PDF page = journal page - 2243).
Official code: github.com/scott-yjyang/DiffMICv2 (`diffuser_trainer.py`, `model.py`, `pipeline.py`, `pretraining/dcg.py`), as summarised in `DiffMICv2.md` (the DCG pre-training loop is only in DiffMIC v1's repo).
Implementation: `baselines/diffmicv2.py`.

**Rule applied where paper and code disagree.** The code differs from the paper in the loss (focal weighting), the epochs (2000 vs 1000), the DCG pre-training recipe (v1 code: lr 1e-3 amsgrad, CE on the fused prior vs paper: lr 2e-4, CE on global and local predictions) and the initial y_T. It cannot be shown to be the code behind the reported tables, so we follow the **paper** and use the code only where the paper is silent (denoiser layout, ConditionalConv, DDIM details). The code variants stay available as options (`--opt focal=1`, `--opt prior=logits`).

**MMD / other regularisers: the paper has none.** The only diffusion objective is the noise-estimation MSE (Eq. 1, p. 2246; Eq. 9, p. 2249; "We employ the noise estimation loss by mean squared error (MSE)", p. 2247). The MMD terms of DiffMIC v1 are not in v2 (paper or code). The code's focal weighting is not in the paper either.

| # | Component | Paper says | Official code | Our implementation (now) | Status |
|---|---|---|---|---|---|
| 1 | DCG global stream | global encoder τ_g → 1×1 conv saliency map; ŷ_g = average response (Sec. III-C1, p. 2247) | ImageNet ResNet-18 trunk, Conv1×1(512→C), top-t% mean with t = 100% | same (ResNet-18 ImageNet, 8×8 CAM at 256 px) | MATCH |
| 2 | ROI retrieval | top-K ROIs by saliency, following GMIC [61]; six 32×32 patches (p. 2247, p. 2250) | greedy max-window on min-max-normalised CAM, window = 1 cell | greedy top-K cells (window = 1 cell, equivalent), crops from channel 0 | MATCH |
| 3 | Local stream + gated attention | α_k = softmax(wᵀ(tanh(V r_k) ⊙ sigm(U r_k))), z = Σ α_k r_k, ŷ_l = one linear layer (Eqs. 2–3, p. 2248) | ResNet-18 local trunk; U, V: 512→128; w: 128→1 | same | MATCH |
| 4 | DCG pre-training | Adam **lr 2e-4**, batch 64, **100 epochs**, CE on **both the global and the local predictions** (Sec. IV-B, p. 2250) | (v1 code) Adam 1e-3 amsgrad, CE on the fused prior, 10 epochs (placental config) | Adam 2e-4, 100 epochs on the labeled split at batch 16 (2,200 iterations on PCOSGen fold 0), CE(ŷ_g) + CE(ŷ_l) | FIXED (was 600 iterations, lr 1e-3 amsgrad, CE(ŷ_f)); batch 16: DEVIATION-KEPT (shared protocol) |
| 5 | DCG during diffusion | pre-trained and frozen (Fig. 1 caption, p. 2247) | frozen, eval, no_grad | same | MATCH |
| 6 | Distance matrix | d_ij = \|i − j\|/(N_p − 1) (Eq. 4, p. 2248) | same | same, N_p now a separate option from K (both 6) | MATCH |
| 7 | Dense guidance map | m_ij = (1 − d_ij) ŷ_g + d_ij ŷ_l on the prior **probability vectors** (Eq. 5, p. 2248: "we expand the probability vectors ŷ_g and ŷ_l") | raw (un-softmaxed) logits | softmax(ŷ_g), softmax(ŷ_l) | FIXED (was raw logits; this also puts M on the same [0, 1] scale as the one-hot y_0) |
| 8 | Image feature prior F | Transformer encoder (EfficientSAM) on the raw image + CNN encoder (ResNet-18) on the ROIs, trained end-to-end; F = Σ Q ⊙ [F_raw, F_roi^1..K], Q ∈ R^{H×(K+1)} learnable (Eq. 6, p. 2248; p. 2250) | same, Q softmax-normalised over the K+1 sources | shared frozen ImageNet ResNet-101 body for both, + trainable Conv1×1/Linear (2048→H) + BN; Q softmax-normalised | Encoders: DEVIATION-KEPT (shared protocol). Q: MATCH (code parameterisation of the learnable Q) |
| 9 | Latent dimension H | 6144 (Table V, p. 2252) | 6144 | 6144 | MATCH |
| 10 | Heterologous forward process | y_0 broadcast to C×N_p×N_p; y_t = √ᾱ_t y_0 + √(1−ᾱ_t) ε; each point's t sampled independently from U[0, T−1] (Eq. 7, Alg. 1, p. 2249) | same | same (one-hot y_0) | MATCH |
| 11 | N_p, K | N_p = 6 (Fig. 4, p. 2252); K = 6 ROIs (Table V) | 6, 6 | 6, 6 | MATCH |
| 12 | Denoiser | ε_θ = D(E(f([y_t, M]), F, t), t), f = 1×1 conv projection, per-point timestep embedding; called a "UNet" without layer details (Eq. 8, p. 2249) | `ConditionalModel`: 3 ConditionalConv2d (1×1 conv ⊙ per-cell timestep embedding) + BN + softplus, × F after the first, 1×1 output conv | the code's `ConditionalModel` | MATCH (paper gives no layer-level detail; code realisation) |
| 13 | Diffusion loss | L_ε = ‖ε − ε_θ(y_t, M, F, t)‖² (Eq. 9, p. 2249); no MMD, no weighting | focal weight w = 1 + 10(1 − p_true)¹ on the MSE | plain MSE (mean over batch, classes and grid points); `--opt focal=1` restores the code's weighting | FIXED (was focal-weighted MSE) |
| 14 | Noise schedule | linear β 1e-4 → 0.02, T = 1000 (p. 2250) | same | same | MATCH |
| 15 | Optimiser / schedule | Adam, lr 1e-3 decayed to **1e-5 with cosine**, batch 64, 1000 epochs (p. 2250) | Adam 1e-3, CosineAnnealing to 1e-5, 2000 epochs | Adam 1e-3, cosine 1e-3 → 1e-5 over the run, no warm-up | FIXED (the harness default decayed to 0 after a 3% warm-up); length: DEVIATION-KEPT (3,000 iterations at batch 16, shared protocol) |
| 16 | Augmentation / input | centre-crop, resize 224, random flipping and rotation (p. 2250) | hflip, RandomRotation(30), 224 | hflip, RandomRotation(30) on the 256-px square cache image | MATCH (size: shared 256-px protocol) |
| 17 | Initial y_T | Alg. 2: `noisy_y = normal(0, 1)`. Eq. 10 writes p(y_T) = N(M, I) (p. 2249) | uniform-random structured map guided_map(U(0,1), U(0,1)) | y_T ~ N(0, I), fixed sampler seed | FIXED (was the code's uniform structured map). The paper is internally inconsistent; N(0, I) is consistent with the zero-mean forward process of Eq. 7 (no prior-shifted mean as in v1/CARD) and with Alg. 2 |
| 18 | Sampler | DDIM, 10 steps, deterministic; timesteps (arange(steps)·T/steps)[::-1]; t shared by all points (Alg. 2, Eq. 10, p. 2249; p. 2250) | diffusers DDIM, η = 0, clip_sample, set_alpha_to_one, leading spacing | same (900, 800, …, 0; x̂_0 clipped to [−1, 1]; final ᾱ = 1) | MATCH |
| 19 | Prediction | y_pred = mean over the N_p × N_p grid (Alg. 2) | same, argmax | same; softmax[:, 1] used as score (harness) | MATCH |
| 20 | Model selection | not stated | best F1 on the **test** list | best validation bacc; test never used | DEVIATION-KEPT (shared protocol) |
| 21 | Data | image + label only, fully supervised | — | labeled split only | MATCH (protocol) |

## Smoke test (PCOSGen fold 0, 200 iterations, eval every 50)

DCG: 2,200 iterations, final CE(g) + CE(l) = 0.004. Diffusion loss 0.99 → 0.37 → 0.24 → 0.20; val bacc 0.64 / 0.56 / 0.65 / 0.69 (best 0.688 at 200). For reference, an intermediate version (all fixes except rows 7 and 15) gave loss 1.22 → 0.34 and best val bacc 0.64 at 200.

## Materiality

Rows 4, 7, 13, 15 and 17 change the training objective, the conditioning prior and the sampler. The X0 runs were produced by the old code (fold 0: val 0.851, test bacc 0.948, AUC 0.998). The effect size is unknown without full runs. **The full DiffMIC-v2 runs must be redone** (about 15–20 min per fold).
