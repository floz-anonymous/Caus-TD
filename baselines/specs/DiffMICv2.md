# DiffMIC-v2: implementation spec (Yang et al., IEEE TMI 2025)

> **Superseded in part (2026-11-21):** the full paper is now available and was checked item by item in `DiffMICv2_verification.md`. Where this spec (built from the code only) and the verification differ, the verification and `baselines/diffmicv2.py` are authoritative.

## 1. Sources

- **Paper:** Y. Yang, H. Fu, A. I. Aviles-Rivero, Z. Xing, L. Zhu, "DiffMIC-v2: Medical Image Classification via Improved Diffusion Network", *IEEE Transactions on Medical Imaging* 44(5):2244–2255, 2025. DOI 10.1109/TMI.2025.3530399 (PubMed 40031019).
  - IEEE page: https://ieeexplore.ieee.org/document/10843287
  - **We did not obtain the full text.** The paper is closed access: Semantic Scholar and OpenAlex list no open-access PDF, it is not on arXiv, and the HKUST portal links only to the DOI. The README's arXiv link (2506.02327) points to a different paper (MeWM).
  - **This spec is therefore built from the official code** (complete for training and inference), the official framework figure (`assets/framework.png`) and the abstract.
  - If the PDF becomes available, re-check §3.5 (loss) and §3.6 (schedule) against the paper's equations and implementation-details paragraph.
- **Official code:** https://github.com/scott-yjyang/DiffMICv2 (PyTorch Lightning 2.0.8, diffusers 0.20.2, torch 1.13). Key files:
  - `diffuser_trainer.py`: LightningModule; training step, focal diffusion loss, dense guidance map, validation and sampling, optimizer.
  - `model.py`: `ConditionalModel` (denoiser and image encoders), `ConditionalConv2d`, `SamEncoder`, `ResNetEncoder`.
  - `pipeline.py`: `SR3scheduler` (a DDIMScheduler subclass) and `SR3Sampler.sample_high_res`.
  - `pretraining/dcg.py`, `pretraining/modules.py`, `pretraining/tools.py`: DCG auxiliary prior model (frozen).
  - `configs/placental.yml`, `option/diff_DDIM.yaml`: hyper-parameters.
  - `utils.py`: label casting, metrics, optimizer factory.
  - `dataloader/loading.py`: transforms.
- **Predecessor:** DiffMIC (MICCAI 2023), https://github.com/scott-yjyang/DiffMIC and arXiv:2303.10610. Its `diffusion_trainer.py` contains the DCG **pre-training** loop, which DiffMIC-v2's repo omits (v2 only loads `pretraining/ckpt/placental_aux_model.pth`).

**Core idea in one line:** a frozen dual-granularity classifier (DCG) produces a global prior and a local (ROI) prior, laid out as a C×K×K "dense guidance map". A diffusion model denoises a K×K grid of one-hot label vectors in which each cell has its own timestep ("heterologous" diffusion). The noise is predicted conditioned on that map and a gated fusion of global-image and ROI embeddings. At test time, 10 DDIM steps are run and the grid is averaged into class scores.

## 2. Notation and shapes (binary case: C = 2; K = num_k = 6)

- B = batch size; input x is (B, 3, H, W), with H = W = 224 in the code.
- ŷ_g, ŷ_l are (B, C): global and local prior **logits** from DCG. They are not softmaxed in v2.
- ŷ_f = ½(ŷ_g + ŷ_l): fused prior logits. They are used only for the loss weight.
- y_0 is (B, C): **one-hot** label. `cast_label_to_one_hot_and_prototype` returns (one-hot, logit-prototype), and v2 uses the one-hot. `label_min_max` is unused.
- The grid is K×K = 6×6 = 36 cells per sample.

## 3. Pipeline

### 3.1 DCG auxiliary prior model (frozen during diffusion training)
Ported from GMIC. `experiment_parameters`: cam_size (7, 7), K = 6, crop_shape (32, 32), post_processing_dim 512, percent_t 1.0, use_v1_global True.

1. **Global network.**
   - Trunk: torchvision **ResNet-18, ImageNet-pretrained**, all children except avgpool and fc, applied to the 3-channel normalised image. Output: (B, 512, 7, 7) for a 224 input.
   - Head: Conv1×1(512 → C, no bias), giving the saliency/CAM map A of shape (B, C, 7, 7).
   - **ŷ_g = top-t% mean of A per class.** With percent_t = 1.0 this is plain global average pooling.
2. **ROI retrieval (greedy, non-differentiable).**
   - Per class, min-max normalise A, then sum over classes to get a (B, 1, 7, 7) map.
   - Crop window in CAM coordinates = round(32·7/224) = 1, i.e. a single cell.
   - Repeat K = 6 times: take the argmax of avg_pool(window, stride 1), record its upper-left position, and mask that window to 0.
   - Map positions to image coordinates as round(pos/7 · H).
   - Crop **32×32 patches from channel 0** of the normalised image with the upper-left method. Pad out-of-range areas with the image minimum.
   - Patches: (B, K, 32, 32).
3. **Local network.**
   - A separate **ImageNet ResNet-18** trunk on each patch (expanded to 3 channels), followed by spatial mean, giving h of shape (B, K, 512).
4. **Gated-attention MIL** (Ilse et al.):
   - `a = softmax_k( w^T [ sigmoid(U h_k) ⊙ tanh(V h_k) ] )`, with U, V: 512→128 (no bias) and w: 128→1 (no bias)
   - z = Σ_k a_k h_k
   - ŷ_l = Linear(512 → C, no bias)(z)
5. ŷ_f = 0.5 (ŷ_g + ŷ_l).
6. DCG returns (ŷ_f, ŷ_g, ŷ_l, patches, a, A).

**DCG pre-training** (not in the v2 repo; recipe from DiffMIC v1 `nonlinear_guidance_model_train_step` and the v2 config `aux_cls` / `aux_optim`):
- Loss: CE(ŷ_f, y).
- Optimizer: Adam, lr 1e-3, amsgrad = True, wd 0, eps 1e-8.
- Epochs: `n_pretrain_epochs` = 10 (placental config). v1 used 15 epochs and aux lr 2e-4 for ISIC and APTOS.
- `joint_train: True` appears in the config, but the v2 trainer keeps DCG in eval mode with `torch.no_grad()`, so **DCG is frozen** in v2 (the framework figure marks it frozen).

### 3.2 Dense guidance map M (`guided_prob_map`)
- For cell (i, j) of the K×K grid, with d = |i − j|:
  `M[b, c, i, j] = (1 − d/(K−1)) · ŷ_g[b, c] + (d/(K−1)) · ŷ_l[b, c]`
- So the diagonal equals ŷ_g, and the two anti-diagonal corners (0, K−1) and (K−1, 0) equal ŷ_l. The code also sets these explicitly.
- M has shape (B, C, K, K).

### 3.3 Heterologous forward diffusion (training)
- Noise schedule: DDPM **linear β from 1e-4 to 0.02, T = 1000** (`diffusers.DDIMScheduler` base, `num_train_timesteps = 1000`).
- Broadcast y_0 to every cell: y_map is (B·K², C).
- Draw **an independent timestep per cell**, t ~ U{0, …, 999} with shape (B·K²,). Draw independent noise ε ~ N(0, I) with shape (B·K², C).
- Forward step: `y_t = sqrt(ᾱ_t) · y_0 + sqrt(1 − ᾱ_t) · ε`. This is standard DDPM. **Unlike DiffMIC v1 / CARD, the mean is not shifted towards the prior.**
- Reshape y_t to (B, C, K, K). Cells along the grid therefore carry the same label at different noise levels. This is the "heterologous diffusion process" in the latent (grid) space.
- Network input: `y_in = concat([M, y_t], dim=1)`, shape (B, 2C, K, K).

### 3.4 Denoiser ε_θ and image-feature prior F (`ConditionalModel`)
- **Global image encoder (`SamEncoder`).** The **EfficientSAM ViT-S** image encoder (embed dim 384, 6 heads), built at image_size 224, outputs a (B, 384, h, w) feature map. Then Conv1×1(384 → D) → adaptive avg-pool → flatten → BatchNorm1d(D), giving f_g of shape (B, D).
  - The authors call a locally modified `build_efficient_sam_vits(image_size=224)` that is not in upstream EfficientSAM; upstream takes no arguments and loads `weights/efficient_sam_vits.pt`.
  - The encoder is trainable: its parameters go to the optimizer, and the figure marks it learnable.
- **ROI encoder (`ResNetEncoder`, local = True).** A torchvision `resnet18()` (**random init** in `model.py`: no pretrained flag) without fc, applied to the K DCG patches (32×32, expanded to 3 channels). Then avgpool → Linear(512 → D) → BatchNorm1d(D), giving f_l of shape (B, K, D).
- **Gated fusion.**
  - X = concat([f_g, f_l]) along a new axis: (B, D, K+1) = (B, D, 7).
  - Learnable `cond_weight` W of shape (1, D, 7), initialised randn.
  - **F = Σ_{k=1..7} softmax_k(W)[:, :, k] · X[:, :, k]**, giving (B, D). The weights are per-channel softmaxed over the 7 sources.
- **Denoiser** (1×1 convs over the K×K grid, so each cell is an MLP; D = `feature_dim` = **6144**):
  - `ConditionalConv2d(cin, cout, n_steps = 1001)`: out = Conv1×1(x) ⊙ γ(t), where γ = `nn.Embedding(1001, cout)` (weights init U(0, 1)) is looked up **per cell** from that cell's own timestep, giving (B, cout, K, K).
  - Layer by layer:
    - h = softplus(BN2d(CC1(y_in, t))), with CC1: 2C → D
    - h = h ⊙ F[:, :, None, None]
    - h = softplus(BN2d(CC2(h, t))), with CC2: D → D
    - h = softplus(BN2d(CC3(h, t))), with CC3: D → D
    - ε̂ = Conv1×1(D → C)(h), shape (B, C, K, K)
  - The skip connection in the unused `DenoiseUNet` class is **not** used by `ConditionalModel`. The `attn` argument (outer product of DCG attention weights) is passed in but **unused**.

### 3.5 Loss (`diffusion_focal_loss`)
- `p_b = softmax(ŷ_f[b])[y_b]`: fused DCG prior probability of the true class.
- `w_b = 1 + α · (1 − p_b)^γ`, with **α = 10, γ = 1**.
- **L = mean_{b, c, i, j} [ w_b · (ε̂ − ε)² ]**
- This is the only loss: there is no CE term, and **no MMD term in v2 code**. `compute_mmd` exists in `utils.py` but is never called; DiffMIC v1 used MSE + 0.5·[MMD(ε, ε̂_g) + MMD(ε, ε̂_l)].
- If the paper describes an MMD or other regulariser, it is not in the released code. Follow the code and note this.

### 3.6 Optimisation (official config)

| item | value |
|---|---|
| trainable | `ConditionalModel` only: EfficientSAM ViT-S, ResNet-18 ROI encoder, projections and BNs, cond_weight, denoiser. DCG frozen. |
| optimizer | Adam, lr **1e-3**, β = (0.9, 0.999), eps 1e-8, wd 0, amsgrad False |
| lr schedule | CosineAnnealingLR, T_max = n_epochs, eta_min = 0.01·lr = 1e-5, stepped per epoch |
| epochs | **2000** (placental); batch **64** |
| grad clip | `grad_clip: 1.0` is in the config but **not applied** (no `gradient_clip_val` in the Trainer) |
| EMA | `ema: True` in the config but **not implemented** in the v2 trainer |
| precision | fp32, 1 GPU |
| augmentation (train) | CropCenterSquare → Resize 224 → RandomHorizontalFlip → RandomRotation(30) → ToTensor → ImageNet Normalize |
| test transform | CropCenterSquare → Resize 224 → Normalize |
| validation | every 5 epochs on the **test list**; checkpoint keeps the best macro-F1. This is test-set model selection; do not replicate it. |

### 3.7 Inference (`validation_step` + `SR3Sampler.sample_high_res`)
1. Run DCG to get ŷ_g, ŷ_l, the patches, and M (§3.2).
2. **Initialise y_T = guided_prob_map(U(0,1)^{B×C}, U(0,1)^{B×C})**: the same diagonal-interpolation structure filled with uniform random "priors", not Gaussian noise.
3. **DDIM, 10 steps** (`num_test_timesteps: 10`, η = 0).
   - The diffusers `DDIMScheduler` defaults apply: ε-prediction, `clip_sample = True` (x̂_0 clipped to [−1, 1]), `set_alpha_to_one = True`, leading spacing, so t ∈ {900, 800, …, 0}.
   - At sampling time **all cells share the same t**.
   - Each step calls the full `ConditionalModel`, including both image encoders. They could be cached, since they do not depend on t.
4. ŷ_0 is (B, C, K, K). **Average over the K² cells** to get scores of shape (B, C).
5. **Predicted class = argmax.** AUROC in the code is computed on these raw averaged scores against the one-hot labels. For binary AUROC, use score[:, 1] or softmax(score)[:, 1]; this is a monotone choice, but keep it consistent.

Single stochastic pass: no ensembling over multiple y_T draws.

## 4. PyTorch re-implementation checklist

1. **DCG module** exactly as in §3.1. Port `tools.get_max_window`, `generate_mask_uplft` and `crop_pytorch`. The crop loop over B·K is Python-level, which is fine at B = 16.
2. **DCG pre-training:** CE on ŷ_f, Adam(lr 1e-3, amsgrad), then freeze (`eval()` + `no_grad`).
3. **Dense map** (§3.2). Vectorise it: build the (K, K) weight matrix once.
4. **Scheduler:** `diffusers.DDIMScheduler(num_train_timesteps=1000, beta_start=1e-4, beta_end=0.02, beta_schedule="linear")`. Use `add_noise` with per-element timesteps over (B·K², C); `set_timesteps(10)` for sampling.
5. **`ConditionalModel`** (§3.4) with D = 6144 and the per-cell timestep embedding.
6. **Loss** (§3.5) and **optimizer/schedule** (§3.6).
7. **Sampler** (§3.7): uniform structured y_T, 10 DDIM steps, mean over the grid, argmax.

## 5. Adaptation to our setting

Our setting: binary PCOM vs normal; 256×256 grayscale replicated to 3 channels; about 200–300 labeled images per fold (20%); 3,000 iterations at batch 16; shared ImageNet ResNet-101 (frozen body + trainable 1×1 reduction + heads); same splits.

**Recommended configuration.** Faithful to the method structure; the deviations are listed explicitly.

| component | official | ours | faithful? |
|---|---|---|---|
| C | 4 (placental) | 2 | yes |
| input size | 224 | **256**, same as all baselines. CAM becomes 8×8; crop window round(32·8/256) = 1 cell; K = 6 still valid. | minor |
| DCG trunks | 2× ImageNet ResNet-18 | **Keep ResNet-18 (ImageNet) for DCG.** DCG is the method's prior generator, not "the classifier". Pre-train on the labeled 20% only. | yes |
| DCG pre-training | 10 epochs, Adam 1e-3 amsgrad, CE(ŷ_f) | **600 iterations** at batch 16 (≈ 10 epochs of 250 images), Adam 1e-3 amsgrad, CE(ŷ_f), same augmentation as below. Then freeze. | yes |
| global image encoder for F | EfficientSAM ViT-S (trainable) | **ImageNet ResNet-101 body, frozen**, + trainable Conv1×1(2048 → D) + GAP + BN1d. This is our shared-encoder rule. | deviation (declared) |
| ROI encoder for F | ResNet-18 random init (trainable) | **The same frozen ResNet-101 body** on the 32×32 crops (gives a 1×1×2048 map) + its own trainable Linear(2048 → D) + BN1d. Alternative closer to the code: a trainable, randomly initialised ResNet-18. Pick one and declare it; we prefer frozen ResNet-101 for parity. | deviation (declared) |
| D (feature_dim) | 6144 | **6144** (keep). About 113 M denoiser parameters; affordable. | yes |
| diffusion | linear β, T = 1000, per-cell t, one-hot y_0 | same | yes |
| loss | focal-weighted ε-MSE, α = 10, γ = 1 | same | yes |
| optimizer | Adam 1e-3, cosine to 1e-5 | Adam 1e-3, **cosine over 3,000 iterations** (per-iteration step) to 1e-5 | yes (schedule rescaled) |
| iterations / batch | 2000 epochs × bs 64 | **3,000 iterations × bs 16 (labeled)**, shared budget | budget change |
| augmentation | hflip + rot30 | hflip + RandomRotation(30) + ImageNet normalisation of the 3-channel replicated image | yes |
| inference | 10 DDIM steps, uniform structured y_T, mean over grid, argmax | same. Fix the sampler RNG seed per fold. Optionally report the mean over 5 y_T draws as a robustness check, but the primary result is 1 draw. | yes |
| model selection | best F1 on test | **last iterate** (or our common validation protocol). Never the test set. | corrected |

Notes:
- The DCG crops are taken from channel 0. Our 3 channels are identical, so nothing is lost.
- The DCG budget (600 iterations) is in addition to the 3,000 diffusion iterations. State this; the official method also pre-trains DCG separately.
- If the reviewers' fairness rule requires *all* image networks to be ResNet-101, the DCG trunks could also become ResNet-101 (frozen body + trainable 1×1 CAM head; local branch on 32×32 crops). This is a bigger departure; we recommend keeping ResNet-18 DCG as in the code.

## 6. Compute estimate (one A100 or V100 class GPU)

- **Parameters:**
  - denoiser 3 × 6144² ≈ 113 M
  - timestep embeddings 3 × 1001 × 6144 ≈ 18 M
  - projections about 13–25 M
  - DCG 2 × 11 M (frozen)
  - ResNet-101 body 42.5 M (frozen)
- **Memory:** Adam state for about 150 M trainable parameters ≈ 1.8 GB, plus activations. Fits in < 12 GB at batch 16.
- **Training:**
  - DCG pre-training (600 iterations): about 3–5 min.
  - Diffusion training (3,000 iterations at bs 16): about 0.1–0.2 s/iteration, so about **5–10 min**. The frozen ResNet-101 forward on 16 images plus 96 crops is cheap; the denoiser is about 2.7 GFLOP per sample.
- **Inference:** 10 DDIM steps. Cache the image features (they are t-independent) to avoid 10× encoder cost. About 10–20 ms/image, so a few seconds per fold.
- **Total:** about **15–20 min per fold, about 1.5 GPU-h for a 5-fold run**. Running the official full recipe (2000 epochs, bs 64) would be orders of magnitude more and is not needed.

## 7. Pitfalls

- **Paper text unavailable.** The loss in the code (focal-weighted MSE, no MMD) may differ from the paper's equations. The code is the ground truth we can cite: "implemented following the official code release".
- **Priors are raw logits.** M is built from un-softmaxed DCG logits, which are unbounded, while y_0 is one-hot in [0, 1]. Keep this to stay faithful, but watch for scale blow-ups if DCG overfits the small labeled set (very large logits). A logged sanity check on |ŷ| is cheap.
- **Per-cell timesteps in training, shared t in sampling.** Implement the embedding lookup per cell (`gamma.reshape(B, K², D)`), and make sure the timestep vector's ordering matches the `view(B, K², C) → permute → reshape(B, C, K, K)` used for y_t and ε.
- **y_T is uniform-random structured, not N(0, I).** Using Gaussian y_T changes results.
- **DDIM `clip_sample=True`** is the diffusers default and is active in the official code. Keep it.
- **BatchNorm in the denoiser:** sampling runs in `eval()`, so BN running statistics come from training over mixed timesteps. Use the same setup; do not switch BN to train mode at test time.
- **Small labeled set and 6144-wide MLP:** overfitting risk. Do not tune D on the test set. If an ablation is needed, report D = 2048 as a secondary result only.
- **DCG frozen after pre-training:** if DCG is weak on 250 images, both the guidance map and the focal weights degrade. Report DCG's own accuracy as a diagnostic.
- **Patch cropping uses `.numpy()` positions:** this is non-differentiable and syncs the GPU. Expected.
- **The official repo hard-codes** `CUDA_VISIBLE_DEVICES='6'`, a test-set validation loader and checkpoint-by-test-F1. Do not copy these.
- **EfficientSAM:** the official code depends on an unreleased modification (`image_size` argument, returns an encoder feature map). This is another reason to substitute our ResNet-101 encoder.
- **Licence:** CC BY-NC 2.0. A re-implementation for research comparison is fine; cite the repo.
