# DiffAug: implementation spec (Zhang et al., ML4H 2023)

## 1. Sources

- **Paper (full text read):** X. Zhang, A. Gangopadhyay, H.-M. Chang, R. Soni, "Diffusion Model-Based Data Augmentation for Lung Ultrasound Classification with Limited Data", *Proceedings of the 3rd Machine Learning for Health Symposium (ML4H 2023)*, **PMLR vol. 225, pp. 664–676**, 2023. The venue is ML4H, not MIDL.
  - Abstract page: https://proceedings.mlr.press/v225/zhang23a.html
  - PDF: https://proceedings.mlr.press/v225/zhang23a/zhang23a.pdf
- **Official DiffAug code:** none. The paper gives no code link, and the authors (GE HealthCare) released none that we could find.
- **The generator it uses is SinDDM** (Kulikov, Yadin, Kleiner, Michaeli, "SinDDM: A Single Image Denoising Diffusion Model", ICML 2023, PMLR 202:17920–17930). The paper takes SinDDM's training hyper-parameters unchanged, so the SinDDM repo is the reference implementation.
  - Code: https://github.com/fallenshock/SinDDM
  - Key files: `main.py` (CLI and defaults), `SinDDM/models.py` (`SinDDMNet`, `MultiScaleGaussianDiffusion`), `SinDDM/functions.py` (`create_img_scales`, `cosine_beta_schedule`), `SinDDM/trainer.py` (`MultiscaleTrainer`).
- **Downstream classifier:** POCOVID-Net (Born et al., *Applied Sciences* 11(2):672, 2021), https://github.com/jannisborn/covid19_ultrasound

**Core idea in one line:** train an unconditional, multi-scale, patch-statistics diffusion model (SinDDM) on each single minority-class image, or on a few images (FewDDM). Sample 32 new variants per model, label them with that class, and add them to the classifier's training set together with standard augmentation.

## 2. Generative model

### 2.1 Conditioning
- **Not class-conditional, not text-conditional, no guidance.** Each model is **unconditional** and is trained on one image (SinDDM) or on 2–3 images of the same class (FewDDM).
- The class label of a synthetic image is the class of the image(s) its generator was trained on. The "image conditioning" is implicit: the model memorises that image's internal patch distribution.
- In the paper only the minority class (bacterial pneumonia) was augmented. Healthy and COVID were not.

### 2.2 Multi-scale forward process (paper Eq. 1)
- Scales are s = 0 … N−1, with s = 0 the coarsest. Each training image is resized (LANCZOS) into a pyramid x^0 … x^{N−1}.
- The blurry version of each scale is x̃^0 = x^0 and x̃^s = up_r(x^{s−1}) for s ≥ 1, where up_r is bicubic upsampling by factor r (the code uses bilinear).
- Forward process:
  `x^s_t = sqrt(ᾱ_t) · ( γ^s_t · x̃^s + (1 − γ^s_t) · x^s ) + sqrt(1 − ᾱ_t) · ε`, with ε ~ N(0, I)
- ᾱ_t follows a **cosine schedule** (Nichol & Dhariwal) with **T = 100** diffusion steps (SinDDM default `--timesteps 100`).
- γ^s_t ∈ [0, 1] is non-increasing in t. In code: σ_t = sqrt(1−ᾱ_t)/sqrt(ᾱ_t) and `γ^s(t) = clip(σ_t / (loss_factor · L_s), 0, 1)`.
  - L_s ("rescale loss") = ‖x^{s+1} − up(x^s)‖₂ / numel, computed once from the pyramid.
  - `loss_factor` = 1.
  - At s = 0 there is no blur mixing.
- **Ideal start step per scale:** `t*_s` = the first t with σ_t > loss_factor · L_{s−1}. Sampling at scale s starts there.
- With `train_full_t=True` (the default), every scale trains on the full t ∈ [0, T).

### 2.3 Pyramid sizes (`create_img_scales`)
- `auto_scale = 50000`: if H·W > 50,000 the image is first shrunk to about 50k pixels. A 256×256 input becomes about 223×223.
- Coarsest short side `small_val` = sqrt(3110 · aspect), clamped to [42, 55]. A square image gives 55.
- Initial `scale_factor = 1.411`.
  - `n_scales = round( log(min_side/small_val) / log(scale_factor) ) + 1`.
  - `scale_factor` is then recomputed so the pyramid spans the range exactly.
- For a 223×223 image this gives **N = 5 scales**: about 55 → 78 → 111 → 157 → 223.

### 2.4 Denoiser network (`SinDDMNet`, dim = 160)
- One fully-convolutional network is shared across all scales. Its receptive field is about 35×35 (the paper says 35×35; a hand count gives about 33).
- Layers:
  - `l1`: Block(3 → 80)
  - `l2`: Block(80 → 160)
  - `l3`: Block(160 → 160)
  - `l4`: Block(160 → 80)
  - `final_conv`: Conv1×1(80 → 3)
- Each **Block(c_in → c_out)**:
  - depthwise Conv5×5 (groups = c_in, pad 2), giving h
  - plus a per-channel bias from the joint embedding: GELU → Linear(32 → 32) → 1×1 conv to c_in, broadcast over space
  - Conv3×3(c_in → c_out) → GELU → Conv3×3(c_out → c_out)
  - residual: output = that + res_conv(x), where res_conv is Conv1×1 when c_in ≠ c_out and identity otherwise
- **Joint (t, s) embedding:** a sinusoidal embedding of t and a sinusoidal embedding of s, combined by an MLP into a 32-d vector that conditions every block. The `multiscale=True` path (`SinEmbTime`, `SinEmbScale`) is required; the `multiscale=False` path is broken in the repo.
- Input and output have 3 channels.
- Prediction target: the paper text says it predicts x^s_0, but the **official code default (`loss_type='l1'`) predicts ε with an L1 loss**: `L = | ε − ε_θ(x^s_t, t, s) |_1` (mean). Re-implement the code version (ε-prediction, L1).

### 2.5 Training (as stated in the paper, identical to SinDDM defaults)

| item | value |
|---|---|
| optimizer | Adam, PyTorch defaults (β = 0.9, 0.999; eps 1e-8; wd 0) |
| initial lr | 1e-3 |
| lr schedule | MultiStep ×0.5 at [20, 40, 70, 80, 90, 110] × 10³ steps |
| steps | **120,000** (`train_num_steps = 120001`) |
| batch size | 32. Each batch item is a random scale s ~ U{0..N−1} and a random t ~ U{0..T−1}; the whole image at that scale, with no cropping. |
| EMA | 0.995 (SinDDM trainer) |
| hardware in paper | V100 |
| precision | fp32 |
| FewDDM | Same procedure, except each iteration first picks one of the 2–3 training images uniformly at random, then builds the batch of noisy variants from that image. |

### 2.6 Sampling
- **Scale 0:** start from pure Gaussian noise at t = T = 100 and run ancestral DDPM down to t = 0. That is 100 network evaluations.
- **Scale s ≥ 1:**
  - Bilinearly upsample the previous sample, giving x_prev.
  - Noise it with q_sample to t = t*_s − 1.
  - Run reverse steps from t*_s − 1 down to 0, with **re-blurring**: x̂_{t−1} = γ_{t−1} · x_prev + (1 − γ_{t−1}) · x̂_0. During sampling γ is additionally clamped to [0, 0.55].
  - The posterior variance at s > 0 is (1−ω)·0 + ω·(1−ᾱ_{t−1}) with ω = 0 (the default), so finer scales are effectively deterministic once the starting noise is drawn.
- **No guidance** (no CFG, no CLIP).
- About 100 + Σ_s t*_s evaluations, i.e. roughly 150–250 forward passes of a tiny conv net per sample.
- Batch size 16 for sampling (default). Output size equals the training size (`scale_mul = (1, 1)`).

### 2.7 How many images, and filtering
- **Per generator model: 32 synthetic samples.**
- Paper: 8 single-image SinDDMs, one per pneumonia *still image* in the whole dataset (pneumonia video frames were never used for generator training). Each model gave 32 samples, which went into the training fold(s) containing the source image. That is about 256 synthetic pneumonia images over all folds and fewer per fold.
- FewDDM: in the 3 of 5 folds that contained more than one pneumonia still image, one FewDDM was trained on all of them. The same number of synthetic images as in the SinDDM setting was added.
- **No filtering or curation** of synthetic samples is described. A sonographer reading (fake-detection rate) was used only for evaluation.
- Reported image quality, used for evaluation only: SIFID 0.38 for SinDDM vs 1.16 for SinGAN; SSIM 0.43 vs 0.23.

## 3. Downstream classifier and recipe (paper)

- **POCOVID-Net:**
  - backbone: VGG-16 (ImageNet), conv trunk
  - head: Dense(64) → ReLU → Dropout(0.5) → BatchNorm → Dense(3) → softmax
  - only the last 3 layers are fine-tuned (about 2.4 M trainable, 12.4 M frozen parameters), starting from the pre-trained POCOVID-Net weights
  - input 224×224
- **Loss:** cross-entropy. No class weighting is mentioned.
- **Optimizer:** Adam. The lr is not stated in the DiffAug paper; the POCOVID-Net repo default is 1e-4.
- **Schedule:** 40 epochs, batch size 8, early stopping.
- **"Regular" augmentation:** rotation ≤ 10°, translation ≤ 10%, horizontal and vertical flips.
- **Best configuration:** synthetic plus regular augmentation, for SinGAN, SinDDM and FewDDM alike.
- **Protocol:**
  - 5-fold CV split at patient level.
  - Only 25% of the pneumonia data in each training fold is kept, to create class imbalance.
  - Synthetic images are added to the training fold only.
  - Metrics: per-class precision, recall and F1; accuracy; balanced accuracy.
- **Headline result** (balanced accuracy): 0.77 with no augmentation; 0.80 with regular augmentation; 0.84 with SinDDM plus regular; **0.90 with FewDDM plus regular**.

## 4. PyTorch re-implementation plan

1. **Pyramid builder.** Port `create_img_scales` from §2.3: LANCZOS resize, compute `n_scales` and the adjusted factor, and compute `L_s` for each consecutive pair.
2. **Schedules.**
   - Cosine β with T = 100.
   - σ_t, then `γ[s, t] = clip(σ_t / L_s, 0, 1)` for s < N−1, then `t*_s` (see §2.2).
3. **Network.** `SinDDMNet(dim=160, multiscale=True)` exactly as in §2.4, with the joint (t, s) embedding.
4. **Training step.**
   - Sample s and t, and a batch of 32 copies of image x^s.
   - If s > 0, form x_mix = γ_{s,t} · up(x^{s−1}) + (1−γ_{s,t}) · x^s.
   - Compute x_t = sqrt(ᾱ_t) · x_mix + sqrt(1−ᾱ_t) · ε.
   - Loss = L1(ε_θ(x_t, t, s), ε).
   - Optimizer: Adam 1e-3 with MultiStep(×0.5), and EMA 0.995.
5. **Sampler.** As in §2.6, using the EMA weights.
6. **Data format.** Images go in at [−1, 1] with 3 channels. Our grayscale-replicated input is fine: use channel 0 or the channel mean afterwards and re-replicate, so the 3 channels stay identical.

The simplest faithful route is to **vendor the official SinDDM repo** rather than rewrite it: call `main.py --mode train` per seed image, then `--mode sample`. Only the dataset folder layout needs a wrapper.

## 5. Adaptation to our setting (PCOM vs normal, about 200–300 labeled images per fold)

What differs from the paper:
- We have hundreds of labeled training images per fold, not 2–8 seed stills.
- Our task is binary.
- Our classifier is the shared frozen ImageNet ResNet-101 (body) + trainable 1×1 reduction + heads, trained for 3,000 iterations with labeled batch 16.

**Recommended faithful configuration (primary):**
1. **Which class to augment.** Augment the **minority class among the labeled 20% of the fold**. This matches the paper, which augments the class that is short of data. If the labeled set is balanced (ratio < 1.2), augment both classes with equal synthetic counts and report this as a declared deviation.
2. **Generator type: SinDDM, with K = 8 seed images per augmented class.**
   - Draw the seeds uniformly at random from that fold's labeled training images, with a fixed seed per fold.
   - Train one SinDDM per seed image. K = 8 matches the paper's 8 generators.
   - Generator training uses **only labeled training images of that fold**: never unlabeled-pool images, never validation or test images.
3. **Samples:** **32 per generator, giving 256 synthetic images per augmented class per fold.** This matches the paper's 8 × 32.
4. **Resolution.** Keep SinDDM's `auto_scale = 50000`, so a 256² image trains at about 223² with 5 scales. Resize synthetic outputs back to 256×256 (bicubic) and replicate to 3 channels.
5. **Steps.** The paper's 120k steps cost about 8 × 5 = 40 SinDDM trainings per class per 5-fold run (see §6). **Feasible faithful variant:** **40k steps** with lr milestones scaled by 1/3, i.e. ×0.5 at [6.7, 13.3, 23.3, 26.7, 30, 36.7] × 10³. Keep batch 32, lr 1e-3 and T = 100. State in the paper that "SinDDM steps were reduced from 120k to 40k; all other hyper-parameters as in Zhang et al./Kulikov et al." Sampling steps are left unchanged (T = 100 plus the per-scale t*_s), because sampling is cheap.
6. **Alternative if even this is too slow: FewDDM.** Train one FewDDM per augmented class per fold on 3 random labeled images, and generate 256 samples. The paper found FewDDM gave the best downstream result, but it is described only for 2–3 images, so do not feed it all ~100+ class images (that is outside what the paper tested).
7. **Filtering:** none, as in the paper.
8. **Classifier (fairness override).**
   - Use our common classifier: ImageNet ResNet-101, frozen body, trainable 1×1 reduction + heads, 3,000 iterations, batch 16, same optimizer and lr as all other baselines.
   - The training set is the labeled real images plus the synthetic images, which are treated as labeled samples.
   - Sampling:
     - Draw each batch uniformly from the union of real and synthetic images. This is how the paper adds the images to the fold.
     - Do not oversample synthetic images.
   - **Apply the paper's "regular" augmentation** (rotation ≤ 10°, translation ≤ 10%, horizontal and vertical flips) to both real and synthetic images. This was the best configuration in the paper.
   - Use CE loss without class weights, matching the paper.
   - Note in the methods that DiffAug's original classifier (POCOVID-Net / VGG-16, 40 epochs, batch 8) was replaced by the shared ResNet-101 protocol for comparability.
9. **Never** let synthetic images from fold k's generators enter fold j ≠ k. Generators are re-trained per fold because the labeled subset differs per fold.

## 6. Compute estimate (one modern GPU, e.g. A100 or V100 class)

The net is tiny (about 1–2 M parameters, about 1–3 GFLOP per 223² forward pass at batch 1). Training is bound by kernel launches and memory bandwidth.

- **SinDDM training, 120k steps, batch 32:** about 1.5–3 h per seed image on a V100 (rough estimate, about 50–90 ms/step). With 8 seeds per class, 1 augmented class and 5 folds, that is 40 models, or **60–120 GPU-h per full CV run**.
- **40k-step variant:** about 0.5–1 h per model, or **20–40 GPU-h per CV run**, which is about 4–8 GPU-h per fold.
  - Models are independent, so they can run in parallel. Several fit on one GPU at once, since each uses only about 2–4 GB.
  - With the ≤ 3 GPU limit, expect about 7–14 h wall-clock.
- **FewDDM alternative:** 1 model per class per fold, about 0.5–1 h (40k steps) or 1.5–3 h (120k steps).
- **Sampling:** 32 samples per model is about 1–2 min.
- **Classifier:** same as our default: 3,000 iterations with a frozen ResNet-101 body, about 5–10 min per fold. The dataset grows by about 256 images, which does not change the iteration count.
- **Inference:** identical to the plain classifier (no diffusion at test time).

These step times are estimates. Time 500 steps on the target GPU before committing.

## 7. Pitfalls

- **Paper vs code target mismatch.** The paper says the denoiser predicts x_0, while the code predicts ε with an L1 loss. Use the code version.
- **The broken `multiscale=False` path in `SinDDMNet`.** Always construct it with `multiscale=True`.
- **Leakage.** Generators must see only labeled training images of the current fold. Synthetic images must never be used for validation or model selection.
- **Single-image memorisation.** SinDDM outputs are close variants of one image (SSIM about 0.43 to the source). With K = 8 seeds the extra diversity is limited, and gains may be small when about 100+ real images per class already exist. The paper's gains were largest at 25% minority data, so expect a smaller effect in our setting and report it honestly.
- **Ultrasound fan geometry.** The small receptive field can lose global structure such as the sector mask and pleural line; for us, the ovary boundary or the sector edge. The paper notes FewDDM sometimes drops the pleural line or chest wall. Optionally re-apply the original sector mask to the samples, but only as a stated deviation.
- **Grayscale.** SinDDM is hard-coded to 3 channels. Replicated channels can drift apart slightly in samples, so collapse to one channel and re-replicate.
- **auto_scale.** Training at about 223² while classifying at 256² requires a resize. Do not disable `auto_scale` without re-checking `n_scales`.
- **Seeds.** Fix the seed-image selection seed, the generator seed and the sampling seed per fold for reproducibility.
- **POCOVID-Net lr.** The DiffAug paper does not state it. Irrelevant if the shared classifier recipe is used.
