# CystNet: implementation spec (re-implementation baseline)

Moral, Mustafi, Mustafi, Sahana, "CystNet: An AI driven model for PCOS detection using multilevel thresholding of
ultrasound images", Scientific Reports 14:25012, 2024. DOI 10.1038/s41598-024-75964-3. PMCID PMC11499604.
Licence CC BY-NC-ND 4.0 (open access).

## 0. Sources and verification status (read this first)

| Item | Status |
|---|---|
| Full text | **Read in full** (Europe PMC full-text XML of PMC11499604, open access). Equations are images in the XML; the ones the implementation depends on were viewed one by one (Eq. 1, 7-11, 22; inline values for rotation range, Gaussian mu/sigma, zoom range). Figures 1, 4 and 5 were viewed. |
| Official code | **None.** No code-availability statement; the data statement only links the Kaggle dataset. GitHub search for "CystNet" found no matching repository (the only hit is an unrelated 2026 repo, "Age-DMoE-Cystnet"). |
| Dataset in the paper | Kaggle "PCOS detection using ultrasound images" (Choudhari), **train folder only** because train and test overlap: 781 infected + 1,143 not infected = 1,924 images, random 70/30 split, 5-fold CV. That is our **PCOS-US**. Also reported on **PCOSGen** (3,200 healthy / 1,468 unhealthy, all of them, not our PCOM label rule) and MMOTU. Their split is image-level on a heavily augmentation-duplicated dataset, so their numbers (96.5 % FC / 97.8 % RF on Kaggle; 94.4 / 96.1 % on PCOSGen) are leakage-inflated and not comparable to ours. |
| Under-specified in the paper | number of thresholding levels, how the multilevel thresholds are chosen, how the segmentation output is fed to the networks, the Gaussian kernel size, zoom range, structuring element, CAE filter counts/kernel sizes/strides, dense-head widths, dropout rate, learning rate, epochs, batch size, the "rescaling" operator. Everything below that is not in the table of verified facts is marked **INFERRED**. |

## 1. Method as published (VERIFIED unless marked)

Pipeline (Fig. 1): data preprocessing (resize, normalisation, augmentation, segmentation, division) -> feature
extraction with CystNet (InceptionNet V3 + convolutional autoencoder) -> classification, either (A) dense/FC layers
or (B) classical ML classifiers (NB, k-NN, RF, AdaBoost; RF best).

### 1.1 Preprocessing
- Resize to 224 x 224.
- Min-max normalisation (Eq. 1): I' = (I - I_min) / (I_max - I_min), I_max "usually 255".
- Augmentation (Eq. 2-6): rotation theta ~ U[-90°, 90°]; horizontal and vertical flips; zoom Z ~ U[Z_min, Z_max]
  (values not given; **INFERRED [0.8, 1.2]**, the Keras `zoom_range=0.2` idiom); width/height shifts up to 20 %.
  (Fill mode not given; **INFERRED** Keras default "nearest" = border replication.)

### 1.2 Segmentation (Section "Image segmentation", Fig. 4), in this order
1. **Noise filtering**: Gaussian blur, Eq. 7-8, G(i,j) = 1/(2 pi sigma^2) exp(-(i^2+j^2)/(2 sigma^2)),
   **mu = 0, sigma = 0.85** (verified). Kernel size **INFERRED 5 x 5**, kernel renormalised to sum 1.
2. **Contrast enhancement**: global histogram equalisation, Eq. 9:
   T(i) = (L-1)/(N x M) * sum_{j<=i} H(j), L = 256.
3. **Watershed**: gradient magnitude treated as topography (no parameters given). In Fig. 4 its output is only a
   green boundary overlay; no later step consumes it (binarisation in Fig. 4 is applied to the enhanced image).
4. **Binarisation**: Otsu, Eq. 10: T = argmax_t sigma_B^2(t).
5. **Multilevel thresholding** (cites Gopalakrishnan et al. [36]), Eq. 11:
   Segment_i = { p : T_{i-1} <= Intensity(p) < T_i }. Number of thresholds and the threshold-selection rule are
   **not stated**. **INFERRED**: multi-level Otsu (Liao, Chen & Chung 2001), i.e. the direct generalisation of the
   paper's Eq. 10, maximising the between-class variance sum_k w_k (mu_k - mu_T)^2 by exhaustive search over the
   256-bin histogram, **K = 3 classes (2 thresholds)**. Fig. 4 shows the multilevel output as a binary image that is
   whiter than the Otsu binarisation (only the darkest structures, follicles/anechoic background, stay black) ->
   **INFERRED** foreground = Intensity >= T_1 (everything except Segment_1, the darkest class).
6. **Morphological processing**: erosion/dilation/opening/closing, Eq. 12-13, structuring element not given.
   **INFERRED**: opening followed by closing with a 5 x 5 square element (Fig. 4: specks removed, contours smoothed).

### 1.3 Feature extraction ("CystNet", Fig. 5)
- **InceptionNet V3** (Keras, ImageNet-pretrained), "retaining three Inception modules and one grid size reduction
  block, followed by Max Pooling and Global Average Pooling" -> **2048-d** vector (Eq. 14-21: conv + ReLU, max-pool,
  GAP f = 1/(MN) sum X).
- **Convolutional autoencoder** (Fig. 5): Conv1 -> Conv2 -> Conv3 -> Flatten -> Encoding (dense) -> Reshape ->
  DeConv3 -> DeConv2 -> DeConv1. Eq. 22: l_i = sigma(p * w_i + b_i); Eq. 23: decoder y = sigma(sum_{i in L} l_i * w~_i + b);
  Eq. 24: MSE reconstruction loss; trained label-free. Encoding = **1024-d**.
- Fusion: both vectors "rescaled and concatenated" -> "3062 features" (sic; 2048 + 1024 = 3072, a typo).
- Fig. 5 shows the same ultrasound image entering both branches; the paper never states whether the networks see the
  raw, the enhanced or the segmented image. The abstract and contribution 1 say the preprocessing (incl. watershed,
  multilevel thresholding) is for "precise image segmentation" feeding the model.

### 1.4 Classification
- **Approach A** (Eq. 25-31): dense layers with ReLU and dropout, sigmoid output, binary cross-entropy, Adam, 5-fold CV.
- **Approach B** (Eq. 33-38): NB / k-NN / RF / AdaBoost on the CystNet features; RF best.

## 2. Re-implementation (baselines/cystnet.py, registered 'cystnet')

```
x (B,3,256,256) ImageNet-normalised gray -> g = gray in [0,1]                 (harness input; Eq. 1 = to_tensor /255)
[train only] g <- PaperAug(g): rot U[-90,90], hflip p=.5, vflip p=.5, zoom U[.8,1.2], shift U[-.2,.2]^2, border fill
b  = Gauss_5x5,sigma=.85(g)                                                    # Eq. 7-8
e  = HE(b)          T(i) = round(255/(HW) * cumsum H(i)) / 255                  # Eq. 9, per image, 256 bins
t1,t2 = multi-Otsu_K=3(e)                                                       # Eq. 10-11 generalised, exhaustive
m0 = 1[e >= t1]                                                                 # Eq. 11, darkest segment -> 0
s  = close_5(open_5(m0))                                                        # Eq. 12-13
Branch I  (InceptionV3 -> shared encoder): f_I = GAP(Reduce(ResNet101_frozen(norm(e))))      512-d
Branch II (CAE on s):                     f_A = Enc_CAE(s)                                  1024-d
z  = [LN(f_I), LN(f_A)]   (parameter-free per-vector standardisation = "rescaling", INFERRED)  1536-d
logit = Dense(1536->512) ReLU Drop(.5) Dense(512->256) ReLU Drop(.5) Dense(256->1)     (widths/dropout INFERRED)
harness logits = [0, logit]  => softmax(.)[1] = sigmoid(logit); CE on these == BCE (Eq. 31)
```
CAE (INFERRED sizes, 256 input): Conv1 1->32 3x3 s2 ReLU + MaxPool2 (64); Conv2 32->64 3x3 s2 ReLU + MaxPool2 (16);
Conv3 64->128 3x3 s2 ReLU (8); Flatten 8192 -> Dense 1024 ReLU (encoding) -> Dense 8192 ReLU -> Reshape 128x8x8;
DeConv3 ConvT 128->64 4/2 ReLU + Up2 (32); DeConv2 ConvT 64->32 4/2 ReLU + Up2 (128); DeConv1 ConvT 32->1 4/2 sigmoid (256).

Training:
1. `pretrain()`: CAE trained alone with MSE (Eq. 24) on the segmentation maps of the **labeled training split only**
   (harness weak aug + paper aug), Adam lr 1e-3, batch 16, `cae_iters` = 1000 (INFERRED). Then frozen (paper: the CAE
   is a feature extractor trained label-free, the classifier is trained on the extracted features).
2. Main loop (harness, 3,000 iterations, labeled batch 16): BCE; trainable = shared 1x1 reduction + dense head.
   Adam lr 1e-3, no weight decay, constant LR (Keras Adam defaults; the paper only says "Adam") -- INFERRED.
3. Model selection = harness validation bacc (cluster-weighted). Inference: no augmentation, same deterministic
   segmentation pipeline, p = sigmoid(logit).

## 3. Adaptation notes / declared deviations
1. **InceptionV3 -> shared frozen ImageNet ResNet-101 body + trainable 1x1 reduction (512-d)**, for fairness with all
   other baselines (2048-d Inception GAP -> 512-d). Fusion width therefore 1536 instead of 3072.
2. **Input pathway** (INFERRED, the paper is silent): the CNN branch sees the Gaussian+HE-enhanced image (preprocessing
   steps 1-2) and the CAE sees the final multilevel-thresholded + morphologically processed segmentation map, so the
   multilevel-thresholding output is actually consumed by the model. Options `enc_input={enhanced,raw,seg}` and
   `cae_input={seg,enhanced}` switch this.
3. **Watershed omitted**: in the paper its output feeds no later step (Fig. 4 overlay only). Otsu binarisation (step 4)
   is likewise a displayed intermediate; multi-Otsu with K=2 equals it (`levels=2`).
4. Resolution 256 (harness) instead of 224. Harness weak flip/crop is applied before the paper augmentation.
5. **Approach B (RF on features) not used** as the reported head: the harness needs differentiable logits and
   per-step validation selection; Approach A (dense head, sigmoid + BCE) is implemented. 5-fold CV replaced by the
   suite's fixed cluster-level split with validation-only selection.
6. The segmentation pipeline runs on GPU in float32 (autocast disabled) with integer histograms (scatter_add) and
   shift-and-add convolution / max-pool morphology, so it is exact and deterministic (no cuDNN algorithm choice
   involved); identical code is used for training and inference.

## 4. Pitfalls
- PCOS-US class shortcut (file size/brightness) survives segmentation (HE + thresholding change, not remove, global
  appearance); do not read in-domain PCOS-US numbers as evidence.
- Multi-Otsu ties: argmax returns the first maximum -> deterministic. Empty classes are given zero contribution.
- Images with large black borders: the darkest class then contains the border and follicles alike (as in the paper).
- Using the CE on [0, logit] is exactly BCE with sigmoid; do not add a second logit.
- The CAE must not see val/test images during pretraining (label-free is not test-free).
