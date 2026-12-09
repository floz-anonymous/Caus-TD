# ST-CEM: implementation spec (re-implementation baseline)

> **Superseded in part (2026-11-21):** the full paper is now available and was checked item by item in `STCEM_verification.md`. Where this spec (built from the code only) and the verification differ, the verification and `baselines/stcem.py` are authoritative.

Li, Li, Jiang, Qian, "A Spatial-Transformation-Based Causality-Enhanced Model for Glioblastoma Progression Diagnosis", IEEE Transactions on Artificial Intelligence 6(6):1529-1539, 2025. DOI 10.1109/TAI.2025.3526137.

## 0. Sources and verification status

| Item | Status |
|---|---|
| Full text | **NOT available** (IEEE, closed; no arXiv). We read the **abstract** (OpenAlex / Semantic Scholar) only. |
| Official code | **Found and read in full**: https://github.com/SJTUBME-QianLab/GBM-STCEM . Key files: `st_cem.py` (training loop, losses, optimiser, evaluation), `torch_cnn.py` (`ResSpiNet` model = IICS + CEM, `ContrastiveLoss`), `util.py` (data loading, background-image pairing `comput_similar_img`, class-balanced batch sampler `get_batch_data`), `get_all_dataset.py` (`TDAS_f`, a **visualisation** of the TDAS sampling surface only; the actual TDAS dataset generation is **not released**: the code loads pre-built pickles `all_sin_dataset-*.pkl`, `all_sin_back_dataset.pkl`). The repo also ships a compiled `torch_cnn.cpython-37m-x86_64-linux-gnu.so` (not inspected; do not execute it). The `.py` source is what I describe. |
| Abstract components | (1) **TDAS**: texture diverse augmentation scheme based on a spatial transformation (DTI 3-D -> 2-D); (2) **IICS**: interference information contrastive strategy: non-lesion (interference) features are actively extracted and **decoupled** from lesion features; (3) **CEM**: causality-enhanced mechanism that highlights the decoupled lesion features. Reported acc 84.1%, precision 85.8%, recall 90.3%; also a lung-nodule dataset. |
| Marking | **[code]** = verified in the official code. **INFERRED** = not in the released code; reconstructed. |

## 1. Causal idea (as implemented)

There is no explicit SCM computation, dictionary or adjustment formula in the code. The "causal" part is:
- The **interference (non-causal) factor** is represented by a paired **background image** b(x): a non-lesion image from a background bank, chosen as the most similar to x by **pixel-space cosine similarity** [code: `comput_similar_img`].
- **Decoupling (IICS)**: lesion-image features and background-image features are pushed to a fixed cosine similarity of 0.5 [code: `t_loss`]. Views of the same subject are pulled together and other subjects pushed apart with NT-Xent [code: `cont_loss2`].
- **Causality enhancement (CEM)**: the classifier sees F(x) - F(b(x)) (the lesion feature with the interference feature subtracted) **plus** a residual F(x), through a shared linear head [code: `ResSpiNet.forward`].

## 2. Architecture [code]

```
inputs per step: N lesion images x (N = 4 subjects x 10 TDAS views = 40) and their N paired background images b (40)
I = cat([x, b])  (2N,1,224,224)  grayscale, 1 channel
backbone: ResNet-18 stem with a NEW conv1 (1->64, 7x7, s2), bn1/relu/maxpool/layer1..4 from torchvision resnet18
F = layer4(I)  -> (2N, 512, 7, 7);   F_x = F[:N], F_b = F[N:]
act  = GAP(F_x - F_b)   (N,512)       # causality-enhanced (interference-removed) feature
res  = GAP(F_x)         (N,512)       # residual lesion feature
out  = L2normalize( head(act) + head(res) )   head = Linear(512 -> 2), SHARED weights
returns out (N,2) and F (2N,512,7,7)
```

Notes from the code:
- `ResSpiNet.__init__` ends with a loop over **all** modules that re-initialises every Conv2d (Kaiming normal, fan_out) and every BN (weight 1, bias 0). That loop includes the "pretrained" layer1-4, so **the ImageNet weights are overwritten** and the released model effectively trains ResNet-18 from scratch.
- The forward permutes the batch before the backbone and un-permutes after. This has no effect on the maths (BN is permutation-invariant), so ignore it.
- Logits are **L2-normalised** 2-vectors fed to CE (temperature 1). Predicted probabilities therefore lie in about [0.20, 0.80].

## 3. Losses [code: `st_cem.py::train`]

With N lesion images (4 subjects x 10 views), F_x and F_b as above:
```
L_ce   = CE( out, y )
L_cont = mean_{0<=i<=j<10} NTXent( vec(F_x[view i of subjects 1..4]), vec(F_x[view j of subjects 1..4]) )   # note: i == j included
         NTXent(z_i, z_j): z normalised; S = cos-sim matrix of cat([z_i, z_j]) (2B x 2B), B = 4 subjects,
         positives = diag(S, +B) and diag(S, -B); denominator = sum_k≠self exp(S/τ), τ = 0.5;
         loss = mean over 2B of -log( exp(pos/τ) / denom )
L_t    = mean_{p,q} | cos( vec(F_x[p]), vec(F_b[q]) ) - 0.5 |        over ALL N x N lesion/background pairs
L      = L_ce + L_cont + L_t        (all weights 1)
```
vec(.) = flatten of the full layer4 map (512*7*7 = 25,088-d), not the pooled vector. A `TripletMarginLoss` is constructed but **unused**.

## 4. Training procedure [code]

- Data per fold: 4-fold CV x 10 repeats. Each subject has **10 TDAS views** stored consecutively. Images are cropped with box (16, 20, 184, 220) and resized to 224x224, grayscale.
- Sampler `get_batch_data(train, sim, 4)`: per step, 2 subjects of class 0 + 2 of class 1 (class-balanced), all 10 views each -> 40 lesion images + 40 paired background images.
- Optimiser: SGD, lr **0.1**, momentum 0.9, weight decay 1e-4. MultiStepLR(milestones=[100, 200], γ=0.1), stepped once per epoch **before** training (so lr = 0.1 for epochs 0-98 and 0.01 for epochs 99-119).
- **120 epochs x 30 iterations = 3,600 iterations.** No other augmentation.
- Pairing: computed once per fold; background bank = `all_sin_back_dataset.pkl` (non-lesion images processed the same way; their exact provenance is not described in the code, **INFERRED**: TDAS-processed non-lesion brain regions).

## 5. Inference [code: `st_cem.py::test`]

- Test images are processed in random groups of 10 views, each with its **paired background image** (nearest neighbour in the same background bank by pixel cosine). out = model(cat[x, b]); p = softmax(out)[:, 1]; prediction = argmax.
- Metrics are computed **per view (image)**, not aggregated per subject.
- Model selection in the released code: the best **test** accuracy over epochs (evaluated whenever train acc > 70%). This is test-set selection; **do not replicate it**.

## 6. TDAS (texture diverse augmentation scheme): what is known

- Abstract: a spatial transformation that turns 3-D DTI into 2-D images with greater texture diversity (a follow-up of the lab's spiral transformation, https://github.com/SJTUBME-QianLab/SpiralTransform `tools/spiral_transformation.py`).
- `get_all_dataset.py::TDAS_f(shape, θ, β)`: on a grid of `shape` = (50, 50, 50), X ∈ [0, 2θπ], Y ∈ [-β, β], Z ∈ [0, 1], V = sin(X) + tanh(Y), sliced at the middle Z. That is a **sinusoid-plus-tanh sampling surface** controlled by θ (number of periods) and β (tanh steepness); demo values θ = 1, β = 3. **INFERRED**: each of the 10 views samples the 3-D tumour volume along such a surface with different (θ, β) (and possibly centre offsets), giving 10 texture-diverse 2-D images per subject.

## 7. Adaptation to our setting (2-D ultrasound, PCOM vs normal)

**Data**: fully supervised, so train on the **labeled 20% only**.

### 7.1 TDAS -> 2-D sinusoidal/tanh spatial warp (INFERRED but closest analogue)
There is no 3-D volume, so the 3-D -> 2-D surface sampling becomes a **2-D coordinate warp with the same functional family**, producing V views per image. In normalised coordinates (u, v) ∈ [-1, 1]^2 (u = x / width, v = y / height):
```
u' = u + A_u * sin(π θ (v + 1) + φ)
v' = v + A_v * tanh(β u) / tanh(β)
view = grid_sample(img, stack(u', v'), mode='bilinear', padding_mode='reflection', align_corners=False)
θ ~ U{0.5, 1, 1.5, 2},  β ~ U(1, 3),  φ ~ U(0, 2π),  A_u, A_v ~ U(0.02, 0.06)   (per view)
```
θ and β play the same roles as in `TDAS_f` (periods of the sine, steepness of the tanh). The amplitudes keep follicle shapes recognisable (a max shift of about 3-8 px at 256). Pre-generate or generate on the fly; V views per labeled image per step.

### 7.2 Background (interference) bank, the main adaptation risk
In GBM the bank holds non-lesion images. The PCOM analogue of "same anatomy without the finding" is a **normal-ovary image**. Recommendation:
- **Primary**: background bank = the **labeled training negatives (PCOM-)** of the current fold, at 256x256, grayscale. Pair every image (train, val, test) with its **nearest neighbour by pixel-space cosine** (as in `comput_similar_img`), **excluding the image itself and every image in the same pHash duplicate cluster** (tau = 6, already computed in our pipeline). Otherwise PCOSGen near-duplicates give F_x - F_b ≈ 0 for negatives, a trivial shortcut. Using training labels to build the bank is allowed: they are training labels, and val/test images only query the bank.
- **Sensitivity (label-free) variant**: bank = 32x32-patch-shuffled versions of all labeled training images (keeps gain, speckle and overlay statistics, destroys follicle arrangement), with the same NN pairing. Report it only if the primary behaves pathologically.
- Background images get the **same TDAS warp parameters** as their lesion image? Not specified. **INFERRED**: no. Pair each view with the un-warped NN background (in GBM the background bank was TDAS-processed independently).

### 7.3 Backbone, heads, losses
- Frozen ImageNet ResNet-101 body (eval BN) on 3-channel replicated 256x256, then our **1x1 reduction 2048 -> 512 + BN + ReLU** (trainable). F has shape (2N, 512, 8, 8). This is a declared deviation from the code (scratch ResNet-18, 1 channel), required by our fairness rule.
- CEM head exactly as in the code: out = L2norm( head(GAP(F_x - F_b)) + head(GAP(F_x)) ), head = Linear(512, 2) shared.
- Losses exactly as §3, with vec(F) = flatten of the reduced map (512 x 64 = 32,768-d), τ = 0.5, all weights 1. NT-Xent is over subjects (images) with views as positives, including the i == j pairs as in the code.

### 7.4 Batch / schedule within our budget
- Per step: **16 distinct labeled images**, class-balanced 8/8 (the code samples balanced subjects), **V = 4 TDAS views** each -> 64 lesion views + 64 backgrounds = 128 images through the frozen backbone. V = 10 (the code value) costs 320 images per step, which is acceptable on a single H200 if desired. Pick one before running. Default V = 4 keeps the 16-image labeled batch.
  - NT-Xent: B = 16 images, views i <= j over the V views.
- **3,000 iterations** (the code ran 3,600). SGD lr 0.1, momentum 0.9, wd 1e-4. Drop the lr ×0.1 at iteration 2,475 (= 99/120 of training, mirroring the code). Only the reduction and head train, so lr 0.1 SGD is reasonable. If training diverges with frozen features, use 0.01 and report it.
- Model selection: our validation protocol. Never test-set selection.

### 7.5 Inference (adapted)
For each test image: one **un-warped** view x plus its NN background b from the training-negative bank (excluding same-cluster items; test clusters are not in train anyway). p = softmax(out)[1]. **INFERRED**: average p over V TDAS views (TTA) only if every method in the comparison uses TTA. Default is no TTA. Note the probability range of about [0.2, 0.8] caused by the normalised logits. AUC is unaffected; use 0.5 or the val-chosen threshold for bacc.

## 8. Pitfalls / ambiguities

1. **TDAS generation is not released**, and for 2-D data it has to be re-designed (§7.1, INFERRED).
2. **The background bank definition is the dominant risk** (§7.2): bad pairing (duplicates, label leakage, near-identical images) can make F_x - F_b a shortcut.
3. The released code silently **re-initialises the ImageNet weights** (from scratch), uses **L2-normalised logits**, and **selects epochs on the test set**. Document the first two as deviations, and do not copy the third.
4. NT-Xent includes the i == j view pairs (identical embeddings as positives). Keep it for faithfulness; it slightly dilutes the loss.
5. L_t averages over **all** lesion x background pairs in the batch, not just matched pairs.
6. Paper loss weights could differ from the code (all 1). Without the full text the code is the reference.
