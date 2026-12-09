# HD-PAN: implementation spec

Zhang, Li, Liu, Li. "Semi-Supervised Disease Classification Based on Limited Medical Image Data." IEEE JBHI 28(3):1575–1586, 2024. DOI 10.1109/JBHI.2024.3349412 (IEEE doc 10381816).

## 0. Sources and how much was verified

| Source | What it gave |
|---|---|
| arXiv 2405.04295v1 (full text, read end to end): https://arxiv.org/abs/2405.04295 | Problem statement, Eq. 5–8, Algorithm 1, datasets, hyperparameter grid, results |
| Official code: https://github.com/wmh12138/Paper_Code (the paper links to `.../tree/master/train`) | Actual losses, networks, optimizer, batching, PU data construction |
| Key code files | `train/HD_PAN_medmnist.ipynb` (MedMNIST: MLP or CNN), `train/HD_PAN_AMD.ipynb` (AMD), `train/KL_PAN_*.ipynb` (KL baseline = original PAN), `hot_map/HD_PAN_grad_cam.py` (Grad-CAM figure only). The method is in the notebook cell that starts `for ratio in ratios:`, in the `if opt.model == 'pan':` branch. The `./cfg/<dataset>/{PN,uPU,nnPU}` config files the notebook reads are **not in the repo**, so `num_labeled`, `overlap`, `max_epoch` and the config `batch_size` cannot be confirmed from code. |

We read both the full text and the code, but they **disagree on several points** (see §8). Where they disagree, this spec follows the **code**, because the code produced the reported numbers, and flags each case.

## 1. What the method is (important framing)

HD-PAN is **PU learning** (positive–unlabeled), not ordinary two-class SSL. Training sees:
- **P**: a small set of labeled *positive* images only;
- **U**: unlabeled images, a mix of positives and negatives.

No labeled negatives are used. The method builds on PAN (Hu et al., "Predictive Adversarial Networks for PU learning", AAAI 2021). In a GAN, the generator is replaced by a classifier **C** (called "recognizer" in the code). A discriminator **D** learns to tell real labeled positives from the unlabeled samples. C is trained to put high positive probability on the unlabeled samples D finds "positive-like". The "Hölder" part is a per-sample Hölder pseudo-divergence between the Bernoulli outputs of D and C. In the **code**, this divergence is used to **select the k most-agreeing unlabeled samples** in each mini-batch, and only those samples enter the C–D coupling term.

## 2. Architecture

Two independent networks, each mapping an image to a scalar in (0,1) via a sigmoid. Neither shares weights with the other.

- **Paper / code, grayscale 28×28 MedMNIST (Breast, Pneumonia, OCT): 3-layer MLP**, the same for D and C:
  `Flatten(784) → Linear(784,512) → BN1d → LeakyReLU(0.2) → Dropout(0.3) → Linear(512,256) → BN1d → LeakyReLU(0.2) → Dropout(0.3) → Linear(256,1) → Sigmoid`
- **BloodMNIST (RGB 28×28): small CNN**, written in the paper as (28×28×3)−C(3×3,84)−C(3×3,84,stride 2)−C(1×1,168)−C(1×1,8)−1000−1. Each conv layer has BN, ReLU and Dropout(0.3). Then `Flatten(8·12·12) → Linear(1152,1000) → LeakyReLU(0.2) → Linear(1000,1) → Sigmoid`.
- No pretrained backbone and no ImageNet weights. Inputs are raw pixels / 255. **No data augmentation at all.**

## 3. Loss terms (exact, as implemented)

Notation: per mini-batch, `x_p` are the labeled positives (n_p of them) and `x_u` the unlabeled samples (n_u of them). D(·) and C(·) are sigmoid outputs in (0,1). Constants are eps = 1e-2, Hölder exponent α (code variable `a`) with conjugate β = α/(α−1) (code `b`), and keep-ratio ρ (code variable `ratio`).

**Step 1. Per-sample Hölder pseudo-divergence** between p = (D(x_u), 1−D(x_u)) and the *inverted* classifier distribution Ĉ = (1−C(x_u), C(x_u)). This is Eq. 5 applied to two Bernoulli distributions:

$$
h_i=-\log\frac{D_i(1-C_i)+(1-D_i)C_i}{\big(D_i^{\alpha}+(1-D_i)^{\alpha}\big)^{1/\alpha}\,\big(C_i^{\beta}+(1-C_i)^{\beta}\big)^{1/\beta}},\quad i\in U_{\text{batch}}
$$

**Step 2. Sample selection.** Take the k = ⌊ρ·n_u⌋ unlabeled samples with the **smallest** h_i (`torch.topk(..., largest=False)`); call this set S. The keep-ratio ρ ∈ {0.4, 0.5, 0.6, 0.7, 0.8} is the number the paper reports as "learning rate" (see §8, P1).

**Step 3. PAN objective** with a hinge on the unlabeled-D term. Code `loss1`/`loss2`; D *maximises* it and C *minimises* it:

$$
\mathcal{V}= \underbrace{\sum_{x\in P}\log\big(D(x)+\epsilon\big)+\sum_{x\in U_{[:n_p]}}\max\!\Big(\log\big(1-D(x)+\epsilon\big)-\log\big(1-\overline{D}_{U[:n_p]}\big),\,0\Big)}_{\texttt{loss1}}
\;+\;\underbrace{\lambda\sum_{x\in S}\Big(\log\big(1-C(x)+\epsilon\big)-\log\big(C(x)+\epsilon\big)\Big)\big(2D(x)-1\big)}_{\texttt{loss2}}
$$

- U[:n_p] means the **first n_p unlabeled samples of the batch**, so the D–unlabeled term is balanced to the positive count. D̄ is their mean D output, detached. The hinge subtracts log(1−D̄), so only samples with D below the batch mean contribute.
- **λ = 1e-4** (hard-coded `0.0001`). The paper's Eq. 8 has a symbolic λ and never gives its value.
- loss2 is the PAN coupling (paper Eq. 8, third term). Where D(x) > 0.5, minimising it pushes C(x) → 1; where D(x) < 0.5, it pushes C(x) → 0.
- Paper Eq. 7 writes the objective as sums of Hölder divergences D^H_α(P||D), D^H_α(D||C) and D^H_α(D||Ĉ), then says it "simplifies" to Eq. 8, which is a KL/log-form PAN objective. **The code optimises the Eq. 8 form plus the Hölder top-k filter, not Eq. 7.** Implement the code version.

**Step 4. Updates (Algorithm 1, k = 1):**
1. Compute S and 𝒱 with a fresh forward pass. Update D by **gradient ascent on 𝒱** (minimise −𝒱).
2. Do a **fresh forward pass** with the updated D, recompute h, S and 𝒱. Update C by **gradient descent on 𝒱**. Only loss2 depends on C. Treat D as fixed in this step (only the C optimizer steps).

The code also computes `w = 1 - exp(-β (D - 1/γ)^4)` with γ = 2 and β = 10, but never uses it. Do not implement it.

## 4. Training procedure (paper + code)

- **Optimizers:** two separate Adam optimizers, one for D and one for C, each with lr = **1e-4**, betas = (0.5, 0.999) and weight_decay = 1e-3. The code defines a step decay (`adjust_lr`, ×0.5 every 20 epochs) but **never calls it**, so the lr is constant.
- **Batch:** 64 in total. Each batch mixes unlabeled and labeled samples **in proportion to their pool sizes** (`PuDataIterator`: u-count ≈ 64·|U|/(|U|+|P|)). There is no fixed labeled/unlabeled batch ratio.
- **PU set construction (code `PuLearningDataSet`):** the training set merges the MedMNIST train and val splits. The first `num_labeled` positives become P. With `overlap=True`, U is the *entire* training set, including copies of the P images. With `overlap=False`, U is everything except P. Which setting the paper used is unknown, because the cfg files are missing. Paper sizes: |P| = 100 for Breast and Pneumonia, 2000 for OCT, 500 for Blood and 50 for AMD.
- **Epochs / stopping:** `n_epochs` = 200 is declared but not enforced. The code evaluates on the **test set** after every epoch and stops when 15 consecutive epochs make neither acc nor F1 improve by ≥ 0.01. The best test acc and best test F1 are then reported, possibly from different epochs. This is test-set model selection, a leakage pitfall; do not copy it (§8).
- **Hyperparameter search in the paper:** α ∈ {1.5, 1.6, 1.7, 1.8, 1.9, 2.0} × ρ ∈ {0.4, …, 0.8}, chosen per dataset on test. Best for BreastMNIST (the most similar task: small, binary, grayscale) was α = 1.8, ρ = 0.7; PneumoniaMNIST α = 1.9, ρ = 0.8; AMD α = 1.8, ρ = 0.8.
- No pseudo-labels, EMA, ramp-up, multi-stage training or augmentation.

## 5. Inference

The prediction is C(x) only (D is discarded): positive if C(x) ≥ 0.5. For AUC, use C(x) as the positive-class score.

## 6. Adaptation to our setting (PCOM vs normal; 20% labeled; 3,000 iters; L16/U32; frozen ResNet-101)

1. **Positive class = PCOM+ (label 1).** This is the clinically "found" class, consistent with PU usage in the paper (disease = positive).
2. **Labeled negatives: recommended faithful protocol.** HD-PAN cannot use labeled negatives. Take the PCOM+ images from the fixed 20% labeled split as **P**. Put **all other training images (the 80% unlabeled plus the labeled negatives, with labels hidden) into U**. This is the closest match to the paper's `overlap=False`. Note in the paper that HD-PAN sees roughly half the label information the other methods get. An optional, clearly labelled variant "HD-PAN + labeled-negative BCE on C" is **not** the published method. Run it only as a sensitivity analysis, if at all.
3. **Backbone.** Use the same frozen ImageNet ResNet-101 body, shared and run once per batch under `no_grad`, giving 2048×8×8 at 256² input. Give **D and C their own trainable heads**, keeping the two-network structure of PAN. Each head: `Conv1x1(2048→d_e, BN, ReLU)` (our default reduction, d_e = 512) → GAP → `Linear(d_e,256) → BN1d → LeakyReLU(0.2) → Dropout(0.3) → Linear(256,1) → Sigmoid`. The head mirrors the paper's MLP after the reduction. Keep the frozen body in eval mode (frozen BN statistics), as in our Backbone class.
4. **Batch composition.** Use 16 P + 32 U per iteration (our standard), not proportional mixing. With |P| ≈ 0.2·0.5·N, proportional mixing would give only ~5 positives per 64 and an unstable loss1. The U[:n_p] slice then takes 16 of the 32 unlabeled samples for the D term, and k = ⌊ρ·32⌋ unlabeled samples for loss2. Document this as a batching deviation.
5. **Iterations.** 3,000 iterations, where one iteration = one D step followed by one C step. Constant lr, both Adam(1e-4, (0.5, 0.999), wd 1e-3), applied only to the trainable heads.
6. **Augmentation.** The paper uses none. For faithfulness, apply only the deterministic resize/normalise (no flips/crops). If the shared pipeline insists on weak augmentation for every method, apply the same weak transform to both P and U and note it.
7. **Hyperparameters.** Pre-register **α = 1.8, ρ = 0.7** (BreastMNIST best) and λ = 1e-4. Optionally choose (α, ρ) on **validation** from α ∈ {1.5, 1.8, 2.0} × ρ ∈ {0.5, 0.7}. Selection must use our cluster-weighted val metric, never test, and must be applied equally to any other tuned baseline. λ = 1e-4 makes loss2 tiny next to loss1; this weighting is faithful to the code and should be left as is.
8. **Model selection / early stopping.** Use our standard val-based checkpoint selection (cluster-weighted balanced accuracy on val), not the paper's test-based stopping.
9. **Class prior.** Not needed; prior-free is a stated advantage of PAN.

## 7. Minimal pseudo-code

```python
for it in range(3000):
    xp = next(P_loader)            # 16 labeled PCOM+ images
    xu = next(U_loader)            # 32 unlabeled (incl. hidden-label labeled negatives)
    fp, fu = body(xp), body(xu)    # frozen, no_grad
    for net, opt, sign in [(D, optD, -1), (C, optC, +1)]:   # D ascent first, then C descent
        Dp, Du, Cu = D(fp), D(fu), C(fu)
        h = -log((Du*(1-Cu) + (1-Du)*Cu) / ((Du**a + (1-Du)**a)**(1/a) * (Cu**b + (1-Cu)**b)**(1/b)))
        idx = topk(h.squeeze(1), int(rho*len(h)), largest=False).indices
        Duh = Du[:len(Dp)]
        loss1 = log(Dp+eps).sum() + clamp(log(1-Duh+eps) - log(1-Duh.detach().mean()), min=0).sum()
        loss2 = 1e-4 * ((log(1-Cu[idx]+eps) - log(Cu[idx]+eps)) * (2*Du[idx]-1)).sum()
        V = loss1 + loss2
        opt.zero_grad(); (sign*V).backward(); opt.step()   # sign=-1 maximises V for D
```
(In the C step, only C's parameters change. Detaching D in the C step is equivalent to the code.)

## 8. Pitfalls / ambiguities

- **P1: "learning rate" in the paper is the code's keep-ratio.** The paper's Table III "lr = 0.4…0.8" values match the `ratios` list. In the code these set the fraction of unlabeled samples kept by the Hölder top-k filter. The true lr is 1e-4. An lr of 0.4–0.8 with Adam would diverge.
- **P2: Eq. 7 vs code.** The Hölder divergence is used only to select samples. The gradient-carrying objective is the PAN log form (Eq. 8) with a hinge on the D–unlabeled term, and that hinge appears nowhere in the paper.
- **P3: index mismatch in code.** `score_D_u_h` / U[:n_p] uses the first n_p unlabeled samples in batch order. Since the batch is shuffled, this amounts to a random subset. Keep it random.
- **P4: test-set early stopping and best-of-run reporting** in the official code. Do not reproduce; use val.
- **P5: Missing cfg files**, so `overlap` and `num_labeled` are unknown for the paper runs. Our recommendation (P = labeled positives, U = rest, no overlap) is the faithful reading of the problem statement.
- **P6: Binary only.** The paper turns multi-class sets into binary by label parity. Our task is already binary.
- **P7:** The "Hölder divergence handles multi-class better than KL" motivation (paper §IV-A) does not apply in this binary-Bernoulli implementation. Do not over-interpret.
- **P8: Fairness disclosure.** Under PU, HD-PAN discards the labeled negatives (~10% of the training labels). State this in the baseline table footnote.
