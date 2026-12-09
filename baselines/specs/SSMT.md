# SSMT (paper's full method: DT-SC = SCMT + SSMT): implementation spec

Zhang, Yang, Zu, Zhang, Wu, Zhou, Wang. "Judge Like a Real Doctor: Dual Teacher Sample Consistency Framework for Semi-Supervised Medical Image Classification." IEEE TETCI 9(5):3364–3375, 2025. DOI 10.1109/TETCI.2025.3526498.

## 0. Sources and verification status

| Source | Status |
|---|---|
| arXiv 2411.03041v1 (accepted version, full text read end to end): https://arxiv.org/abs/2411.03041 | Method §III (Eq. 1–11), Algorithm I and implementation details §IV-C were all read |
| Official code | **None found.** The arXiv page lists no repo, there is no GitHub link in the paper, and GitHub searches on the title, "DT-SC", "SCMT/SSMT" and the authors' handles found nothing. |
| Base code the paper says it follows | SRC-MT (Liu et al., TMI 2020): https://github.com/liuquande/SRC-MT, `code/train_SRC_MT.py`, `code/networks/models.py`. The paper says "on ISIC 2019 we follow SRC-MT" and "SCMT and SSMT typically follow the MT framework". I used it only to fill unspecified details (perturbations, dropout, EMA warm-up), and those details are marked INFERRED. |

**Naming:** the paper's proposed method is **DT-SC** (Dual Teacher Sample Consistency). **SSMT** (Sample Scatter Mean Teacher) is one of its two sub-networks; the other is **SCMT**. The tables report "Proposed" = DT-SC. To be faithful, implement DT-SC and label it "SSMT/DT-SC [Zhang et al. 2025]" in our table.

## 1. Architecture

One **student** f(·; θ) and **two EMA teachers**:
- **sample-consistency teacher** f_sc(·; θ_sc): an EMA of the student, used in SCMT;
- **sample-scatter teacher** f_ss(·; θ_ss): an EMA of the student, used in SSMT.

All three share the backbone architecture. "Absolute location feature" A ∈ ℝ^K is the backbone's latent (pooled) feature vector. With DenseNet-121, K = 1024 = the GAP feature, which matches the paper's "RSP size = feature dimension = 1024". The classifier is a linear layer on A.

SSMT adds an **asymmetric** head (BYOL/MoCo-v3 style):
- student: projector ProP (MLP) followed by predictor PreP (MLP): q_i = PreP(ProP(A_i));
- scatter teacher: projector ProP′ (an EMA copy of ProP; INFERRED, the paper just says "one MLP projector"), with no predictor: k_i = ProP′(A″_i).
- MLP sizes are **not given** (INFERRED: 2-layer MLP `Linear(K,K)-BN-ReLU-Linear(K,128)` for ProP; predictor `Linear(128,512)-BN-ReLU-Linear(512,128)`). q and k are L2-normalised before InfoNCE (INFERRED; standard for MoCo).

Memory structures:
- **Reference Sample Pool (RSP)**: FIFO queue of K reference features R_k ∈ ℝ^K (K slots = feature dim).
- **Memory bank ℳ**: FIFO queue of M = 4096 key features k_j (MoCo style).

Backbones in the paper: **CvT-13 at 256×256** (Pneumonia CXR) and **DenseNet-121 at 224×224** (ISIC 2019, Alzheimer MRI). Dropout and perturbation follow MT/SRC-MT (INFERRED).

## 2. Loss terms

Given x_i, the student and teachers see differently perturbed views η, η′, η″.

**Supervised:** L_s = CE(f(x_i), y_i) on labeled samples only.

**Absolute-location consistency (AL-c), Eq. 1–2.** A_i = f(x_i, η; θ), A′_i = f_sc(x_i, η′; θ_sc):

$$\mathcal L_{ALc}=\frac{1}{N_l+N_u}\sum_{i=1}^{N_l+N_u}\Big\|\tfrac{A_i}{|A_i|}-\tfrac{A'_i}{|A'_i|}\Big\|_2^2$$

This is MSE on **L2-normalised features**, not on softmax outputs (unlike vanilla MT). It is computed over **labeled and unlabeled** samples. The teacher side is stop-gradient.

**Reference construction, Eq. 3.** R_i = α·Â_i + (1−α)·Â′_i with **α = 0.5** (Â = L2-normalised A). Note: R_i is not re-normalised in the paper.

**Relative-location features, Eq. 4–5.** For each reference R_k in the RSP:
r_{i,k} = Â_i · R_kᵀ and r′_{i,k} = Â′_i · R_kᵀ, giving
𝐫_i = [r_{i,1}, …, r_{i,K}] and 𝐫′_i = [r′_{i,1}, …, r′_{i,K}]. The references must be samples older than i ("k < i"), i.e. already in the queue.

**Relative-location consistency (RL-c), Eq. 6:**
$$\mathcal L_{RLc}=\frac{1}{N_l+N_u}\sum_i\|\mathbf r_i-\mathbf r'_i\|_2^2$$
The teacher side is stop-gradient; the RSP entries are detached.

**Contrastive scatter loss (SSMT), Eq. 7–9.** A_i = f(x_i, η; θ), A″_i = f_ss(x_i, η″; θ_ss); q_i = PreP(ProP(A_i)), k_i = ProP′(A″_i):
$$\mathcal L_{SL}=\sum_{i=1}^{N_l+N_u}-\log\frac{\exp(q_i\cdot k_i/\tau)}{\sum_{j=1}^{M}\exp(q_i\cdot k_j/\tau)}$$
Use **τ = 0.7** (as stated; unusually high for MoCo). The positive is the same sample's teacher key; the negatives are the M keys in ℳ. In practice, put the positive in the denominator as well (standard MoCo logits = [pos, negs]). Average over the batch instead of summing (INFERRED; sum vs mean only rescales λ_SL).

**Phase losses:**
- Sample Scatter Phase (epochs 0 … epoch_ss): **L_SS = L_s + λ_SL · L_SL**, with **λ_SL = 0.1** (Eq. 10).
- Sample Consistency Phase (epoch_ss … E): **L_SC = L_s + λ_A · L_ALc + λ_R · L_RLc**, with **λ_A = λ_R = 1** (Eq. 11).

In the consistency phase, SSMT / L_SL is **switched off** ("we abandoned the SSMT network"). No ramp-up is mentioned; the weights are constant from the phase switch (INFERRED: none). There is no pseudo-labeling or confidence threshold.

## 3. Training procedure (paper §III-D, §IV-C)

- Adam, lr = 1e-4 (betas and weight decay not stated; SRC-MT uses (0.9, 0.999), wd 5e-4, which is INFERRED), 100 epochs.
- Batch 64 = **16 labeled + 48 unlabeled**.
- **20 epochs Sample Scatter Phase, then 80 epochs Sample Consistency Phase.** The scatter phase comes first.
- RSP size K = 1024 (= feature dimension); memory bank M = 4096.
- **EMA:** Algorithm I line 17 says "update θ_sc, θ_ss as EMA of θ with ε = 0.9 and 0.999". The text says 0.999 is used "in the SSMT network to achieve a slowly updating teacher". So **θ_sc: 0.9 and θ_ss: 0.999**. Both teachers are updated every iteration in both phases (line 17 is outside the phase branch). A warm-up α_t = min(1 − 1/(t+1), ε) as in SRC-MT is INFERRED.
- Queues (Algorithm I, line 16): enqueue to **both** ℳ and RSP every iteration, in both phases. ℳ receives the k_i of the batch. RSP receives the R_i of the batch. §III-B says instead that "at the end of each epoch the newly generated R_i will be enqueued" (ambiguity A2).
- **Perturbations η, η′, η″: not specified.** INFERRED from SRC-MT/MT: an independent random view per network, using `RandomAffine(degrees=10, translate=(0.02,0.02))` + `RandomHorizontalFlip`, plus dropout (p = 0.2 before the classifier in SRC-MT's DenseNet). MT-style input noise is optional (commented out in SRC-MT).
- Reported: 5 runs, mean.

## 4. Inference

The paper does not say which network is evaluated. INFERRED recommendation: evaluate the **student** f, with softmax over the classifier logits, argmax for the label and P(PCOM+) for AUC. Pre-register this choice. The θ_sc teacher at ε = 0.9 is nearly identical to the student anyway.

## 5. Adaptation to our setting

1. **Backbone.** Use the frozen ResNet-101 body, then the trainable `Conv1x1(2048→d_e)+BN+ReLU` reduction, then GAP to give A ∈ ℝ^{d_e}, then a linear classifier. **K = d_e.** With our default d_e = 512, set **RSP size = 512**. This keeps the paper's rule "RSP size = feature dim", which their ablation shows is the best setting. The two teachers are EMA copies of the trainable parts only (reduction, classifier, ProP); the frozen body is shared.
2. **Iteration budget.** Map 100 epochs → 3,000 iterations, keeping the 20/80 split: **iterations 0–599 = Scatter Phase (L_SS)** and **600–2999 = Consistency Phase (L_SC)**.
3. **Batch.** 16 labeled + 32 unlabeled (our standard; the paper uses 16 + 48). L_ALc, L_RLc and L_SL are computed over all 48 samples, as the paper sums over N_l + N_u.
4. **Memory bank.** M = 4096 exceeds our ~1,000–1,500 training images, so the bank would hold several stale keys of the same image. A same-image key counts as a false negative. **Recommend M = 1024** (≤ the unlabeled pool size, a power of two; with 48 keys per iteration it refreshes every ~21 iterations). Report it as a dataset-size adaptation. Keep τ = 0.7 and λ_SL = 0.1.
5. **RSP warm start.** Fill the RSP from iteration 0 (Algorithm I line 16), so it is full long before RL-c starts at iteration 600. Use the per-iteration FIFO (line 16), not per-epoch enqueueing; at 3,000 iterations, per-epoch enqueueing would barely cycle.
6. **Duplicates.** Our data has near-duplicate clusters, which makes "different images = negatives" false for same-cluster images. The paper has no remedy. Do **not** add cluster-aware negative masking in the main run (it would not be faithful). Mention it as a limitation.
7. **Perturbations.** Use the shared weak transform (flip + reflect-pad crop) independently per network as η, η′, η″. This is close to SRC-MT's affine + flip. Do not use RandAugment; the method is MT-style with small noise.
8. **Optimizer.** Adam lr 1e-4, wd 5e-4 (SRC-MT, INFERRED), constant lr, trainable params only.
9. **Class count.** Binary. The method itself is label-count agnostic.

## 6. Pseudo-code (one iteration)

```python
xl, yl = next(L); xu = next(U); x = cat(xl, xu)
v1, v2, v3 = aug(x), aug(x), aug(x)
A  = student.feat(v1); logits = student.cls(A)
Ls = CE(logits[:16], yl)
if it < 600:                                   # Sample Scatter Phase
    q = norm(pred(proj(A)))
    with no_grad(): k = norm(proj_ss(ss_teacher.feat(v3)))
    l_pos = (q*k).sum(1, keepdim=True); l_neg = q @ bank.T
    Lsl = CE(cat([l_pos, l_neg], 1)/0.7, zeros)  # target index 0
    loss = Ls + 0.1*Lsl
    with no_grad(): Ap = sc_teacher.feat(v2)   # needed only to fill the RSP
else:                                          # Sample Consistency Phase
    with no_grad(): Ap = sc_teacher.feat(v2)
    a, ap = norm(A), norm(Ap)
    Lal = ((a-ap)**2).sum(1).mean()
    r, rp = a @ RSP.T, ap @ RSP.T              # RSP: K x K, detached
    Lrl = ((r-rp)**2).sum(1).mean()
    loss = Ls + 1.0*Lal + 1.0*Lrl
step(loss)
enqueue(RSP, 0.5*norm(A).detach() + 0.5*norm(Ap)); enqueue(bank, k if it < 600 else skip)
ema(sc_teacher, student, 0.9); ema(ss_teacher, student, 0.999)  # ss_teacher's proj_ss tracks proj
```

## 7. Pitfalls / ambiguities

- **A1:** Both phases are titled "Sample Scatter Phase" in §III-D (a typo; the second is the Sample Consistency Phase). Algorithm I line 10 says "update θ w.r.t. L_SS" in the consistency branch; it should be L_SC.
- **A2:** RSP update is per-epoch (§III-B) vs per-iteration (Algorithm I). We use per-iteration.
- **A3:** "Both SCMT and SSMT … share the same EMA weight of the student" (§III-A) contradicts the two decay rates 0.9 / 0.999. We use two separate teachers with 0.9 / 0.999.
- **A4:** The AL-c/RL-c loss is on latent features. The paper never applies a prediction-level MT loss; do not add one.
- **A5:** The projector/predictor architecture, q/k normalisation and the positive's placement in the InfoNCE denominator are unspecified (INFERRED above).
- **A6:** Whether the memory bank keeps receiving keys during the consistency phase is moot, because L_SL is off.
- **A7:** Perturbation types, Adam betas/wd and the evaluated network are unspecified (INFERRED). The ε = 0.9 teacher is unusual for MT; keep it as written.
- **A8:** No official code exists, so the paper's numbers cannot be cross-checked against an implementation. State "re-implemented from the paper" in the baseline table.
