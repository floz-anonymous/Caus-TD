# CaPC: implementation spec (re-implementation baseline)

> **SUPERSEDED (2026-11-21):** the full paper was obtained and checked; see `CaPC_verification.md`. The code now follows the paper, not this abstract-level reconstruction.

Qu, Xiao, Wei, Qian, "A causality-inspired generalized model for automated pancreatic cancer diagnosis", Medical Image Analysis 94:103154, 2024. DOI 10.1016/j.media.2024.103154. PMID 38552527. ("CaPC" is our short name.)

## 0. Sources and verification status (read this first)

| Item | Status |
|---|---|
| Full text | **NOT available.** Closed access (Elsevier; no PMC copy, no arXiv/preprint; Unpaywall/OpenAlex: closed). We did **not** read the method section. |
| Official code | **None found.** Checked every repository of the authors' lab GitHub (https://github.com/SJTUBME-QianLab, 32 repos). None corresponds to this paper. GitHub keyword search also found nothing. |
| What could be verified | **Abstract** (PubMed 38552527): contrast-enhanced CT (CECT) PC diagnosis; confounders = **intensity and texture appearance variations** that induce spurious correlation; components: (1) a **continuous image generation strategy** that simulates wide intensity differences caused by imaging heterogeneity, with **Monte Carlo sampling** "to further enhance the continuity of simulated images"; (2) a **texture diversification method in conjunction with gradient-based data augmentation**; (3) a **causal intervention strategy** that alleviates confounding by **decoupling causal and non-causal factors and combining them randomly** (the lab page phrases it "on the potential appearances ... for unbiased prediction"); cross-validation set plus 3 independent test sets, 782 subjects, mean acc 0.87. **Lab highlights page** (https://mihi.sjtu.edu.cn/highlights.html): "1) diversity strategies for potential confounders, and 2) a de-confounding approach for unbiased prediction"; two confounders: intensity differences caused by imaging uncertainties, and texture. **Citing papers**: confounders are "intensity variations from contrast agent metabolism and scanning times, as well as texture differences caused by individual non-cancerous factors" (scoping review on Clever-Hans effects); the method "introduces interventions after image encoding, combining continuous image generation, texture diversification, and Monte Carlo sampling to recalibrate the model's internal representations" (Causality-Adjusted Data Augmentation paper). |
| Not verifiable | 2-D vs 3-D input, backbone, the generator used for "continuous image generation", the exact gradient-based augmentation, the decoupling architecture, all loss formulas and weights, all hyper-parameters. |
| Marking | Everything in §2-§6 that goes beyond the table above is **INFERRED**. The reconstruction follows the abstract and the recipe this lab uses in its other released causal models: decoupled causal/non-causal branches, a random-combination intervention, and a uniform-prediction constraint on the non-causal branch, which is the "causal attention + random combination" backdoor recipe of Sui et al., KDD 2022, used across the Qian lab's causal GNN papers. |

**Recommendation to the authors**: present this as "CaPC re-implemented from its published description (no public code)". If the MedIA full text can be obtained through a library, check §2-§5 against it before the final runs. The items most likely to differ are listed in §8.

## 1. Causal model (verified at the level of the abstract)

- Y = PC diagnosis. Causal factor = pancreatic lesion morphology/texture that defines cancer. **Confounders**: (a) **intensity** differences (contrast-agent phase/timing, scanner); (b) **texture appearance** variations not caused by cancer.
- Strategy: (i) **diversify** the confounders so they decorrelate from Y (data-level intervention: approximate do() by sampling confounder values independently of Y); (ii) **decouple** causal and non-causal representations and **randomly recombine** them, so the prediction from the causal part is invariant to the non-causal part. That is a feature-level backdoor approximation: P(Y | do(C)) = sum_n P(Y | C, n) P(n), estimated by pairing each causal representation with non-causal representations taken from other samples.

## 2. Architecture (INFERRED)

```
x_aug = Diversify(x)                                    # §3: continuous intensity generation (MC) + texture diversification + gradient-based aug
F = Encoder(x_aug)                (B, D, h, w)           # backbone
m = sigmoid(Conv1x1(D -> 1)(F))   (B, 1, h, w)           # soft spatial causal mask (decoupler)
c = GAP(m * F)                    (B, D)                 # causal representation
n = GAP((1 - m) * F)              (B, D)                 # non-causal representation
Φ_c: MLP(D -> D/2 -> 2)  on c                            # causal classifier (used at test time)
Φ_n: MLP(D -> D/2 -> 2)  on n                            # non-causal classifier (pushed to uniform)
Φ_r: MLP(D -> D/2 -> 2)  on c_i + n_π(i)                 # intervention classifier, π = random batch permutation
```
- The mask can also be channel-wise (two branches). **Choose the spatial mask** because the confounders here (intensity and texture of the background/organ) are spatially distributed, and a spatial mask is the decoupling a lesion-classification network most plausibly learned.
- Random combination by **addition** (Sui et al. 2022) rather than concatenation. Either is plausible; addition keeps Φ_r's input dimension equal to Φ_c's.

## 3. Confounder diversification (INFERRED reconstruction of the abstract's components)

### 3.1 Continuous intensity generation with Monte Carlo sampling
CECT intensity heterogeneity is a continuous family (phase timing, contrast uptake, window). Implement a **continuous, monotone, parametric intensity transform** T_ω and sample ω by Monte Carlo:
```
T_ω(x) = clip( a * x^γ + b , 0, 1 )      x in [0,1]
ω = (a, γ, b):  log γ ~ U(log 0.6, log 1.6),  a ~ U(0.75, 1.25),  b ~ U(-0.1, 0.1)
Monte Carlo: S = 4 independent ω per image per step; the loss is the average over the S samples
```
("continuity" = ω drawn from a continuous distribution and the expectation over it estimated by MC averaging, not a fixed set of discrete phases.) If the original used a learned generator (for example, to synthesise other contrast phases), this parametric family is the closest model-free analogue.

### 3.2 Texture diversification + gradient-based augmentation
- **Texture diversification**: random-convolution texture perturbation (RandConv, Xu et al. ICLR 2021): x_tex = α x + (1 - α) RandConv_k(x), with k ∈ {3, 5} and kernel weights ~ N(0, 1/(k^2)), the same kernel replicated across the 3 channels (grayscale), α ~ U(0.5, 1). This changes local texture statistics but keeps shapes.
- **Gradient-based augmentation**: one-step adversarial (FGSM-style) perturbation toward higher loss, applied to the texture-diversified image: x_adv = clip(x_tex + ε * sign(∇_x L_ce(Φ_c(c(x_tex)), y)), 0, 1), ε = 2/255. The gradient flows through the frozen backbone to the input; parameters are not updated in this pass.
- Per sample, pick one of {T_ω(x), T_ω(x_tex), T_ω(x_adv)} with equal probability (**INFERRED** mixing).

## 4. Losses (INFERRED)

```
L_c   = CE( Φ_c(c), y )                                          # causal branch
L_n   = KL( U || softmax(Φ_n(n)) ) = sum_k (1/K) log((1/K) / p_n,k), averaged over the batch   # non-causal branch carries no label information, K = 2
L_r   = CE( Φ_r(c + n_π), y )                                    # random-combination intervention; π = randperm(B), labels follow c
L     = mean over the S MC intensity samples of [ L_c + λ_n L_n + λ_r L_r ]
λ_n = 0.5, λ_r = 1.0     (Sui et al. 2022 defaults)
```

## 5. Training / inference (INFERRED)

- Optimiser: not verifiable. Use the common optimiser of our baseline suite (see §6) rather than inventing one.
- Inference: no diversification, no MC. p = softmax(Φ_c(c(x)))[1]. Φ_n and Φ_r are training-only.

## 6. Adaptation to our setting

- **Data**: fully supervised, so train on the **labeled 20% only**.
- **2-D**: the input dimensionality of the original CT model (2-D slices vs 3-D volumes) is unknown. Everything above is defined for 2-D images, so no further adaptation is needed. Input is grayscale 256x256 replicated to 3 channels with ImageNet normalisation, **after** diversification. Apply T_ω, RandConv and FGSM in [0,1] grayscale space, then replicate.
- **Ultrasound intensity confounders** replace the CECT ones: global gain (a), dynamic-range/compression (γ), offset (b), plus **time-gain compensation**: multiply by a depth ramp g(row) = 1 + t (row/H - 0.5), t ~ U(-0.3, 0.3). That is the ultrasound counterpart of "imaging heterogeneity". Texture: RandConv as above, which also mimics speckle/filter differences between scanners.
- **Backbone**: frozen ImageNet ResNet-101 body (eval BN) + our 1x1 reduction 2048 -> 512 + BN + ReLU. F is (B, 512, 8, 8). D = 512.
- **Budget**: 3,000 iterations, labeled batch 16. With S = 4 MC samples each step forwards 64 images through the frozen backbone, plus one extra backward to the input for FGSM. Use our common optimiser and schedule (state which).
- **Model selection**: our validation protocol.

## 7. Pseudocode (one training step)

```python
x, y = labeled_batch()                                  # (16,1,256,256) in [0,1]
xs = []
for s in range(S):                                      # Monte Carlo over intensity confounders
    xt = maybe_randconv(x)                              # texture diversification
    xt = maybe_fgsm(xt, y, eps=2/255)                   # gradient-based augmentation (no param update)
    xs.append(intensity_transform(xt, sample_omega()))  # continuous intensity (gain/gamma/offset/TGC)
X = torch.cat(xs).repeat(1,3,1,1); Y = y.repeat(S)
F = reduce(body(norm(X)))                               # body frozen, no_grad
m = torch.sigmoid(mask_conv(F)); c = (m*F).mean((2,3)); n = ((1-m)*F).mean((2,3))
perm = torch.randperm(len(Y))
L = ce(Phi_c(c), Y) + 0.5*kl_uniform(Phi_n(n)) + 1.0*ce(Phi_r(c + n[perm]), Y)
```

## 8. Pitfalls / ambiguities

1. **The whole mechanism is reconstructed from the abstract.** The parts most likely to differ in the real paper: (a) "continuous image generation" may be a learned generative model rather than a parametric transform; (b) "gradient-based augmentation" may mean image-gradient (edge-based) augmentation rather than adversarial perturbation; (c) the decoupling may be channel-wise or use separate encoders; (d) loss weights.
2. Randomly combining c_i with n_j from a **different class** is intended. Do not restrict π to the same class.
3. Make sure the mask cannot collapse (m ≡ 1 makes n ≡ 0, which trivially satisfies L_n). If it collapses (mean m > 0.95 over training), add the standard fix: a mask-area prior or a mask entropy term. Report it as a deviation.
4. FGSM through a frozen BN backbone: keep the body in eval mode for both passes.
5. Do not tune the diversification ranges on the test set. Fix them before running.
