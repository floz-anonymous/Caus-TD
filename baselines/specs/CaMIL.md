# CaMIL: implementation spec (re-implementation baseline)

Chen, Sun, Zhao, "CaMIL: Causal Multiple Instance Learning for Whole Slide Image Classification", AAAI 2024, 38(2):1120-1128. DOI 10.1609/aaai.v38i2.27873.

## 0. Sources and verification status

| Item | Status |
|---|---|
| Full text | **Read in full** (AAAI gold open access PDF: https://ojs.aaai.org/index.php/AAAI/article/view/27873 , PDF `.../article/download/27873/27771`). Sections 3.1-3.3 and 4.2 are the method and implementation. |
| Official code | **None found.** Searched GitHub (repo search, author handles), Papers-with-Code style queries, and the paper itself, which has no code link. Related public code: IBMIL (Lin et al., CVPR 2023), the backdoor MIL method CaMIL compares against, at https://github.com/HHHedo/IBMIL. It is useful for the base-aggregator plumbing, but it is not CaMIL. |
| Everything below marked **INFERRED** | Not stated in the paper; it is our most faithful choice. |

## 1. Causal model (as in the paper)

- Variables: X = instance-level features, Z = bag-level feature (aggregated from X), Y = prediction, C = **unobserved** confounder (examples: stain colour, scanner, tissue type; slide-level appearance shared by all patches of one slide).
- Edges: X -> Z -> Y (causal), and C -> X, C -> Y (spurious path X <- C -> Y).
- No confounder dictionary is built. Because C is unobserved, the paper uses the **front-door adjustment** with Z as the mediator:
  - Step I: P(z | do(x)) = P(z | x)  (Eq. 3)
  - Step II: P(y | do(z)) = sum_x' P(y | z, x') P(x')  (Eq. 4)
  - Step III: P(y | do(x)) = sum_z P(z | x) sum_x' P(y | z, x') P(x')  (Eq. 5)
- Implementation: z = g(x) is deterministic, so the sum over z collapses:
  P(y | do(x)) = sum_x' P(y | z=g(x), x') P(x') = E_x'[P(y | z, x')]  (Eq. 6).
- x' ranges over "all instances in the training set". This is approximated by K-means cluster centres of a global **instance buffer** (Sec. 3.3). This buffer is the closest thing CaMIL has to a "dictionary": a set of **instance-feature prototypes**, not confounder prototypes.
- Expectation via NWGM: concatenate z with an attention-weighted summary of the prototypes and do one forward pass (Eq. 8).

## 2. Architecture (paper)

```
patch p_ij --f (frozen, offline)--> x_ij (512 for ResNet18 / 384 CLS for ViT-S)
x_ij --FC--> x~_ij in R^d  (d = 512 default; the ablation found 1024 best)
{x~_ij}_j --g (MIL aggregator: ABMIL / DSMIL / TransMIL / CLAM / DTFD)--> z in R^d
buffer of x~ from all training bags --KMeans(K=8)--> centres x'_1..x'_K (means of cluster members)
phi(z, x') = P(x') * softmax( (Wq z)^T (Wk x') / sqrt(d) ) (Wv x')      (Eq. 7), P(x') = 1/K
logits = h( concat[z, phi(z, x')] )                                       (Eq. 8), h = MLP
```

- f: ImageNet-pretrained ResNet18 (512-d) or ViT-small (CLS token, 384-d). It is frozen and run once, offline.
- FC: "instance-level features are mapped to 512-dimensional space via a fully connected layer". Activation: **INFERRED** Linear + ReLU, as in ABMIL/DSMIL/IBMIL code.
- g: the base aggregator. All ablations use **ABMIL** (Ilse et al. 2018): a_j = softmax_j( w^T tanh(V x~_j) ), z = sum_j a_j x~_j, with V in R^{128 x d} and w in R^{128} (**INFERRED**: the standard ABMIL hidden size 128, non-gated).
- Wq, Wk, Wv: three linear projections, d -> d (**INFERRED** output dim d; the paper says only "three linear projections"). sqrt(d) uses d = feature dim (512).
- h: "multi-layer perception". **INFERRED**: Linear(2d, d) - ReLU - Linear(d, C). When wrapping an aggregator that already has a classifier, widen its input from d to 2d.
- K-means centres are **constants** (no gradient goes through clustering). Gradients reach Wk and Wv through the projections of the fixed centres.

## 3. Instance buffer / clustering (paper Sec. 3.3, 4.2, 4.4)

- Contents: up to **4,000 randomly selected instances per training bag** (the ablation shows 1,000 already suffices), pooled over **all training bags**.
- Clustering: **K-means, K = 8** (the ablation tested 2/4/8/16, all of which beat the baseline). x'_k = mean of the instance features in cluster k.
- Update: the buffer and its clustering are **recomputed every epoch** (the ablation tested 1/2/4/8 epochs; slower updates do worse). Training is single-stage; nothing is pre-trained.
- Which features go into the buffer? The paper says "the instance-level features used for clustering are continuously updated". f is frozen, so this can only mean the **trainable FC-projected features x~**. **INFERRED**: at the start of each epoch, recompute x~ for the buffered instances with the current FC in eval mode, under no_grad, then run K-means.
- K-means details (init, n_init, iterations): not given. **INFERRED**: k-means++ init, n_init = 3, max_iter = 100, Euclidean distance on un-normalised x~. If a cluster comes out empty, re-seed it from the farthest point.

## 4. Loss

- Only bag-level **cross-entropy** between Y_i and the prediction from Eq. 8 (Sec. 3.1: "optimized by minimizing the cross-entropy"). No extra causal loss and no weights.
- **INFERRED**: when wrapping DSMIL/CLAM/DTFD, keep that aggregator's native auxiliary losses (CaMIL is described as "plug-and-play"). For ABMIL there are none.

## 5. Training procedure (paper Sec. 4.2)

- Adam, lr **2e-4**, weight decay **5e-4** (Lookahead only for TransMIL). Mini-batch = **1 bag**. **100 epochs**. LR schedule is not stated (**INFERRED**: constant).
- No augmentation; features are pre-extracted.
- Camelyon16 patches: 256x256 at 5x (~3k per slide). TCGA-NSCLC: 20x (~14k per slide).
- Threshold "same as DSMIL". DSMIL picks the ROC-optimal threshold on the evaluation set; **do not copy that** (see Pitfalls).

## 6. Inference

One forward pass: z = g(x~), phi from the **centres of the last training epoch** (frozen), logits = h([z, phi]). No buffer update at test time (**INFERRED**; the paper does not discuss it, but test instances must not enter the buffer).

## 7. Adaptation to our setting (PCOM vs normal, 2-D ultrasound, 256x256 -> 3ch)

### 7.1 What is the bag? (recommendation: instances = cells of the frozen ResNet-101 feature map)

Bag = one ultrasound image. Instances = the **8x8 = 64 spatial cells** of the frozen ImageNet ResNet-101 `layer4` output for a 256x256 input (2048-d each).

Why this is the most faithful option under our fairness rules:
1. CaMIL's defining assumptions are (i) a **frozen** instance encoder f, (ii) a trainable per-instance FC to d, (iii) a permutation-invariant aggregator, and (iv) a buffer of instances from all training bags. Our shared backbone already provides (i). Our default trainable **1x1 reduction conv (2048 -> 512)** is exactly CaMIL's per-instance FC applied to every cell. So the method maps 1:1 onto our backbone + reduction + head budget without inventing new parts.
2. PCOM is a "positive if some regions show the finding" label (multiple peripheral follicles), which is a reasonable fit to the MIL assumption in Eq. 1.
3. The confounder story carries over: whole-image appearance (gain, depth, scanner, overlays) is shared by all cells of one image. That is the same role stain colour plays for the patches of one slide.

Known deviation: layer4 cells have overlapping receptive fields, so instances are not independent the way separately encoded WSI patches are. **Sensitivity variant (optional, closer to "independent patches")**: a 4x4 grid of non-overlapping 64x64 crops, each resized to 224, encoded separately by the frozen ResNet-101 + GAP (16 instances of 2048-d, 16x backbone cost). Report it only as an ablation. The primary run should use the shared backbone forward.

### 7.2 Concrete recommended configuration

```
x (B,3,256,256) -> ResNet-101 body (frozen, eval-mode BN) -> F (B,2048,8,8)
reduce = Conv1x1(2048->512) + BN + ReLU   [our default reduction = CaMIL's FC; keep BN+ReLU for parity with other baselines]
instances: X~ = reduce(F).flatten(2).transpose(1,2)        # (B, 64, 512)
ABMIL: a = softmax_j(w^T tanh(V x~_j)), V: 512->128, w: 128->1; z = sum_j a_j x~_j      # (B,512)
centres C in R^{8x512} (buffer, no grad)
q = Wq z (B,512); k = Wk C (8,512); v = Wv C (8,512)
phi = (1/8) * softmax(q k^T / sqrt(512), dim=-1) @ v        # (B,512)   literal Eq. 7, including the 1/K
logits = MLP([z, phi])  : Linear(1024,512)-ReLU-Dropout(0.25 INFERRED)-Linear(512,2)
loss = CE(logits, y)
```

- **Data**: CaMIL is fully supervised, so train on the **labeled 20% only**.
- **Buffer**: all 64 instances of every labeled training image (under the 4,000 cap: about 200-300 images x 64 = 13k-19k vectors). Recompute x~ with the current `reduce` (eval mode, no aug, no grad) once per "epoch" = one pass over the labeled set (about 13-19 iterations at batch 16). That gives roughly 150-230 refreshes over 3,000 iterations. K-means with K=8 on about 15k x 512 takes milliseconds to a second on GPU (faiss or a torch implementation). Before the first refresh, initialise the centres from the untrained reduce, i.e. run the refresh at iteration 0.
  - Unlabeled images: CaMIL's buffer uses "all training bags" and needs no labels. Including the 80% unlabeled images would make it semi-supervised. **Recommendation: labeled images only** (fully supervised protocol). Optionally report the buffer-with-unlabeled variant as a clearly labelled extra.
- **Optimiser**: keep the paper's Adam lr 2e-4, wd 5e-4, constant LR, for **3,000 iterations at labeled batch 16**. Batching is fine because ABMIL and the cross-attention act per image. The batch-1 bag of the paper is not needed: bags here all have the same size (64).
- **Augmentation**: use the same light augmentation as the other baselines in our pipeline. Buffer refreshes use un-augmented images.
- **Duplicates**: the PCOSGen near-duplicate clusters do not affect the buffer (no labels used), but keep the cluster-grouped splits.

## 8. Pitfalls / ambiguities

1. **The 1/K prior**: softmax over K clusters already sums to 1, so the extra P(x') = 1/K only rescales phi by 1/8 relative to z. Implement it literally (it is in Eq. 7). If optimisation is unstable, note it, but do not silently drop it.
2. **Buffer features must be the trainable projected features** (Sec. 4.5: "the instances needed for clustering evolve with network updates"). Clustering raw frozen 2048-d features would make the buffer static. That is the IBMIL-style setup CaMIL explicitly contrasts itself with.
3. **No test instances in the buffer**, and freeze the centres from the last epoch for val/test.
4. **Threshold**: DSMIL chooses the threshold on the evaluation set (leaky). Use 0.5 on softmax, or a threshold selected on our validation split, the same as all other methods.
5. The phrase "sample z multiple times with distinct aggregators" (Sec. 4.5, Fig. 6) is an **optional ensemble**, not part of the default method. Use a single ABMIL.
6. d = 512 default. The ablation favoured 1024; keep 512 for parity with our reduction.
7. The causal argument assumes that C only affects X and Y. With the 8x8 grid, image-level confounders hit all instances equally, so the expected gain from the cross-attention over all-training-set prototypes is plausibly small. That is a fair finding to report, not a bug.
