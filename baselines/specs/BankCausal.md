# BankCausal (IEEE TMI 2026): causal intervention via backdoor adjustment over a learned confounder bank

> **Superseded in part (2026-11-21):** checked against the full paper; see `BankCausal_verification.md`. The binary adaptation now follows the paper's design rules: **1 disease query + ASL**, **K = 2 prototypes** (2× classes, the small-dataset rule), **queue = labeled-set size**, prior per Eq. 10–11, SwAV loss per Eq. 9, and **no dim-1 normalisation** of the class features (Eq. 12). The INFERRED choices below (2 queries, softmax CE, M = 6, queue 256) are replaced.

## Citation (checked 2026-11-21)
J. Xie, Y. Zhao, X. Chen, Y. Meng, H. Zhao, U. Alam, X. Li, Y. Zheng. "Beyond Correlation: Causal Intervention for Multi-Label Medical Image Diagnosis." *IEEE Transactions on Medical Imaging*, vol. 45, no. 8, pp. 4315–4326, Aug. 2026. Published online 29 May 2026.
- DOI: https://doi.org/10.1109/TMI.2026.3698052
- PubMed: PMID 42213561 ("2026 Aug;45(8):4315-4326"). OpenAlex publication_date 2026-05-29.
- How it was checked: PubMed E-utilities record, OpenAlex, and the repo README, which states "accepted by IEEE Transactions on Medical Imaging" and gives this DOI. The IEEE Xplore full text is paywalled and was not read.

## Official code
https://github.com/davelailai/BankCausal (MMPreTrain/MMEngine, created 2026-05-27). Files read for this spec:
- `models/heads/multi_label_Q2LBankcausal_head.py`
- `models/losses/swav_loss.py`
- `models/necks/multi_label_swav_neck.py`
- `models/hooks/swav_hook.py`
- `configs/ODIR/ODIR_BankCausal.py`
- `configs/_base_/datasets/ODIR_512.py`
- `configs/_base_/schedules/FFA_bs512_100e_coslr_warmup.py`

**Sources for this spec:** the abstract plus the official code. Equations are written from the code (CODE). Anything not in the code is marked INFERRED. Before writing the related-work text, get the paper PDF through institutional access and check the notation against it.

## Why it is a fair and relevant comparison
- It is the most recent top-venue **causal-intervention** medical classifier: TMI, Aug 2026, priority (b). It uses the same causal tool that Caus-TD's causal module and our existing causal baselines (CaPC, CaIMA, CaMIL, ST-CEM) use: **backdoor adjustment** `P(Y|do(X)) = Σ_c P(Y|X,c) P(c)` over latent confounders.
- In BankCausal the confounder strata are a *learned prototype bank* (SwAV clusters with a running prior P(c)), not hand-defined. Our backdoor-style confounder perturbation is the natural contrast.
- It works on single 2-D images with a standard CNN or transformer backbone. The released configs use ConvNeXt-S, Swin-S, and SwAV-ResNet-50 (commented out), so ResNet-101 is a straightforward drop-in.
- Caveat to state in the paper: it was designed for *multi-label* diagnosis, where the confounding comes from disease co-occurrence. In our binary task the confounder bank instead captures any shared latent factor (acquisition and appearance clusters), which is exactly the confounding Caus-TD targets. It is fully supervised, so it uses the 20 % labeled data only, like our other causal baselines.

## Method summary (abstract + code)
1. Backbone feature map, then a Query2Label transformer with one learnable query per class, giving class-specific features h_k.
2. A SwAV-style online clustering of image-level features learns M prototype "confounder" vectors {c_m}, with a running prior π_m = P(c_m).
3. Each class feature attends to every confounder. The classifier is evaluated *per confounder stratum*, and the outputs are combined with the prior π. This is the explicit backdoor adjustment.
4. The final logit averages the adjusted logit with a plain (global) logit.

## Implementation spec (PyTorch)

### Architecture (CODE)
- **Backbone:** in the official ODIR config, ConvNeXt-S (IN-1k), input 448 (resize 512 → random crop 448), last-stage map with 768 channels. For us: ResNet-101 `layer4` (2048 channels).
- **Input projection** (`MultiLabelSwAVNeck` with hid = 0): `Conv1×1(C_in → d)`, d = **512**, with no norm. Gives `S ∈ R^{B×d×h×w}`.
- **Positional encoding:** 2-D sine (DETR style, normalised, N_steps = d/2), grid `img_size/32`.
- **Query2Label transformer:** d = 512, 8 heads, **1 encoder layer**, **2 decoder layers**, FFN 2048, dropout 0.1, post-norm, decoder self-attention kept.
  - K learnable query embeddings `Q_emb ∈ R^{K×d}`, decoder tgt initialised to zeros.
  - Outputs: decoder `H ∈ R^{B×K×d}` (last layer) and encoder memory `Mem ∈ R^{B×d×h×w}`.
- **GroupWiseLinear** (per-class linear): `GWL(H)_k = ⟨W_k, H_k⟩ + b_k`, with W ∈ R^{K×d} and uniform init ±1/√d.
- **Confounder bank** (`MultiLabelSwAVLoss`):
  - Prototypes `P ∈ R^{M×d}` with M = K × `prototype_ratio` (= 3), orthogonal (QR) init, then L2-normalised, trainable.
  - Prior π ∈ Δ^M, initialised uniform, kept as a buffer (`with_avePrior=True`).
  - EMA copy `P_ema`.
- **CausalIntervention** module (`causal_type='explicit'`, `confounder_norm=True`), 8 heads, head_dim 64:
  1. `X = normalize(H, dim=1)`. Code quirk: dim=1 is the class axis. Replicate it as is.
  2. `C = normalize(P_bank, dim=1)`, where P_bank is `P_ema` (or a detached P before the first EMA update).
  3. `Q = W_q X`, `K_c = W_k C`, `V = W_v C`, each `Linear(d,d)`, then split into 8 heads.
  4. `a_{b,k,m,h} = softmax_m( ⟨Q_{b,k,h}, K_{m,h}⟩ / √64 )`.
  5. Per-stratum context: `u_{b,k,m,h} = Q_{b,k,h} + a_{b,k,m,h} · V_{m,h}`. Concatenate the heads, then apply LayerNorm(d) and Dropout(0.1).
  6. Per-stratum logits: `ℓ_{b,m,k} = GWL_out(u_{b,k,m})`.
  7. **Backdoor adjustment:** `z^causal_{b,k} = Σ_m π̄_m ℓ_{b,m,k}`, with `π̄ = (π + 1e-8) / Σ(π + 1e-8)`.
- **Global branch** (`with_global=True`, `global_ratio=0.5`): `z^glob = GWL_fc(H)`.
- **Final logits:** `z = 0.5·z^glob + 0.5·z^causal`.
- **Warm-up behaviour:**
  - For epoch < `warmup_epoch` (10): `z^causal` is replaced by `GWL_out(H)` (no intervention).
  - For epochs 10–15: linear blend `z^causal ← α·z^causal + (1−α)·GWL_out(H)` with α = (epoch − 10)/5.

### Confounder learning: SwAV on encoder memory (CODE)
- **Two augmented views** per image (`MultiLabelMultiView`, num_views = 2). Both views go through the whole network.
- **SwAV input:** `f = normalize(GAP(Mem).detach())`. Because Mem is **detached**, the SwAV loss trains only the prototypes, not the backbone.
- **Scores:** `s = f Pᵀ`. For each assigning view v ∈ {0,1}:
  1. **Codes:** `q_v = Sinkhorn([queue; s_v])`, with ε = 0.05 and 3 iterations, using the *relaxed* Sinkhorn:
     - `Q ← exp(s/ε)ᵀ / ΣQ`.
     - Repeat: `Q ← Q / u^{0.9} / M^{0.1}` (row sums u, α = 0.1), then `Q ← Q / v^{0.7} / B^{0.3}` (column sums v, β = 0.3), then rescale so ΣQ = B.
     - Keep the last-batch rows.
  2. **Swapped prediction:** `L_swav += −(1/(V−1)) Σ_{v'≠v} mean_b Σ_m q_{v,bm} log softmax_m(s_{v',b}/0.1)`.
  3. Average over the assigning views.
- **Feature queue:** per view, length **5,600** (hook, batch 32). Queue features are used for the Sinkhorn only after the queue is full.
- **Prior update** (each step, once the queue is full): `α* = 0.6·mean_b q_batch + 0.4·mean q_queue`, then `π ← normalize(0.8·π + 0.2·α*)`.
- **EMA prototypes:** `P_ema ← normalize(μ P_ema + (1−μ) P)`, with μ ramped linearly 0.1 → 0.9 over the first `warmup_epoch` epochs.
- **Prototype diversity term** `−mean offdiag cos(P,P)` × 0.1. It is computed under `no_grad` in the code, so it has **no gradient effect**. It can be omitted.
- **SwAV weight schedule:** 1.0 until epoch 10, then linear decay to 0 at epoch 30. Prototypes are **frozen from epoch 30**.

### Classification loss (CODE)
- Official: AsymmetricLoss (sigmoid, multi-label, weight 1.0) on z, applied to both views. Targets are repeated for the second view.
- **Total:** `L = L_cls(z_view1, y) + L_cls(z_view2, y) + w_swav(t)·L_swav`. The two-view classification loss is implemented as one batch of 2B, averaged.

### Training (CODE)
- SGD, LR 5e-3, momentum 0.9, wd 1e-4. Linear LR warm-up (start factor 0.01) for 10 epochs, then cosine to epoch 100. 100 epochs.
- Augmentations: Resize 512, RandomCrop 448, RandomGrayscale p = 0.2, GaussianBlur p = 0.2 (σ 0.1–1.0), HFlip 0.5. CLIP mean/std normalisation.

### Inference
Single view, logits z from the final formula. Official: sigmoid per label. Ours: softmax (below).

## Adaptation to the Caus-TD protocol
| Item | Official | Ours |
|---|---|---|
| Backbone | ConvNeXt-S (IN-1k) | **ResNet-101 (IN-1k)** `layer4`, C_in = 2048. At 256 input the map is 8×8, so the sine-PE grid is 256/32 = 8. |
| Input | 448 crops from 512, RGB | 256×256 grayscale ×3. Use our standard augmentation and add a second stochastic view (RandomGrayscale is meaningless for grayscale; keep blur and flip). Two views are required for SwAV. |
| Classes / queries | K = 7–14, multi-label | **K = 2 queries** (normal, PCOM). INFERRED loss: **softmax CE over the 2 GroupWise logits**, the multi-class analogue of ASL. Alternative: ASL on one-hot targets. Pick one and state it. |
| Prototypes | M = 3K | **M = 6** (ratio 3). INFERRED sensitivity: M ∈ {6, 16} on fold-1 validation only. 6 strata is small but faithful. |
| Queue | 5,600 | INFERRED: the labeled set is only about 200–300 images (×2 views), so use **queue = 256** per view. It must stay below the number of labeled images seen before reuse, otherwise the Sinkhorn runs on stale duplicates. |
| Labels | 100 % (supervised) | **20 % labeled only**, batch 16 (×2 views). The unlabeled 80 % is unused. INFERRED optional extension (not the default): the SwAV branch is label-free, so unlabeled images *could* feed the queue and prototypes. Do not report that as BankCausal. |
| Schedule | 100 epochs | **3,000 iterations**, with epoch thresholds mapped proportionally: LR warm-up and no-intervention phase 0–300 it; intervention blend 300–450 it; SwAV weight decay 1 → 0 over 300–900 it; prototype freeze at 900 it; P_ema momentum ramp 0–300 it; cosine LR to 3,000. |
| Optimiser | SGD 5e-3 | Same. INFERRED: backbone at 0.1× LR if fine-tuning becomes unstable with only about 250 labeled images. |
| Synthetic data | n/a | Not used. |

Implementation notes:
- Write a plain PyTorch version without MMPreTrain: about 300 lines. Reuse the DETR/Query2Label transformer and the code above.
- Keep the code quirks (normalisation along dim = 1, un-detached Q in the context, detached SwAV input) for faithfulness, and list them in the supplement.
- Report the same metrics and checkpoint rule as the other baselines.
