# AttrGuide (MICCAI 2026): attribute-guided dual-branch ultrasound image classification

## Citation (checked 2026-11-21)
B. Zhao, Y. Li, J. Liu, B. Du. "Boosting Ultrasound Image Classification via Attribute-Guided Dual-Branch Framework." In: *Medical Image Computing and Computer Assisted Intervention – MICCAI 2026*, LNCS vol. 16886, Springer, Sept. 2026 (page numbers still "pending").
- MICCAI 2026 open-access page: https://papers.miccai.org/miccai-2026/0113-Paper3025.html
- Paper PDF: https://papers.miccai.org/miccai-2026/paper/3025_paper.pdf
- Proceedings book: https://link.springer.com/book/10.1007/978-3-032-38059-3. A paper-level DOI is not yet assigned. Cite it as LNCS 16886 and update the DOI before camera-ready.
- How it was checked: papers.miccai.org (official MICCAI 2026 open-access proceedings, LNCS volume listed) and the JunMa11 MICCAI-2026 papers-with-code list. We read the full PDF.

## Official code
https://github.com/zhaobo253-crypto/AttrGuide. It includes a `resnet50_attrguide` and a `vitbase_attrguide` experiment and supports `--backbone resnet101`. Files read: `models/FetalAttributeClassifier.py`, `utils/losses.py`, `train_fetal_attribute_model.py`, `generate_attribute_embeddings.py`, `utils/attribute_processor.py`, `examples/attributes_breast.csv`.

## Why it is a fair and relevant comparison
- It is a 2026 **ultrasound-specific** classification method, which covers priority (c). It targets the failure modes that Caus-TD also addresses: speckle, low contrast, operator- and device-dependent appearance, and reliance on superficial texture shortcuts.
- Its motivation is robustness to acquisition shift through domain-agnostic clinical priors. That is a non-causal answer to the same confounding problem Caus-TD handles by intervention. So it is an informative contrast for the "causal vs. knowledge-prior" debate.
- It is plug-and-play on a standard CNN, and the code natively supports **ResNet-101**. We can therefore run it on the *same backbone* as Caus-TD.
- The authors themselves attach it to **DiffMIC-v2**, which is already one of our baselines. That makes the comparison chain coherent: DiffMIC-v2 → DiffMIC-v2/ResNet + AttrGuide → Caus-TD.
- It is a supervised method, used on the labeled 20 % only, just like our supervised causal baselines (CaPC, CaIMA, etc.).

## Method summary
- A baseline encoder + FC branch gives z_cls.
- A parallel **attribute-guided branch** works as follows:
  - An LLM generates clinical attribute phrases per class.
  - CLIP's text encoder embeds the phrases offline.
  - The visual patch features and the attribute embeddings are projected into a shared space.
  - Patch–attribute cosine maps are pooled into attribute logits.
  - A fixed binary class–attribute matrix M converts these into class logits z_attr.
- A learnable fusion weight mixes z_cls and z_attr into z_fus.
- Training uses CE on z_fus plus an attribute BCE and an attribute regulariser. The attribute targets come **only from class labels** through M; no per-image attribute annotation is needed.

## Implementation spec (PyTorch)
In the source tags below, "PAPER" means the MICCAI paper text and "CODE" means the released code. Where they differ, the code value is used and the difference is noted.

### Offline attribute embedding (CODE `generate_attribute_embeddings.py`)
1. **Attribute table (CSV):** one row per class with about 30 short attribute phrases (`name,attr_1,…,attr_30`).
2. Collect the **unique** phrases across all classes, keeping first-occurrence order. This gives K attributes. A phrase listed for several classes appears once in A and gets a 1 in each of those classes' rows of M.
3. Build the class–attribute matrix `M ∈ {0,1}^{C×K}` with M[c,k] = 1 if phrase k is in class c's row. It is fixed and not trainable (`register_buffer`, `requires_grad_(False)`).
4. Compute the text anchors `e_k = CLIP_text(prompt(a_k))` with CLIP **ViT-B/32** (d = 512). The prompt template is `"an ultrasound image showing {attr}"`, with "smart prompt" on: fragments that are already sentence-like are used raw. Save E ∈ R^{K×512}. CLIP is not used at train or test time beyond this.

### Network (CODE `FetalAttributeClassifier`, PAPER Eq. 1, 4, 5)
- **Backbone B:** torchvision ResNet (ImageNet weights) truncated before `fc` and keeping the avg-pool. *Code detail:* `nn.Sequential(*children[:-1])` keeps `avgpool`, so for ResNet the "patch" set collapses to a single 1×1 vector. To follow the paper's patch-level design, take the **layer4 map before avg-pool** (see adaptation notes; INFERRED fix).
  - Feature map `F ∈ R^{B×2048×h×w}`, patches `v_i`, i = 1..N = h·w.
  - Global feature `g = GAP(F) ∈ R^{2048}`.
- **Baseline branch:** `z_cls = Dropout_{0.1}(W_cls g)` with `W_cls: Linear(2048, C)`. In the code the dropout is applied to the logits.
- **Projections:**
  - `ṽ_i = norm(Dropout_{0.4}(W_v v_i))` with `W_v: Linear(2048, 512)`. The same layer is shared for patches and for g.
  - `ẽ_k = norm(Dropout_{0.2}(W_a e_k))` with `W_a: Linear(512, 512)`.
- **Patch–attribute similarity and pooling (Eq. 1):**
  `s_{k,i} = cos(ṽ_i, ẽ_k)`, `w_{k,i} = softmax_i(γ s_{k,i})` with **γ = 2.0** (CODE), `ℓ_k = Σ_i w_{k,i} s_{k,i} / (1.2·τ)`.
  τ is a learnable temperature initialised at 1.0. The 1.2 factor is CODE only.
- **Attribute activations:** `p = σ(ℓ) ∈ [0,1]^K`.
- **Attribute-to-class mapping (Eq. 4):**
  `s_c = Σ_k M_{c,k} p_k² / (Σ_k M_{c,k} p_k + ε)`, then `z_attr,c = 20·(s_c − 0.5)` (CODE scaling to about [−10, 10]). If a class has no attributes, its logit is −1e6.
- **Adaptive fusion (Eq. 5):** `α = σ(w_α)` with `w_α` learnable, initialised at **0.7** (so α ≈ 0.668), and `z_fus = α·z_cls/τ + (1−α)·z_attr/τ`, using the same learnable τ.

### Losses (PAPER Eq. 2, 3, 6; weights from CODE defaults)
Let `m_y = M[y] ∈ {0,1}^K`.
- `L_fus = CE(z_fus, y)`.
- `L_attr-pred = BCEWithLogits(ℓ, m_y)`, averaged over K and the batch.
- `L_reg = MSE(σ(ℓ), m_y) + β_cos · (1 − cos(σ(ℓ), m_y))`. The **paper uses β_cos = 1** and the **code uses β_cos = 0.2**. Use 0.2 to match the released results, and note this in the supplement.
- **Total:** `L = 0.5·L_fus + 0.3·L_reg + 0.2·L_attr-pred` (λ_fus = 0.5, λ_reg = 0.3, λ_attr-pred = 0.2, `train_mode = "fus"`).
- All modules are trained jointly: backbone, projections, W_cls, τ, w_α.

### Training (CODE defaults)
- Adam (β = 0.9, 0.999), LR **1e-4**, weight decay **3e-4**, batch 32, 100 epochs, AMP.
- Optional StepLR (step = epochs/3, γ = 0.5) when `--use_scheduler` is set.
- Augmentation: Resize(256), RandomCrop(224), RandomHorizontalFlip, ImageNet normalisation. Test: Resize(256), CenterCrop(224).
- Model selection: best validation accuracy (`--save_best_only`).

### Inference
`argmax softmax(z_fus)`. The attribute activations p give interpretable evidence (optional figure).

## Adaptation to the Caus-TD protocol
1. **Backbone:** `--backbone resnet101` with ImageNet weights, the same initialisation as Caus-TD. Fix the patch-pooling detail (INFERRED): drop both `avgpool` and `fc`, take `layer4` (2048×8×8 at 256 input, so N = 64 patches), and compute g = GAP. This implements the paper's Eq. (1) as written. Also report the code-as-released variant if time permits.
2. **Input:** 256×256 grayscale replicated to 3 channels. Use the same augmentations as the other baselines rather than Resize/Crop to 224. INFERRED: the method is resolution-agnostic.
3. **Classes:** C = 2 (normal, PCOM). **The attribute table must be written for PCOM.** The paper generates it with an LLM from guidelines and reports that expert-selected attributes do slightly better (86.4 vs 85.4 %). We recommend an LLM draft that a clinician co-author then checks against the Rotterdam / 2023 International PCOS Guideline ultrasound criteria. Freeze the table *before* any test-fold evaluation. Below is an illustrative starting point (INFERRED, to be checked by a clinician), about 10–15 phrases per class:
   - `pcom`: "multiple small peripheral follicles", "string of pearls follicle arrangement", "twenty or more follicles per ovary", "follicles 2 to 9 mm in diameter", "enlarged ovarian volume", "increased central stromal echogenicity", "increased stromal area", "absence of a dominant follicle", "peripherally displaced follicles", "rounded enlarged ovary", "hyperechoic dense stroma", "numerous uniform small cysts".
   - `normal`: "normal sized ovary", "few scattered follicles", "dominant follicle present", "follicles of varying sizes", "normal stromal echogenicity", "homogeneous ovarian stroma", "fewer than twenty follicles", "no peripheral follicle crowding", "corpus luteum present", "normal ovarian volume", "random follicle distribution".
   - Avoid phrases that leak acquisition or label artefacts, such as "image annotation", device names or caliper marks.
4. **Labels / SSL:** train on the **20 % labeled** split only (batch 16). The method is supervised, and adding pseudo-labels would no longer be AttrGuide. The unlabeled 80 % is not used. Synthetic diffusion images: **not used**.
5. **Schedule:** **3,000 iterations**, Adam 1e-4, wd 3e-4, StepLR ×0.5 at iterations 1,000 and 2,000 (equivalent to `--use_scheduler` with epochs/3). Optional (INFERRED): give the newly initialised branch (W_v, W_a, W_cls, τ, w_α) a 10× LR. Not in the code, so leave it off by default.
6. **Model selection and metrics:** the same validation-based checkpoint rule and metrics as the other baselines.
7. **Cost:** under 5 % overhead and about 1.3M extra parameters compared with plain ResNet-101 (paper rebuttal).
