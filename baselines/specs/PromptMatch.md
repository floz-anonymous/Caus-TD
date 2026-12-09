# PromptMatch (MedIA 2026): semi-supervised visual prompt tuning for medical image classification

> **Superseded in part (2026-11-21):** checked against the full paper; see `PromptMatch_verification.md`. The optimiser is now SGD lr **0.008**, wd **0.01**: `tune_medical.py` overwrites the yaml values 1e-3 / 1e-4 quoted below, and paper p. 6 confirms the new values.

## Citation (checked 2026-11-21)
J. Xu, Q. Yang, W. Li, Z. Li, Y. Guo, Y. Wang. "PromptMatch: Semi-supervised visual prompt tuning for medical image classification." *Medical Image Analysis*, vol. 115, art. 104274, Jan. 2027 issue. **Published online (Epub) 4 Sep 2026.**
- DOI: https://doi.org/10.1016/j.media.2026.104274
- PubMed: PMID 42705146 (record says "Epub 2026 Sep 4"). OpenAlex gives publication_date 2026-09-04.
- How it was checked: PubMed E-utilities record and OpenAlex record. The ScienceDirect full text is paywalled and was not read.
- Note for the response letter: the printed issue is dated January 2027, but the article was published online in 2026 with a 2026 DOI (`media.2026.*`). Cite it as "MedIA, 2026 (online)".

## Official code
https://github.com/fdu-farm/PromptMatch (MIT-style repo, created 2026-05-25). It is built on PEFAT and VPT. Files read for this spec: `src/engine/PromptMatchTrainer.py`, `src/models/vit_models.py`, `src/models/vit_prompt/swin_transformer.py`, `src/models/vit_backbones/swin_transformer.py`, `src/configs/config.py`, `configs/prompt/isic/.../isic2018-20.yaml`, `sh/isic/isic.sh`.

**Sources for this spec:** the abstract, plus the official code. We could not open the paper body. Every hyper-parameter below comes from the released code or launch script (marked CODE). Details I filled in are marked INFERRED.

## Why it is a fair and relevant comparison
- It is a 2026 semi-supervised classification method for **medical images** in a top journal. It answers the reviewers' "strong recent SSL baseline" request directly, at priority (a).
- It is a consistency-regularisation SSL method (VAT-style adversarial consistency plus confidence-thresholded pseudo-labels). Caus-TD's teacher–student consistency competes with exactly this family.
- Its protocol matches ours: evaluated on ISIC-2018 with **20 % labels** under 5-fold CV, plus NCT-CRC and OCT. Code with fold configs is public.
- It has no diffusion augmentation and no causal component. So it isolates "modern SSL alone" against Caus-TD.

## Method summary (abstract)
The backbone is a frozen, large-scale pre-trained model. Only visual prompts and the heads are learned. The newly initialised prompts are sensitive to perturbation, so PromptMatch **adversarially perturbs the prompts on unlabeled data** and enforces prediction consistency (prompt-space VAT). There are two add-ons:
1. **Deep Prompt Supervision (DPS):** an auxiliary classifier on every block's prompt output.
2. **Instance-Specific Prompts (ISP):** prompts mixed with pooled patch tokens of the current image.

## Implementation spec (PyTorch)

### Architecture (CODE)
- **Backbone:** Swin-B (patch 4, window 7, depths [2,2,18,2], embed dim 128, so stage dims 128/256/512/1024), ImageNet-22k, 224×224 (`swin_base_patch4_window7_224_22k.pth`). Fully **frozen**, kept in eval mode, including dropout and drop-path.
- **Deep VPT prompts:** `NUM_TOKENS = N_p = 5`, prepended ("prepend" location).
  - Shallow prompt `P_0 ∈ R^{1×5×128}` is concatenated after patch embedding.
  - Deep prompts are one 5-token set per Swin block: stage 0 has `depth−1 = 1` set (the first block uses the shallow prompt); stages 1–3 have 2, 18 and 2 sets with dims 256/512/1024.
  - Initialisation: U(−v, v), with v = sqrt(6 / (3·4·4 + 128)) (VPT/Xavier rule).
  - Prompt dropout 0.1.
  - In window attention the prompts are expanded to every window. After attention the prompt outputs are averaged over windows. At patch merging the prompt tokens are channel-concatenated 4× to match the doubled dim.
- **ISP, instance-specific prompts (CODE `BasicLayer.forward`).** Before every block *i*, with patch tokens `X ∈ R^{B×L×C}`:
  `P̃_i = α · AdaptiveAvgPool1d_{N_p}(X^T)^T + (1−α) · P_i`
  - The patch tokens are pooled along the token axis down to 5 tokens.
  - α = `MODEL.PROMPT.DYNAMIC_WEIGHT` = **0.02** in the released ISIC launch script (config default 0.1).
- **Main head:** LayerNorm, then mean over all tokens (prompts and patches), then `Linear(1024, n_cls)` (`MLP_NUM = 0`).
- **DPS heads:** one `Linear(C_l, n_cls)` per block, 24 heads in total, with in-dims [128]·2 + [256]·2 + [512]·18 + [1024]·2. Each head takes the block's output prompt tokens averaged over the 5 tokens: `p_l ∈ R^{B×C_l}`. For the last block, the final-normed prompt average replaces it.
- **Trainable parameters:** prompts, main head and DPS heads only.

### Losses (CODE)
Notation:
- x_l, y: labeled batch; x_u: unlabeled batch.
- f(·): full model logits; f_l(·): DPS head *l*.
- e: current epoch (100 epochs in total).

1. **Supervised loss with DPS:**
   `L_sup = CE(f(x_l), y) + w_dps · Σ_{l=1}^{24} CE(f_l(x_l), y)`, with **w_dps = 0.01** (script `DEEP_SUPERVISION_WEIGHT`). Class weights: none.

2. **Prompt-space adversarial consistency (VAT on prompts).** Active only for e > 20.
   - Perturbed parameters: the deep prompts of the **last stage** (`deep_prompt_embeddings_3`, both blocks, each shaped 5×1024).
   - Steps:
     - `p̂ = softmax(f(x_u))`, the pseudo-target.
     - Initialise `d ~ N(0, I)`, L2-normalised **per prompt token** (row-wise over the 1024 dims).
     - Repeat `N_ITER = 8` times:
       - Set `P ← P + ξ·d` with ξ = 0.01.
       - Compute `D = KL(p̂ ‖ softmax(f(x_u; P+ξd)))` (`F.kl_div(log q, p̂, 'batchmean')`).
       - Set `d ← normalize_rowwise(∂D/∂P)`.
     - Final perturbation: `P_adv = P + d`. Note that the code uses radius ε = 1 per token row, with no extra scaling.
   - `L_adv = KL(p̂ ‖ softmax(f(x_u; P_adv)))`, then the prompts are restored. Weight = 1.
   - Code quirk: p̂ is detached during the power iterations but **not** in the final KL. To be faithful, keep it un-detached. Detaching it is a valid, minor variant.

3. **Unlabeled prompt contrastive loss (DPS on unlabeled data).** Active for e ≥ 20.
   - Run x_u through the model, then compute `conf, ŷ = max softmax(f(x_u))`.
   - Keep samples with conf > **0.95**.
   - Features: final-layer prompt averages of the labeled batch (label y) and of the confident unlabeled samples (label ŷ), each L2-normalised.
   - `L_con = SupCon(features, labels; τ = 0.07, base τ = 0.07, contrast_mode='all')`.
   - Weight: `λ_con(e) = 0.05 · exp(−5 (1 − clip((e−20)/80, 0, 1))²)` (sigmoid ramp-up over 80 epochs; 0.05 = `UNLABEL_DEEP_SUPERVISION_WEIGHT`).

**Total loss:**
- e < 20: `L = L_sup`, and only L_sup is back-propagated.
- After that: `L = L_sup + L_adv + λ_con(e) · L_con`.

### Training procedure (CODE)
- Labeled batch 16. Unlabeled batch 16 × `UNLABEL_MULTIPLIER` 3 = 48. Labeled and unlabeled samples are concatenated in one loader.
- Optimiser: SGD (momentum 0.9), base LR **1e-3**, weight decay 1e-4. Cosine schedule with 10 warm-up epochs, **100 epochs**. Gradient-norm clip 5.0. bf16 autocast.
- Input crop 224 with ImageNet normalisation. The exact augmentation pipeline is inherited from VPT/PEFAT: Resize, then RandomCrop/flip for training and Resize + CenterCrop for test (INFERRED, not re-checked line-by-line).
- Model selection: evaluated on val each epoch; the repo logs val and test every epoch.

### Inference
Use the main head only: `softmax(f(x))`, with ISP active and prompts unperturbed. DPS heads are discarded.

## Adaptation to the Caus-TD protocol
| Item | Official | Our setting | Notes |
|---|---|---|---|
| Backbone | frozen Swin-B-22k + prompts | **Keep Swin-B-22k** (frozen) | PromptMatch's mechanism is prompt-space perturbation, which needs a transformer. A ResNet-101 cannot host VPT prompts, so state this backbone deviation explicitly in the paper. (Optional, INFERRED, not faithful: a "PromptMatch-R101" variant that adds learnable FiLM vectors after each ResNet stage and perturbs the last-stage FiLM vectors. Report it only as a supplementary variant.) |
| Input | 224 RGB | 256×256 grayscale replicated to 3 ch, then **resize to 224** | Swin window 7 needs 224 (56/7 = 8). |
| Classes | 7 (ISIC) | 2 (normal vs PCOM) | Heads become `Linear(C, 2)`. SupCon works unchanged. |
| Batches | 16 L / 48 U | **16 L / 32 U** | Same labeled batch; the unlabeled ratio is 2 instead of 3. |
| Length | 100 epochs | **3,000 iterations** | Convert the epoch-based switches to fractions of training: supervised-only warm-up for the first **20 % (600 it)**; LR warm-up for the first 10 % (300 it), then cosine to 3,000; SupCon ramp-up over iterations 600 → 3,000. |
| LR / optimiser | SGD 1e-3, wd 1e-4, clip 5 | same | Only about 1M parameters are trainable, so this LR is stable. INFERRED: if training is too slow in 3k iterations, try a small sweep {1e-3, 5e-3} on fold-1 validation only. |
| Labels | 20 % | 20 % | Use the same labeled/unlabeled index files as the other baselines. |
| Diffusion synthetic data | n/a | **not used** | Keep PromptMatch on real data only, as for the other SSL baselines. |

Practical notes:
- The perturbation loop costs 8 extra forward/backward passes on the unlabeled batch for each iteration after 20 % of training. This is expensive but fine for 3k iterations.
- Use fp32 or bf16. In the official code, the KL falls back to `log_softmax` when NaN/Inf appears. Implement `F.kl_div(F.log_softmax(logits_d, 1), p̂, reduction='batchmean')` directly.
- Report accuracy, sensitivity, specificity, F1 and AUC with the same thresholds as for the other baselines.
