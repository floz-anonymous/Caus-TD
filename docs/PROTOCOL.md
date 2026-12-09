# Evaluation protocol

A checklist for anyone evaluating on these collections. Each item exists because
ignoring it changes the conclusions.

## 1. Split by duplicate cluster, never by image

The development collections are web-sourced and carry no patient identifiers.
`scripts/01_build_manifest.py` computes an MD5 digest and a 64-bit perceptual hash for
every image, links two images when the digests match or the hashes differ in at most
τ = 6 bits, and merges linked images into clusters with union–find **across all three
datasets jointly**.

Calibration of τ uses OvUS-301 as a negative control, since nearly every image there
comes from a different patient:

| τ | OvUS-301 clusters | Label conflicts |
|---|---|---|
| 0 | 297 | 0 |
| 6 | 294 | 0 |
| 8 | 282 | 4 |
| 10 | 237 | 16 |

τ = 6 is the largest threshold that introduces no conflicting-label cluster.
Full output: `results/audit.txt`.

## 2. Weight every metric by cluster

Each image is weighted by the inverse size of its duplicate cluster within the
evaluation set, so each independent scan contributes equally. Without this, a source
scan with 340 augmented copies dominates the score.

## 3. Test for a class-wise acquisition gap

In PCOS-US the two classes differ in properties unrelated to morphology:

| | PCOM+ | PCOM− |
|---|---|---|
| Median file size | 13.4 KB | 54.1 KB |
| Mean brightness | 73.1 | 53.1 |
| Mean black-border fraction | 0.15 | 0.31 |

and no image dimension occurs in both classes. PCOSGen shows no comparable gap.

## 4. Include an external test set

Where the training data contain such a gap, in-domain accuracy saturates and stops
discriminating between methods. Across the 18 methods trained on PCOS-US, in-domain
balanced accuracy spans 0.5 points (99.5–100 %) while external balanced accuracy spans
six points, and the two are unrelated (|ρ| = 0.14, p = 0.57; Spearman). Trained on
PCOSGen, which has no such gap, the two are related (ρ = 0.61, p = 0.01).

## 5. Report uncertainty, two ways

* **Wilcoxon signed-rank** over the 15 paired (fold, seed) runs, Holm-corrected within
  each dataset and evaluation set — reflects variability across training runs.
* **Paired cluster bootstrap** (B = 2,000) at run level, recomputing the mean over the
  same 15 paired runs — reflects variability of the test sample.

They answer different questions; report both and state which criterion a difference meets.

## 6. Keep synthesis inside the fold

A generative model trained before the split has seen test images. Train it per fold on
that fold's training clusters only, and filter samples against **their own source
image** within a band that excludes both corrupted outputs and near-copies.
