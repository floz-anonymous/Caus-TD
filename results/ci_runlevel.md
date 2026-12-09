# Run-level paired cluster-bootstrap 95 % CIs of Δbacc (Caus-TD − baseline)

Estimand = mean over paired (fold, seed) runs of cluster-weighted balanced accuracy (threshold 0.5), i.e. the same quantity as the mean columns of the main tables. B = 2000 cluster resamples (within fold for test; shared for external).


## test — trained on PCOS-US

| Baseline | paired runs | Δbacc (mean) | 95 % CI | CI excludes 0 |
|---|---|---|---|---|
| sup | 15 | +0.0 | [+0.0, +0.0] | no |
| mt | 15 | +0.0 | [+0.0, +0.0] | no |
| fixmatch | 15 | +0.0 | [+0.0, +0.0] | no |
| habit | 15 | +0.0 | [+0.0, +0.0] | no |
| hdpan | 15 | +0.5 | [+0.3, +0.7] | yes (Caus-TD higher) |
| mcssal | 15 | +0.0 | [+0.0, +0.1] | no |
| ssmt | 15 | +0.0 | [+0.0, +0.0] | no |
| camil | 15 | +0.0 | [+0.0, +0.0] | no |
| capc | 15 | +0.0 | [+0.0, +0.0] | no |
| caima | 15 | +0.1 | [+0.0, +0.2] | no |
| stcem | 15 | +0.3 | [+0.1, +0.5] | yes (Caus-TD higher) |
| diffaug | 15 | +0.0 | [+0.0, +0.0] | no |
| diffmicv2 | 15 | +0.0 | [+0.0, +0.1] | no |
| cystnet | 15 | +0.0 | [+0.0, +0.0] | no |
| attrguide | 15 | +0.0 | [+0.0, +0.0] | no |
| bankcausal | 15 | +0.0 | [+0.0, +0.0] | no |
| promptmatch | 15 | +0.0 | [+0.0, +0.1] | no |
| sup_full | 5 | +0.0 | [+0.0, +0.0] | no |

## test — trained on PCOSGen

| Baseline | paired runs | Δbacc (mean) | 95 % CI | CI excludes 0 |
|---|---|---|---|---|
| sup | 15 | -2.5 | [-3.6, -1.5] | yes (baseline higher) |
| mt | 15 | -1.6 | [-3.0, -0.0] | yes (baseline higher) |
| fixmatch | 15 | +2.1 | [+0.2, +3.9] | yes (Caus-TD higher) |
| habit | 15 | -2.5 | [-3.7, -1.2] | yes (baseline higher) |
| hdpan | 15 | +1.6 | [+0.3, +2.9] | yes (Caus-TD higher) |
| mcssal | 15 | -0.8 | [-1.9, +0.4] | no |
| ssmt | 15 | -0.6 | [-1.6, +0.5] | no |
| camil | 15 | -1.8 | [-2.8, -0.7] | yes (baseline higher) |
| capc | 15 | -1.0 | [-2.3, +0.1] | no |
| caima | 15 | +2.1 | [+0.9, +3.5] | yes (Caus-TD higher) |
| stcem | 15 | +3.6 | [+2.3, +5.0] | yes (Caus-TD higher) |
| diffaug | 15 | -1.8 | [-2.9, -0.7] | yes (baseline higher) |
| diffmicv2 | 15 | -0.5 | [-2.0, +0.9] | no |
| cystnet | 15 | -1.0 | [-2.5, +0.4] | no |
| attrguide | 15 | +0.4 | [-0.7, +1.5] | no |
| bankcausal | 15 | -2.0 | [-3.3, -1.0] | yes (baseline higher) |
| promptmatch | 15 | +0.4 | [-1.0, +1.8] | no |
| sup_full | 5 | -4.8 | [-6.9, -2.6] | yes (baseline higher) |

## external — trained on PCOS-US

| Baseline | paired runs | Δbacc (mean) | 95 % CI | CI excludes 0 |
|---|---|---|---|---|
| sup | 15 | +2.6 | [+0.0, +5.2] | yes (Caus-TD higher) |
| mt | 15 | +2.8 | [+0.3, +5.3] | yes (Caus-TD higher) |
| fixmatch | 15 | +2.4 | [-0.1, +4.9] | no |
| habit | 15 | +4.5 | [+0.1, +8.4] | yes (Caus-TD higher) |
| hdpan | 15 | -0.2 | [-2.5, +1.8] | no |
| mcssal | 15 | +0.7 | [-2.3, +3.7] | no |
| ssmt | 15 | +3.1 | [-0.2, +6.6] | no |
| camil | 15 | +2.0 | [-0.5, +4.6] | no |
| capc | 15 | +0.1 | [-2.8, +3.0] | no |
| caima | 15 | +4.0 | [+0.7, +7.2] | yes (Caus-TD higher) |
| stcem | 15 | +5.5 | [+2.3, +8.8] | yes (Caus-TD higher) |
| diffaug | 15 | +0.2 | [-2.7, +3.4] | no |
| diffmicv2 | 15 | -0.5 | [-3.5, +2.6] | no |
| cystnet | 15 | +3.8 | [+0.4, +7.2] | yes (Caus-TD higher) |
| attrguide | 15 | +3.0 | [-0.6, +6.6] | no |
| bankcausal | 15 | +4.0 | [+1.2, +6.8] | yes (Caus-TD higher) |
| promptmatch | 15 | +1.1 | [-2.8, +5.1] | no |
| sup_full | 5 | +3.0 | [+0.0, +5.7] | yes (Caus-TD higher) |

## external — trained on PCOSGen

| Baseline | paired runs | Δbacc (mean) | 95 % CI | CI excludes 0 |
|---|---|---|---|---|
| sup | 15 | -1.3 | [-2.8, +0.1] | no |
| mt | 15 | +2.1 | [+0.5, +3.8] | yes (Caus-TD higher) |
| fixmatch | 15 | +2.0 | [+0.2, +3.8] | yes (Caus-TD higher) |
| habit | 15 | +0.7 | [-1.9, +3.2] | no |
| hdpan | 15 | +4.6 | [+2.6, +6.6] | yes (Caus-TD higher) |
| mcssal | 15 | -2.6 | [-5.5, +0.2] | no |
| ssmt | 15 | -1.1 | [-3.3, +1.1] | no |
| camil | 15 | -0.8 | [-1.9, +0.5] | no |
| capc | 15 | -1.2 | [-3.1, +0.7] | no |
| caima | 15 | +3.4 | [+1.2, +5.6] | yes (Caus-TD higher) |
| stcem | 15 | +2.6 | [+0.1, +5.2] | yes (Caus-TD higher) |
| diffaug | 15 | -2.7 | [-4.9, -0.7] | yes (baseline higher) |
| diffmicv2 | 15 | +2.6 | [+0.4, +4.9] | yes (Caus-TD higher) |
| cystnet | 15 | +1.2 | [-1.3, +4.0] | no |
| attrguide | 15 | -0.4 | [-2.2, +1.3] | no |
| bankcausal | 15 | +1.4 | [-0.1, +2.8] | no |
| promptmatch | 15 | +2.4 | [-0.5, +4.9] | no |
| sup_full | 5 | -9.9 | [-13.3, -6.5] | yes (baseline higher) |
