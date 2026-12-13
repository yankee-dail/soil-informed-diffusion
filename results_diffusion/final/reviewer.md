## Group (c), n=2419: baselines against the ensemble (per-patch RMSE)

| Method | runs | RMSE | MAE | PSNR | SSIM | SAM | diff vs ensemble | 95% CI (ROI bootstrap) | relative | improved | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Ensemble | 1 | 0.0594 | 0.0424 | 25.27 | 0.836 | 12.68 | 0 | | | | |
| + mean training residual mu | 1 | 0.0581 | 0.0422 | 25.17 | 0.810 | 12.07 | -0.0013 | [-0.0040, +0.0016] | -2.2% | 63% | 6.9e-25 |
| + offset from clear input pixels | 1 | 0.0635 | 0.0471 | 24.84 | 0.818 | 14.83 | +0.0041 | [+0.0014, +0.0068] | +6.9% | 31% | 1.8e-67 |
| + gain and offset from clear input pixels | 1 | 0.0661 | 0.0483 | 24.55 | 0.806 | 15.34 | +0.0066 | [+0.0024, +0.0120] | +11.2% | 26% | 7.9e-129 |
| + histogram matching to clear input pixels | 1 | 0.0691 | 0.0503 | 24.12 | 0.792 | 15.96 | +0.0097 | [+0.0046, +0.0161] | +16.3% | 20% | 6.8e-206 |
| + clear input pixels pasted in | 1 | 0.0668 | 0.0480 | 24.36 | 0.798 | 14.83 | +0.0074 | [+0.0027, +0.0142] | +12.5% | 22% | 2.9e-175 |
| UnCRtainTS model 1 | 1 | 0.0619 | 0.0433 | 25.03 | 0.830 | 12.55 | +0.0025 | [+0.0006, +0.0050] | +4.1% | 40% | 2.0e-36 |
| model 1 fine-tuned | 3 | 0.0483 ± 0.0005 | 0.0342 ± 0.0003 | 26.64 ± 0.10 | 0.853 ± 0.001 | 10.43 ± 0.26 | -0.0111 | [-0.0196, -0.0030] | -18.7% | 72% | 7.4e-124 |
| head on model 1 | 3 | 0.0536 ± 0.0010 | 0.0380 ± 0.0006 | 26.05 ± 0.10 | 0.826 ± 0.000 | 11.02 ± 0.02 | -0.0059 | [-0.0103, -0.0022] | -9.8% | 66% | 1.8e-71 |
| head on ensemble (proposed) | 3 | 0.0509 ± 0.0010 | 0.0373 ± 0.0006 | 26.40 ± 0.10 | 0.831 ± 0.001 | 11.00 ± 0.10 | -0.0085 | [-0.0135, -0.0043] | -14.4% | 74% | 1.5e-140 |
| head (unchanged) on fine-tuned model 1 | 3 | 0.0518 ± 0.0009 | 0.0380 ± 0.0007 | 26.01 ± 0.16 | 0.839 ± 0.002 | 10.78 ± 0.09 | -0.0077 | [-0.0158, +0.0000] | -12.9% | 64% | 2.2e-53 |
| head retrained on fine-tuned model 1 | 1 | 0.0471 | 0.0349 | 27.01 | 0.842 | 10.25 | -0.0123 | [-0.0191, -0.0060] | -20.7% | 79% | 3.5e-201 |
| head with SSIM loss, on ensemble | 1 | 0.0581 | 0.0422 | 25.17 | 0.810 | 12.07 | -0.0013 | [-0.0040, +0.0016] | -2.2% | 63% | 6.9e-25 |
| small head (16 ch), on ensemble | 1 | 0.0512 | 0.0377 | 26.38 | 0.834 | 11.47 | -0.0082 | [-0.0120, -0.0044] | -13.8% | 79% | 1.5e-184 |

head on model 1 minus model 1 fine-tuned: +0.0052 [-0.0023, +0.0132], +10.9%, first better on 38% of patches, Wilcoxon p 4.6e-42

head on ensemble minus model 1 fine-tuned: +0.0025 [-0.0036, +0.0085], +5.3%, first better on 42% of patches, Wilcoxon p 4.0e-19

head on fine-tuned model 1 minus fine-tuned model 1 (run 1): +0.0041 [+0.0015, +0.0068], +8.7%, first better on 34% of patches, Wilcoxon p 9.5e-78

head retrained on fine-tuned model 1 minus fine-tuned model 1 (run 1): -0.0005 [-0.0041, +0.0029], -1.0%, first better on 49% of patches, Wilcoxon p 3.4e-02

## Fine-tuned model 1 against the head: per ROI, leave one ROI out, cloud strata, error thirds (group (c), relative RMSE change vs ensemble)

| ROI | n | ensemble | head on ensemble | fine-tuned (3 run(s)) | head retrained on fine-tuned |
|---|---|---|---|---|---|
| ROIs1868_100 | 172 | 0.0496 | -4.4% | +4.5% | -5.1% |
| ROIs1868_119 | 227 | 0.0440 | -6.5% | -9.1% | -8.3% |
| ROIs1868_142 | 179 | 0.0708 | -13.1% | -16.8% | -15.3% |
| ROIs1868_73 | 232 | 0.0358 | -1.3% | +20.3% | -8.9% |
| ROIs1970_132 | 13 | 0.0335 | +13.0% | +27.6% | +23.0% |
| ROIs1970_139 | 270 | 0.0475 | -5.5% | +5.5% | +0.8% |
| ROIs1970_20 | 256 | 0.0802 | -23.7% | -49.0% | -42.9% |
| ROIs2017_103 | 345 | 0.0668 | -7.7% | -22.0% | -23.1% |
| ROIs2017_108 | 189 | 0.0539 | -27.5% | -27.9% | -34.2% |
| ROIs2017_140 | 226 | 0.0634 | -38.3% | -20.1% | -36.2% |
| ROIs2017_32 | 15 | 0.0388 | +41.5% | +42.5% | +38.9% |
| ROIs2017_63 | 295 | 0.0756 | -11.3% | -27.4% | -15.3% |

head on ensemble: leave-one-ROI-out change -15.6% to -11.7%; ROIs worse than ensemble: 2

fine-tuned (3 run(s)): leave-one-ROI-out change -21.1% to -13.6%; ROIs worse than ensemble: 5

head retrained on fine-tuned: leave-one-ROI-out change -22.8% to -17.0%; ROIs worse than ensemble: 3

| stratum (group (c)) | head on ensemble | fine-tuned (3 run(s)) | head retrained on fine-tuned |
|---|---|---|---|
| cloud fraction (0, 0.1] n=1340 | -14.9% (75%) | -23.9% (78%) | -24.8% (83%) |
| cloud fraction (0.1, 0.3] n=306 | -11.3% (63%) | -9.4% (53%) | -18.8% (75%) |
| cloud fraction (0.3, 0.6] n=271 | -8.3% (58%) | -2.3% (48%) | -11.0% (60%) |
| cloud fraction (0.6, 1] n=502 | -17.2% (87%) | -17.2% (81%) | -15.4% (82%) |
| offset part of ensemble error (0.00211, 0.034] n=806 | +17.0% (34%) | +26.0% (27%) | +8.9% (47%) |
| offset part of ensemble error (0.034, 0.0558] n=806 | -17.3% (89%) | -20.5% (91%) | -23.0% (92%) |
| offset part of ensemble error (0.0558, 0.121] n=806 | -25.7% (99%) | -36.3% (98%) | -31.6% (99%) |

Full protocol, fine-tuned with the clear-input rule: all 0.0381, (a) 0.0013, (b) 0.0483, (c) 0.0483
Fine-tuned without the rule: all 0.0451, (a) 0.0397, (b) 0.0377, (c) 0.0483
fine-tuned MAE in (c): 0.0342
fine-tuned PSNR in (c): 26.6424
fine-tuned SSIM in (c): 0.8530
fine-tuned SAM in (c): 10.4294

## Relative RMSE change (head on ensemble vs ensemble) by patch property, group (c)

| property | Spearman rho with relative change | p | tercile 1 | tercile 2 | tercile 3 |
|---|---|---|---|---|---|
| ensemble RMSE | -0.58 | 1.2e-214 | +13.3% (≤0.0484, n=807) | -17.3% (≤0.0699, n=806) | -23.1% (≤0.135, n=806) |
| offset part of the ensemble error | -0.71 | 0.0e+00 | +17.2% (≤0.034, n=807) | -17.3% (≤0.0558, n=806) | -25.7% (≤0.121, n=806) |
| target brightness (mean reflectance) | -0.45 | 2.5e-121 | +1.1% (≤0.141, n=807) | -17.4% (≤0.158, n=806) | -22.6% (≤0.244, n=806) |
| target texture (mean gradient) | -0.17 | 2.4e-16 | -12.1% (≤0.00639, n=807) | -13.4% (≤0.00837, n=806) | -17.1% (≤0.024, n=806) |
| target NDVI | -0.22 | 1.5e-27 | -13.9% (≤0.298, n=807) | -7.4% (≤0.515, n=806) | -19.4% (≤0.816, n=806) |
| snow fraction (NDSI > 0.4) | +0.20 | 1.6e-23 | -17.0% (≤0, n=1794) | -6.0% (≤0.1, n=593) | +11.0% (≤0.985, n=32) |
| cloud fraction of least cloudy input | +0.02 | 3.1e-01 | -14.1% (≤0.015, n=807) | -14.7% (≤0.27, n=806) | -14.3% (≤1, n=806) |

Share of the ensemble's MSE that is a per-band patch offset, group (c): median 0.65

## The two ROIs where the head is worse, against the other ten (group (c), medians)

| ROI | n | relative change | ensemble RMSE | offset share of MSE | brightness | NDVI | snow | texture |
|---|---|---|---|---|---|---|---|---|
| ROIs1970_132 | 13 | +13.0% | 0.0305 | 0.36 | 0.159 | 0.36 | 0.00 | 0.0135 |
| ROIs2017_32 | 15 | +41.5% | 0.0409 | 0.17 | 0.141 | 0.08 | 0.11 | 0.0074 |
| other ROIs | 2391 | -14.7% | 0.0609 | 0.65 | 0.150 | 0.38 | 0.00 | 0.0074 |

## SSIM terms and NDVI error, group (c) (mean over patches; head averaged over runs)

| method | SSIM | luminance term | contrast-structure term | NDVI MAE | NDVI bias | offset RMSE |
|---|---|---|---|---|---|---|
| Ensemble | 0.8365 | 0.9428 | 0.8830 | 0.1958 | -0.1457 | 0.0464 |
| Proposed (head on ensemble) | 0.8311 | 0.9436 | 0.8807 | 0.1765 | -0.0576 | 0.0352 |
| model 1 fine-tuned (run 1) | 0.8546 | 0.9587 | 0.8908 | 0.1607 | +0.0198 | 0.0323 |
| head with SSIM loss (run 1) | 0.8096 | 0.9167 | 0.8829 | 0.1949 | +0.0746 | 0.0446 |
| histogram matching | 0.7920 | 0.9143 | 0.8601 | 0.2371 | -0.1904 | 0.0528 |

NDVI MAE, proposed minus ensemble: -0.0193 [-0.0464, +0.0051], -9.8%, lower on 64% of patches

SSIM change (proposed minus ensemble) by target texture tercile: -0.0054, -0.0082, -0.0025
ssim_l change: +0.0008, higher on 52% of patches
ssim_cs change: -0.0023, higher on 26% of patches

## Ensemble spread (per patch) as an error indicator, group (c)

Spearman rho, spread vs ensemble RMSE: 0.30; spread vs proposed RMSE: 0.37
