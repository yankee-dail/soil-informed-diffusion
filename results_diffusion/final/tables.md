## 1. Official protocol, 5 regions, n=3716 (2911 cloudy = target not an input). Mean ± std over seeds

| Method | seeds | RMSE | SSIM | SAM | cloudy RMSE | cloudy PSNR | cloudy SSIM | cloudy SAM | america | africa | asiaEast | asiaWest | europa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UnCRtainTS model 1 | 1 | 0.0512 | 0.866 | 10.21 | 0.0596 | 25.57 | 0.842 | 11.76 | 0.0301 | 0.0374 | 0.0414 | 0.0431 | 0.0689 |
| UnCRtainTS 5-model ensemble | 1 | 0.0489 | 0.872 | 10.22 | 0.0574 | 25.80 | 0.848 | 11.87 | 0.0287 | 0.0351 | 0.0416 | 0.0416 | 0.0650 |
| UnCRtainTS model 1 + copy rule | 1 | 0.0469 | 0.872 | 9.41 | 0.0596 | 25.56 | 0.837 | 11.95 | 0.0188 | 0.0311 | 0.0412 | 0.0433 | 0.0645 |
| UnCRtainTS ensemble + copy rule | 1 | 0.0453 | 0.876 | 9.49 | 0.0575 | 25.75 | 0.842 | 12.06 | 0.0188 | 0.0294 | 0.0413 | 0.0422 | 0.0614 |
| head (model 1 base) + copy rule | 3 | 0.0416 ± 0.0007 | 0.869 ± 0.000 | 8.45 ± 0.02 | 0.0527 ± 0.0009 | 26.40 ± 0.08 | 0.834 ± 0.000 | 10.68 ± 0.02 | 0.0190 ± 0.0001 | 0.0202 ± 0.0002 | 0.0402 ± 0.0007 | 0.0423 ± 0.0006 | 0.0562 ± 0.0017 |
| head (model 1 base), no copy rule | 3 | 0.0489 ± 0.0009 | 0.853 ± 0.002 | 10.40 ± 0.19 | 0.0520 ± 0.0007 | 26.37 ± 0.14 | 0.834 ± 0.002 | 10.99 ± 0.20 | 0.0293 ± 0.0003 | 0.0376 ± 0.0012 | 0.0412 ± 0.0007 | 0.0460 ± 0.0034 | 0.0633 ± 0.0017 |
| head trained on model 1, ensemble base + copy rule | 3 | 0.0398 ± 0.0006 | 0.872 ± 0.000 | 8.42 ± 0.06 | 0.0504 ± 0.0008 | 26.69 ± 0.08 | 0.838 ± 0.000 | 10.66 ± 0.08 | 0.0189 ± 0.0001 | 0.0190 ± 0.0001 | 0.0398 ± 0.0005 | 0.0409 ± 0.0006 | 0.0529 ± 0.0015 |
| head trained on ensemble base + copy rule | 3 | 0.0394 ± 0.0007 | 0.873 ± 0.001 | 8.35 ± 0.07 | 0.0499 ± 0.0009 | 26.82 ± 0.15 | 0.839 ± 0.002 | 10.56 ± 0.08 | 0.0190 ± 0.0001 | 0.0190 ± 0.0005 | 0.0384 ± 0.0006 | 0.0421 ± 0.0022 | 0.0524 ± 0.0013 |
| head trained on model 1, ensemble base, no copy rule | 3 | 0.0467 ± 0.0009 | 0.857 ± 0.002 | 10.29 ± 0.16 | 0.0497 ± 0.0006 | 26.67 ± 0.13 | 0.838 ± 0.003 | 10.94 ± 0.17 | 0.0285 ± 0.0003 | 0.0359 ± 0.0013 | 0.0407 ± 0.0005 | 0.0444 ± 0.0036 | 0.0593 ± 0.0015 |
| head trained on ensemble base, no copy rule | 3 | 0.0467 ± 0.0016 | 0.856 ± 0.004 | 10.31 ± 0.17 | 0.0495 ± 0.0018 | 26.72 ± 0.30 | 0.838 ± 0.004 | 10.89 ± 0.17 | 0.0300 ± 0.0008 | 0.0366 ± 0.0008 | 0.0392 ± 0.0007 | 0.0479 ± 0.0069 | 0.0589 ± 0.0029 |
| head (model 1 base) + copy rule, seed 0 only | 1 | 0.0409 | 0.869 | 8.45 | 0.0518 | 26.45 | 0.834 | 10.69 | 0.0189 | 0.0199 | 0.0410 | 0.0432 | 0.0541 |
| head without terrain inputs (model 1 base) + copy rule, seed 0 | 1 | 0.0412 | 0.871 | 8.46 | 0.0523 | 26.45 | 0.836 | 10.70 | 0.0189 | 0.0200 | 0.0397 | 0.0426 | 0.0557 |
| head (model 1 base) + copy rule + flip averaging, seed 0 | 1 | 0.0409 | 0.869 | 8.45 | 0.0518 | 26.45 | 0.834 | 10.69 | 0.0189 | 0.0199 | 0.0410 | 0.0432 | 0.0541 |

## 2. RMSE by patch group

| Method | target is an input (n=805) | clear input, not the target (n=492) | no clear input (n=2419) |
|---|---|---|---|
| UnCRtainTS model 1 | 0.0209 | 0.0484 | 0.0619 |
| UnCRtainTS 5-model ensemble | 0.0182 | 0.0477 | 0.0594 |
| UnCRtainTS model 1 + copy rule | 0.0010 | 0.0483 | 0.0619 |
| UnCRtainTS ensemble + copy rule | 0.0009 | 0.0483 | 0.0594 |
| head (model 1 base) + copy rule | 0.0014 ± 0.0001 | 0.0483 ± 0.0000 | 0.0536 ± 0.0010 |
| head (model 1 base), no copy rule | 0.0379 ± 0.0019 | 0.0441 ± 0.0031 | 0.0536 ± 0.0010 |
| head trained on model 1, ensemble base + copy rule | 0.0014 ± 0.0000 | 0.0483 ± 0.0000 | 0.0509 ± 0.0010 |
| head trained on ensemble base + copy rule | 0.0013 ± 0.0001 | 0.0483 ± 0.0000 | 0.0502 ± 0.0011 |
| head trained on model 1, ensemble base, no copy rule | 0.0356 ± 0.0020 | 0.0439 ± 0.0032 | 0.0509 ± 0.0010 |
| head trained on ensemble base, no copy rule | 0.0367 ± 0.0018 | 0.0461 ± 0.0050 | 0.0502 ± 0.0011 |
| head (model 1 base) + copy rule, seed 0 only | 0.0014 | 0.0483 | 0.0525 |
| head without terrain inputs (model 1 base) + copy rule, seed 0 | 0.0014 | 0.0483 | 0.0531 |
| head (model 1 base) + copy rule + flip averaging, seed 0 | 0.0014 | 0.0483 | 0.0525 |

## 3. Paired tests on per-patch RMSE (method − baseline; the method's error is its mean over seeds). Interval: 95%, bootstrap over ROIs

| Method | Baseline | Patches | Mean diff | 95% CI | Relative | Improved | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| head (model 1 base) + copy rule | unc1 | all (n=3716, 13 ROIs) | -0.0096 | [-0.0154, -0.0049] | -18.8% | 73% | 3.5e-239 |
| head (model 1 base) + copy rule | unc1 | cloudy (n=2911, 13 ROIs) | -0.0069 | [-0.0117, -0.0028] | -11.6% | 67% | 1.4e-117 |
| head (model 1 base) + copy rule | ens | all (n=3716, 13 ROIs) | -0.0074 | [-0.0112, -0.0039] | -15.0% | 70% | 2.2e-168 |
| head (model 1 base) + copy rule | ens | cloudy (n=2911, 13 ROIs) | -0.0048 | [-0.0086, -0.0016] | -8.3% | 63% | 3.1e-66 |
| head (model 1 base) + copy rule | unc1_copy | all (n=3716, 13 ROIs) | -0.0053 | [-0.0091, -0.0019] | -11.3% | 46% | 1.5e-117 |
| head (model 1 base) + copy rule | unc1_copy | cloudy (n=2911, 13 ROIs) | -0.0069 | [-0.0117, -0.0027] | -11.6% | 59% | 3.0e-124 |
| head (model 1 base) + copy rule | ens_copy | all (n=3716, 13 ROIs) | -0.0037 | [-0.0067, -0.0011] | -8.2% | 43% | 3.1e-66 |
| head (model 1 base) + copy rule | ens_copy | cloudy (n=2911, 13 ROIs) | -0.0049 | [-0.0086, -0.0017] | -8.4% | 54% | 1.8e-71 |
| head (model 1 base), no copy rule | unc1 | all (n=3716, 13 ROIs) | -0.0023 | [-0.0061, +0.0018] | -4.5% | 56% | 5.7e-19 |
| head (model 1 base), no copy rule | unc1 | cloudy (n=2911, 13 ROIs) | -0.0076 | [-0.0126, -0.0033] | -12.8% | 70% | 7.4e-129 |
| head (model 1 base), no copy rule | ens | all (n=3716, 13 ROIs) | -0.0000 | [-0.0034, +0.0036] | -0.1% | 52% | 1.8e-03 |
| head (model 1 base), no copy rule | ens | cloudy (n=2911, 13 ROIs) | -0.0055 | [-0.0095, -0.0020] | -9.5% | 65% | 2.4e-75 |
| head (model 1 base), no copy rule | unc1_copy | all (n=3716, 13 ROIs) | +0.0020 | [-0.0029, +0.0076] | +4.3% | 54% | 5.9e-01 |
| head (model 1 base), no copy rule | unc1_copy | cloudy (n=2911, 13 ROIs) | -0.0076 | [-0.0124, -0.0033] | -12.8% | 69% | 3.8e-122 |
| head (model 1 base), no copy rule | ens_copy | all (n=3716, 13 ROIs) | +0.0036 | [-0.0014, +0.0094] | +8.0% | 51% | 3.5e-04 |
| head (model 1 base), no copy rule | ens_copy | cloudy (n=2911, 13 ROIs) | -0.0056 | [-0.0094, -0.0022] | -9.7% | 65% | 3.6e-74 |
| head trained on model 1, ensemble base + copy rule | unc1 | all (n=3716, 13 ROIs) | -0.0114 | [-0.0186, -0.0061] | -22.3% | 76% | 2.1e-282 |
| head trained on model 1, ensemble base + copy rule | unc1 | cloudy (n=2911, 13 ROIs) | -0.0092 | [-0.0152, -0.0041] | -15.4% | 70% | 1.3e-156 |
| head trained on model 1, ensemble base + copy rule | ens | all (n=3716, 13 ROIs) | -0.0091 | [-0.0140, -0.0051] | -18.7% | 75% | 7.3e-250 |
| head trained on model 1, ensemble base + copy rule | ens | cloudy (n=2911, 13 ROIs) | -0.0070 | [-0.0115, -0.0032] | -12.2% | 70% | 8.8e-131 |
| head trained on model 1, ensemble base + copy rule | unc1_copy | all (n=3716, 13 ROIs) | -0.0071 | [-0.0118, -0.0029] | -15.1% | 48% | 6.9e-158 |
| head trained on model 1, ensemble base + copy rule | unc1_copy | cloudy (n=2911, 13 ROIs) | -0.0091 | [-0.0151, -0.0040] | -15.3% | 62% | 2.2e-164 |
| head trained on model 1, ensemble base + copy rule | ens_copy | all (n=3716, 13 ROIs) | -0.0055 | [-0.0090, -0.0023] | -12.1% | 48% | 1.7e-133 |
| head trained on model 1, ensemble base + copy rule | ens_copy | cloudy (n=2911, 13 ROIs) | -0.0071 | [-0.0115, -0.0033] | -12.3% | 62% | 1.5e-140 |
| head trained on ensemble base + copy rule | unc1 | all (n=3716, 13 ROIs) | -0.0119 | [-0.0190, -0.0065] | -23.1% | 78% | 0.0e+00 |
| head trained on ensemble base + copy rule | unc1 | cloudy (n=2911, 13 ROIs) | -0.0097 | [-0.0157, -0.0047] | -16.3% | 73% | 2.4e-192 |
| head trained on ensemble base + copy rule | ens | all (n=3716, 13 ROIs) | -0.0096 | [-0.0143, -0.0056] | -19.6% | 79% | 1.6e-292 |
| head trained on ensemble base + copy rule | ens | cloudy (n=2911, 13 ROIs) | -0.0076 | [-0.0118, -0.0037] | -13.2% | 74% | 2.7e-169 |
| head trained on ensemble base + copy rule | unc1_copy | all (n=3716, 13 ROIs) | -0.0075 | [-0.0123, -0.0033] | -16.1% | 51% | 2.6e-193 |
| head trained on ensemble base + copy rule | unc1_copy | cloudy (n=2911, 13 ROIs) | -0.0097 | [-0.0156, -0.0046] | -16.3% | 65% | 1.0e-199 |
| head trained on ensemble base + copy rule | ens_copy | all (n=3716, 13 ROIs) | -0.0059 | [-0.0094, -0.0028] | -13.1% | 52% | 5.9e-171 |
| head trained on ensemble base + copy rule | ens_copy | cloudy (n=2911, 13 ROIs) | -0.0077 | [-0.0119, -0.0038] | -13.3% | 66% | 1.9e-178 |
| head trained on model 1, ensemble base, no copy rule | unc1 | all (n=3716, 13 ROIs) | -0.0046 | [-0.0094, +0.0002] | -8.9% | 60% | 2.7e-44 |
| head trained on model 1, ensemble base, no copy rule | unc1 | cloudy (n=2911, 13 ROIs) | -0.0099 | [-0.0161, -0.0047] | -16.6% | 74% | 3.9e-167 |
| head trained on model 1, ensemble base, no copy rule | ens | all (n=3716, 13 ROIs) | -0.0023 | [-0.0057, +0.0015] | -4.7% | 59% | 1.4e-22 |
| head trained on model 1, ensemble base, no copy rule | ens | cloudy (n=2911, 13 ROIs) | -0.0077 | [-0.0123, -0.0038] | -13.5% | 73% | 1.2e-139 |
| head trained on model 1, ensemble base, no copy rule | unc1_copy | all (n=3716, 13 ROIs) | -0.0002 | [-0.0051, +0.0054] | -0.5% | 56% | 1.6e-05 |
| head trained on model 1, ensemble base, no copy rule | unc1_copy | cloudy (n=2911, 13 ROIs) | -0.0099 | [-0.0160, -0.0047] | -16.6% | 72% | 2.3e-161 |
| head trained on model 1, ensemble base, no copy rule | ens_copy | all (n=3716, 13 ROIs) | +0.0014 | [-0.0031, +0.0067] | +3.0% | 56% | 5.0e-02 |
| head trained on model 1, ensemble base, no copy rule | ens_copy | cloudy (n=2911, 13 ROIs) | -0.0078 | [-0.0122, -0.0040] | -13.6% | 72% | 1.9e-138 |
| head trained on ensemble base, no copy rule | unc1 | all (n=3716, 13 ROIs) | -0.0045 | [-0.0099, +0.0010] | -8.7% | 61% | 7.8e-47 |
| head trained on ensemble base, no copy rule | unc1 | cloudy (n=2911, 13 ROIs) | -0.0101 | [-0.0164, -0.0045] | -16.9% | 76% | 2.8e-187 |
| head trained on ensemble base, no copy rule | ens | all (n=3716, 13 ROIs) | -0.0022 | [-0.0062, +0.0022] | -4.5% | 61% | 3.6e-25 |
| head trained on ensemble base, no copy rule | ens | cloudy (n=2911, 13 ROIs) | -0.0079 | [-0.0125, -0.0035] | -13.8% | 76% | 5.4e-162 |
| head trained on ensemble base, no copy rule | unc1_copy | all (n=3716, 13 ROIs) | -0.0001 | [-0.0057, +0.0061] | -0.3% | 59% | 3.8e-06 |
| head trained on ensemble base, no copy rule | unc1_copy | cloudy (n=2911, 13 ROIs) | -0.0101 | [-0.0162, -0.0046] | -16.9% | 75% | 3.0e-180 |
| head trained on ensemble base, no copy rule | ens_copy | all (n=3716, 13 ROIs) | +0.0015 | [-0.0037, +0.0074] | +3.2% | 60% | 1.2e-02 |
| head trained on ensemble base, no copy rule | ens_copy | cloudy (n=2911, 13 ROIs) | -0.0080 | [-0.0125, -0.0038] | -14.0% | 76% | 4.9e-160 |
| head (model 1 base) + copy rule, seed 0 only | unc1 | all (n=3716, 13 ROIs) | -0.0103 | [-0.0164, -0.0053] | -20.2% | 73% | 2.0e-236 |
| head (model 1 base) + copy rule, seed 0 only | unc1 | cloudy (n=2911, 13 ROIs) | -0.0078 | [-0.0129, -0.0032] | -13.1% | 67% | 2.6e-121 |
| head (model 1 base) + copy rule, seed 0 only | ens | all (n=3716, 13 ROIs) | -0.0081 | [-0.0121, -0.0044] | -16.5% | 70% | 6.1e-173 |
| head (model 1 base) + copy rule, seed 0 only | ens | cloudy (n=2911, 13 ROIs) | -0.0057 | [-0.0097, -0.0020] | -9.9% | 63% | 6.2e-73 |
| head (model 1 base) + copy rule, seed 0 only | unc1_copy | all (n=3716, 13 ROIs) | -0.0060 | [-0.0102, -0.0022] | -12.8% | 46% | 7.3e-122 |
| head (model 1 base) + copy rule, seed 0 only | unc1_copy | cloudy (n=2911, 13 ROIs) | -0.0078 | [-0.0129, -0.0030] | -13.1% | 59% | 3.1e-127 |
| head (model 1 base) + copy rule, seed 0 only | ens_copy | all (n=3716, 13 ROIs) | -0.0044 | [-0.0076, -0.0015] | -9.7% | 43% | 1.0e-73 |
| head (model 1 base) + copy rule, seed 0 only | ens_copy | cloudy (n=2911, 13 ROIs) | -0.0058 | [-0.0097, -0.0022] | -10.0% | 55% | 2.6e-78 |
| head without terrain inputs (model 1 base) + copy rule, seed 0 | unc1 | all (n=3716, 13 ROIs) | -0.0100 | [-0.0158, -0.0053] | -19.5% | 75% | 4.1e-244 |
| head without terrain inputs (model 1 base) + copy rule, seed 0 | unc1 | cloudy (n=2911, 13 ROIs) | -0.0073 | [-0.0122, -0.0032] | -12.3% | 69% | 4.9e-125 |
| head without terrain inputs (model 1 base) + copy rule, seed 0 | ens | all (n=3716, 13 ROIs) | -0.0077 | [-0.0116, -0.0042] | -15.7% | 71% | 4.1e-175 |
| head without terrain inputs (model 1 base) + copy rule, seed 0 | ens | cloudy (n=2911, 13 ROIs) | -0.0052 | [-0.0090, -0.0020] | -9.0% | 64% | 2.4e-73 |
| head without terrain inputs (model 1 base) + copy rule, seed 0 | unc1_copy | all (n=3716, 13 ROIs) | -0.0057 | [-0.0095, -0.0023] | -12.1% | 48% | 5.7e-124 |
| head without terrain inputs (model 1 base) + copy rule, seed 0 | unc1_copy | cloudy (n=2911, 13 ROIs) | -0.0073 | [-0.0121, -0.0031] | -12.3% | 61% | 5.5e-130 |
| head without terrain inputs (model 1 base) + copy rule, seed 0 | ens_copy | all (n=3716, 13 ROIs) | -0.0040 | [-0.0071, -0.0015] | -8.9% | 44% | 4.6e-73 |
| head without terrain inputs (model 1 base) + copy rule, seed 0 | ens_copy | cloudy (n=2911, 13 ROIs) | -0.0053 | [-0.0091, -0.0022] | -9.2% | 56% | 5.3e-78 |
| head (model 1 base) + copy rule + flip averaging, seed 0 | unc1 | all (n=3716, 13 ROIs) | -0.0103 | [-0.0164, -0.0053] | -20.2% | 73% | 1.4e-236 |
| head (model 1 base) + copy rule + flip averaging, seed 0 | unc1 | cloudy (n=2911, 13 ROIs) | -0.0078 | [-0.0129, -0.0032] | -13.1% | 67% | 2.1e-121 |
| head (model 1 base) + copy rule + flip averaging, seed 0 | ens | all (n=3716, 13 ROIs) | -0.0081 | [-0.0121, -0.0044] | -16.5% | 70% | 4.5e-173 |
| head (model 1 base) + copy rule + flip averaging, seed 0 | ens | cloudy (n=2911, 13 ROIs) | -0.0057 | [-0.0097, -0.0020] | -9.9% | 63% | 5.2e-73 |
| head (model 1 base) + copy rule + flip averaging, seed 0 | unc1_copy | all (n=3716, 13 ROIs) | -0.0060 | [-0.0102, -0.0022] | -12.8% | 46% | 5.7e-122 |
| head (model 1 base) + copy rule + flip averaging, seed 0 | unc1_copy | cloudy (n=2911, 13 ROIs) | -0.0078 | [-0.0129, -0.0030] | -13.1% | 59% | 2.5e-127 |
| head (model 1 base) + copy rule + flip averaging, seed 0 | ens_copy | all (n=3716, 13 ROIs) | -0.0044 | [-0.0076, -0.0015] | -9.7% | 43% | 8.1e-74 |
| head (model 1 base) + copy rule + flip averaging, seed 0 | ens_copy | cloudy (n=2911, 13 ROIs) | -0.0058 | [-0.0097, -0.0022] | -10.0% | 55% | 2.2e-78 |

## 4. Validation split (3 regions, n=737, official protocol): used to choose the final method

| Method | seeds | RMSE | cloudy RMSE | SSIM | SAM |
|---|---|---|---|---|---|
| UnCRtainTS model 1 + copy rule | 1 | 0.0203 | 0.0405 | 0.932 | 5.00 |
| UnCRtainTS ensemble + copy rule | 1 | 0.0193 | 0.0384 | 0.935 | 4.59 |
| head (model 1 base) + copy rule | 3 | 0.0202 ± 0.0001 | 0.0402 ± 0.0002 | 0.931 ± 0.000 | 4.71 ± 0.05 |
| head trained on model 1, ensemble base + copy rule | 3 | 0.0192 ± 0.0001 | 0.0381 ± 0.0002 | 0.934 ± 0.000 | 4.52 ± 0.04 |
| head trained on ensemble base + copy rule | 3 | 0.0197 ± 0.0002 | 0.0392 ± 0.0004 | 0.933 ± 0.001 | 4.63 ± 0.04 |
| head (model 1 base) + copy rule, seed 0 only | 1 | 0.0204 | 0.0405 | 0.930 | 4.76 |
