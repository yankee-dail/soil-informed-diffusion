## 1. Official protocol, 5 regions, n=3716 (2911 cloudy = target not an input). Mean ± std over seeds

| Method | seeds | RMSE | SSIM | SAM | cloudy RMSE | cloudy PSNR | cloudy SSIM | cloudy SAM | america | africa | asiaEast | asiaWest | europa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UnCRtainTS model 1 | 1 | 0.0512 | 0.866 | 10.21 | 0.0596 | 25.57 | 0.842 | 11.76 | 0.0301 | 0.0374 | 0.0414 | 0.0431 | 0.0689 |
| UnCRtainTS 5-model ensemble | 1 | 0.0489 | 0.872 | 10.22 | 0.0574 | 25.80 | 0.848 | 11.87 | 0.0287 | 0.0351 | 0.0416 | 0.0416 | 0.0650 |
| UnCRtainTS model 1 + copy rule | 1 | 0.0469 | 0.872 | 9.41 | 0.0596 | 25.56 | 0.837 | 11.95 | 0.0188 | 0.0311 | 0.0412 | 0.0433 | 0.0645 |
| UnCRtainTS ensemble + copy rule | 1 | 0.0453 | 0.876 | 9.49 | 0.0575 | 25.75 | 0.842 | 12.06 | 0.0188 | 0.0294 | 0.0413 | 0.0422 | 0.0614 |
| head (model 1 base) + copy rule | 3 | 0.0416 ± 0.0006 | 0.870 ± 0.000 | 8.50 ± 0.09 | 0.0528 ± 0.0008 | 26.43 ± 0.10 | 0.834 ± 0.001 | 10.75 ± 0.11 | 0.0190 ± 0.0001 | 0.0202 ± 0.0001 | 0.0397 ± 0.0004 | 0.0419 ± 0.0002 | 0.0567 ± 0.0012 |
| head trained on model 1, ensemble base + copy rule | 3 | 0.0399 ± 0.0005 | 0.873 ± 0.000 | 8.50 ± 0.11 | 0.0506 ± 0.0007 | 26.70 ± 0.09 | 0.838 ± 0.000 | 10.76 ± 0.14 | 0.0189 ± 0.0001 | 0.0191 ± 0.0001 | 0.0394 ± 0.0005 | 0.0406 ± 0.0001 | 0.0534 ± 0.0009 |
| head trained on ensemble base + copy rule | 3 | 0.0394 ± 0.0007 | 0.873 ± 0.001 | 8.35 ± 0.07 | 0.0499 ± 0.0009 | 26.82 ± 0.15 | 0.839 ± 0.002 | 10.56 ± 0.08 | 0.0190 ± 0.0001 | 0.0190 ± 0.0005 | 0.0384 ± 0.0006 | 0.0421 ± 0.0022 | 0.0524 ± 0.0013 |
| head trained on model 1, ensemble base, no copy rule | 3 | 0.0465 ± 0.0009 | 0.858 ± 0.001 | 10.30 ± 0.17 | 0.0498 ± 0.0006 | 26.69 ± 0.10 | 0.839 ± 0.001 | 11.00 ± 0.26 | 0.0290 ± 0.0008 | 0.0358 ± 0.0013 | 0.0403 ± 0.0005 | 0.0430 ± 0.0016 | 0.0594 ± 0.0014 |
| head trained on ensemble base, no copy rule | 3 | 0.0467 ± 0.0016 | 0.856 ± 0.004 | 10.31 ± 0.17 | 0.0495 ± 0.0018 | 26.72 ± 0.30 | 0.838 ± 0.004 | 10.89 ± 0.17 | 0.0300 ± 0.0008 | 0.0366 ± 0.0008 | 0.0392 ± 0.0007 | 0.0479 ± 0.0069 | 0.0589 ± 0.0029 |

## 2. RMSE by patch group

| Method | target is an input (n=805) | clear input, not the target (n=492) | no clear input (n=2419) |
|---|---|---|---|
| UnCRtainTS model 1 | 0.0209 | 0.0484 | 0.0619 |
| UnCRtainTS 5-model ensemble | 0.0182 | 0.0477 | 0.0594 |
| UnCRtainTS model 1 + copy rule | 0.0010 | 0.0483 | 0.0619 |
| UnCRtainTS ensemble + copy rule | 0.0009 | 0.0483 | 0.0594 |
| head (model 1 base) + copy rule | 0.0014 ± 0.0001 | 0.0483 ± 0.0000 | 0.0537 ± 0.0010 |
| head trained on model 1, ensemble base + copy rule | 0.0013 ± 0.0001 | 0.0483 ± 0.0000 | 0.0511 ± 0.0008 |
| head trained on ensemble base + copy rule | 0.0013 ± 0.0001 | 0.0483 ± 0.0000 | 0.0502 ± 0.0011 |
| head trained on model 1, ensemble base, no copy rule | 0.0348 ± 0.0019 | 0.0434 ± 0.0024 | 0.0511 ± 0.0008 |
| head trained on ensemble base, no copy rule | 0.0367 ± 0.0018 | 0.0461 ± 0.0050 | 0.0502 ± 0.0011 |

## 3. Paired tests on per-patch RMSE (method − baseline; the method's error is its mean over seeds). Interval: 95%, bootstrap over ROIs

| Method | Baseline | Patches | Mean diff | 95% CI | Relative | Improved | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| head (model 1 base) + copy rule | unc1 | all (n=3716, 13 ROIs) | -0.0096 | [-0.0152, -0.0051] | -18.7% | 75% | 2.0e-259 |
| head (model 1 base) + copy rule | unc1 | cloudy (n=2911, 13 ROIs) | -0.0068 | [-0.0114, -0.0031] | -11.5% | 69% | 2.6e-132 |
| head (model 1 base) + copy rule | ens | all (n=3716, 13 ROIs) | -0.0073 | [-0.0111, -0.0040] | -14.9% | 71% | 5.6e-180 |
| head (model 1 base) + copy rule | ens | cloudy (n=2911, 13 ROIs) | -0.0047 | [-0.0084, -0.0018] | -8.2% | 64% | 2.3e-72 |
| head (model 1 base) + copy rule | unc1_copy | all (n=3716, 13 ROIs) | -0.0053 | [-0.0088, -0.0021] | -11.2% | 47% | 3.1e-133 |
| head (model 1 base) + copy rule | unc1_copy | cloudy (n=2911, 13 ROIs) | -0.0068 | [-0.0113, -0.0030] | -11.5% | 60% | 6.8e-141 |
| head (model 1 base) + copy rule | ens_copy | all (n=3716, 13 ROIs) | -0.0036 | [-0.0065, -0.0014] | -8.0% | 44% | 5.0e-73 |
| head (model 1 base) + copy rule | ens_copy | cloudy (n=2911, 13 ROIs) | -0.0048 | [-0.0084, -0.0020] | -8.3% | 56% | 9.1e-79 |
| head trained on model 1, ensemble base + copy rule | unc1 | all (n=3716, 13 ROIs) | -0.0113 | [-0.0182, -0.0061] | -22.0% | 77% | 3.3e-301 |
| head trained on model 1, ensemble base + copy rule | unc1 | cloudy (n=2911, 13 ROIs) | -0.0090 | [-0.0149, -0.0042] | -15.1% | 71% | 9.2e-170 |
| head trained on model 1, ensemble base + copy rule | ens | all (n=3716, 13 ROIs) | -0.0090 | [-0.0137, -0.0051] | -18.4% | 77% | 2.0e-267 |
| head trained on model 1, ensemble base + copy rule | ens | cloudy (n=2911, 13 ROIs) | -0.0068 | [-0.0111, -0.0032] | -11.9% | 72% | 2.1e-142 |
| head trained on model 1, ensemble base + copy rule | unc1_copy | all (n=3716, 13 ROIs) | -0.0070 | [-0.0115, -0.0030] | -14.8% | 49% | 1.3e-172 |
| head trained on model 1, ensemble base + copy rule | unc1_copy | cloudy (n=2911, 13 ROIs) | -0.0090 | [-0.0148, -0.0041] | -15.1% | 63% | 1.2e-179 |
| head trained on model 1, ensemble base + copy rule | ens_copy | all (n=3716, 13 ROIs) | -0.0053 | [-0.0087, -0.0024] | -11.8% | 50% | 4.2e-147 |
| head trained on model 1, ensemble base + copy rule | ens_copy | cloudy (n=2911, 13 ROIs) | -0.0069 | [-0.0112, -0.0034] | -12.1% | 63% | 8.9e-155 |
| head trained on ensemble base + copy rule | unc1 | all (n=3716, 13 ROIs) | -0.0119 | [-0.0190, -0.0065] | -23.1% | 78% | 0.0e+00 |
| head trained on ensemble base + copy rule | unc1 | cloudy (n=2911, 13 ROIs) | -0.0097 | [-0.0157, -0.0047] | -16.3% | 73% | 2.4e-192 |
| head trained on ensemble base + copy rule | ens | all (n=3716, 13 ROIs) | -0.0096 | [-0.0143, -0.0056] | -19.6% | 79% | 1.6e-292 |
| head trained on ensemble base + copy rule | ens | cloudy (n=2911, 13 ROIs) | -0.0076 | [-0.0118, -0.0037] | -13.2% | 74% | 2.7e-169 |
| head trained on ensemble base + copy rule | unc1_copy | all (n=3716, 13 ROIs) | -0.0075 | [-0.0123, -0.0033] | -16.1% | 51% | 2.6e-193 |
| head trained on ensemble base + copy rule | unc1_copy | cloudy (n=2911, 13 ROIs) | -0.0097 | [-0.0156, -0.0046] | -16.3% | 65% | 1.0e-199 |
| head trained on ensemble base + copy rule | ens_copy | all (n=3716, 13 ROIs) | -0.0059 | [-0.0094, -0.0028] | -13.1% | 52% | 5.9e-171 |
| head trained on ensemble base + copy rule | ens_copy | cloudy (n=2911, 13 ROIs) | -0.0077 | [-0.0119, -0.0038] | -13.3% | 66% | 1.9e-178 |
| head trained on model 1, ensemble base, no copy rule | unc1 | all (n=3716, 13 ROIs) | -0.0047 | [-0.0093, -0.0000] | -9.1% | 60% | 2.4e-49 |
| head trained on model 1, ensemble base, no copy rule | unc1 | cloudy (n=2911, 13 ROIs) | -0.0098 | [-0.0156, -0.0050] | -16.5% | 74% | 3.2e-184 |
| head trained on model 1, ensemble base, no copy rule | ens | all (n=3716, 13 ROIs) | -0.0024 | [-0.0055, +0.0012] | -4.9% | 60% | 3.6e-25 |
| head trained on model 1, ensemble base, no copy rule | ens | cloudy (n=2911, 13 ROIs) | -0.0077 | [-0.0120, -0.0040] | -13.4% | 74% | 3.9e-154 |
| head trained on model 1, ensemble base, no copy rule | unc1_copy | all (n=3716, 13 ROIs) | -0.0004 | [-0.0050, +0.0052] | -0.8% | 57% | 2.0e-06 |
| head trained on model 1, ensemble base, no copy rule | unc1_copy | cloudy (n=2911, 13 ROIs) | -0.0098 | [-0.0155, -0.0050] | -16.5% | 73% | 7.7e-177 |
| head trained on model 1, ensemble base, no copy rule | ens_copy | all (n=3716, 13 ROIs) | +0.0013 | [-0.0031, +0.0065] | +2.8% | 58% | 1.4e-02 |
| head trained on model 1, ensemble base, no copy rule | ens_copy | cloudy (n=2911, 13 ROIs) | -0.0078 | [-0.0120, -0.0042] | -13.5% | 74% | 1.3e-152 |
| head trained on ensemble base, no copy rule | unc1 | all (n=3716, 13 ROIs) | -0.0045 | [-0.0099, +0.0010] | -8.7% | 61% | 7.8e-47 |
| head trained on ensemble base, no copy rule | unc1 | cloudy (n=2911, 13 ROIs) | -0.0101 | [-0.0164, -0.0045] | -16.9% | 76% | 2.8e-187 |
| head trained on ensemble base, no copy rule | ens | all (n=3716, 13 ROIs) | -0.0022 | [-0.0062, +0.0022] | -4.5% | 61% | 3.6e-25 |
| head trained on ensemble base, no copy rule | ens | cloudy (n=2911, 13 ROIs) | -0.0079 | [-0.0125, -0.0035] | -13.8% | 76% | 5.4e-162 |
| head trained on ensemble base, no copy rule | unc1_copy | all (n=3716, 13 ROIs) | -0.0001 | [-0.0057, +0.0061] | -0.3% | 59% | 3.8e-06 |
| head trained on ensemble base, no copy rule | unc1_copy | cloudy (n=2911, 13 ROIs) | -0.0101 | [-0.0162, -0.0046] | -16.9% | 75% | 3.0e-180 |
| head trained on ensemble base, no copy rule | ens_copy | all (n=3716, 13 ROIs) | +0.0015 | [-0.0037, +0.0074] | +3.2% | 60% | 1.2e-02 |
| head trained on ensemble base, no copy rule | ens_copy | cloudy (n=2911, 13 ROIs) | -0.0080 | [-0.0125, -0.0038] | -14.0% | 76% | 4.9e-160 |

## 4. Validation split (3 regions, n=737, official protocol): used to choose the final method

| Method | seeds | RMSE | cloudy RMSE | SSIM | SAM |
|---|---|---|---|---|---|
| UnCRtainTS model 1 + copy rule | 1 | 0.0203 | 0.0405 | 0.932 | 5.00 |
| UnCRtainTS ensemble + copy rule | 1 | 0.0193 | 0.0384 | 0.935 | 4.59 |
| head (model 1 base) + copy rule | 3 | 0.0202 ± 0.0001 | 0.0401 ± 0.0002 | 0.931 ± 0.000 | 4.69 ± 0.04 |
| head trained on model 1, ensemble base + copy rule | 3 | 0.0191 ± 0.0001 | 0.0380 ± 0.0002 | 0.934 ± 0.000 | 4.49 ± 0.03 |
| head trained on ensemble base + copy rule | 3 | 0.0197 ± 0.0002 | 0.0392 ± 0.0004 | 0.933 ± 0.001 | 4.63 ± 0.04 |
