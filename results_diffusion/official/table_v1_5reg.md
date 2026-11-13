Official protocol, all 5 test regions (n=3716). excl. = target not an input; ident. = target is an input; copy rule = output an input whose s2cloudless coverage (our masks) is 0; TTA = mean over 8 flips/transposes

| Method | RMSE | PSNR | SSIM | SAM | RMSE excl. | RMSE ident. | america | africa | asiaEast | asiaWest | europa |
|---|---|---|---|---|---|---|---|---|---|---|---|
| least_cloudy | 0.0786 | 70.01 | 0.817 | 12.25 | 0.1003 | 0.0000 | 0.0185 | 0.0447 | 0.0668 | 0.0432 | 0.1213 |
| UnCRtainTS model 1 | 0.0512 | 27.84 | 0.866 | 10.21 | 0.0596 | 0.0209 | 0.0301 | 0.0374 | 0.0414 | 0.0431 | 0.0689 |
| UnCRtainTS model 1 + copy rule | 0.0469 | 70.23 | 0.872 | 9.41 | 0.0596 | 0.0010 | 0.0188 | 0.0311 | 0.0412 | 0.0433 | 0.0645 |
| UnCRtainTS 5-model ensemble | (missing) |
| UnCRtainTS ensemble + copy rule | (missing) |
| head v1, no copy rule (3 seeds) | 0.0487 ± 0.0009 | 27.22 ± 0.16 | 0.855 ± 0.001 | 10.40 ± 0.18 | 0.0519 ± 0.0007 | 0.0372 ± 0.0018 | 0.0297 ± 0.0007 | 0.0376 ± 0.0012 | 0.0406 ± 0.0004 | 0.0445 ± 0.0014 | 0.0633 ± 0.0017 |
| head v1 + copy rule (3 seeds) | 0.0416 ± 0.0006 | 70.88 ± 0.08 | 0.870 ± 0.000 | 8.50 ± 0.09 | 0.0528 ± 0.0008 | 0.0014 ± 0.0001 | 0.0190 ± 0.0001 | 0.0202 ± 0.0001 | 0.0397 ± 0.0004 | 0.0419 ± 0.0002 | 0.0567 ± 0.0012 |
| head v1 + copy rule + TTA | 0.0410 | 70.96 | 0.870 | 8.63 | 0.0520 | 0.0013 | 0.0189 | 0.0201 | 0.0395 | 0.0419 | 0.0554 |
| head v1 + copy rule, without terrain | 0.0412 | 70.90 | 0.871 | 8.46 | 0.0523 | 0.0014 | 0.0189 | 0.0200 | 0.0397 | 0.0426 | 0.0557 |
| head v2 (s2cloudless input/target rule, 128 px crops), no copy rule | 0.0475 | 28.07 | 0.859 | 9.92 | 0.0544 | 0.0225 | 0.0271 | 0.0340 | 0.0409 | 0.0408 | 0.0628 |
| head v2 + copy rule | 0.0433 | 70.68 | 0.869 | 8.83 | 0.0550 | 0.0009 | 0.0188 | 0.0258 | 0.0407 | 0.0409 | 0.0585 |
| head v1 (trained on model 1) on the ensemble base + copy rule | (missing) |
| head v1 recipe trained on the ensemble base | (missing) |
|   + copy rule | (missing) |
|   + copy rule + TTA | (missing) |
