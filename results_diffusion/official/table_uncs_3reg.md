Official protocol, 3 test regions, n=1826 (excl. = the 1233 patches whose target is not an input)

| Method | RMSE | SSIM | SAM | RMSE excl. | SSIM excl. | america | africa | asiaEast |
|---|---|---|---|---|---|---|---|---|
| least_cloudy | 0.0472 | 0.884 | 7.02 | 0.0699 | 0.828 | 0.0185 | 0.0447 | 0.0668 |
| UnCRtainTS (released, model 1) | 0.0372 | 0.910 | 7.12 | 0.0477 | 0.880 | 0.0301 | 0.0374 | 0.0414 |
| UnCRtainTS + copy rule | 0.0321 | 0.916 | 5.88 | 0.0471 | 0.877 | 0.0188 | 0.0311 | 0.0412 |
| UnCRtainTS + correction head | 0.0371 | 0.904 | 7.85 | 0.0409 | 0.884 | 0.0307 | 0.0381 | 0.0404 |
| UnCRtainTS + head + copy rule | 0.0284 | 0.918 | 5.71 | 0.0413 | 0.881 | 0.0189 | 0.0201 | 0.0395 |
