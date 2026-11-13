Official protocol, 3 test regions, n=1826 (excl. = the 1233 patches whose target is not an input; ident. = the 593 whose target is an input)

| Method | RMSE | SSIM | SAM | RMSE excl. | SSIM excl. | RMSE ident. | america | africa | asiaEast |
|---|---|---|---|---|---|---|---|---|---|
| least_cloudy | 0.0472 | 0.884 | 7.02 | 0.0699 | 0.828 | 0.0000 | 0.0185 | 0.0447 | 0.0668 |
| UnCRtainTS (released, model 1) | 0.0372 | 0.910 | 7.12 | 0.0477 | 0.880 | 0.0152 | 0.0301 | 0.0374 | 0.0414 |
| UnCRtainTS + copy rule (official s2cloudless stats) | 0.0321 | 0.916 | 5.88 | 0.0471 | 0.877 | 0.0010 | 0.0188 | 0.0311 | 0.0412 |
| UnCRtainTS + copy rule (our s2cloudless) | 0.0322 | 0.916 | 5.88 | 0.0471 | 0.877 | 0.0011 | 0.0188 | 0.0311 | 0.0412 |
| + head v1 | 0.0371 | 0.904 | 7.85 | 0.0409 | 0.884 | 0.0290 | 0.0307 | 0.0381 | 0.0404 |
| + head v1 + copy rule (official stats) | 0.0284 | 0.918 | 5.71 | 0.0413 | 0.881 | 0.0014 | 0.0189 | 0.0201 | 0.0395 |
| + head v1 + copy rule (our s2cloudless) | 0.0284 | 0.918 | 5.71 | 0.0413 | 0.881 | 0.0014 | 0.0189 | 0.0201 | 0.0395 |
| + head v2 (s2cloudless input, official target rule) | 0.0352 | 0.909 | 6.97 | 0.0440 | 0.879 | 0.0167 | 0.0271 | 0.0340 | 0.0409 |
| + head v2 + copy rule (our s2cloudless) | 0.0304 | 0.916 | 5.68 | 0.0446 | 0.877 | 0.0010 | 0.0188 | 0.0258 | 0.0407 |
