# Soil-informed conditional diffusion for cloud removal

A conditional DDPM that reconstructs a cloud-free Sentinel-2 scene from T cloudy observations
plus SAR, optionally conditioned on terrain covariates (elevation, slope, a concavity-based TWI
proxy) derived from SRTM at each patch's real coordinates.

Everything runs against the SEN12MS-CR-TS loader from
[UnCRtainTS](https://github.com/PatrickTUM/UnCRtainTS), so the metrics are comparable with the
numbers published for that dataset.

## Status

Pilot runs only. The pipeline is complete and verified end to end, but the model has been
trained on a small subset (3 ROIs of `asiaWest`, ~824 samples) and does not yet reconstruct
usable imagery. See `ЗАПУСК.md` for the full run log and what the numbers mean.

| run | train set | augmentation | test/train eps error | RMSE | SSIM |
|---|---|---|---|---|---|
| 2 | 540 samples | no | 7.3x | 0.183 | 0.079 |
| 3 | 824 samples | yes | 3.7x | 0.115 | 0.215 |

`least_cloudy` on the same split scores RMSE 0.067 / SSIM 0.784, so the model is still well
behind the trivial baseline. The gap between train and test error is the limiting factor, and
it responds to dataset size: that is the lever to pull next.

## Layout

| path | what it does |
|---|---|
| `diffusion/model.py` | conditional UNet (epsilon predictor) |
| `diffusion/gaussian_diffusion.py` | cosine-schedule DDPM loss, DDIM sampler |
| `diffusion/data.py` | batch to (x0, cond) tensors, per-band standardisation |
| `diffusion/terrain.py` | SRTM fetch, elevation/slope/TWI per patch, cached |
| `diffusion/train.py` | training loop, checkpointing, augmentation |
| `diffusion/my_adapter.py` | plugs a checkpoint into the eval harness |
| `diffusion/check_overfit.py` | train vs test epsilon error |
| `diffusion/make_figure.py` | qualitative RGB figure |
| `sen12mscrts/eval_sen12mscrts.py` | evaluation harness (RMSE/PSNR/SSIM/SAM) |
| `sen12mscrts/compare.py` | comparison table against published numbers |
| `run_training.sh` | driver for every stage: download, terrain, train, eval |
| `scripts/` | one entry point per stage |

## Quick start

```bash
scripts/setup.sh                      # venv, dependencies, UnCRtainTS, smoke test
scripts/download.sh                   # 2 train ROIs + 1 test ROI of asiaWest, ~65 GB
scripts/download_all.sh               # or every region, 617 GiB, for the official split
scripts/terrain.sh                    # SRTM covariates
scripts/train.sh --fresh              # both models, then evaluation
scripts/report.sh                     # overfitting check, metrics, figure
```

Every stage is a separate script under `scripts/`; each checks its prerequisites and stops
with a clear message if something is missing. Settings are passed as environment variables:

```bash
EPOCHS=100 BATCH_SIZE=16 PATCH=128 NUM_WORKERS=16 scripts/train.sh --fresh
```

`run_training.sh` is the underlying driver, selected by `STAGES`; the scripts are thin
wrappers around it. Full instructions, including how much data to fetch and what the numbers
mean, are in `ЗАПУСК.md`.
