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

## Running it, start to finish

Each script checks its prerequisites and stops with a clear message if something is missing,
so the order below is also the order in which things can go wrong. Steps 2 and 5 take hours;
run them under `tmux`. Any step can be repeated: finished work is skipped and training resumes
from its last checkpoint.

```bash
git clone git@github.com:yankee-dail/soil-informed-diffusion.git
cd soil-informed-diffusion
```

**1. Environment** — virtualenv, dependencies, UnCRtainTS, then a smoke test on synthetic
data. A few minutes, no GPU or dataset needed. If this fails, nothing below will work.

```bash
scripts/setup.sh
```

**2. Data.** Either the whole dataset, which is what makes the evaluation comparable with the
published table, or a subset to try things out. Sizes are per region, train and test, S2 and
S1 together: asiaWest 86 GiB, africa 95, america 105, asiaEast 119, europa 213, all five 617.

```bash
scripts/download_all.sh -n                    # how much space is needed vs free
scripts/download_all.sh                       # all five regions, 617 GiB
scripts/download_all.sh -j 3 -d /mnt/data     # three at a time, elsewhere
```

A smaller start, and the validation ROI, which is a separate download and without which there
is no `best.pt`:

```bash
scripts/download.sh                           # 2 train + 1 test ROI of asiaWest, ~65 GB
scripts/download.sh asiaWest "ROIs1868/127" ""  # the asiaWest validation ROI
```

**3. Terrain covariates** — SRTM elevation, slope and a TWI proxy per patch. Minutes, no GDAL
required. Skip only if training with `USE_TERRAIN=0`; the ablation is meaningless without it.

```bash
scripts/terrain.sh
```

**4. Timing** — measure seconds per step before committing to a long run.

```bash
scripts/speed.sh
```

**5. Training and evaluation.** Each variant trains two models, with and without terrain
conditioning, and evaluates both against the `least_cloudy` baseline.

```bash
scripts/variants.sh                           # both variants, then a side-by-side table
scripts/variants.sh base                      # just the first
VARIANT=v2 scripts/train.sh --fresh           # one variant by hand
```

On a machine with a real GPU and the whole dataset:

```bash
REGION=all CLOUD_MASKS=s2cloudless_mask EPOCHS=100 BATCH_SIZE=16 PATCH=128 \
    NUM_WORKERS=16 PATIENCE=10 SNAPSHOT_EVERY=10 scripts/variants.sh
```

`REGION=all` selects the authors' official split, whose test set spans every continent; it
applies to training and evaluation only, since the archives are published per region.
`CLOUD_MASKS=s2cloudless_mask` is the authors' own detector and belongs in any run whose
numbers are meant to be compared with theirs — it segfaults on macOS but is fine on Linux.

**6. Report** — train versus test error, the metrics table and a qualitative figure.

```bash
scripts/report.sh                             # VARIANT=v2 scripts/report.sh for the other
scripts/eval.sh 50                            # a quick evaluation on 50 samples
EVAL_CKPT=best.pt scripts/eval.sh             # score the best epoch instead of the last
```

Results land in `results_diffusion/` as `least_cloudy.json` and `<variant>_terrain.json`,
`<variant>_noterrain.json`, with the figure in `diffusion/figure_<variant>.png`.

### Variants

Two independent answers, sharing only the data and the terrain cache:

| variant | diffusion target | loss weighting |
|---|---|---|
| `base` | the scene itself | uniform |
| `v2` | residual from the least cloudy input frame | min-SNR |

Separate run directories, separate band statistics and separate result files, so neither can
influence the other.

### Settings

Everything is an environment variable. The ones that matter most:

| | default | |
|---|---|---|
| `EPOCHS` | 40 | |
| `BATCH_SIZE` | 8 | 16-32 on a 4090 |
| `PATCH` | 0 | 128 adds random crops |
| `NUM_WORKERS` | 6 | set to the core count; cloud masks are CPU-bound |
| `SEED` | 0 | vary it to repeat the ablation |
| `EMA` | 0.999 | sampling uses these weights |
| `PATIENCE` | 0 | stop after N epochs without a better validation loss |
| `EVAL_SAMPLES` | 1 | average several diffusion draws |
| `CLOUD_MASKS` | `cloud_cloudshadow_mask` | `s2cloudless_mask` for published comparability |

`run_training.sh` is the underlying driver, selected by `STAGES`; the scripts are thin
wrappers around it. The full runbook, including hardware notes, known failures and what the
numbers do and do not mean, is in `ЗАПУСК.md`.
