# Residual correction and clear-observation reuse for multitemporal cloud removal

Code and results for improving a pretrained multitemporal cloud removal model,
[UnCRtainTS](https://github.com/PatrickTUM/UnCRtainTS), on
[SEN12MS-CR-TS](https://patricktum.github.io/cloud_removal/) without retraining it.
The base model stays frozen and three inexpensive components are added:

1. **Residual correction head.** A U-Net with 6.7 M parameters takes the frozen prediction, the
   three input dates of Sentinel-1 and Sentinel-2 and their cloud masks. It predicts a per-pixel
   correction under cloud and one radiometric offset per band elsewhere.
2. **Copy rule.** If a recomputed s2cloudless mask finds an input date cloud-free, that date is
   returned unchanged.
3. **Ensemble base.** At inference the mean of the five released UnCRtainTS checkpoints replaces
   the single model. The head is not retrained.

## Results

Official UnCRtainTS test protocol, five regions, 3,716 patches. "Target-absent" are the 2,911 patches
whose target is not one of the inputs. The head is trained three times
with one configuration (mean ± standard deviation).

| Method | RMSE | Target-absent RMSE | SAM |
|---|---|---|---|
| UnCRtainTS, one model | 0.0512 | 0.0596 | 10.21 |
| UnCRtainTS, ensemble of five | 0.0489 | 0.0574 | 10.22 |
| Ensemble + copy rule (strongest baseline) | 0.0453 | 0.0575 | 9.49 |
| Ensemble + mean residual offset, no network + copy rule | 0.0445 | 0.0565 | |
| Head on one model + copy rule | 0.0416 ± 0.0007 | 0.0527 ± 0.0009 | 8.45 |
| **Head on ensemble + copy rule (proposed)** | **0.0398 ± 0.0006** | **0.0504 ± 0.0008** | 8.42 |

The full tables, including RMSE by patch group, paired tests with a bootstrap over regions of
interest, and the validation scores, are in
[results_diffusion/final/tables.md](results_diffusion/final/tables.md). Per-patch metrics of
every method are stored next to it as `<name>.per_patch.npz`. The scores of an earlier first run
that used 128-pixel crops are kept in `results_diffusion/final/seed0_crop128/` and are not used.

Known limits: about 40% of the gain comes from the copy rule, which relies on the protocol
choosing its target with the same cloud detector; the gain is uneven across sites (10 of 13
regions of interest improve); structural similarity does not improve; terrain covariates and
flip averaging gave no measurable gain.

## Layout

| Path | What it does |
|---|---|
| `diffusion/model.py` | the head (U-Net used as a deterministic regressor) |
| `diffusion/data.py` | input tensor, blend mask, loss terms, copy rule |
| `diffusion/train.py` | training loop, validation, early stopping, resume |
| `diffusion/patch_cache.py` | on-disk cache of patches (inputs, targets, masks, base predictions) |
| `diffusion/official_protocol.py` | adds the official test targets to a cache |
| `diffusion/s2cloudless_cache.py` | recomputes s2cloudless masks of the inputs |
| `diffusion/uncrtaints_adapter.py`, `unc_ensemble.py` | frozen base model and its five-model mean |
| `diffusion/terrain.py` | SRTM elevation, slope and wetness proxy per patch |
| `diffusion/my_adapter.py` | plugs a trained head into the evaluation |
| `diffusion/final_table.py` | tables and paired tests from the per-patch metrics |
| `diffusion/offset_baseline.py` | offset-only baseline (no network) and a per-patch offset oracle |
| `diffusion/inference_time.py` | inference time per patch of the base models, the head and the cloud detector |
| `sen12mscrts/eval_sen12mscrts.py` | evaluation (RMSE, PSNR, SSIM, SAM), per-patch output |
| `metrics.py`, `tests/test_metrics.py` | the metrics, cross-checked against the UnCRtainTS code |
| `scripts/final_runs.sh`, `scripts/retrain_seed0.sh` | the queues that produced `results_diffusion/final/` |
| `paper/` | manuscript text, build script and figure script |
| `results_diffusion/final/` | results used in the paper |
| `results_diffusion/` (other files), `legacy/` | earlier experiments, kept for the record |

## Reproducing

Requirements: Python 3.10, a GPU with 6 GB of memory, the packages in
`diffusion/requirements.txt`, a clone of UnCRtainTS, its released checkpoints and precomputed
cloud statistics, and the SEN12MS-CR-TS regions you want to use (`scripts/download.sh`,
`scripts/download_all.sh`). `scripts/setup.sh` creates the environment and clones UnCRtainTS.

The pipeline works on patch caches, so the raw data is read once:

```bash
cd diffusion
python official_protocol.py --region america --stats <precomputed statistics as JSON>   # per test region
python s2cloudless_cache.py ../patch_cache      # our own s2cloudless masks, every cache
python unc_ensemble.py ../patch_cache           # five-model mean of the base prediction
bash ../scripts/final_runs.sh                   # trainings, evaluations, tables (resumable)
bash ../scripts/retrain_seed0.sh                # seed 0 with the recipe of seeds 1 and 2
python final_table.py ../results_diffusion/final
```

A single evaluation, for example the proposed method with one trained head:

```bash
cd diffusion
PYTHONPATH=. DIFF_CKPT=runs/uncs_terrain_america-africa-asiaEast_seed1/best.pt \
DIFF_TERRAIN=terrain_cache DIFF_COPY_CLEAR=0 \
python ../sen12mscrts/eval_sen12mscrts.py --region america,africa,asiaEast,asiaWest,europa \
    --split test --cloud_masks cloud_cloudshadow_mask --cache_dir ../patch_cache \
    --protocol official --batch_size 8 --base_pred 1 --base_file unc_pred_ens.npy --s2c 1 \
    --model my_adapter:predict --out ../results_diffusion/final/example.json
```

`DIFF_COPY_CLEAR=-1` turns the copy rule off; `--base_file unc_pred.npy` uses the single model.

Trained checkpoints and patch caches are not in the repository (size).

## Paper

`paper/content.py` holds the text, tables and references; `paper/build_paper.py` builds the
Word file in the journal template; `paper/make_figures.py` draws the figures from the stored
results.

## History

The repository began as a terrain-conditioned diffusion model for cloud removal ("soil-informed
diffusion"), hence its name. Terrain conditioning did not help, and the diffusion model was
replaced by the correction head described above. The earlier graph-interpolation benchmark,
pilot runs and run notes are in `legacy/`.
