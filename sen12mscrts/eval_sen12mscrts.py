"""Evaluate a cloud-removal model on SEN12MS-CR-TS with the metrics of UnCRtainTS.

Typical use (on YOUR machine, where the dataset is downloaded):

  git clone https://github.com/PatrickTUM/UnCRtainTS  ~/UnCRtainTS
  # dataset: https://mediatum.ub.tum.de/1659251 (test split) ; optional cloud statistics from the repo README
  python sen12mscrts/eval_sen12mscrts.py --repo ~/UnCRtainTS --root2 /data/SEN12MSCRtest \
         --model least_cloudy --out results/least_cloudy.json          # validates data + metrics
  python sen12mscrts/eval_sen12mscrts.py --repo ~/UnCRtainTS --root2 /data/SEN12MSCRtest \
         --model my_adapter:predict --out results/mine.json             # your diffusion backbone
  python sen12mscrts/compare.py results/least_cloudy.json results/mine.json

A model adapter is a function  predict(batch) -> numpy array (B, 13, H, W) in [0, 1]  where `batch` is the
default-collated sample dict of the authors' data loader (batch['input']['S2'] is a list of T tensors
(B,13,H,W); batch['input']['S1'] the SAR frames; batch['input']['coverage'] a list of T tensors (B,)).

  python sen12mscrts/eval_sen12mscrts.py --dry_run          # pipeline self-test on synthetic data
"""
import argparse, importlib, json, os, re, sys, time, warnings


warnings.filterwarnings("ignore", message=".*OpenSSL.*")
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from metrics import img_metrics_batch, Meter


def least_cloudy(batch):
    """Copy the input frame with the lowest cloud coverage (the 'least cloudy' baseline of the paper)."""
    frames = torch.stack(batch["input"]["S2"], 1)
    # under the official protocol the baseline ranks the inputs by the official (s2cloudless) coverage
    key = "coverage_baseline" if "coverage_baseline" in batch["input"] else "coverage"
    cov = torch.stack([torch.as_tensor(c) for c in batch["input"][key]], 1).float()
    best = cov.argmin(1)
    return frames[torch.arange(frames.shape[0]), best].numpy()


def oracle(batch):
    return batch["target"]["S2"][0].numpy()


BUILTIN = {"least_cloudy": least_cloudy, "oracle": oracle}


def load_model(spec):
    if spec in BUILTIN:
        return BUILTIN[spec]
    mod, fn = spec.split(":")
    sys.path.insert(0, os.getcwd())
    return getattr(importlib.import_module(mod), fn)


def build_dataset(a, region=None):
    if a.dry_run:
        from mock_dataset import MockSEN12MSCRTS
        return MockSEN12MSCRTS()
    from repo_loader import load_sen12mscrts
    SEN12MSCRTS = load_sen12mscrts(a.repo)
    imported = None
    if a.import_data_path:
        imported = np.load(os.path.expanduser(a.import_data_path), allow_pickle=True).item()
    return SEN12MSCRTS(os.path.expanduser(a.root2), split="test", region=region or a.region, sample_type="cloudy_cloudfree",
                       n_input_samples=a.input_t, import_data_path=imported, sampler="fixed", custom_samples=None,
                       cloud_masks=a.cloud_masks)


def build_datasets(a):
    """[(region, dataset)]: --region may list several regions; with --cache_dir each test split is
    read from (and on first use written to) the patch cache that training and headroom.py use."""
    out = []
    for r in ([a.region] if a.dry_run else [x.strip() for x in a.region.split(",") if x.strip()]):
        if a.cache_dir and not a.dry_run:
            sys.path.insert(0, os.path.join(HERE, "..", "diffusion"))
            from patch_cache import cached, find_cache, CachedDataset
            root = find_cache(a.cache_dir, a.split, r, a.input_t, a.cloud_masks)
            if root:  # no raw data needed
                out.append((r, CachedDataset(root, protocol=a.protocol, base=(a.base_file if a.base_pred else False), s2c=bool(a.s2c))))
                continue
        if a.protocol != "cache":
            raise SystemExit(f"--protocol {a.protocol} needs a test cache for {r} (run official_protocol.py)")
        ds = build_dataset(a, r)
        if a.cache_dir and not a.dry_run:
            root = os.path.join(a.cache_dir, f"test_{r}_t{a.input_t}_{a.cloud_masks}_n{len(ds)}")
            ds = cached(ds, root, num_workers=4, cloud_masks=a.cloud_masks)
        out.append((r, ds))
    return out


IDENTICAL = 1e-4  # least_cloudy RMSE below this: the target is one of the input frames


ROI = re.compile(r"(ROIs\d+)_(\d+)_ImgNo")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="~/UnCRtainTS")
    ap.add_argument("--root2", default="", help="folder of the SEN12MS-CR-TS TEST split")
    ap.add_argument("--region", default="all")
    ap.add_argument("--cloud_masks", default="s2cloudless_mask",
                    choices=["s2cloudless_mask", "s2cloudless_map", "cloud_cloudshadow_mask"],
                    help="must match whatever the model was trained with")
    ap.add_argument("--input_t", type=int, default=3)
    ap.add_argument("--import_data_path", default=None, help="optional pre-computed cloud statistics (.npy dict) from the repo README")
    ap.add_argument("--model", default="least_cloudy")
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--out", default="results/eval.json")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--cache_dir", default=None, help="read the test split from the patch cache")
    ap.add_argument("--metrics_device", default="auto",
                    help="where SSIM is computed: auto (cuda if available), cuda, cpu (torch) or numpy; "
                         "same values to within float rounding, cuda is much faster")
    ap.add_argument("--protocol", default="cache", choices=["cache", "official"],
                    help="target dates: as the cache was built (cloud_cloudshadow_mask), or the official "
                         "UnCRtainTS test protocol (s2cloudless, precomputed statistics; see "
                         "diffusion/official_protocol.py)")
    ap.add_argument("--split", default="test", choices=["test", "val"],
                    help="with --cache_dir: which cached split to score (val: for model selection)")
    ap.add_argument("--base_pred", type=int, default=0,
                    help="1: serve the stored base prediction (unc_pred.npy in the cache) as input['base']")
    ap.add_argument("--base_file", default="unc_pred.npy",
                    help="with --base_pred: which stored base (unc_pred_ens.npy: the UnCRtainTS 5-model ensemble mean)")
    ap.add_argument("--s2c", type=int, default=0,
                    help="1: serve our own s2cloudless masks/coverage of the inputs (s2cloudless_cache.py); "
                         "needed by models trained with --s2c 1, and used by the copy rules")
    a = ap.parse_args()
    mdev = a.metrics_device
    if mdev == "auto":
        mdev = "cuda" if torch.cuda.is_available() else "numpy"
    mdev = None if mdev == "numpy" else mdev

    predict = load_model(a.model)
    meter, n, t0 = Meter(), 0, time.time()
    # patches whose target is one of the input frames: least_cloudy is exact there, so they are
    # also left out in metrics_excl_identical
    meter_ex, n_ident, per_region = Meter(), 0, {}
    per_patch = []  # one row per patch, in evaluation order: region, identical flag, every metric
    for region, ds in build_datasets(a):
        dl = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, shuffle=False)
        rm = per_region.setdefault(region, Meter())
        for batch in dl:
            target = batch["target"]["S2"][0].numpy()
            pred = np.asarray(predict(batch), dtype=np.float32)
            assert pred.shape == target.shape, (pred.shape, target.shape)
            ref = least_cloudy(batch)
            # an input frame is clear by our s2cloudless masks (where the copy rule fires), if served
            cs = batch["input"].get("coverage_s2c") if isinstance(batch.get("input"), dict) else None
            clear = (np.stack([np.asarray(c, dtype=np.float32) for c in cs], 1).min(1) <= 0) if cs is not None else None
            paths = batch["input"].get("S2 path") if isinstance(batch.get("input"), dict) else None
            rois = [("_".join(m.groups()) if m else "") for m in
                    (ROI.search(os.path.basename(str(x).replace("\\", "/"))) for x in paths[0])] if paths else None
            for b, m in enumerate(img_metrics_batch(target, pred, mdev)):
                meter.add(m)
                rm.add(m)
                ident = bool(np.sqrt(np.mean((ref[b] - target[b]) ** 2)) < IDENTICAL)
                per_patch.append((region, ident, m, bool(clear[b]) if clear is not None else False,
                                  rois[b] if rois else ""))
                if ident:
                    n_ident += 1
                else:
                    meter_ex.add(m)
                n += 1
            if a.max_samples and n >= a.max_samples:
                break
        if a.max_samples and n >= a.max_samples:
            break
    res = {"model": a.model, "region": a.region, "protocol": a.protocol, "n_samples": n, "input_t": a.input_t,
           "metrics": meter.value(), "n_identical": n_ident,
           "metrics_excl_identical": meter_ex.value() if n > n_ident else None,
           "per_region": {r: m.value() for r, m in per_region.items()},
           "seconds": round(time.time() - t0, 1), "dry_run": a.dry_run}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    if per_patch and not a.dry_run:
        # per-patch metrics next to the json, for paired tests between methods (same patch order
        # for every method evaluated on the same regions and caches)
        keys = sorted(per_patch[0][2])
        np.savez_compressed(os.path.splitext(a.out)[0] + ".per_patch.npz",
                            region=np.array([r[0] for r in per_patch]),
                            identical=np.array([r[1] for r in per_patch]),
                            clear_input=np.array([r[3] for r in per_patch]),
                            roi=np.array([r[4] for r in per_patch]),
                            **{k: np.array([float(r[2][k]) for r in per_patch], dtype=np.float64) for k in keys})
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
