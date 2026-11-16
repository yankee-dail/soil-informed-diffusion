"""Build the patch caches (train, val, test; with cloud masks and terrain) for several regions,
named exactly as train.py and eval_sen12mscrts.py look them up, so training and evaluation can
run without the raw GeoTIFFs afterwards.

    python prepare_regions.py --repo ~/UnCRtainTS --root D:/data/SEN12MSCRTS \\
        --region america,africa,asiaEast --cache_dir ../patch_cache --terrain_cache terrain_cache

Rerunning is cheap: complete caches are only checked. Validation uses the same evenly spaced
subset as training (--val_batches x --batch_size patches per region).
"""
from __future__ import annotations

import argparse, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sen12mscrts"))

from train import region_datasets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="~/UnCRtainTS")
    ap.add_argument("--root", required=True)
    ap.add_argument("--region", required=True)
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--cache_dir", default=os.path.join(HERE, "..", "patch_cache"))
    ap.add_argument("--terrain_cache", default=None)
    ap.add_argument("--cloud_masks", default="cloud_cloudshadow_mask")
    ap.add_argument("--input_t", type=int, default=3)
    ap.add_argument("--val_batches", type=int, default=16)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=4)
    a = ap.parse_args()
    a.dry_run, a.patch, a.rebuild_cache = False, 0, False
    os.environ["UNCRTAINTS_REPO"] = os.path.expanduser(a.repo)

    t0 = time.time()
    for split in a.splits.split(","):
        parts = region_datasets(a, split)
        print(f"== {split}: {sum(len(p) for p in parts)} patches over {len(parts)} region(s) "
              f"({(time.time() - t0) / 60:.0f} min so far)", flush=True)
    print("all caches ready", flush=True)


if __name__ == "__main__":
    main()
