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
import argparse, importlib, json, os, sys, time, warnings


warnings.filterwarnings("ignore", message=".*OpenSSL.*")
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from metrics import img_metrics, Meter


def least_cloudy(batch):
    """Copy the input frame with the lowest cloud coverage (the 'least cloudy' baseline of the paper)."""
    frames = torch.stack(batch["input"]["S2"], 1)
    cov = torch.stack([torch.as_tensor(c) for c in batch["input"]["coverage"]], 1).float()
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


def build_dataset(a):
    if a.dry_run:
        from mock_dataset import MockSEN12MSCRTS
        return MockSEN12MSCRTS()
    from repo_loader import load_sen12mscrts
    SEN12MSCRTS = load_sen12mscrts(a.repo)
    imported = None
    if a.import_data_path:
        imported = np.load(os.path.expanduser(a.import_data_path), allow_pickle=True).item()
    return SEN12MSCRTS(os.path.expanduser(a.root2), split="test", region=a.region, sample_type="cloudy_cloudfree",
                       n_input_samples=a.input_t, import_data_path=imported, sampler="fixed", custom_samples=None,
                       cloud_masks=a.cloud_masks)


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
    a = ap.parse_args()

    ds = build_dataset(a)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, shuffle=False)
    predict = load_model(a.model)
    meter, n, t0 = Meter(), 0, time.time()
    for batch in dl:
        target = batch["target"]["S2"][0].numpy()
        pred = np.asarray(predict(batch), dtype=np.float32)
        assert pred.shape == target.shape, (pred.shape, target.shape)
        for b in range(target.shape[0]):
            meter.add(img_metrics(target[b:b + 1], pred[b:b + 1]))
            n += 1
        if a.max_samples and n >= a.max_samples:
            break
    res = {"model": a.model, "n_samples": n, "input_t": a.input_t, "metrics": meter.value(),
           "seconds": round(time.time() - t0, 1), "dry_run": a.dry_run}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
