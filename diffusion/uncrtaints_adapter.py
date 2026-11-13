"""Adapter that runs a pretrained UnCRtainTS (or U-TAE) checkpoint through eval_sen12mscrts.py,
on exactly the batches our own models see (the patch cache), so all methods share one test set.

    UNC_CKPT=D:/data/uncrtaints_checkpoints/diagonal_1  python eval_sen12mscrts.py --model uncrtaints_adapter:predict ...

The model is built from the checkpoint's conf.json the way UnCRtainTS test_reconstruct.py does it, and
fed as in its prepare_data_multi: S1 and S2 stacked per date, inputs scaled by scale_by, dates as days
since the Sentinel-1 launch averaged over the S1 and S2 acquisition of each input. The S1 dates are
not in the cache, so they are read from the S1 file names under UNC_DATA_ROOT. Output: the predicted
mean (first 13 channels), unscaled, not clipped (as the published evaluation).
"""
from __future__ import annotations

import argparse, datetime as dt, glob, json, os, re, sys, types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.environ.get("UNC_REPO", os.path.join(HERE, "..", "~", "UnCRtainTS")))
CKPT = os.environ.get("UNC_CKPT", "D:/data/uncrtaints_checkpoints/diagonal_1")
DATA_ROOT = os.environ.get("UNC_DATA_ROOT", "D:/data/SEN12MSCRTS")
S1_LAUNCH = dt.date(2014, 4, 3)
KEY = re.compile(r"(ROIs\d+)_(\d+)_ImgNo_(\d+)_(\d{4}-\d{2}-\d{2})_patch_(\d+)")
_state = {}


def _load():
    if _state:
        return
    model, config = build(CKPT)
    _state.update(model=model, config=config)


def build(ckpt):
    """(model, config) of one released checkpoint folder (conf.json + model.pth.tar)."""
    sys.path.insert(0, os.path.join(REPO, "model"))
    sys.path.insert(0, REPO)
    try:
        import fvcore.nn  # noqa: F401  (only used for profiling by base_model)
    except ImportError:
        stub = types.ModuleType("fvcore.nn")
        stub.FlopCountAnalysis = stub.flop_count_table = None
        sys.modules["fvcore"] = types.ModuleType("fvcore")
        sys.modules["fvcore.nn"] = stub
    from parse_args import create_parser
    from src import utils
    from src.model_utils import get_model
    conf = json.load(open(os.path.join(ckpt, "conf.json")))
    parser = create_parser(mode="test")
    config = parser.parse_args([], namespace=argparse.Namespace(**conf))
    config.device = "cuda" if torch.cuda.is_available() else "cpu"
    config = utils.str2list(config, ["encoder_widths", "decoder_widths", "out_conv"])
    model = get_model(config).to(config.device)
    ck = torch.load(os.path.join(ckpt, "model.pth.tar"), map_location=lambda storage, loc: storage,
                    weights_only=True)
    sd = ck["state_dict"]
    try:
        model.load_state_dict(sd, strict=True)
    except RuntimeError:
        # the released checkpoints name the blocks in_block1, in_block2, ... (1-based); the current
        # code keeps them in ModuleLists in_block.0, in_block.1, ... (UnCRtainTS load_checkpoint
        # renames to in_block0, written for an intermediate version of the code)
        ren = {re.sub(r"\.(in_block|out_block)(\d+)\.", lambda m: f".{m.group(1)}.{int(m.group(2)) - 1}.", k): v
               for k, v in sd.items()}
        model.load_state_dict(ren, strict=True)
    model.eval()
    n = sum(p.numel() for p in model.netG.parameters() if p.requires_grad)
    print(f"[uncrtaints_adapter] {config.model} from {ckpt}: {n} trainable parameters, "
          f"scale_by={config.scale_by}, use_sar={config.use_sar}", file=sys.stderr)
    return model, config


def _days(date):
    return (dt.date.fromisoformat(date) - S1_LAUNCH).days


def _dates(s2_paths):
    """Per input frame: mean of the S2 and the S1 acquisition day (days since the S1 launch)."""
    out = []
    for p in s2_paths:
        m = KEY.search(os.path.basename(p.replace("\\", "/")))
        roi, tile, t, d2, patch = m.groups()
        f = glob.glob(os.path.join(DATA_ROOT, roi, tile, "S1", t, f"s1_{roi}_{tile}_ImgNo_{t}_*_patch_{patch}.tif"))
        if len(f) != 1:
            raise RuntimeError(f"S1 file for {roi}/{tile} date {t} patch {patch} not found: {f}")
        d1 = KEY.search(os.path.basename(f[0])).group(4)
        out.append((_days(d1) + _days(d2)) / 2.0)
    return out


def predict_cached(batch):
    """The stored UnCRtainTS prediction (eval with --base_pred), optionally with the copy rule
    (UNC_COPY_CLEAR=<max coverage>): no GPU, and identical to predict() up to float16 storage."""
    from data import copy_clear
    out = np.asarray(batch["input"]["base"], dtype=np.float32)
    thr = float(os.environ.get("UNC_COPY_CLEAR", "-1"))
    return copy_clear(out, batch, thr) if thr >= 0 else out


@torch.no_grad()
def predict(batch):
    _load()
    return run(_state["model"], _state["config"], batch)


@torch.no_grad()
def run(model, config, batch, dates=None):
    """The predicted mean (B, 13, H, W) of one model; dates (B, T) can be passed to reuse them."""
    dev = config.device
    s2 = torch.stack([torch.as_tensor(f, dtype=torch.float32) for f in batch["input"]["S2"]], 1)
    x = s2
    if config.use_sar:
        s1 = torch.stack([torch.as_tensor(f, dtype=torch.float32) for f in batch["input"]["S1"]], 1)
        x = torch.cat([s1, s2], dim=2)
    if dates is None:
        dates = batch_dates(batch)
    out = model.netG(config.scale_by * x.to(dev), batch_positions=dates.to(dev))
    mean = out[:, :, :13] / config.scale_by
    return mean[:, 0].float().cpu().numpy()


def batch_dates(batch):
    """(B, T) input dates of a batch, as the model takes them."""
    paths = batch["input"]["S2 path"]  # list over frames of lists over the batch (default_collate)
    T, B = len(paths), len(paths[0])
    return torch.tensor([_dates([paths[t][b] for t in range(T)]) for b in range(B)], dtype=torch.float32)
