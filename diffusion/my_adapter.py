"""Adapter for eval_sen12mscrts.py.

    DIFF_CKPT=runs/exp1/last.pt DIFF_TERRAIN=terrain_cache/ DIFF_STEPS=50 \
        python ../sen12mscrts/eval_sen12mscrts.py --model my_adapter:predict

"""
from __future__ import annotations

import os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from model import UNet
from gaussian_diffusion import GaussianDiffusion
from data import build_conditioning, unscale, denormalise, reference_frame
try:
    from terrain import TerrainCache
except ImportError:
    TerrainCache = None

_CKPT_PATH = os.environ.get("DIFF_CKPT", os.path.join(HERE, "runs", "exp1", "last.pt"))
_TERRAIN_DIR = os.environ.get("DIFF_TERRAIN", None)
_DDIM_STEPS = int(os.environ.get("DIFF_STEPS", "50"))
_SAMPLES = int(os.environ.get("DIFF_SAMPLES", "1"))
_SEED = int(os.environ.get("DIFF_SEED", "1234"))
_USE_EMA = os.environ.get("DIFF_EMA", "1") != "0"

_device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
_state = {"net": None, "diffusion": None, "terrain_cache": None}


def _lazy_load():
    if _state["net"] is not None:
        return
    ck = torch.load(_CKPT_PATH, map_location=_device)
    net = UNet(cond_ch=ck["cond_ch"], base=ck.get("base_ch", 48)).to(_device)
    weights, which = ck["net"], "raw"
    if _USE_EMA and ck.get("ema"):
        weights, which = ck["ema"], "ema"
    net.load_state_dict(weights)
    net.eval()
    diffusion = GaussianDiffusion(T=ck.get("diffusion_steps", 1000), device=_device)
    _state["net"] = net
    _state["diffusion"] = diffusion
    _state["band_stats"] = ck.get("band_stats")
    _state["residual"] = ck.get("target_mode", "absolute") == "residual"
    if _state["band_stats"] is None:
        print("[my_adapter] WARNING: checkpoint has no band_stats; falling back to the old "
              "[-1, 1] mapping, which does not match a run trained with standardisation",
              file=sys.stderr)
    if _TERRAIN_DIR and TerrainCache is not None:
        _state["terrain_cache"] = TerrainCache(_TERRAIN_DIR)
    print(f"[my_adapter] loaded {_CKPT_PATH} on {_device}, cond_ch={ck['cond_ch']}, "
          f"ddim_steps={_DDIM_STEPS}, terrain={'on' if _state['terrain_cache'] else 'off'}, "
          f"weights={which}, samples={_SAMPLES}, "
          f"target={ck.get('target_mode', 'absolute')}", file=sys.stderr)


@torch.no_grad()
def predict(batch):
    _lazy_load()
    net, diffusion = _state["net"], _state["diffusion"]
    stats = _state["band_stats"]
    residual = _state["residual"]
    x0, cond = build_conditioning(batch, _state["terrain_cache"], stats, residual=residual)
    cond = cond.to(_device)
    shape = (cond.shape[0], 13, cond.shape[2], cond.shape[3])

    acc = None
    for k in range(_SAMPLES):
        torch.manual_seed(_SEED + k)
        x0_pred = diffusion.ddim_sample(net, cond, shape, n_steps=_DDIM_STEPS)
        acc = x0_pred if acc is None else acc + x0_pred
    x0_pred = acc / _SAMPLES

    if stats is None:
        out = unscale(x0_pred)
    elif residual:
        out = (denormalise(x0_pred, stats, clamp=False)
               + reference_frame(batch).to(_device)).clamp(0, 1)
    else:
        out = denormalise(x0_pred, stats)
    return out.cpu().numpy()
