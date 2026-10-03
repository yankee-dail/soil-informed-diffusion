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
from data import build_conditioning, unscale, denormalise
try:
    from terrain import TerrainCache
except ImportError:
    TerrainCache = None

_CKPT_PATH = os.environ.get("DIFF_CKPT", os.path.join(HERE, "runs", "exp1", "last.pt"))
_TERRAIN_DIR = os.environ.get("DIFF_TERRAIN", None)
_DDIM_STEPS = int(os.environ.get("DIFF_STEPS", "50"))

_device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
_state = {"net": None, "diffusion": None, "terrain_cache": None}


def _lazy_load():
    if _state["net"] is not None:
        return
    ck = torch.load(_CKPT_PATH, map_location=_device)
    net = UNet(cond_ch=ck["cond_ch"], base=ck.get("base_ch", 48)).to(_device)
    net.load_state_dict(ck["net"])
    net.eval()
    diffusion = GaussianDiffusion(T=ck.get("diffusion_steps", 1000), device=_device)
    _state["net"] = net
    _state["diffusion"] = diffusion
    _state["band_stats"] = ck.get("band_stats")
    if _state["band_stats"] is None:
        print("[my_adapter] WARNING: checkpoint has no band_stats; falling back to the old "
              "[-1, 1] mapping, which does not match a run trained with standardisation",
              file=sys.stderr)
    if _TERRAIN_DIR and TerrainCache is not None:
        _state["terrain_cache"] = TerrainCache(_TERRAIN_DIR)
    print(f"[my_adapter] loaded {_CKPT_PATH} on {_device}, cond_ch={ck['cond_ch']}, "
          f"ddim_steps={_DDIM_STEPS}, terrain={'on' if _state['terrain_cache'] else 'off'}", file=sys.stderr)


@torch.no_grad()
def predict(batch):
    _lazy_load()
    net, diffusion = _state["net"], _state["diffusion"]
    stats = _state["band_stats"]
    x0, cond = build_conditioning(batch, _state["terrain_cache"], stats)
    cond = cond.to(_device)
    shape = (cond.shape[0], 13, cond.shape[2], cond.shape[3])
    x0_pred = diffusion.ddim_sample(net, cond, shape, n_steps=_DDIM_STEPS)
    out = denormalise(x0_pred, stats) if stats is not None else unscale(x0_pred)
    return out.cpu().numpy()
