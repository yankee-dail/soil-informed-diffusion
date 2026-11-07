"""Adapter for eval_sen12mscrts.py."""
from __future__ import annotations

import os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from model import UNet
from gaussian_diffusion import GaussianDiffusion
from data import build_conditioning, cond_blend_mask, copy_clear, reference_mask
from inference import predict_x0, to_reflectance
try:
    from terrain import TerrainCache
except ImportError:
    TerrainCache = None

_CKPT_PATH = os.environ.get("DIFF_CKPT", os.path.join(HERE, "runs", "exp1", "last.pt"))
_TERRAIN_DIR = os.environ.get("DIFF_TERRAIN", None)
_DDIM_STEPS = int(os.environ.get("DIFF_STEPS", "50"))
_SAMPLES = int(os.environ.get("DIFF_SAMPLES", "1"))
_SEED = int(os.environ.get("DIFF_SEED", "1234"))
# coverage gate: where the least cloudy frame has at most this fraction of cloudy pixels, copy it
# unchanged (the model is worse than copying on nearly clear patches). 0 = off.
_GATE = float(os.environ.get("DIFF_GATE", "0"))
_USE_EMA = os.environ.get("DIFF_EMA", "1") != "0"
# copy rule: where an input is clear (coverage <= this), output it unchanged. < 0 = off.
_COPY = float(os.environ.get("DIFF_COPY_CLEAR", "-1"))

_device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
_state = {"net": None, "diffusion": None, "terrain_cache": None}


def _lazy_load():
    if _state["net"] is not None:
        return
    ck = torch.load(_CKPT_PATH, map_location=_device, weights_only=False)
    net = UNet(cond_ch=ck["cond_ch"], base=ck.get("base_ch", 48),
               out_ch=16 if ck.get("mix") else (26 if ck.get("shift") else 13), x_ch=13).to(_device)
    weights, which = ck["net"], "raw"
    if _USE_EMA and ck.get("ema"):
        weights, which = ck["ema"], "ema"
    net.load_state_dict(weights)
    net.eval()
    diffusion = GaussianDiffusion(T=ck.get("diffusion_steps", 1000), device=_device)
    _state["net"] = net
    _state["diffusion"] = diffusion
    _state["band_stats"] = ck.get("band_stats")
    _state["cond_stats"] = ck.get("cond_stats")
    _state["residual"] = ck.get("target_mode", "absolute") == "residual"
    _state["objective"] = ck.get("objective", "diffusion")
    _state["pred"] = ck.get("pred", "eps")
    _state["blend"] = bool(ck.get("blend", 0))
    _state["mask_dilate"] = ck.get("mask_dilate", 0)
    _state["mix"] = bool(ck.get("mix", 0))
    _state["shift"] = bool(ck.get("shift", 0))
    _state["base"] = bool(ck.get("base", 0))
    if _state["band_stats"] is None:
        print("[my_adapter] WARNING: checkpoint has no band_stats; falling back to [-1, 1]",
              file=sys.stderr)
    if _TERRAIN_DIR and TerrainCache is not None and ck.get("train_terrain", True):
        _state["terrain_cache"] = TerrainCache(_TERRAIN_DIR)
    else:
        _state["terrain_cache"] = None
    print(f"[my_adapter] loaded {_CKPT_PATH} on {_device}, cond_ch={ck['cond_ch']}, "
          f"ddim_steps={_DDIM_STEPS}, terrain={'on' if _state['terrain_cache'] else 'off'}, "
          f"weights={which}, samples={_SAMPLES}, "
          f"target={ck.get('target_mode', 'absolute')}, objective={_state['objective']}, "
          f"pred={_state['pred']}, blend={_state['blend']} (dilate {_state['mask_dilate']}), mix={_state['mix']}, shift={_state['shift']}, base={_state['base']}, gate={_GATE}, copy_clear={_COPY}",
          file=sys.stderr)


@torch.no_grad()
def predict(batch):
    _lazy_load()
    net, diffusion = _state["net"], _state["diffusion"]
    stats = _state["band_stats"]
    residual = _state["residual"]
    if _state["base"] and "base" not in batch["input"]:
        raise RuntimeError("this checkpoint corrects a base prediction: evaluate with --base_pred")
    x0, cond = build_conditioning(batch, _state["terrain_cache"], stats, residual=residual,
                                  cond_stats=_state["cond_stats"], masks=_state["blend"],
                                  mask_dilate=_state["mask_dilate"], mix=_state["mix"])
    cond = cond.to(_device, non_blocking=True)
    x0_pred = predict_x0(net, diffusion, cond, objective=_state["objective"], pred=_state["pred"],
                         n_steps=_DDIM_STEPS, samples=_SAMPLES, seed=_SEED, mix=_state["mix"], shift=_state["shift"])
    # shift models return the full output (clear pixels corrected too): nothing to blend
    mask = cond_blend_mask(cond) if (_state["blend"] and not _state["shift"]) else None
    if mask is not None and _GATE > 0:
        cov = reference_mask(batch, 0).mean(dim=(1, 2, 3)).to(mask.device)
        mask = mask * (cov > _GATE).to(mask.dtype)[:, None, None, None]
    out = to_reflectance(x0_pred, batch, stats, residual, mask=mask).cpu().numpy()
    return copy_clear(out, batch, _COPY) if _COPY >= 0 else out
