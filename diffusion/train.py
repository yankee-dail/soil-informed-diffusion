"""Train the conditional diffusion model (or its regression baseline) on SEN12MS-CR-TS."""
from __future__ import annotations

import argparse, copy, gc, os, shutil, sys, time, warnings
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

warnings.filterwarnings("ignore", message=".*OpenSSL.*")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "sen12mscrts"))

from model import UNet
from gaussian_diffusion import GaussianDiffusion
from data import (Prepare, build_conditioning, cond_blend_mask, cond_channels, band_stats, reference_frame,
                  mix_output, MIX_HEADS, grad_loss, shift_output, SHIFT_HEADS, ssim_loss)
from inference import predict_x0, to_reflectance
from patch_cache import CachedDataset, cached, find_cache, _finish
try:
    from terrain import TerrainCache
except ImportError:
    TerrainCache = None


class EMA:
    """Exponential moving average of the weights with step-based warmup."""

    def __init__(self, module, decay):
        self.decay = decay
        self.num_updates = 0
        self.shadow = {k: v.detach().clone().float() for k, v in module.state_dict().items()}

    def update(self, module):
        self.num_updates += 1
        decay = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for k, v in module.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(decay).add_(v.detach().float(), alpha=1.0 - decay)
            else:
                self.shadow[k] = v.detach().clone()

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, sd):
        self.shadow = {k: v.clone() for k, v in sd.items()}


@torch.no_grad()
def validate(net, diffusion, loader, terrain_cache, stats, cond_stats, residual, device, a, seed=1234):
    """Returns (loss, rmse, rmse_least_cloudy). The loss is the training objective at fixed noise
    levels, which a model can drive down by denoising alone without using its conditioning. rmse is
    what evaluation measures: sampled reflectance against the target, on the first
    val_sample_batches batches, next to the least cloudy input frame on the same patches."""
    net.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    losses, err, err_ref = [], [], []
    use_amp = (device == "cuda")
    for bi, batch in enumerate(loader):
        x0, cond = build_conditioning(batch, terrain_cache, stats, residual=residual,
                                      cond_stats=cond_stats, masks=bool(a.blend), mask_dilate=a.mask_dilate,
                                      mix=bool(a.mix))
        x0 = x0.to(device, non_blocking=True)
        cond = cond.to(device, non_blocking=True)
        mask = cond_blend_mask(cond) if a.blend else None
        b = x0.shape[0]
        loss_mask = None if a.shift else mask
        if a.objective == "regression":
            out = predict_x0(net, diffusion, cond, objective="regression", mix=bool(a.mix), shift=bool(a.shift))
            losses.append(regression_loss(out, x0, loss_mask).item())
        else:
            for t_val in (100, 400, 800):
                t = torch.full((b,), t_val, device=device, dtype=torch.long)
                noise = torch.randn(x0.shape, generator=g).to(device)
                xt, _ = diffusion.q_sample(x0, t, noise=noise)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = net(xt, cond, t)
                target = diffusion.target(x0, noise, t, a.pred)
                losses.append(torch.nn.functional.mse_loss(out.float(), target.float()).item())
        if a.val_sample_batches <= 0 or bi < a.val_sample_batches:
            x0_hat = predict_x0(net, diffusion, cond, objective=a.objective, pred=a.pred,
                                n_steps=a.val_steps, seed=seed, mix=bool(a.mix), shift=bool(a.shift))
            pred = to_reflectance(x0_hat, batch, stats, residual, mask=None if a.shift else mask)
            tgt = torch.as_tensor(batch["target"]["S2"][0], dtype=torch.float32).to(device)
            ref = reference_frame(batch).to(device).clamp(0, 1)
            err += ((pred - tgt) ** 2).mean(dim=(1, 2, 3)).sqrt().tolist()
            err_ref += ((ref - tgt) ** 2).mean(dim=(1, 2, 3)).sqrt().tolist()
    net.train()
    mean = lambda v: sum(v) / len(v) if v else None
    return mean(losses), mean(err), mean(err_ref)


def adapt_to_mix(old, new, old_cond_ch, head_bias=None):
    """Weights of a network without the mixture heads -> the shapes with them. The 14 extra
    conditioning channels sit just before the last one (the blend mask); they and the new heads
    start at zero, with the logit bias favouring the network's own estimate."""
    out = {}
    for k, v in new.items():
        o = old[k].to(v.device, v.dtype)
        if o.shape == v.shape:
            out[k] = o
        elif k == "in_conv.weight":
            w = torch.zeros_like(v)
            n = 13 + old_cond_ch
            w[:, :n - 1] = o[:, :n - 1]
            w[:, -1] = o[:, n - 1]
            out[k] = w
        elif k == "out_conv.weight":
            w = torch.zeros_like(v)
            w[:13] = o
            out[k] = w
        elif k == "out_conv.bias":
            b = torch.zeros_like(v)
            b[:13] = o
            init = head_bias if head_bias is not None else [0.0, 0.0, 3.0]
            b[13:] = torch.tensor(init[:v.shape[0] - 13], dtype=v.dtype, device=v.device)
            out[k] = b
        else:
            raise RuntimeError(f"cannot adapt {k}: {tuple(o.shape)} -> {tuple(v.shape)}")
    return out


def regression_loss(out, x0, mask=None):
    """L1; with a blend mask only cloudy pixels count, since blending replaces the rest. Averaged
    over all pixels, which is the gradient of the L1 of the blended output."""
    err = (out.float() - x0).abs()
    return err.mean() if mask is None else (err * mask).mean()


def load_or_compute_stats(path, ds, a, residual):
    """Per-band stats of the target (residual=False: plain reflectance), cached at path."""
    if path and os.path.exists(path):
        print(f"band statistics loaded from {path}", flush=True)
        return torch.load(path, map_location="cpu", weights_only=False)
    kind = "residual" if residual else "reflectance"
    print(f"computing per-band {kind} statistics ...", flush=True)
    span = torch.linspace(0, max(len(ds) - 1, 0), steps=min(a.stat_batches * a.batch_size, len(ds)))
    subset = torch.utils.data.Subset(ds, sorted({int(i) for i in span}))
    stat_dl = DataLoader(subset, batch_size=a.batch_size, shuffle=False, num_workers=0)
    stats = band_stats(stat_dl, max_batches=a.stat_batches, residual=residual)
    if path:
        torch.save(stats, path)
        print(f"band statistics cached to {path}", flush=True)
    print("  mean:", " ".join(f"{v:.4f}" for v in stats[0].tolist()))
    print("  std: ", " ".join(f"{v:.4f}" for v in stats[1].tolist()), flush=True)
    return stats


def _cache_name(a, split, n, region=None):
    return f"{split}_{region or a.region}_t{a.input_t}_{a.cloud_masks}_n{n}"


def regions(a):
    """--region takes one region or a comma-separated list (america,africa,asiaEast)."""
    return [r.strip() for r in a.region.split(",") if r.strip()]


def val_subset(vds, a):
    """The evenly spaced validation patches used for one region."""
    span = torch.linspace(0, len(vds) - 1, steps=min(a.val_batches * a.batch_size, len(vds)))
    return torch.utils.data.Subset(vds, sorted({int(i) for i in span}))


def interleave(datasets):
    """Concatenate, ordered round-robin across the parts, so the first validation batches (the
    ones sampled when val_sample_batches > 0) cover every region."""
    cat = torch.utils.data.ConcatDataset(datasets)
    offs = [0] + list(np.cumsum([len(d) for d in datasets]))
    order = [offs[k] + i for i in range(max(len(d) for d in datasets))
             for k, d in enumerate(datasets) if i < len(d)]
    return torch.utils.data.Subset(cat, order)


def region_datasets(a, split, crop=0):
    """One dataset per region, each through its own patch cache when --cache_dir is set."""
    out = []
    for r in regions(a):
        root = find_cache(a.cache_dir, split, r, a.input_t, a.cloud_masks) if a.cache_dir else None
        if root and not a.rebuild_cache:
            # no raw data needed: the loader would list folders that may have been deleted
            ds = _finish(root, crop, a.terrain_cache, a.cloud_masks, base=(a.base_file if a.base else False), s2c=bool(a.s2c),
                         target_rule=a.target_rule if split == "train" else "cache",
                         protocol=a.val_protocol if split == "val" else "cache")
            print(f"{split}: {len(ds)} patches from {r} (cache {os.path.basename(root)})", flush=True)
            out.append(ds)
            continue
        ra = copy.copy(a)
        ra.region = r
        ds = build_dataset(ra, split=split)
        if len(ds) == 0:
            print(f"{split} split of {r} is empty", flush=True)
            continue
        if split == "val":
            ds = val_subset(ds, a)
        if a.cache_dir:
            ds = cached(ds, os.path.join(a.cache_dir, _cache_name(a, split, len(ds), r)), a.num_workers,
                        crop=crop, terrain_dir=a.terrain_cache, cloud_masks=a.cloud_masks)
        print(f"{split}: {len(ds)} patches from {r}", flush=True)
        out.append(ds)
    return out


def build_dataset(a, split="train"):
    if a.dry_run:
        from mock_dataset import MockSEN12MSCRTS
        return MockSEN12MSCRTS(n=8 if split == "val" else 32, T=a.input_t,
                               H=a.patch or 128, W=a.patch or 128)
    from repo_loader import load_sen12mscrts
    SEN12MSCRTS = load_sen12mscrts(a.repo)
    return SEN12MSCRTS(os.path.expanduser(a.root), split=split, region=a.region,
                       sample_type="cloudy_cloudfree", n_input_samples=a.input_t, sampler="fixed",
                       cloud_masks=a.cloud_masks)


def main():
    os.environ.setdefault("GDAL_CACHEMAX", "32")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(2)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="~/UnCRtainTS")
    ap.add_argument("--root", default="", help="folder of the SEN12MS-CR-TS TRAIN split")
    ap.add_argument("--region", default="all", help="a region, or several: america,africa,asiaEast")
    ap.add_argument("--cloud_masks", default="cloud_cloudshadow_mask",
                    choices=["s2cloudless_mask", "s2cloudless_map", "cloud_cloudshadow_mask"],
                    help="cloud_cloudshadow_mask is pure numpy/scipy and much faster than LightGBM")
    ap.add_argument("--input_t", type=int, default=3)
    ap.add_argument("--patch", type=int, default=0)
    ap.add_argument("--terrain_cache", default=None)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--diffusion_steps", type=int, default=1000)
    ap.add_argument("--base_ch", type=int, default=48)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--out", default="runs/exp1")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--reset_epochs", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target", default="residual", choices=["absolute", "residual"])
    ap.add_argument("--objective", default="diffusion", choices=["diffusion", "regression"],
                    help="regression: the same UNet predicts x0 in one pass with an L1 loss (baseline)")
    ap.add_argument("--pred", default="v", choices=["eps", "v"],
                    help="what the diffusion model predicts; with eps the model can ignore its "
                         "conditioning at high noise, v makes it estimate x0 there")
    ap.add_argument("--blend", type=int, default=0,
                    help="1: per-pixel cloud masks as conditioning, the output keeps the least cloudy "
                         "frame wherever it is clear, and the loss covers only the cloudy pixels")
    ap.add_argument("--mix", type=int, default=0,
                    help="1 (needs --blend 1, regression, residual): the network also outputs per-pixel "
                         "weights over copy / temporal composite / its own estimate. Starting from a "
                         "checkpoint without it (--resume --reset_epochs) adapts the weights.")
    ap.add_argument("--base_file", default="unc_pred.npy",
                    help="with --base: the base prediction file in each cache (unc_pred_ens.npy: the UnCRtainTS 5-model ensemble)")
    ap.add_argument("--base", type=int, default=0,
                    help="1 (needs --target residual): correct a base prediction stored in the caches "
                         "(unc_pred.npy, e.g. UnCRtainTS) instead of the least cloudy frame; the base is "
                         "also given to the network as 13 extra input channels")
    ap.add_argument("--s2c", type=int, default=0,
                    help="1: give the network our own s2cloudless masks of the inputs (masks_s2c.npy in the "
                         "caches, from s2cloudless_cache.py) as T extra channels")
    ap.add_argument("--target_rule", default="cache", choices=["cache", "s2c_clear"],
                    help="training target: as cached, or s2c_clear: an input frame with s2cloudless "
                         "coverage 0 is the target (how the official test protocol picks it)")
    ap.add_argument("--val_protocol", default="cache", choices=["cache", "official"],
                    help="validation targets: as cached, or the official protocol (official_protocol.py "
                         "--split val), so checkpoints are selected on the protocol they are tested on")
    ap.add_argument("--shift", type=int, default=0,
                    help="1 (needs --blend 1, regression, residual): also predict one offset per band for "
                         "the whole patch, applied to the clear pixels that blending otherwise copies; "
                         "the loss then covers every pixel. A checkpoint without it is adapted.")
    ap.add_argument("--mask_noise", type=float, default=0.0,
                    help="probability per training sample of adding false cloud flags (blobs up to 20%% "
                         "of the patch) to the least cloudy frame's mask; teaches the model to keep "
                         "pixels that are flagged but clear")
    ap.add_argument("--grad_loss", type=float, default=0.0,
                    help="weight of an L1 loss on spatial gradients under the clouds (sharper output)")
    ap.add_argument("--ssim_loss", type=float, default=0.0,
                    help="weight of 1 - SSIM of the full output in reflectance (needs --shift 1 --base 1)")
    ap.add_argument("--mask_dilate", type=int, default=0,
                    help="pixels by which the blend mask grows past the detected clouds")
    ap.add_argument("--loss_weight", default="min_snr", choices=["uniform", "min_snr"])
    ap.add_argument("--min_snr_gamma", type=float, default=5.0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--val_batches", type=int, default=4)
    ap.add_argument("--val_every", type=int, default=5, help="validate every N epochs (and at the end)")
    ap.add_argument("--val_sample_batches", type=int, default=2,
                    help="validation batches also sampled and scored by RMSE; best.pt follows that "
                         "RMSE; 0 scores all of them (cheap for regression)")
    ap.add_argument("--val_steps", type=int, default=10, help="DDIM steps for validation sampling")
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--augment", type=int, default=1)
    ap.add_argument("--snapshot_every", type=int, default=0)
    ap.add_argument("--stats_cache", default=None)
    ap.add_argument("--cache_dir", default=None,
                    help="preprocessed patch cache (float16 memmaps); built on first use")
    ap.add_argument("--rebuild_cache", action="store_true",
                    help="build caches from the raw data even when a finished one exists")
    ap.add_argument("--stat_batches", type=int, default=20)
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--max_steps", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    ck_preview = None
    if a.resume and os.path.exists(a.resume):
        ck_preview = torch.load(a.resume, map_location="cpu", weights_only=False)
        if "target_mode" in ck_preview:
            a.target = ck_preview["target_mode"]
        a.objective = ck_preview.get("objective", "diffusion")
        a.pred = ck_preview.get("pred", "eps")
        a.blend = int(ck_preview.get("blend", 0))
        a.mask_dilate = ck_preview.get("mask_dilate", 0)
        if ck_preview.get("mix"):
            a.mix = 1
        elif a.mix:
            a.reset_epochs = True      # adapting a checkpoint that has no mixture heads: a new run
        if ck_preview.get("base"):
            a.base = 1
        if ck_preview.get("s2c"):
            a.s2c = 1
        if ck_preview.get("shift"):
            a.shift = 1
        elif a.shift:
            a.reset_epochs = True      # adapting a checkpoint that has no shift head: a new run
    if a.mix and not (a.blend and a.objective == "regression" and a.target == "residual"):
        raise SystemExit("--mix needs --blend 1, --objective regression and --target residual")
    if a.shift and not (a.blend and a.objective == "regression" and a.target == "residual"):
        raise SystemExit("--shift needs --blend 1, --objective regression and --target residual")
    if a.shift and a.mix:
        raise SystemExit("--shift and --mix are not combined")

    if a.target_rule != "cache" and not a.cache_dir:
        raise SystemExit("--target_rule needs --cache_dir")
    if a.base and a.target != "residual":
        raise SystemExit("--base needs --target residual")
    if a.stats_cache is None:
        a.stats_cache = os.path.join(HERE, f"band_stats_{a.target}{'_base' if a.base else ''}.pt")

    print("device:", device, "seed:", a.seed, "target:", a.target, "objective:", a.objective,
          "pred:", a.pred, "loss:", a.loss_weight, "clouds:", a.cloud_masks,
          "blend:", f"{a.blend} (dilate {a.mask_dilate})", "mix:", a.mix,
          "mask_noise:", a.mask_noise, "grad_loss:", a.grad_loss, "shift:", a.shift, "base:", a.base,
          "s2c:", a.s2c, "target_rule:", a.target_rule, "val_protocol:", a.val_protocol)
    os.makedirs(a.out, exist_ok=True)

    train_workers = 0 if a.dry_run else a.num_workers
    parts = region_datasets(a, "train", crop=a.patch)
    ds = parts[0] if len(parts) == 1 else torch.utils.data.ConcatDataset(parts)

    residual = a.target == "residual"
    val_dl = None
    if a.val_batches:
        try:
            vparts = region_datasets(a, "val")
            if not vparts:
                print("validation split is empty; training without validation.", flush=True)
            else:
                vds = vparts[0] if len(vparts) == 1 else interleave(vparts)
                val_dl = DataLoader(vds, batch_size=a.batch_size, shuffle=False, num_workers=0)
                print(f"validation: {len(vds)} patches")
        except Exception as exc:
            print(f"validation split unavailable ({exc}); training without it", flush=True)

    terrain_cache = TerrainCache(a.terrain_cache) if (a.terrain_cache and TerrainCache is not None) else None

    stats, cond_stats = None, None
    if ck_preview is not None:
        stats = ck_preview.get("band_stats")
        # checkpoints from before cond_stats existed normalised the inputs with the target stats
        cond_stats = ck_preview.get("cond_stats", stats)
    if stats is None:
        stats = load_or_compute_stats(a.stats_cache, ds, a, residual)
    if cond_stats is None:
        cond_path = os.path.splitext(a.stats_cache)[0] + "_cond.pt" if a.stats_cache else ""
        cond_stats = load_or_compute_stats(cond_path, ds, a, False) if residual else stats

    dl = DataLoader(
        ds,
        batch_size=a.batch_size,
        shuffle=True,
        num_workers=train_workers,
        persistent_workers=(train_workers > 0),
        pin_memory=(device == "cuda"),
        drop_last=True,
        collate_fn=Prepare(stats, cond_stats, residual, terrain_cache, crop=a.patch, augment=bool(a.augment),
                           masks=bool(a.blend), mask_dilate=a.mask_dilate, mix=bool(a.mix),
                           mask_noise=a.mask_noise if a.blend else 0.0),
    )

    cch = cond_channels(a.input_t, masks=bool(a.blend), mix=bool(a.mix), base=bool(a.base), s2c=bool(a.s2c))
    extra_out = MIX_HEADS if a.mix else (SHIFT_HEADS if a.shift else 0)
    net = UNet(cond_ch=cch, base=a.base_ch, out_ch=13 + extra_out, x_ch=13).to(device)
    diffusion = GaussianDiffusion(T=a.diffusion_steps, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr)
    ema = EMA(net, a.ema) if a.ema > 0 else None

    start_epoch, gstep = 0, 0
    best_val, since_best = float("inf"), 0
    if a.resume and os.path.exists(a.resume):
        ck = torch.load(a.resume, map_location=device, weights_only=False)
        adapt = (bool(a.mix) and not ck.get("mix")) or (bool(a.shift) and not ck.get("shift"))
        if adapt and a.shift:
            # the offset head starts at "no shift": standardised residual 0 reflectance, per band
            no_shift = (-stats[0] / stats[1]).tolist()
            net.load_state_dict(adapt_to_mix(ck["net"], net.state_dict(), ck["cond_ch"], head_bias=no_shift))
            print("adapted the checkpoint to the shift head (starts with no shift)", flush=True)
        elif adapt:
            net.load_state_dict(adapt_to_mix(ck["net"], net.state_dict(), ck["cond_ch"]))
            print("adapted the checkpoint to the mixture heads (new inputs start at zero; the network "
                  "keeps most of the weight at first)", flush=True)
        else:
            net.load_state_dict(ck["net"])
            opt.load_state_dict(ck["opt"])
        if ema is not None and ck.get("ema"):
            ema.load_state_dict(adapt_to_mix(ck["ema"], net.state_dict(), ck["cond_ch"],
                                             head_bias=no_shift if a.shift else None) if adapt else ck["ema"])
            ema.num_updates = ck.get("gstep", 0)
        if a.reset_epochs:
            start_epoch = 0
            best_val = float("inf")
            gstep = ck.get("gstep", 0)
            print(f"loaded weights from {a.resume} (reset epoch counter to 0)")
        else:
            best_val = ck.get("best_val", float("inf"))
            start_epoch, gstep = ck["epoch"], ck["gstep"]
            print(f"resumed from {a.resume} at epoch {start_epoch}")
    del ck_preview
    gc.collect()

    use_amp = (device == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    net.train()
    t0 = time.time()
    steps_per_epoch = len(dl)
    for epoch in range(start_epoch, a.epochs):
        running = 0.0
        n = 0
        bar = tqdm(dl, desc=f"epoch {epoch+1}/{a.epochs}", unit="step",
                   dynamic_ncols=True, mininterval=2.0)
        for x0, cond in bar:
            x0 = x0.to(device, non_blocking=True)
            cond = cond.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                if a.objective == "regression":
                    t_zero = torch.zeros(x0.shape[0], dtype=torch.long, device=device)
                    out = net(torch.zeros_like(x0), cond, t_zero)
                    if a.mix:
                        out = mix_output(out, cond)
                    if a.shift:
                        # every pixel counts: the clear ones are corrected by the offset head now
                        full = shift_output(out, cond)
                        loss = regression_loss(full, x0, None)
                        if a.ssim_loss:
                            loss = loss + a.ssim_loss * ssim_loss(full, x0, cond, stats, cond_stats)
                        out = out[:, :13]
                    else:
                        loss = regression_loss(out, x0, cond_blend_mask(cond) if a.blend else None)
                    if a.grad_loss and a.blend:
                        loss = loss + a.grad_loss * grad_loss(out, x0, cond_blend_mask(cond), stats)
                else:
                    loss = diffusion.training_loss(net, x0, cond, weighting=a.loss_weight,
                                                   gamma=a.min_snr_gamma, pred=a.pred)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            if ema is not None:
                ema.update(net)
            running += loss.item(); n += 1; gstep += 1
            bar.set_postfix(loss=f"{loss.item():.4f}", avg=f"{running/n:.4f}", refresh=False)

            if a.log_every and n % a.log_every == 0:
                done = (epoch - start_epoch) * steps_per_epoch + n
                todo = (a.epochs - start_epoch) * steps_per_epoch - done
                el = time.time() - t0
                print(f"  step {n}/{steps_per_epoch} (epoch {epoch+1}/{a.epochs})  loss={loss.item():.4f}"
                      f"  avg={running/n:.4f}  {el/done:.1f}s/step  elapsed {el/60:.0f}m"
                      f"  eta {todo*el/done/60:.0f}m", flush=True)
            if a.max_steps and gstep >= a.max_steps:
                break
        bar.close()
        gc.collect()
        last_epoch = epoch + 1 == a.epochs or bool(a.max_steps and gstep >= a.max_steps)
        val = rmse = rmse_ref = None
        if val_dl and (last_epoch or (epoch + 1) % max(a.val_every, 1) == 0):
            # score the EMA weights, which are what evaluation samples with
            vnet = net
            if ema is not None:
                vnet = copy.deepcopy(net)
                vnet.load_state_dict(ema.state_dict())
            val, rmse, rmse_ref = validate(vnet, diffusion, val_dl, terrain_cache, stats, cond_stats,
                                           residual, device, a)
            del vnet
        msg = f"epoch {epoch+1}/{a.epochs}  loss={running/max(n,1):.4f}"
        if val is not None:
            msg += f"  val={val:.4f}"
        if rmse is not None:
            msg += f"  val_rmse={rmse:.4f} (least_cloudy {rmse_ref:.4f})"
        print(msg + f"  ({time.time()-t0:.0f}s elapsed)", flush=True)
        ck_path = os.path.join(a.out, "last.pt")
        if a.snapshot_every and (epoch + 1) % a.snapshot_every == 0:
            if os.path.exists(ck_path):
                shutil.copyfile(ck_path, os.path.join(a.out, f"epoch{epoch:03d}.pt"))
        score = rmse if rmse is not None else val
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1, "gstep": gstep,
                    "cond_ch": cch, "base_ch": a.base_ch, "diffusion_steps": a.diffusion_steps,
                    "input_t": a.input_t, "region": a.region, "band_stats": stats, "cond_stats": cond_stats, "train_crop": a.patch,
                    "train_terrain": bool(a.terrain_cache), "seed": a.seed,
                    "target_mode": a.target, "loss_weight": a.loss_weight,
                    "objective": a.objective, "pred": a.pred,
                    "blend": int(a.blend), "mask_dilate": a.mask_dilate, "mix": int(a.mix),
                    "mask_noise": a.mask_noise, "grad_loss": a.grad_loss, "ssim_loss": a.ssim_loss, "shift": int(a.shift), "base": int(a.base), "base_file": a.base_file,
                    "s2c": int(a.s2c), "target_rule": a.target_rule, "val_protocol": a.val_protocol,
                    "ema": ema.state_dict() if ema is not None else None,
                    "val": val, "val_rmse": rmse, "best_val": best_val}, ck_path)
        if score is not None:
            if score < best_val:
                best_val, since_best = score, 0
                shutil.copyfile(ck_path, os.path.join(a.out, "best.pt"))
                print(f"  new best validation {'RMSE' if rmse is not None else 'loss'} {score:.4f}", flush=True)
            else:
                since_best += 1
                if a.patience and since_best >= a.patience:
                    print(f"stopping: {since_best} validations without improvement", flush=True)
                    break
        if a.max_steps and gstep >= a.max_steps:
            break
    tail = f", best.pt (val {best_val:.4f})" if best_val < float("inf") else ""
    print("done. checkpoint:", os.path.join(a.out, "last.pt") + tail)


if __name__ == "__main__":
    main()
