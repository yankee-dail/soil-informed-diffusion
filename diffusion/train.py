"""Train the conditional diffusion model on SEN12MS-CR-TS.

    python train.py --root /data/SEN12MSCRTS --region asiaWest --out runs/exp1
    python train.py --dry_run

"""
from __future__ import annotations

import argparse, os, sys, time, warnings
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
from data import build_conditioning, cond_channels, band_stats
try:
    from terrain import TerrainCache
except ImportError:
    TerrainCache = None


class EMA:
    """Exponential moving average of the weights, used for sampling."""

    def __init__(self, module, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in module.state_dict().items()}

    def update(self, module):
        for k, v in module.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach().float(), alpha=1 - self.decay)
            else:
                self.shadow[k] = v.detach().clone()

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, sd):
        self.shadow = {k: v.clone() for k, v in sd.items()}


@torch.no_grad()
def validation_loss(net, diffusion, loader, terrain_cache, stats, device, seed=1234, residual=False):
    """Epsilon MSE on held-out patches with a fixed noise draw, so epochs are comparable."""
    net.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    total, n = 0.0, 0
    for batch in loader:
        x0, cond = build_conditioning(batch, terrain_cache, stats, residual=residual)
        x0, cond = x0.to(device), cond.to(device)
        b = x0.shape[0]
        for t_val in (100, 400, 800):
            t = torch.full((b,), t_val, device=device, dtype=torch.long)
            noise = torch.randn(x0.shape, generator=g).to(device)
            xt, _ = diffusion.q_sample(x0, t, noise=noise)
            total += torch.nn.functional.mse_loss(net(xt, cond, t), noise).item()
            n += 1
    net.train()
    return total / n if n else None


def random_crop(x0, cond, size):
    """Crop x0 and cond to size x size at the same random offset."""
    H, W = x0.shape[-2:]
    if not size or (H <= size and W <= size):
        return x0, cond
    i = int(torch.randint(0, max(H - size, 0) + 1, (1,)))
    j = int(torch.randint(0, max(W - size, 0) + 1, (1,)))
    return x0[..., i:i + size, j:j + size], cond[..., i:i + size, j:j + size]


def augment(x0, cond):
    """Random flips and 90-degree rotations, applied to x0 and cond alike."""
    if torch.rand(1).item() < 0.5:
        x0, cond = torch.flip(x0, [-1]), torch.flip(cond, [-1])
    if torch.rand(1).item() < 0.5:
        x0, cond = torch.flip(x0, [-2]), torch.flip(cond, [-2])
    k = int(torch.randint(0, 4, (1,)))
    if k:
        x0, cond = torch.rot90(x0, k, (-2, -1)), torch.rot90(cond, k, (-2, -1))
    return x0.contiguous(), cond.contiguous()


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="~/UnCRtainTS")
    ap.add_argument("--root", default="", help="folder of the SEN12MS-CR-TS TRAIN split")
    ap.add_argument("--region", default="all")
    ap.add_argument("--cloud_masks", default="s2cloudless_mask",
                    choices=["s2cloudless_mask", "s2cloudless_map", "cloud_cloudshadow_mask"],
                    help="the authors' cloud detector; s2cloudless_mask is their default but pulls in "
                         "lightgbm, whose OpenMP runtime segfaults alongside torch on some macOS setups "
                         "(cloud_cloudshadow_mask is pure numpy/scipy and much faster)")
    ap.add_argument("--input_t", type=int, default=3)
    ap.add_argument("--patch", type=int, default=0, help="training crop size (0 = none; patches are 256x256). A crop is pure augmentation here: it does not speed this GPU up, which is overhead- not pixel-bound")
    ap.add_argument("--terrain_cache", default=None, help="dir written by terrain.py; omit to disable soil-conditioning")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--diffusion_steps", type=int, default=1000)
    ap.add_argument("--base_ch", type=int, default=48)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--out", default="runs/exp1")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target", default="absolute", choices=["absolute", "residual"],
                    help="residual trains on target minus the least cloudy input frame")
    ap.add_argument("--loss_weight", default="uniform", choices=["uniform", "min_snr"])
    ap.add_argument("--min_snr_gamma", type=float, default=5.0)
    ap.add_argument("--ema", type=float, default=0.999, help="EMA decay for the sampling weights (0 disables)")
    ap.add_argument("--val_batches", type=int, default=16, help="held-out batches scored each epoch (0 disables)")
    ap.add_argument("--patience", type=int, default=0, help="stop after N epochs without a better validation loss")
    ap.add_argument("--augment", type=int, default=1, help="random flips/rotations (0 to disable)")
    ap.add_argument("--snapshot_every", type=int, default=0, help="also keep a copy every N epochs")
    ap.add_argument("--stats_cache", default=os.path.join(HERE, "band_stats.pt"),
                    help="shared cache so every run normalises identically; '' to recompute each time")
    ap.add_argument("--stat_batches", type=int, default=40, help="batches used to estimate per-band target statistics")
    ap.add_argument("--log_every", type=int, default=20, help="print a progress line every N steps (0 = only the tqdm bar)")
    ap.add_argument("--max_steps", type=int, default=0, help="stop after N optimizer steps (0 = full epochs); useful for the smoke test")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", device, "seed:", a.seed, "target:", a.target, "loss:", a.loss_weight)
    os.makedirs(a.out, exist_ok=True)

    ds = build_dataset(a)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=True, num_workers=0 if a.dry_run else a.num_workers, drop_last=True)

    residual = a.target == "residual"
    val_dl = None
    if a.val_batches:
        try:
            vds = build_dataset(a, split="val")
            if len(vds) == 0:
                print("validation split is empty: its ROIs are not on disk, so training will "
                      "run without validation and without best.pt. The val ROIs of this region "
                      "are listed in UnCRtainTS/data/dataLoader.py; fetch one with "
                      "scripts/download.sh.", flush=True)
            else:
                span = torch.linspace(0, len(vds) - 1, steps=min(a.val_batches * a.batch_size, len(vds)))
                vds = torch.utils.data.Subset(vds, sorted({int(i) for i in span}))
                val_dl = DataLoader(vds, batch_size=a.batch_size, shuffle=False,
                                    num_workers=0 if a.dry_run else a.num_workers)
                print(f"validation: {len(vds)} patches")
        except Exception as exc:
            print(f"validation split unavailable ({exc}); training without it", flush=True)

    terrain_cache = TerrainCache(a.terrain_cache) if (a.terrain_cache and TerrainCache is not None) else None


    stats = None
    if a.resume and os.path.exists(a.resume):
        stats = torch.load(a.resume, map_location="cpu").get("band_stats")
    if stats is None and a.stats_cache and os.path.exists(a.stats_cache):
        stats = torch.load(a.stats_cache, map_location="cpu")
        print(f"band statistics loaded from {a.stats_cache}", flush=True)
    if stats is None:
        print("computing per-band target statistics ...", flush=True)
        span = torch.linspace(0, max(len(ds) - 1, 0), steps=min(a.stat_batches * a.batch_size, len(ds)))
        subset = torch.utils.data.Subset(ds, sorted({int(i) for i in span}))
        stat_dl = DataLoader(subset, batch_size=a.batch_size, shuffle=False,
                             num_workers=0 if a.dry_run else a.num_workers)
        stats = band_stats(stat_dl, max_batches=a.stat_batches, residual=residual)
        if a.stats_cache:
            torch.save(stats, a.stats_cache)
            print(f"band statistics cached to {a.stats_cache}", flush=True)
        print("  mean:", " ".join(f"{v:.4f}" for v in stats[0].tolist()))
        print("  std: ", " ".join(f"{v:.4f}" for v in stats[1].tolist()), flush=True)
    cch = cond_channels(a.input_t)
    net = UNet(cond_ch=cch, base=a.base_ch).to(device)
    diffusion = GaussianDiffusion(T=a.diffusion_steps, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr)
    ema = EMA(net, a.ema) if a.ema > 0 else None

    start_epoch, gstep = 0, 0
    best_val, since_best = float("inf"), 0
    if a.resume and os.path.exists(a.resume):
        ck = torch.load(a.resume, map_location=device)
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"])
        if ema is not None and ck.get("ema"):
            ema.load_state_dict(ck["ema"])
        best_val = ck.get("best_val", float("inf"))
        start_epoch, gstep = ck["epoch"], ck["gstep"]
        print(f"resumed from {a.resume} at epoch {start_epoch}")

    net.train()
    t0 = time.time()
    steps_per_epoch = len(dl)
    for epoch in range(start_epoch, a.epochs):
        running = 0.0
        n = 0
        bar = tqdm(dl, desc=f"epoch {epoch+1}/{a.epochs}", unit="step",
                   dynamic_ncols=True, mininterval=2.0)
        for batch in bar:
            x0, cond = build_conditioning(batch, terrain_cache, stats, residual=residual)
            x0, cond = random_crop(x0, cond, a.patch)
            if a.augment:
                x0, cond = augment(x0, cond)
            x0, cond = x0.to(device), cond.to(device)
            loss = diffusion.training_loss(net, x0, cond, weighting=a.loss_weight,
                                           gamma=a.min_snr_gamma)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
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
        val = validation_loss(net, diffusion, val_dl, terrain_cache, stats, device,
                                      residual=residual) if val_dl else None
        msg = f"epoch {epoch+1}/{a.epochs}  loss={running/max(n,1):.4f}"
        if val is not None:
            gap = val / max(running / max(n, 1), 1e-9)
            msg += f"  val={val:.4f}  val/train={gap:.1f}x"
        print(msg + f"  ({time.time()-t0:.0f}s elapsed)", flush=True)
        ck_path = os.path.join(a.out, "last.pt")
        if a.snapshot_every and (epoch + 1) % a.snapshot_every == 0:
            import shutil
            if os.path.exists(ck_path):
                shutil.copyfile(ck_path, os.path.join(a.out, f"epoch{epoch:03d}.pt"))
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1, "gstep": gstep,
                    "cond_ch": cch, "base_ch": a.base_ch, "diffusion_steps": a.diffusion_steps,
                    "input_t": a.input_t, "band_stats": stats, "train_crop": a.patch,
                    "train_terrain": terrain_cache is not None, "seed": a.seed,
                    "target_mode": a.target, "loss_weight": a.loss_weight,
                    "ema": ema.state_dict() if ema is not None else None,
                    "val": val, "best_val": best_val}, ck_path)
        if val is not None:
            if val < best_val:
                best_val, since_best = val, 0
                import shutil
                shutil.copyfile(ck_path, os.path.join(a.out, "best.pt"))
                print(f"  new best validation loss {val:.4f}", flush=True)
            else:
                since_best += 1
                if a.patience and since_best >= a.patience:
                    print(f"stopping: {since_best} epochs without improvement", flush=True)
                    break
        if a.max_steps and gstep >= a.max_steps:
            break
    tail = f", best.pt (val {best_val:.4f})" if best_val < float("inf") else ""
    print("done. checkpoint:", os.path.join(a.out, "last.pt") + tail)


if __name__ == "__main__":
    main()
