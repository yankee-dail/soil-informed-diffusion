"""Fine-tuning baseline for the head: the released UnCRtainTS model 1 (diagonal_1), all weights trained
further on the data the head is trained on (america, africa, asiaEast training caches, the cached
target dates, full 256 px patches, the same flips/transposes), with an L1 + spatial-gradient loss on
the predicted mean (lambda = 1, as the head's loss). Selected on the validation RMSE of the same
three regions (cached targets, as the head is selected); writes the best model's test predictions as
unc_pred_ft<seed>.npy in every test cache, for eval with uncrtaints_adapter:predict_cached.

    python finetune_unc.py --seed 0 --out runs/ft_unc_s0
"""
from __future__ import annotations

import argparse, os, sys, time

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uncrtaints_adapter as U  # noqa: E402
from patch_cache import CachedDataset, find_cache  # noqa: E402

REG3 = ["america", "africa", "asiaEast"]
REG5 = ["america", "africa", "asiaEast", "asiaWest", "europa"]


class WithDates(Dataset):
    """(x (T, 15, H, W) S1+S2 unscaled, dates (T,), target (13, H, W)) of a cache; the input dates
    (needed by the model, read from the S1 file names) are computed once and stored next to the cache."""

    def __init__(self, root, protocol, augment):
        self.ds = CachedDataset(root, protocol=protocol)
        self.augment = augment
        p = os.path.join(root, "unc_dates.npy")
        if not os.path.exists(p):
            meta = self.ds.meta["paths"]
            d = np.array([U._dates(meta[i]) for i in self.ds.index], dtype=np.float32)
            np.save(p, d)
        self.dates = np.load(p)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        s = self.ds[i]
        x = np.concatenate([np.stack(s["input"]["S1"]), np.stack(s["input"]["S2"])], 1)  # (T, 15, H, W)
        y = s["target"]["S2"][0]
        x, y = torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))
        if self.augment:
            if torch.rand(1) < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            if torch.rand(1) < 0.5:
                x, y = x.flip(-2), y.flip(-2)
            if torch.rand(1) < 0.5:
                x, y = x.transpose(-1, -2), y.transpose(-1, -2)
        return x, torch.from_numpy(self.dates[i]), y


def forward(model, config, x, dates):
    out = model.netG(config.scale_by * x, batch_positions=dates)
    return out[:, 0, :13] / config.scale_by


def loss_fn(p, y, lam):
    l1 = (p - y).abs().mean()
    gx = ((p[..., :, 1:] - p[..., :, :-1]) - (y[..., :, 1:] - y[..., :, :-1])).abs().mean()
    gy = ((p[..., 1:, :] - p[..., :-1, :]) - (y[..., 1:, :] - y[..., :-1, :])).abs().mean()
    return l1 + lam * (gx + gy)


def train_mode(net):
    """Train mode with the batch-norm statistics of the released model kept fixed (batch of one)."""
    net.train()
    for m in net.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()


@torch.no_grad()
def val_rmse(model, config, dl, dev):
    model.netG.eval()
    se = []
    for x, d, y in dl:
        p = forward(model, config, x.to(dev), d.to(dev))
        se.append(torch.sqrt(((p - y.to(dev)) ** 2).mean(dim=(1, 2, 3))).cpu())
    train_mode(model.netG)
    return float(torch.cat(se).mean())


@torch.no_grad()
def write_test(model, config, name, dev, cache_dir):
    model.netG.eval()
    for reg in REG5:
        root = find_cache(cache_dir, "test", reg)
        out = os.path.join(root, f"unc_pred_{name}.npy")
        if os.path.exists(out):
            continue
        ds = WithDates(root, "official", False)
        pred = np.lib.format.open_memmap(out + ".part.npy", mode="w+", dtype=np.float16,
                                         shape=(len(ds), 13, ds.ds.meta["H"], ds.ds.meta["W"]))
        k = 0
        for x, d, _ in DataLoader(ds, batch_size=4, num_workers=2):
            p = forward(model, config, x.to(dev), d.to(dev)).float().cpu().numpy()
            pred[k:k + len(p)] = p.astype(np.float16)
            k += len(p)
        pred.flush()
        del pred
        os.replace(out + ".part.npy", out)
        print(f"  test {reg}: {k} patches -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="D:/data/uncrtaints_checkpoints/diagonal_1")
    ap.add_argument("--cache_dir", default="../patch_cache")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--accum", type=int, default=4, help="gradient accumulation: effective batch = batch_size * accum")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--no_test", action="store_true", help="learning-rate sweep: no test predictions")
    ap.add_argument("--grad_loss", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=0, help="smoke test: stop after this many steps")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    model, config = U.build(a.ckpt)
    dev = config.device
    tr = ConcatDataset([WithDates(find_cache(a.cache_dir, "train", r), "cache", True) for r in REG3])
    # validation with the training target rule, as the head (train.py --val_protocol cache): under the
    # official protocol most validation patches have a clear input that is the target, which is not
    # the task either model is trained for
    va = ConcatDataset([WithDates(find_cache(a.cache_dir, "val", r), "cache", False) for r in REG3])
    dl = DataLoader(tr, batch_size=a.batch_size, shuffle=True, num_workers=4, drop_last=True,
                    persistent_workers=True, pin_memory=True)
    vdl = DataLoader(va, batch_size=4, num_workers=2)
    opt = torch.optim.Adam(model.netG.parameters(), lr=a.lr)
    last = os.path.join(a.out, "last.pt")  # state after each epoch, so an interrupted run resumes
    start, stop = 0, False
    if os.path.exists(last):
        ck = torch.load(last, map_location=dev, weights_only=True)
        model.netG.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["rng"].cpu())
        start, best, since, step, stop = ck["epoch"], ck["best"], ck["since"], ck["step"], ck["stop"]
        print(f"resumed from {last} after epoch {start} (best val RMSE {best:.5f})", flush=True)
    else:
        best = val_rmse(model, config, vdl, dev)
        print(f"train {len(tr)}, val {len(va)}; released model val RMSE {best:.5f}", flush=True)
        torch.save(model.netG.state_dict(), os.path.join(a.out, "best.pt"))
        since, step = 0, 0
    t0 = time.time()
    train_mode(model.netG)
    opt.zero_grad(set_to_none=True)
    for ep in range(start, a.epochs):
        if stop:
            break
        run = 0.0
        for i, (x, d, y) in enumerate(dl):
            p = forward(model, config, x.to(dev, non_blocking=True), d.to(dev))
            loss = loss_fn(p, y.to(dev, non_blocking=True), a.grad_loss)
            (loss / a.accum).backward()
            if (i + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.netG.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            run += loss.item()
            step += 1
            if step % 100 == 0:
                print(f"  epoch {ep + 1} step {i + 1}/{len(dl)} loss {run / (i + 1):.5f} "
                      f"{(time.time() - t0) / step:.2f}s/step", flush=True)
            if a.max_steps and step >= a.max_steps:
                break
        v = val_rmse(model, config, vdl, dev)
        msg = f"epoch {ep + 1} loss {run / max(i + 1, 1):.5f} val_rmse {v:.5f} ({(time.time() - t0) / 60:.0f} min)"
        if v < best:
            best, since = v, 0
            torch.save(model.netG.state_dict(), os.path.join(a.out, "best.pt"))
            msg += " new best"
        else:
            since += 1
        print(msg, flush=True)
        stop = bool((a.max_steps and step >= a.max_steps) or since >= a.patience)
        torch.save({"net": model.netG.state_dict(), "opt": opt.state_dict(), "rng": torch.get_rng_state(),
                    "epoch": ep + 1, "best": best, "since": since, "step": step, "stop": stop}, last + ".tmp")
        os.replace(last + ".tmp", last)
    print(f"best val RMSE {best:.5f}", flush=True)
    if a.max_steps or a.no_test:
        return
    model.netG.load_state_dict(torch.load(os.path.join(a.out, "best.pt"), map_location=dev, weights_only=True))
    write_test(model, config, f"ft{a.seed}", dev, a.cache_dir)
    print("done.", flush=True)


if __name__ == "__main__":
    main()
