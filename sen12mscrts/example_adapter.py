"""Template for plugging in your own model.  `predict(batch)` must return (B, 13, H, W) in [0, 1]."""
import numpy as np


def predict(batch):
    # replace with your diffusion backbone; here: mean of the T input frames (a trivial placeholder)
    frames = np.stack([f.numpy() for f in batch["input"]["S2"]], 1)   # (B,T,13,H,W)
    return frames.mean(1)
