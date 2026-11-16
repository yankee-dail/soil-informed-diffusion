"""Tiny synthetic dataset with the same sample structure as UnCRtainTS' SEN12MSCRTS
(sample_type='cloudy_cloudfree'), used to test the evaluation pipeline without the real data."""
import numpy as np
from torch.utils.data import Dataset


class MockSEN12MSCRTS(Dataset):
    def __init__(self, n=8, T=3, C=13, H=64, W=64, seed=0):
        self.n, self.T, self.C, self.H, self.W = n, T, C, H, W
        self.rng = np.random.default_rng(seed)
        self.data = []
        for _ in range(n):
            clear = np.clip(self.rng.uniform(0.02, 0.5, (C, 1, 1)) * (1 + 0.2 * self.rng.normal(size=(C, H, W))), 0, 1).astype("float32")
            inputs, covs, masks = [], [], []
            for t in range(T):
                cov = float(self.rng.uniform(0.1, 0.9))
                mask = (self.rng.random((H, W)) < cov).astype("float32")
                cloudy = clear * (1 - mask) + 0.7 * mask
                inputs.append(cloudy.astype("float32")); covs.append(float(mask.mean())); masks.append(mask)
            self.data.append((inputs, covs, clear, masks))

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        inputs, covs, clear, masks = self.data[i]
        return {"input": {"S2": inputs, "coverage": covs, "masks": masks},
                "target": {"S2": [clear], "coverage": [0.0]}}
