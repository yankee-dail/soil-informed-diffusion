"""Load the UnCRtainTS SEN12MSCRTS class."""
from __future__ import annotations

import os


def load_sen12mscrts(repo: str):

    os.environ["UNCRTAINTS_REPO"] = os.path.expanduser(repo)
    import uncrtaints_dataLoader
    return uncrtaints_dataLoader.SEN12MSCRTS
