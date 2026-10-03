"""The UnCRtainTS loader, exposed under an importable module name.

Our own diffusion/data.py occupies the top-level name `data`, so `data.dataLoader` cannot
resolve. Executing the file into this module also keeps DataLoader workers able to unpickle
the dataset, since macOS spawns them. Repo path comes from $UNCRTAINTS_REPO.

"""
import importlib.util, os, sys

_repo = os.path.expanduser(os.environ.get("UNCRTAINTS_REPO", "~/UnCRtainTS"))
_path = os.path.join(_repo, "data", "dataLoader.py")
if not os.path.isfile(_path):
    raise ImportError(f"{_path} not found — clone https://github.com/PatrickTUM/UnCRtainTS "
                      f"to {_repo}, or point $UNCRTAINTS_REPO at it")
if _repo not in sys.path:
    sys.path.append(_repo)

importlib.util.spec_from_file_location(__name__, _path).loader.exec_module(sys.modules[__name__])
