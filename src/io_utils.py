"""
io_utils.py — Safe file writing
================================
On Windows another process (antivirus, search indexer, an editor's file
watcher) can briefly lock a file that was just written. Overwriting it then
fails with "Invalid argument" / "Permission denied" (seen in practice when
re-saving models/xgboost_viral.json and the notebook charts).

atomic_write() writes to a temp file next to the target and swaps it in with
os.replace(), retrying with a short backoff. Readers never see a half-written
file. save_fig() does the same for matplotlib figures.
"""

import os
import time
from pathlib import Path

RETRYABLE = (OSError,)
try:  # XGBoost reports file errors as its own exception type
    import xgboost as _xgb
    RETRYABLE = (OSError, _xgb.core.XGBoostError)
except ImportError:  # pragma: no cover
    pass


def atomic_write(path, write, retries: int = 6, base_delay: float = 0.25) -> None:
    """Call `write(tmp_path)`, then atomically replace `path` with it (retrying on transient locks)."""
    path = Path(path)
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")   # same extension: format detection still works
    for attempt in range(retries):
        try:
            write(tmp)
            os.replace(tmp, path)
            return
        except RETRYABLE:
            if attempt == retries - 1:
                raise
            time.sleep(base_delay * 2 ** attempt)


def save_fig(path, fig=None, **savefig_kwargs) -> None:
    """Drop-in for plt.savefig(path, **kwargs) that survives transient Windows file locks."""
    import matplotlib.pyplot as plt
    fig = fig or plt.gcf()
    atomic_write(path, lambda p: fig.savefig(p, **savefig_kwargs))
