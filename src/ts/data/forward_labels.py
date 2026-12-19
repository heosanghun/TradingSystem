"""Training rows whose one-bar return is realized within the same split."""
import numpy as np
import pandas as pd


def within_split_next_bar(indices, timestamps=None):
    rows = np.asarray(indices)
    if rows.ndim != 1 or not np.issubdtype(rows.dtype, np.integer):
        raise ValueError("Expected one-dimensional integer bar positions")
    if np.any(rows < 0) or np.any(rows[1:] <= rows[:-1]):
        raise ValueError("Training bar positions must be nonnegative, sorted and unique")
    keep = np.diff(rows) == 1
    if timestamps is not None:
        t = pd.DatetimeIndex(timestamps)
        if t.hasnans or not t.is_unique or not t.is_monotonic_increasing:
            raise ValueError("Expected unique increasing timestamps")
        if rows.size and rows[-1] >= len(t):
            raise ValueError("Bar outside timeline")
        keep &= np.diff(t.take(rows).as_unit("ns").asi8) == pd.Timedelta(hours=1).value
    return rows[:-1][keep]


def training_positions(indices, timestamps):
    """Return positions within the fold, and the last continuous warm-up slice."""
    rows = np.asarray(indices)
    good = within_split_next_bar(rows, timestamps)
    if not len(good):
        raise ValueError("No complete hourly rewards inside training split")
    pos = np.searchsorted(rows, good)
    breaks = np.flatnonzero(np.diff(pos) != 1)
    start = int(pos[breaks[-1]+1]) if len(breaks) else int(pos[0])
    return pos, slice(start, int(pos[-1])+1)
