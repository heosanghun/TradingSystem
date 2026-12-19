"""All indices refer to candle opens. A decision is made one hour later."""
from dataclasses import dataclass
import pandas as pd
import numpy as np
from ts.eval.walk_forward import generate_phase2_walk_forward_folds
from ts.data.temporal_guard import assert_purged_train_horizon


@dataclass(frozen=True)
class Fold:
    number: int
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def labeled(self, part, horizon=24):
        idx = getattr(self, part)
        if not 0 < horizon < len(idx):
            raise ValueError("invalid horizon")
        kept = idx[:-horizon]
        assert_purged_train_horizon(int(kept[-1]), horizon, int(idx[-1])+1)
        return kept

    @property
    def all(self):
        return np.concatenate([self.train, self.val, self.test])

    def parts(self):
        return np.repeat(["train", "val", "test"], [len(self.train),len(self.val),len(self.test)])


def split_folds(index, cfg):
    if index.tz is None or not index.equals(pd.date_range(index[0],index[-1],freq="h",tz="UTC")):
        raise ValueError("expected continuous hourly UTC grid")
    s = cfg["split"]
    windows = generate_phase2_walk_forward_folds(
        index, pd.Timestamp(cfg["period"]["first_train_start"], tz="UTC").isoformat(),
        s["train"]+s["val"],s["test"],s["step"],s["folds"])
    for w in windows:
        t = w.train_indices
        boundary = w.test_start - pd.DateOffset(months=s["val"])
        f = Fold(w.fold_id,t[index[t]<boundary],t[index[t]>=boundary],w.test_indices)
        if index[f.train[0]]!=w.train_start or index[f.test[-1]]!=w.test_end.floor("h"):
            raise ValueError("incomplete fold")
        yield f


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, train, axis=0):
        x = np.asarray(train)
        if x.size==0 or not np.isfinite(x).all():
            raise ValueError("non-finite training data")
        return cls(x.mean(axis=axis,keepdims=True,dtype=np.float64),
                   x.std(axis=axis,keepdims=True,dtype=np.float64).clip(1e-8))

    def transform(self,x,clip=None):
        z = (x-self.mean)/self.std
        return (z if clip is None else z.clip(-clip,clip)).astype("float32")
