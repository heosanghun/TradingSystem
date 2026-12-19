"""Offline smoke test. Perturb held-out prices and compare real Study 1 training results."""
from dataclasses import replace
import hashlib
import random
import numpy as np
import pandas as pd
import torch
import scripts.run_study1 as s
from ts.data.minute_coverage import complete_indices, with_tail


def branch(frame, fold, cfg):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    tr = fold.train_indices
    pos, warm = s.training_positions(tr, frame.index)
    enc = cfg.study1_encoders
    labeler = s.TrendScanningLabeler(
        horizon_min=enc.trend_scan_min_horizon, horizon_max=enc.trend_scan_max_horizon,
        t_threshold=None if enc.trend_scan_use_quantile else enc.trend_scan_t_threshold,
        trend_quantile=enc.trend_quantile if enc.trend_scan_use_quantile else None,
        unit_root_scale=enc.trend_scan_unit_root_scale)
    labels = labeler.fit_label_train_fold(frame.close.iloc[tr])
    tech = s.TechnicalIndicatorCalculator(zscore_window=enc.tech_zscore_window).compute(frame)
    costs = s.compute_phase2_bar_base_cost_rates(frame, fee_rate=cfg.evaluation.phase2_fee_rate,
        atr_period=cfg.evaluation.phase2_atr_period, kappa=cfg.evaluation.phase2_kappa)
    ret = frame.close.pct_change(fill_method=None).shift(-1).to_numpy(copy=True)
    ret[np.flatnonzero(frame.index[1:]-frame.index[:-1] != pd.Timedelta(hours=1))] = np.nan
    result = s._run_study1_fold_branch(
        fold=fold, reward_pos=pos, warm=warm, tr_labels=labels,
        charts_all=None, tech_all=tech.to_numpy(dtype=np.float32),
        senti_all=np.zeros((len(frame), 3), dtype=np.float32), next_ret_all=ret,
        base_costs_all=costs, cfg=cfg, modality_mode="tech_only", pretrained_resnet=False,
        pretrain_epochs=1, ppo_rollouts=1, pool_experts=1, eval_experts_subset=1,
        prev_initial_regime=s.REGIME_SIDEWAYS, prev_initial_action=s.NEUTRAL_ACTION_INDEX,
        base_seed_offset=0, log_dir=None, tag_prefix="split", device=torch.device("cpu"))
    h = hashlib.sha256()
    for a in (labels, ret[tr[pos]], costs[tr[pos]], result.tr_states, result.tr_pred_regimes):
        h.update(np.asarray(a).tobytes())
    for experts in result.ensemble.pools.values():
        for exp in experts:
            for net in [exp.actor, exp.critic]:
                for p in net.parameters():
                    h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


def main():
    torch.set_num_threads(2)
    cfg = s.SystemConfig.from_json(s.DEFAULT_CONFIG_PATH)
    cache = s.PROJECT_ROOT / "data" / "cache"
    frame = pd.read_parquet(cache / "btcusdt_1h_20200725_20231231.parquet")
    minutes = with_tail(pd.read_parquet(cache / "btcusdt_1m_20200801_20231231.parquet"))
    folds = s.generate_phase2_walk_forward_folds(frame.index)
    valid = complete_indices(frame.index, minutes.index, length=154)
    idx = np.concatenate([f.test_indices for f in folds])
    print("154-minute proxy, complete / OOS", valid[idx].sum(), len(idx), flush=True)
    for f in folds:
        pos, _ = s.training_positions(f.train_indices, frame.index)
        rows = f.train_indices[pos]
        if not (np.isin(rows + 1, f.train_indices).all() and
                (frame.index[rows+1] - frame.index[rows] == pd.Timedelta(hours=1)).all()):
            raise ValueError("cross-boundary reward")
        small = replace(f, train_indices=f.train_indices[-1440:], test_indices=f.test_indices[:24])
        modified = frame.copy()
        modified.loc[frame.index[f.test_indices[0]], ["open","high","low","close"]] *= 1.10
        a, b = (branch(data, small, cfg) for data in (frame, modified))
        if a != b:
            raise ValueError("training changed with held-out prices")
        print(f.fold_id, len(f.train_indices), len(rows), "same", a, flush=True)


if __name__ == "__main__":
    main()
