"""
Choose the student's action-switch confidence threshold on data inside the first training
fold (D-18).

The student decides each bar independently. Without a rule for keeping a position, small
changes in its action probabilities flip the argmax between neighbouring actions and the
position changes far more often than the teacher's. The thesis handles the same problem for
regimes with a confidence threshold (Eq. III.16): switch only when the top probability is
at least theta, otherwise keep the previous choice. D-18 applies that rule to the student's
action.

Protocol (written to the decision log, now docs/DECISIONS.md, before this script was run):
- Only the first training fold (2020-10-01 .. 2021-09-30) is used.
- Two validation splits inside it, each with a student trained on the months before it:
    split A: train .. 2021-05-31, validate 2021-06-01 .. 2021-07-31
    split B: train .. 2021-07-31, validate 2021-08-01 .. 2021-09-30
- The student and its training are unchanged (default loss weights, 50 epochs). Only the
  execution rule differs between candidates.
- Candidates: theta in {0 (plain argmax), 0.5, 0.6, 0.7, 0.8}.
- Selected: highest mean Phase 2 Sharpe after costs over the two validation windows; within
  0.05 of the best, the lowest mean turnover, then the smallest theta.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from ts.data.forward_labels import within_split_next_bar
import pandas as pd
import torch

from scripts.run_study3 import _build_bar_lob_windows, _load_and_validate_teacher_signals
from ts.config import output_root
from ts.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, SystemConfig
from ts.data.binance_fetcher import BinanceDataFetcher
from ts.data.lob_processor import LOBWindowProcessor
from ts.eval.backtester import CausalPortfolioBacktester
from ts.eval.cost_model import compute_phase2_bar_base_cost_rates
from ts.eval.walk_forward import generate_phase2_walk_forward_folds
from ts.ledger import read_git_state
from ts.study1.ppo_expert import ACTION_WEIGHTS
from ts.study3.distillation import StudentDistillationTrainer
from ts.study3.student_model import execute_student_actions
from ts.study3.teacher_signal import FinBERTReasoningEncoder, build_aligned_distillation_dataset

THETA_GRID = (0.0, 0.5, 0.6, 0.7, 0.8)
SPAN_GRID = (1,)
SPLITS = (
    ("A", "2021-06-01T00:00:00Z", "2021-08-01T00:00:00Z"),
    ("B", "2021-08-01T00:00:00Z", "2021-10-01T00:00:00Z"),
)
# D-19 adds an earlier validation window and the smoothing span.
D19_THETA_GRID = (0.0, 0.6, 0.7, 0.8)
D19_SPAN_GRID = (1, 24, 72, 168, 336)
D19_SPLITS = (
    ("C", "2021-04-01T00:00:00Z", "2021-06-01T00:00:00Z"),
    ("A", "2021-06-01T00:00:00Z", "2021-08-01T00:00:00Z"),
    ("B", "2021-08-01T00:00:00Z", "2021-10-01T00:00:00Z"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Select the student's action confidence threshold inside training fold 1.")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--study2-dir", type=str, default=str(output_root(PROJECT_ROOT) / "study2"))
    parser.add_argument("--output", type=str, default=str(output_root(PROJECT_ROOT) / "study3" / "fold1_val_action_gate.json"))
    parser.add_argument("--preregistered-commit", type=str, default="")
    parser.add_argument("--d19", action="store_true", help="Use the D-19 grid (smoothing span x threshold, three splits).")
    args = parser.parse_args()
    theta_grid, span_grid, splits = (D19_THETA_GRID, D19_SPAN_GRID, D19_SPLITS) if args.d19 else (THETA_GRID, SPAN_GRID, SPLITS)
    candidates = [(sp, th) for sp in span_grid for th in theta_grid]

    cfg = SystemConfig.from_json(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir = PROJECT_ROOT / "data" / "cache"
    binance = BinanceDataFetcher(cache_dir=cache_dir)
    df_all, _ = binance.fetch_ohlcv(symbol=cfg.data.primary_symbol, interval=cfg.data.bar_interval,
                                    start_utc=cfg.data.warmup_start, end_utc=cfg.data.eval_end, realign_grid=False)
    folds = generate_phase2_walk_forward_folds(
        pd.DatetimeIndex(df_all.index), first_train_start=cfg.data.first_train_start,
        train_months=cfg.evaluation.walk_forward_train_months, test_months=cfg.evaluation.walk_forward_test_months,
        step_months=cfg.evaluation.walk_forward_step_months, num_folds=cfg.evaluation.walk_forward_num_folds)
    tr_idx = folds[0].train_indices
    ts_tr = df_all.index[tr_idx]
    assert int(tr_idx[-1]) < int(np.min(folds[0].test_indices))

    w_final_full, consensus_full, _present, _sim = _load_and_validate_teacher_signals(
        study2_dir=Path(args.study2_dir), total_bars=len(df_all), required_bar_indices=np.unique(tr_idx),
        expected_config_sha256=cfg.config_sha256, allow_test_fallbacks=False)
    df_1m, _ = binance.fetch_ohlcv(symbol=cfg.data.primary_symbol, interval="1m",
                                   start_utc=cfg.data.warmup_start, end_utc=cfg.data.eval_end, realign_grid=False)
    lob_proc = LOBWindowProcessor(seq_len=cfg.study3.lob_seq_len, num_features=cfg.study3.lob_input_dim,
                                  windows_per_bar=cfg.data.lob_windows_per_bar)
    per_bar_train_wins, online_wins_all, lob_mode = _build_bar_lob_windows(df_all, df_1m, lob_proc, allow_hourly_test_fallback=False)
    finbert = FinBERTReasoningEncoder(model_name=cfg.study3.finbert_model, device=device)

    closes = df_all["close"].to_numpy(dtype=np.float64)
    next_ret = np.zeros(len(df_all), dtype=np.float64)
    next_ret[:-1] = closes[1:] / np.maximum(closes[:-1], 1e-8) - 1.0
    costs = compute_phase2_bar_base_cost_rates(df_all, fee_rate=cfg.evaluation.phase2_fee_rate,
                                               atr_period=cfg.evaluation.phase2_atr_period, kappa=cfg.evaluation.phase2_kappa)
    bt = CausalPortfolioBacktester(initial_capital=cfg.evaluation.initial_capital_usdt, bars_per_year=cfg.evaluation.btc_bars_per_year)

    rows: List[Dict[str, object]] = []
    for split_name, v_start, v_end in splits:
        v0, v1 = pd.Timestamp(v_start), pd.Timestamp(v_end)
        sub_idx = tr_idx[ts_tr < v0]
        sub_idx = within_split_next_bar(sub_idx, df_all.index)
        val_idx = tr_idx[(ts_tr >= v0) & (ts_tr < v1)]
        val_idx = np.asarray([i for i in val_idx if per_bar_train_wins[i]], dtype=np.int64)
        assert len(sub_idx) and len(val_idx) and np.max(sub_idx) < np.min(val_idx)
        pack = build_aligned_distillation_dataset(
            source_rows=sub_idx,
            per_bar_lob_windows=[per_bar_train_wins[i] for i in sub_idx], w_final_per_bar=w_final_full[sub_idx],
            consensus_texts_per_bar=[consensus_full[i] for i in sub_idx], next_bar_returns=next_ret[sub_idx],
            one_way_cost_rates=costs[sub_idx], finbert_encoder=finbert,
            sigma_w=cfg.study3.teacher_sigma_w, tau=cfg.study3.distill_temperature_tau)
        trainer = StudentDistillationTrainer(
            lambda_reasoning=cfg.study3.lambda_reasoning, tau=cfg.study3.distill_temperature_tau,
            ppo_clip=cfg.study3.student_ppo_clip, c_v=cfg.study3.student_value_coef, c_e=cfg.study3.student_entropy_coef,
            lr=cfg.study3.learning_rate, batch_size=cfg.study3.batch_size, epochs=int(cfg.study3.epochs),
            max_grad_norm=cfg.study3.max_grad_norm, seed=43, device=device)
        student, _ = trainer.fit(pack)
        student.eval()
        with torch.no_grad():
            _, probs_t = student.act_online(torch.as_tensor(online_wins_all[val_idx], dtype=torch.float32, device=device))
        probs = probs_t.cpu().numpy()
        df_val = df_all.iloc[val_idx].copy()
        for span, theta in candidates:
            acts = execute_student_actions(probs, theta, span)
            w = ACTION_WEIGHTS[acts]
            res = bt.run_decisions(df_val, w, phase=2)
            gross = res.bar_gross_returns
            row = {
                "split": split_name, "span": span, "theta": theta, "sub_train_bars": int(len(sub_idx)), "val_bars": int(len(val_idx)),
                "val_action_counts": np.bincount(acts, minlength=5).tolist(),
                "val_mean_turnover": round(float(np.mean(np.abs(np.diff(w, prepend=0.0)))), 4),
                "val_sharpe": round(float(res.summary.sharpe), 3),
                "val_pre_cost_sharpe": round(float(np.mean(gross) / max(np.std(gross, ddof=1), 1e-12) * np.sqrt(cfg.evaluation.btc_bars_per_year)), 3),
                "val_cum_return_pct": round(float(res.summary.cum_return_pct), 2),
                "val_mdd_pct": round(float(res.summary.mdd_pct), 2),
                "mean_top_probability": round(float(np.mean(probs.max(axis=1))), 4),
            }
            print("[Gate Row]", json.dumps(row), flush=True)
            rows.append(row)

    table = []
    for span, theta in candidates:
        rs = [r for r in rows if r["theta"] == theta and r["span"] == span]
        table.append({"span": span, "theta": theta,
                      "mean_val_sharpe": round(float(np.mean([r["val_sharpe"] for r in rs])), 3),
                      "mean_val_turnover": round(float(np.mean([r["val_mean_turnover"] for r in rs])), 4),
                      "mean_non_cash_share": round(float(np.mean([1.0 - r["val_action_counts"][2] / r["val_bars"] for r in rs])), 4),
                      "val_sharpe_by_split": {r["split"]: r["val_sharpe"] for r in rs}})
    best = max(t["mean_val_sharpe"] for t in table)
    tied = [t for t in table if best - t["mean_val_sharpe"] <= 0.05]
    tied.sort(key=lambda t: (t["mean_val_turnover"], t["span"], t["theta"]))
    selected = tied[0]
    out = {
        "script_path": "scripts/calibrate_study3_action_gate.py", "preregistered_in_commit": args.preregistered_commit,
        "executed_on_git_state": read_git_state().label, "test_fold_accessed": False, "lob_input_mode": lob_mode,
        "selection_rule": "highest mean Phase 2 Sharpe over the validation splits; ties within 0.05 -> lowest mean turnover -> smallest span -> smallest theta",
        "grid": [list(c) for c in candidates], "splits": [list(x) for x in splits], "summary_by_candidate": table,
        "selected_span": selected["span"], "selected_theta": selected["theta"], "rows": rows,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[Gate Selected]", json.dumps(selected), flush=True)


if __name__ == "__main__":
    main()
