"""Rebuild the last archived Study 3 student for forward paper trading."""
from pathlib import Path
import json
import os
import runpy
import tempfile

import numpy as np
import pandas as pd
import torch

from ts.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, SystemConfig
from ts.data.lob_processor import LOBWindowProcessor
from ts.eval.cost_model import compute_phase2_bar_base_cost_rates
from ts.eval.walk_forward import generate_phase2_walk_forward_folds
from ts.study3.distillation import StudentDistillationTrainer
from ts.study3.teacher_signal import FinBERTReasoningEncoder, build_aligned_distillation_dataset


def main():
    cfg = SystemConfig.from_json(DEFAULT_CONFIG_PATH)
    s = cfg.study3
    archive = PROJECT_ROOT / "runs/study3"
    if json.loads((archive / "metrics.json").read_text("utf-8"))["config_sha256"] != cfg.config_sha256:
        raise ValueError("Historical run configuration differs")
    funcs = runpy.run_path(str(PROJECT_ROOT / "scripts/run_study3.py"))
    cache = PROJECT_ROOT / "data/cache"
    hour = pd.read_parquet(cache / "btcusdt_1h_20200801_20231231.parquet")
    minute = pd.read_parquet(cache / "btcusdt_1m_20200801_20231231.parquet")
    fold = generate_phase2_walk_forward_folds(hour.index, cfg.data.first_train_start,
        cfg.evaluation.walk_forward_train_months, cfg.evaluation.walk_forward_test_months,
        cfg.evaluation.walk_forward_step_months, cfg.evaluation.walk_forward_num_folds)[-1]
    from ts.data.forward_labels import within_split_next_bar
    from ts.data.minute_coverage import with_tail, complete_indices
    minute = with_tail(minute)
    usable = complete_indices(hour.index,minute.index,s.lob_seq_len+6*(cfg.data.lob_windows_per_bar-1))
    train, test = within_split_next_bar(fold.train_indices, hour.index), fold.test_indices
    train = train[usable[train]]
    test = test[usable[test]]
    target, texts, _, simulated = funcs["_load_and_validate_teacher_signals"](
        study2_dir=PROJECT_ROOT / "runs/study2", total_bars=len(hour), required_bar_indices=train,
        expected_config_sha256=cfg.config_sha256, allow_test_fallbacks=False)
    if simulated:
        raise ValueError("Simulated teacher")
    proc = LOBWindowProcessor(s.lob_seq_len, s.lob_input_dim, cfg.data.lob_windows_per_bar)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Preparing original minute windows for fold", fold.fold_id, flush=True)
    windows, _, _ = funcs["_build_bar_lob_windows"](hour.iloc[train], minute, proc)
    prices = hour.close.to_numpy()
    costs = compute_phase2_bar_base_cost_rates(hour, cfg.evaluation.phase2_fee_rate,
        cfg.evaluation.phase2_atr_period, cfg.evaluation.phase2_kappa)
    pack = build_aligned_distillation_dataset(windows, target[train], [texts[i] for i in train],
        prices[train+1] / prices[train] - 1, costs[train],
        FinBERTReasoningEncoder(s.finbert_model, device=device), s.teacher_sigma_w, s.distill_temperature_tau, source_rows=train)
    del windows
    print("Training", s.epochs, "epochs on", device, flush=True)
    trainer = StudentDistillationTrainer(lambda_reasoning=s.lambda_reasoning, tau=s.distill_temperature_tau,
        ppo_clip=s.student_ppo_clip, c_v=s.student_value_coef, c_e=s.student_entropy_coef,
        lr=s.learning_rate, batch_size=s.batch_size, epochs=s.epochs, max_grad_norm=s.max_grad_norm,
        task_objective=s.task_objective, bars_per_year=cfg.evaluation.btc_bars_per_year,
        seed=42+fold.fold_id, device=device)
    model, _ = trainer.fit(pack)
    model.eval()
    idx = minute.index.searchsorted(hour.index[test] + pd.Timedelta(hours=1)) - 1
    features = np.stack([proc.extract_from_subbar_klines(minute, int(i))[0] for i in idx])
    with torch.inference_mode():
        predicted = model.act_online(torch.from_numpy(features).to(device))[1].cpu().numpy()
    with np.load(archive / "student_oos_predictions.npz") as reference:
        ids = reference["oos_bar_indices"]
        where = np.searchsorted(ids, test)
        if not np.array_equal(ids[where], test):
            raise ValueError("Archived bar index mismatch")
        expected = reference["student_action_probs"][where]
    if not np.isfinite(predicted).all():
        raise ValueError("Invalid predictions")
    report = dict(fold=int(fold.fold_id), config=cfg.config_sha256, bars=len(test),
        argument_max_agreement=float((predicted.argmax(1)==expected.argmax(1)).mean()),
        max_probability_error=float(np.abs(predicted-expected).max()),
        matches_archive=bool(np.allclose(predicted, expected, rtol=1e-5, atol=1e-6)))
    out = PROJECT_ROOT / "runs/study3_paper"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out, delete=False) as tmp:
        torch.save(dict(model=model.cpu().state_dict(), report=report), tmp)
    os.replace(tmp.name, out / "student.pt")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
