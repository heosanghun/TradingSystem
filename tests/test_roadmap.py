import csv
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from scripts import run_full_pipeline as pipeline
from ts.data.forward_labels import training_positions, within_split_next_bar
from ts.eval.walk_forward import generate_phase2_walk_forward_folds
from ts.study1.regime_labeling import TrendScanningLabeler


def test_clock_and_holdout_mutation():
    clock = pd.date_range("2020-10-01", "2024-01-01", freq="h", tz="UTC").delete(800)
    folds = generate_phase2_walk_forward_folds(clock)
    assert len(folds) == 9
    for fold in folds:
        tr = fold.train_indices
        pos, warm = training_positions(tr, clock)
        rows = tr[pos]
        assert rows[-1]+1 < fold.test_indices[0]
        assert (clock[rows+1]-clock[rows] == pd.Timedelta(hours=1)).all()
        assert np.all(np.isin(tr[warm],rows))
        prices = np.arange(1, len(clock)+1, dtype=float)
        baseline = prices[rows+1]/prices[rows]-1
        prices[fold.test_indices] *= 10
        np.testing.assert_array_equal(prices[rows+1]/prices[rows]-1,baseline)


def test_removed_blocks_and_duplicate_hours():
    clock = pd.date_range("2020-10-01", periods=14, freq="h", tz="UTC").delete(3)
    rows = np.array([0,1,2,3,4,7,8,9])
    assert within_split_next_bar(rows,clock).tolist() == [0,1,3,7,8]
    with pytest.raises(ValueError):
        within_split_next_bar(rows,clock.insert(2,clock[1]))
    labels = TrendScanningLabeler(horizon_min=3,horizon_max=4).fit_label_train_fold(
        pd.Series(np.arange(len(clock))+10, index=clock))
    assert np.all(labels[:3] == -1)


@pytest.mark.parametrize("smoke",[True,False])
def test_orchestrator_paths_and_arguments(monkeypatch,tmp_path,smoke):
    import ast
    source = Path(pipeline.__file__).parent
    calls = []
    def stage(title,cmd,env):
        name = Path(cmd[1]).stem
        parser = ast.parse((source/(name+".py")).read_text(encoding="utf8"))
        allowed = {arg.value for node in ast.walk(parser) if isinstance(node,ast.Call)
                   and getattr(node.func,"attr",None)=="add_argument" for arg in node.args
                   if isinstance(arg,ast.Constant)}
        assert all(arg in allowed for arg in cmd[2:] if arg.startswith("--"))
        run = tmp_path/"runs"/"experiments"/env["TS_RUN_ID"]
        ledger = run/"ledger"/("provisional.csv" if smoke else "numbers.csv")
        calls.append(name)
        if name=="run_study2":
            assert cmd[cmd.index("--counterfactual-every")+1] == ("12" if smoke else "2")
        if name=="make_tables":
            assert cmd[cmd.index("--ledger")+1] == str(ledger)
            return
        kind = name.split("_")[1]
        log = run/kind/"metrics.json"
        log.parent.mkdir(exist_ok=True)
        log.write_text("{}")
        ledger.parent.mkdir(exist_ok=True)
        with ledger.open("a",newline="") as f:
            w=csv.writer(f)
            if f.tell()==0:w.writerow(["run_stage","run_log_path"])
            w.writerow([kind,log.relative_to(tmp_path)])
    monkeypatch.setattr(pipeline,"PROJECT_ROOT",tmp_path)
    monkeypatch.setattr(pipeline,"_run_stage",stage)
    monkeypatch.setattr(sys,"argv",["pipeline"]+(["--smoke-test"] if smoke else []))
    pipeline.main()
    assert len(calls)==6 and calls[-1]=="make_tables"
    assert not (tmp_path/"ledger").exists()


def test_incomplete_minute_history_is_excluded():
    from scripts.run_study3 import _build_bar_lob_windows
    from ts.data.lob_processor import LOBWindowProcessor
    from ts.data.minute_coverage import complete_indices
    grid = pd.date_range("2023-01-01",periods=360,freq="min",tz="UTC").delete(179)
    hours = pd.date_range("2023-01-01",periods=6,freq="h",tz="UTC")
    assert complete_indices(hours,grid,154).tolist()==[False,False,False,False,False,True]
    frame = pd.DataFrame(dict(open=4.,high=5.,low=2.,close=3.,volume=1.),index=grid)
    wins,online,_=_build_bar_lob_windows(pd.DataFrame(index=hours),frame,LOBWindowProcessor())
    assert [len(w) for w in wins]==[0,0,0,0,0,10]
    assert np.all(online[:5]==0)


def test_output_root_blocks_path_traversal(monkeypatch,tmp_path):
    from ts.config import output_root
    monkeypatch.setenv("TS_RUN_ID","../ledger")
    with pytest.raises(ValueError):
        output_root(tmp_path)
