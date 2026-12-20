"""Observation-only tracker: monthly discriminating-event counts for the Rev20 forward run.

Reads completed forward outputs (forward/<end>/net.parquet) and the historical results.
Writes only its own files (blocks_tracker.csv, blocks_monthly.csv, blocks_tracker.jsonl).
It changes no frozen file and no pipeline state, and it is NOT part of the pre-registered
decision rule in protocol.json: the counts are diagnostic, to see each month whether the
forward period is producing events that can distinguish the arms at all.

The active-block definition mirrors stats20.analyze exactly: daily log-return gaps between
<mode>_kd and each control arm, grouped into 30-day blocks anchored at the panel start;
a block is active when its summed gap is nonzero (>1e-10).
"""
from pathlib import Path
import datetime as dt
import json
import sys

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
cfg = json.loads((H / 'protocol.json').read_text(encoding='utf-8-sig'))
EPS = 1e-10


def gaps(net):
    d = np.log1p(net).resample('D').sum()
    n = len(d)
    rows, monthly = [], []
    for mode in cfg['modes']:
        a = mode + '_kd'
        for ctrl in cfg['arms'][1:]:
            dif = d[a] - d[mode + '_' + ctrl]
            blocks = dif.groupby(np.arange(n) // 30).sum()
            nz = dif.abs() > EPS
            rows.append([mode, ctrl, n, int(nz.sum()),
                         int((blocks.abs() > EPS).sum()), len(blocks)])
            idx = dif.index.tz_localize(None) if dif.index.tz is not None else dif.index
            per_month = nz.groupby(idx.to_period('M'))
            counts, sizes = per_month.sum(), per_month.count()
            for mth in counts.index:
                monthly.append([str(mth), mode, ctrl, int(counts[mth]), int(sizes[mth])])
    cum = pd.DataFrame(rows, columns='mode control days nonzero_days active_blocks_30d total_blocks_30d'.split())
    mon = pd.DataFrame(monthly, columns='month mode control nonzero_days days_in_month'.split())
    return cum, mon


def main():
    forward = sorted((H / 'forward').glob('20??-??-??')) if (H / 'forward').exists() else []
    st = dict(time=dt.datetime.now(dt.timezone.utc).isoformat(),
              observer='track_blocks20', months=len(forward))
    if forward:
        latest = forward[-1]
        cum, mon = gaps(pd.read_parquet(latest / 'net.parquet'))
        cum.to_csv(H / 'blocks_tracker.csv', index=False)
        mon.to_csv(H / 'blocks_monthly.csv', index=False)
        k = cum[(cum['mode'] == 'standard') & (cum['control'] == 'direct')].iloc[0]
        st.update(through_exclusive=latest.name, days=int(k.days),
                  kd_vs_direct_nonzero_days=int(k.nonzero_days),
                  kd_vs_direct_active_blocks=int(k.active_blocks_30d),
                  min_active_blocks=int(cum.active_blocks_30d.min()),
                  blocks_needed_to_confirm=10)
    else:
        st['state'] = 'NO_FORWARD_OUTPUT_YET'
    with (H / 'blocks_tracker.jsonl').open('a', encoding='utf8') as f:
        f.write(json.dumps(st) + '\n')
    print(json.dumps(st))


def selftest():
    """Recompute active blocks on the sealed historical 'paper' sample and require an
    exact match with the active_blocks column stats20 wrote to results/tests.csv."""
    cum, _ = gaps(pd.read_parquet(H / 'results/paper/net.parquet'))
    t = pd.read_csv(H / 'results/tests.csv')
    t = t[(t['sample'] == 'paper') & (t.days == 30)]
    merged = t.merge(cum, on=['mode', 'control'])
    assert len(merged) == 12, f'expected 12 contrasts, got {len(merged)}'
    if not (merged.active_blocks == merged.active_blocks_30d).all():
        print(merged[['mode', 'control', 'active_blocks', 'active_blocks_30d']])
        print('selftest FAIL')
        sys.exit(1)
    print('selftest PASS: 12/12 contrasts match results/tests.csv')


if __name__ == '__main__':
    if sys.argv[1:] == ['selftest']:
        selftest()
    else:
        main()
