"""One-hour student gate, with inventory carried between consecutive observed hours."""
import numpy as np
import pandas as pd
from audit import interval
from lob_quotes import DEST


def execute(a,w,fee):
    # All prices are observed 0.01 BTC sweep prices. Normalize each contiguous block to unit equity.
    # Fees are charged on traded notional. No trading through a missing hour.
    cut = a.index
    dt = pd.Timedelta(hours=1)
    cash,units = 1.,0.
    result = []
    for j,r in enumerate(a.itertuples()):
        if j==0 or cut[j]-cut[j-1]!=dt:
            cash,units = 1.,0.
        mid = (r.buy+r.bid)/2
        equity = cash+units*mid
        target = equity*w[j]/mid
        change = target-units
        cost = change*(r.buy if change>0 else r.bid)
        cash -= cost+abs(cost)*fee/1e4
        units = target
        turn = abs(cost)
        if j+1==len(a) or cut[j+1]-cut[j]!=dt:
            turn += units*r.sell
            cash += units*r.sell*(1-fee/1e4)
            units = 0.
            after = cash
        else:
            assert np.isclose(r.sell,a.bid.iloc[j+1])
            after = cash+units*(r.sell+a.buy.iloc[j+1])/2
        assert cash>=0 and after>0
        result.append([(after/equity-1)*1e4,turn/equity])
    return pd.DataFrame(result,index=cut,columns=['net_bp','turn'])


def main():
    led = pd.read_csv(DEST/'gate_ledger.csv',parse_dates=['decision'])
    quotes = pd.read_csv(DEST/'historic_quotes.csv',parse_dates=['cut'])
    tables = []
    rows = []
    for delay,block in led.query("model=='teacher'").groupby('delay_ms'):
        a = block.set_index('decision').sort_index()
        a['bid'] = quotes[quotes.delay_ms==delay].set_index('cut').sell
        assert not a.bid.isna().any() and (a.buy>=a.bid).all()
        for fee in [0,5,10]:
            teacher = a.teacher.to_numpy()
            direct = execute(a,teacher,fee)
            for name,w in [('teacher',teacher),('quarter',np.full(len(a),.25)),('cash',np.zeros(len(a))),
                    *[('split_'+str(m),teacher*(a.split.to_numpy()>m/100)) for m in [0,2,5]]]:
                sim = execute(a,w,fee)
                contrast = sim.net_bp-direct.net_bp
                day = sim.groupby(sim.index.normalize()).net_bp.sum()
                active = pd.Series(w,index=a.index).groupby(a.index.normalize()).max()>0
                held = sim.turn.sum()
                rows.append([delay,fee,name,len(sim),int((w>0).sum()),int(active.sum()),w.mean(),held,
                             *interval(sim.net_bp),*interval(contrast),day.max(),day.min(),int((day>0).sum())])
                tables.append(sim.assign(model=name,fee_bp=fee,delay_ms=delay,w=w))
    df = pd.DataFrame(rows,columns=('delay_ms fee_bp model n hours active_days exposure turnover '
                        'mean_bp lo hi delta_teacher delta_lo delta_hi best_day_sum_bp worst_day_sum_bp positive_days').split())
    df.to_csv(DEST/'rebalance.csv',index=False)
    pd.concat(tables).to_csv(DEST/'rebalance_ledger.csv',index_label='cut')
    print(df.query("delay_ms==1000 and fee_bp==5 or model=='split_5' and delay_ms==1000").round(4).to_string(index=False))


if __name__=='__main__':
    main()

