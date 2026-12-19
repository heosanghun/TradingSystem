"""Reconcile independent outputs, check end-to-end timing and stress delayed entry."""
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from local_archives import OUT, ROOT, RAW


def read(name):
    return pd.read_csv(OUT/(name+'.csv'))


def main():
    files = read('parquet')
    days = read('days')
    w = read('windows')
    months = read('months')
    hist = read('hours')
    assert set(files.file)=={p.name for p in RAW.glob('*.parquet')}
    assert set(months.loc[months.status=='verified','month'])=={p.stem[-7:] for p in RAW.glob('*.zip')}
    assert hist.trades.sum()==months.trades.sum() and hist[['missing_ids','boundary_gap']].eq(0).all().all()
    assert files[files.kind=='trades'].rows.sum()==days.trades.sum()
    assert days.windows.sum()==len(w) and w.cut_ms.is_unique and (w.cut_ms>w.last_ms).all()
    assert w[w.split=='train'].cut_ms.max()<w[w.split=='val'].cut_ms.min()<w[w.split=='test'].cut_ms.min()
    prev = ROOT/'results/free_market'
    if (prev/'hf_files.csv').exists():
        same = files.merge(pd.read_csv(prev/'hf_files.csv'),on=['day','kind','sha256','rows'])
        assert len(same)==len(files)
        cross = w.merge(pd.read_csv(prev/'hf_top10_6min.csv'),on='cut_ms')
        assert (cross.bid==cross.bid_px1).all() and (cross.ask==cross.ask_px1).all()
        assert (cross.uid==cross.last_update_id).all() and (cross.last_ms==cross.last_received_ms).all()
        print('Identical files and common cuts:',len(same),len(cross))
    p = pd.read_csv(OUT/'predictions.csv.gz')
    assert not p.duplicated(['cut_ms','h']).any()
    for s in read('classification').itertuples():
        a = p[p.h==s.h]
        if s.sample=='grid':
            a = a[a.cut_ms%(max(60,s.h)*1000)==0]
        prob = a[[s.model+'_'+str(i) for i in range(3)]].to_numpy()
        assert len(a)==s.n and np.allclose(prob.sum(1),1)
        assert np.isclose((prob.argmax(1)==a.label).mean(),s.accuracy)
    for s in read('regression').itertuples():
        a = p[p.h==s.h]
        assert np.isclose((a[s.model]-a.actual_bp).abs().mean(),s.mae_bp)
    for s in read('costs').itertuples():
        a = p[(p.h==s.h)&(p.cut_ms%(1000*max(60,s.h))==0)]
        if s.model in ['always','cash']:
            signal = np.full(len(a),s.model=='always')
        elif s.model in ['cnn1','cnn2','joint_logit']:
            signal = a[[s.model+'_'+str(i) for i in range(3)]].to_numpy().argmax(1)==2
        else:
            signal = a[s.model].to_numpy()>s.fee_bp*2
        assert signal.sum()==s.trades and len(a)==s.eligible
        after = (10000+a.actual_bp[signal])*(1-s.fee_bp/1e4)**2-10000
        assert np.isclose(after.sum()/len(a),s.net_per_slot_bp)
    stress = []
    clocks = []
    for d in sorted(p.day.unique()):
        fp = files[(files.day==d)&(files.kind=='trades')].file.item()
        t,e,i,b = [c.to_numpy() for c in pq.read_table(RAW/fp,columns=['timestamp_ms','exchange_ts','trade_id','price']).columns]
        clocks.append([d,*np.percentile(t-e,[1,50,95,99]),(t<e).sum()])
        for h in sorted(p.h.unique()):
            a = p[(p.day==d)&(p.h==h)&(p.cut_ms%(1000*max(h,60))==0)]
            ts = a.cut_ms.to_numpy()
            prob = a[['joint_logit_'+str(j) for j in range(3)]].to_numpy()
            for delay in [100,1000,3000,5000]:
                start = ts+delay
                end = start+h*1000
                u,v = [np.minimum(t.searchsorted(s),len(t)-1) for s in [start,end]]
                ret = (b[v]/b[u]-1)*1e4
                if delay==1000:
                    assert np.allclose(ret,a.actual_bp)
                # Strict sensitivity: distinct trades, no missing IDs and exchange time after decision.
                valid = ((t[u]>=start)&(t[v]>=end)&(t[u]<=start+5000)&(t[v]<=end+5000)&
                         (i[v]-i[u]==v-u)&(v>u)&(e[u]>=ts)&(e[v]>=ts+h*1000))
                pred = prob.argmax(1)
                buy = (pred==2)&valid
                y = np.where(ret>(5 if h==3600 else 0),2,np.where(ret<(-5 if h==3600 else 0),0,1))
                stress.append([d,h,delay,len(ts),valid.sum(),(pred[valid]==y[valid]).sum(),buy.sum(),
                               ret[buy].sum(),((10000+ret[buy])*.9995**2-10000).sum()])
    clock = pd.DataFrame(clocks,columns='day p01_ms median_ms p95_ms p99_ms negative'.split())
    clock.to_csv(OUT/'clocks.csv',index=False)
    print(clock)
    stress = pd.DataFrame(stress,columns='day h delay_ms available n hits trades gross_sum net_sum'.split())
    stress.to_csv(OUT/'delay_days.csv',index=False)
    v = stress.drop(columns='day').groupby(['h','delay_ms']).sum()
    v['accuracy'] = v.hits/v.n
    v['gross_bp'] = v.gross_sum/v.trades
    v['net_bp'] = v.net_sum/v.trades
    v.to_csv(OUT/'delay.csv')
    print(v[['n','trades','accuracy','gross_bp','net_bp']].round(4))
    print('PASS: inventory, chronology, reference, classification, MAE, costs, delayed labels')


if __name__=='__main__':
    main()

