from pathlib import Path
import sys,json
D=Path(__file__).resolve().parent;R=D/'results'
sys.path.insert(0,str(D.parent/'rev11'))
from inference11 import daily,paired_daily,episodes,concentration,alpha
import numpy as np,pandas as pd
def main():
    tests=[];sources=[];windows=[];diffs=[];groups=[]
    root=R/'paper'
    net=pd.read_parquet(root/'net.parquet');held=pd.read_parquet(root/'held.parquet')
    metrics=pd.read_csv(R/'metrics.csv').query("period=='paper'")
    ev=(R/'extra.csv').exists()
    cal=pd.read_csv(R/'extra.csv').query("period=='paper'") if ev else None
    px=pd.Series(np.load(R/'paper.npz')['spot'],index=net.index)
    market=px.resample('D').last().pct_change().dropna()
    for mode in ['standard','stress']:
        def extract(df):
            x=df.filter(regex='^'+mode+'_').copy()
            x.columns=x.columns.str.replace(mode+'_','',regex=False)
            return x
        frame=extract(net);h=extract(held)
        stats=metrics[metrics.cost==mode].set_index('model')
        arms=[('main','kd_mix',['hard_mix','permuted_mix','shifted_mix'])]
        if ev:
            frame=frame.join(pd.read_parquet(root/(mode+'_extra.parquet')))
            h=h.join(pd.read_parquet(root/(mode+'_active.parquet')))
            stats=pd.concat([stats,cal[cal.cost==mode].set_index('model')])
            for tag in ['prior','transfer']:
                arms.append((tag,tag+'_kd',[tag+'_'+a for a in ['hard','permuted','shifted']]))
        for k in stats.index:
            goals=['cum_return_pct','cagr_pct','sharpe','sortino','mdd_pct']
            gaps=stats.loc[k,goals].astype(float)-stats.loc['archive',goals].astype(float)
            diffs.append(dict(cost=mode,model=k,passed=int((gaps>=-1e-9).sum()),**gaps))
        a=daily(frame['only']);base=daily(frame.archive)
        sources.append(dict(cost=mode,net=stats.loc['only','cum_return_pct'],corr=a.corr(base),**alpha(a.loc[market.index],market)))
        for tag,t,c in arms:
            contrasts=[(t,x) for x in c]
            for block in (7,30,60):
                for item in paired_daily(frame[[t]+c],contrasts,block):
                    tests.append(dict(cost=mode,family=tag,**item))
            # Use common BTC exposure windows for economic comparisons. Do not count paired funding clips as BTC bets.
            state=h.archive.values;ids=episodes(state)
            for group in np.unique(ids[ids>0]):
                m=ids==group
                groups.append(dict(cost=mode,family=tag,group=group,start=str(frame.index[m][0]),end=str(frame.index[m][-1]),
                    kd=100*np.expm1(np.log1p(frame[t][m]).sum()),hard=100*np.expm1(np.log1p(frame[c[0]][m]).sum())))
        for item in paired_daily(frame[['archive_mix','archive']],[('archive_mix','archive')],30):
            tests.append(dict(cost=mode,family='carry_increment',**item))
        for k in ['archive','kd_mix','only']+(['prior_kd','transfer_kd','transfer_archive'] if ev else []):
            for start in pd.date_range(frame.index[0],periods=21,freq='MS'):
                end=start+pd.DateOffset(months=7)
                sel=(frame.index>=start)&(frame.index<end)
                s=frame.loc[sel,k]
                info=concentration(s.values,s.index,episodes(h.loc[sel,k]),'')
                windows.append(dict(cost=mode,model=k,start=str(start.date()),net=100*np.expm1(np.log1p(s).sum()),**info))
    W=pd.DataFrame(windows);T=pd.DataFrame(tests);S=pd.DataFrame(sources);G=pd.DataFrame(diffs)
    for f,t in [('windows',W),('paired',T),('standalone',S),('gaps',G),('groups',pd.DataFrame(groups))]:t.to_csv(R/(f+'.csv'),index=False)
    main=T.query('family=="main" and block==30')
    c=main[main.cost=='standard']
    criteria=dict(maintain=bool((G.query('model=="kd_mix"').passed==5).all()),
        independent_source=bool(((S.net>0)&(S['corr'].abs()<.25)&(S.low>0)).all()),
        concentration=bool(W.query("model=='kd_mix'").diversified.all()),
        kd_superiority=bool((c.low>0).all() and (c.holm<.05).all() and (main.gap>0).all()))
    verdict=dict(criteria=criteria,passed=all(criteria.values()),future_confirmed=False,live=False)
    (R/'verdict.json').write_text(json.dumps(verdict,indent=2))
    print(S.round(5).to_string(index=False))
    print(W.groupby(['cost','model']).agg(passed=('diversified','sum'),ex90=('without_90d',lambda x:(x>1e-9).sum()),positive=('net',lambda x:(x>0).sum())).to_string())
    print(T.query('block==30 and metric=="cum_gap_pp" and (control.str.contains("hard") or control=="archive")',engine='python').round(4).to_string(index=False))
    print(verdict)
if __name__=='__main__':main()
