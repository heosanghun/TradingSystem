"""Post-hoc factorial check on the shared-cash exploration.
Use daily data for joint accounts, without treating daily alt marks as hourly observations.
"""
from cash10 import *
def paired_daily(panel,contrasts,block):
    r=panel.values;d=len(r)
    names=panel.columns
    mat=np.c_[np.log1p(r),r,r*r]
    cumul=np.vstack([np.zeros(mat.shape[1]),np.cumsum(np.vstack([mat,mat]),axis=0)])
    lengths=np.minimum(block,d-np.arange(0,d,block))
    def estimate(q):
        z,s,t=np.split(q,3,axis=-1)
        vol=np.sqrt(np.maximum((t-s*s/d)/(d-1),0.))
        return 100*np.expm1(z),np.divide(np.sqrt(365)*s/d,vol,where=vol>1e-12,out=np.full_like(vol,np.nan))
    rng=np.random.default_rng(25113+block)
    starts=rng.integers(0,d,size=(10000,len(lengths)))
    z=estimate((cumul[starts+lengths]-cumul[starts]).sum(axis=1))
    rows=[]
    for label,point,draws in zip(('cum_gap_pp','sharpe'),estimate(mat.sum(0)),z):
        for a,b in contrasts:
            i,j=names.get_indexer([a,b])
            delta=point[i]-point[j];v=draws[:,i]-draws[:,j];v=v[np.isfinite(v)]
            lo,hi=np.percentile(v,[2.5,97.5]);p=(1+(abs(v-delta)>=abs(delta)).sum())/(1+len(v))
            rows.append(dict(block=block,metric=label,treatment=a,control=b,gap=delta,low=lo,high=hi,p=p))
    floor=0
    for j,row in enumerate(sorted(rows,key=lambda a:a['p'])):
        floor=max(floor,min(1,(len(rows)-j)*row['p']))
        row.update(holm=floor)
    return rows
def main():
    check()
    b,f,p=get_data()
    c,v=inputs();signal=signals(c,p.resample('D').last())['pullback']
    obs=hourly_features(pd.concat([b[kd.COLS],f[kd.COLS]])).loc[f.index].values
    w=base(p,f);days=f.index[f.index.hour==0]
    tests=[];metrics_list=[];records=[]
    for mode,impact in [('normal',.001),('stress',.002)]:
        reference=pd.read_csv(OUT10/f'study_long_{mode}.csv',index_col=0,parse_dates=True)
        panel=reference[['btc']].copy()
        for arm in ['kd','hard','permuted','shifted','plain']:
            policy=None if arm=='plain' else load_policy(arm)
            sleeve=Sleeve(c.loc[days],v.loc[days],signal.loc[days],impact)
            s=single(f,w,sleeve,obs,policy,impact*.6,True)
            panel[arm]=daily(pd.Series(s['r'],index=f.index))
            if arm=='kd':
                np.testing.assert_allclose(panel[arm],reference.cash,atol=1e-12,rtol=0)
                for cut in [24*165,24*600,24*950]:
                    ff=f.iloc[:cut];ix=days[:cut//24]
                    limited=Sleeve(c.loc[ix],v.loc[ix],signal.loc[ix],impact)
                    sub=single(ff,w.iloc[:cut],limited,obs[:cut],policy,impact*.6,True)
                    np.testing.assert_array_equal(sub['r'][:-2],s['r'][:cut-2])
                for year,t in panel.groupby(panel.index.year):
                    records.append(dict(year=year,mode=mode,btc=compounded(t.btc),cash=compounded(t.kd)))
            details=concentration(s['r'],f.index,s['groups'],'')
            metrics_list.append(dict(model=arm,cost=mode,**daily_stats(panel[arm]),**details))
        for block in [30,7,60]:
            tests.extend([dict(**z,cost=mode) for z in paired_daily(panel,[('kd',i) for i in ['hard','permuted','shifted','plain','btc']],block)])
        panel.to_csv(OUT10/f'factorial_{mode}.csv')
    tab=pd.DataFrame(tests)
    tab.to_csv(OUT10/'factorial_tests.csv',index=False)
    pd.DataFrame(metrics_list).to_csv(OUT10/'factorial.csv',index=False)
    pd.DataFrame(records).to_csv(OUT10/'annual.csv',index=False)
    print(tab.query("block==30 and cost=='normal'").round(4).to_string(index=False))
    print(pd.DataFrame(records).round(3).to_string(index=False))
if __name__=='__main__':main()
