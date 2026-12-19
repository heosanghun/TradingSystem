import pandas as pd,numpy as np,math,json
from pathlib import Path
D=Path(__file__).resolve().parent
R=D/'results'

def paired_daily(panel,contrasts,block):
    r=panel.values;d=len(r)
    names=panel.columns
    mat=np.c_[np.log1p(r),r,r*r]
    mat=mat.reshape(d//24,24,-1).sum(1)
    nd=len(mat)
    cumul=np.vstack([np.zeros(mat.shape[1]),np.cumsum(np.vstack([mat,mat]),axis=0)])
    lengths=np.minimum(block,nd-np.arange(0,nd,block))
    def estimate(q):
        z,s,t=np.split(q,3,axis=-1)
        vol=np.sqrt(np.maximum((t-s*s/d)/(d-1),0.))
        return 100*np.expm1(z),np.divide(np.sqrt(8760)*s/d,vol,where=vol>1e-12,out=np.full_like(vol,np.nan))
    rng=np.random.default_rng(25113+block)
    starts=rng.integers(0,nd,size=(10000,len(lengths)))
    z=estimate((cumul[starts+lengths]-cumul[starts]).sum(axis=1))
    rows=[]
    for label,point,draws in zip(('cum_gap_pp','sharpe'),estimate(mat.sum(0)),z):
        for a,b in contrasts:
            i,j=names.get_indexer([a,b])
            delta=point[i]-point[j];v=draws[:,i]-draws[:,j];v=v[np.isfinite(v)]
            lo,hi=np.percentile(v,[2.5,97.5]) if len(v)>=9500 else (np.nan,np.nan);p=(1+(abs(v-delta)>=abs(delta)).sum())/(1+len(v)) if len(v)>=9500 else 1.
            rows.append(dict(block=block,metric=label,treatment=a,control=b,gap=delta,low=lo,high=hi,p=p))
    floor=0
    for j,row in enumerate(sorted(rows,key=lambda a:a['p'])):
        floor=max(floor,min(1,(len(rows)-j)*row['p']))
        row.update(holm=floor)
    return rows

def alpha(y,x):
    # Bootstrap both alpha and beta. Daily arithmetic alpha annualized in percentage points.
    def estimate(x,y):
        m=x.mean(axis=-1);n=y.mean(axis=-1)
        b=((x*y).mean(axis=-1)-m*n)/((x*x).mean(axis=-1)-m*m)
        return (n-m*b)*36500,b
    x=x.to_numpy();y=y.to_numpy();n=len(x);rng=np.random.default_rng(8211)
    a,b=estimate(x,y);series=[]
    for _ in range(50):
        ix=(rng.integers(0,n,(200,math.ceil(n/30),1))+np.arange(30))%n
        ix=ix.reshape(200,-1)[:,:n]
        series.extend(estimate(x[ix],y[ix])[0])
    lo,hi=np.quantile(series,[.025,.975])
    return dict(beta=b,annual_alpha=a,low=lo,high=hi)

def concentration(r,index,group,tag):
    # group 0 means no exposure. Mark all residual dust below venue minimum at market.
    log=np.log1p(r);cs=np.r_[0.,np.cumsum(log)]
    gain=cs[2160:]-cs[:-2160];i=int(gain.argmax())
    ids=np.asarray(group,int)
    rows=[]
    for n in np.unique(ids):
        if n<=0:continue
        loc=np.flatnonzero(ids==n)
        rows.append([loc[0],loc[-1],log[loc].sum()])
    clusters=[]
    for start,end,g in rows:
        if clusters and start-clusters[-1][1]-1<=168:
            clusters[-1][1]=end;clusters[-1][2]+=g
        else:clusters.append([start,end,g])
    pos=np.maximum([a[2] for a in clusters],0.)
    share=pos/pos.sum() if pos.sum() else np.zeros(len(pos))
    effective=1/(share@share) if share.sum() else 0.
    without=lambda z:100*np.expm1(cs[-1]-z)
    info=dict(episodes=len(rows),clusters=len(clusters),winning_clusters=int((pos>0).sum()),effective_winners=effective,
        top_share_pct=100*share.max(initial=0),without_entry=without(max([a[2] for a in rows]+[0.])),
        without_cluster=without(pos.max(initial=0)),without_90d=without(gain[i]),
        start90=str(index[i]),end90=str(index[i+2159]))
    info['diversified']=bool(effective>=4 and info['top_share_pct']<=40 and min(info['without_cluster'],info['without_90d'])>0)
    if tag:
        pd.DataFrame([dict(start=index[a],end=index[b],gain_pct=100*np.expm1(c),positive_share_pct=100*h) for (a,b,c),h in zip(clusters,share)]).to_csv(R/(tag+'_clusters.csv'),index=False)
    return info
def episodes(exposed):
    active=np.asarray(exposed,bool)
    prev=np.r_[False,active[:-1]]
    return np.cumsum(active&~prev)*(active|prev)


def daily(x):
    return np.expm1(np.log1p(x).resample('D').sum())
def tail(x):
    z=np.log1p(np.asarray(x,float));n=len(z)
    blocks=np.add.reduceat(z,np.arange(0,n,30))
    pos=blocks.clip(min=0)
    cs=np.r_[0.,z.cumsum()]
    k=int((cs[90:]-cs[:-90]).argmax())
    return dict(top30_share=100*pos.max()/pos.sum() if pos.sum()>0 else 100,
          effective30=pos.sum()**2/(pos@pos) if pos.sum()>0 else 0,
          no30=100*np.expm1(z.sum()-blocks.max()),no90=100*np.expm1(z.sum()-(cs[k+90]-cs[k])),
          best90_start=str(x.index[k]))


def stats(key,tests,wins,sources):
    path=R/key
    frame=pd.read_parquet(path/'frame.parquet')
    ret=pd.read_parquet(path/'net.parquet')
    held=pd.read_parquet(path/'held.parquet')
    ix=ret.index
    assert len(ix)==(19728 if key=='paper' else 5112)
    market=frame.close.resample('D').last().pct_change()
    market.iloc[0]=market.iloc[0] if pd.notna(market.iloc[0]) else 0
    for mode in ('standard','stress'):
        x=ret.filter(like=mode+'_').rename(columns=lambda z:z[len(mode)+1:])
        for group,comparisons in [('primary',[('kd_mix',n+'_mix') for n in ('hard','permuted','shifted')]),
            ('btc',[('kd',n) for n in ('hard','permuted','shifted')]),
            ('increment',[('kd_mix','kd'),('kd_mix','plain_mix'),('archive_mix','archive')])]:
            for b in [30,7,60]:
                tests.extend(dict(period=key,cost=mode,family=group,**z) for z in paired_daily(x,comparisons,b))
        y=daily(x.only_mix)
        sources.append(dict(period=key,cost=mode,gain=100*np.expm1(np.log1p(y).sum()),correlation=y.corr(daily(x.kd)),
            **alpha(y.iloc[1:],market.iloc[1:]),**tail(y)))
        for label in ['kd','kd_mix','archive','archive_mix','only_mix','hard_mix']:
            curve=x[label]
            flag=held[mode+'_'+label]
            starts=pd.date_range(ix[0],periods=21 if key=='paper' else 1,freq='MS')
            for t in starts:
                end=t+pd.DateOffset(months=7)
                mask=(ix>=t)&(ix<end)
                s=curve[mask]
                assert len(s)==int((end-t)/pd.Timedelta(hours=1))
                rr=concentration(s.values,s.index,episodes(flag[mask]),'')
                wins.append(dict(period=key,cost=mode,strategy=label,start=str(t.date()),end_exclusive=str(end.date()),
                    gain=100*np.expm1(np.log1p(s).sum()),**rr,**tail(daily(s))))
def main():
    t=[];w=[];a=[]
    for period in ('paper','check'):stats(period,t,w,a)
    tests=pd.DataFrame(t);windows=pd.DataFrame(w);sources=pd.DataFrame(a)
    tests.to_csv(R/'paired.csv',index=False)
    windows.to_csv(R/'windows.csv',index=False)
    sources.to_csv(R/'independence.csv',index=False)
    p=pd.read_csv(R/'paper/metrics.csv')
    goals=json.loads((D/'protocol.json').read_text())['goals']
    out=[]
    for _,row in p.iterrows():
        out.append(dict(model=row.arm,mix=row.mix,cost=row['mode'],count=sum(row[k]>val for k,val in goals.items()),**{k:row[k]-val for k,val in goals.items()}))
    g=pd.DataFrame(out)
    g.to_csv(R/'phase1_gap.csv',index=False)
    main=g[g.mix & (g.model=='kd') & g.cost.isin(['standard','stress'])]
    normal=tests.query("period=='paper' and family=='primary' and block==30 and cost=='standard'")
    stress=tests.query("period=='paper' and family=='primary' and block==30 and cost=='stress'")
    assert len(main)==2 and len(normal)==len(stress)==6
    win=windows.query('strategy=="kd_mix"')
    assert len(win)==44
    verdict=dict(all_five=bool((main['count']==5).all()),economic=bool((normal.holm<.05).all() and (normal.low>0).all() and (stress.gap>0).all()),
        independence=bool((sources.gain>0).all() and (sources.correlation.abs()<.25).all() and (sources.low>0).all()),
        concentration=bool(win.diversified.all()))
    (R/'verdict.json').write_text(json.dumps(dict(criteria=verdict,passed=all(verdict.values()),new_holdout=False,live=False),indent=2))
    print(verdict)
    print(normal.round(5).to_string(index=False));print(sources.round(3).to_string(index=False))
    print(windows.query("period=='paper' and cost=='standard'").groupby('strategy')[['diversified','effective_winners','top_share_pct','without_90d']].agg(['sum','median']).round(2).to_string())
if __name__=='__main__':main()
