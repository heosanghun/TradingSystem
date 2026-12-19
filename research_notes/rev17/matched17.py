"""Secondary isolated BTC intervention test, starting from a common pre-existing holding."""
from btc17 import *
def branch(u,b,i,act,mode):
    lag,rate,impact=(1,.05,.0003) if mode=='standard' else (5,.025,.0006)
    cash,lots,paired,nav=b[i];lots=int(round(lots*1e5))
    assert not paired
    path=[];avg=0.;active=True;logs=[];filled=False
    for h in range(47):
        j=i+h+1;px=u['spot'][j-1];w=u[mode+'_parent'][j-1]
        value=cash+lots*1e-5*px;weight=lots*1e-5*px/value;band=.05
        if w<=0 or lots*1e-5*px<10:active=False
        if active and act and DELAY[act]<=h<24:
            if h==DELAY[act]:
                cap=min(weight,w)*(1-SIZE[act]);band=threshold(weight,cap)
            w=min(w*(1-SIZE[act]),cap)
        if h>=24:w=0.
        before=lots
        lots,avg,cash=spot_step(j,u['tape'],w,value,px,lots,avg,cash,lag,rate,impact,logs,band)
        if active and h==DELAY[act] and lots<before:filled=True
        path.append(cash+lots*1e-5*u['spot'][j])
    return path[-1]/nav*10000-10000,filled,lots*1e-5*u['spot'][i+47]


def blocks(x,d,block=30):
    q=np.bincount(d,weights=x,minlength=d.max()+1)
    n=np.bincount(d,minlength=len(q))
    N=len(q)
    rng=np.random.default_rng(13071)
    length=np.minimum(block,N-np.arange(0,N,block))
    i=rng.integers(0,N,(10000,len(length)))
    def bs(y):
        cs=np.r_[0,np.cumsum(np.tile(y,2))]
        return (cs[i+length]-cs[i]).sum(1)
    den=bs(n);delta=bs(q)[den>0]/den[den>0]
    lo,hi=np.percentile(delta,[2.5,97.5])
    return dict(n=len(x),different=int((abs(x)>1e-8).sum()),wins=int((x>1e-8).sum()),mean_bp=x.mean(),low=lo,high=hi,
        p=(1+sum(abs(delta-x.mean())>=abs(x.mean())))/(1+len(delta)),groups=np.unique(d[abs(x)>1e-8]//block).size)
def run():
    verify17()
    rows=[];table=[]
    for name in ['paper','check','extra','proxy','nov']:
        ix,u=load_data(name)
        for mode in ['standard','stress']:
            a=simulate(ix,u,None,mode,exit_hours=last_hours(name),sleeve='base')
            arms=['kd','hard','shifted','permuted','teacher']
            ps={arm:policy15(ix,u,arm,False) for arm in arms}
            next_at=0;active=[]
            for i in range(2,len(ix)-47,3):
                if i<next_at or not a['states'][i,0]:continue
                x=np.r_[u['obs'][i],a['states'][i]]
                opts={arm:func(i,x) for arm,func in ps.items()}
                if opts['kd'].get('missing'):continue
                next_at=i+48
                row=dict(sample=name,cost=mode,time=ix[i]+pd.Timedelta(hours=1),end=ix[i+47]+pd.Timedelta(hours=1),day=i//24)
                choices={arm:z['student'] for arm,z in opts.items()}
                choices['hold']=0
                choices['screen']=choices['kd'] if opts['kd']['gain_bp']>2.*min(x[-5],x[-1])*SIZE[choices['kd']] else 0
                paths={k:branch(u,a['balances'],i,k,mode) for k in set(choices.values())}
                for arm,k in choices.items():
                    pnl,sold,res=paths[k]
                    row[arm]=pnl;row[arm+'_action']=k;row[arm+'_residual']=res
                    assert res<10,(name,i,k,res)
                active.append(row);rows.append(row)
            if not active:continue
            f=pd.DataFrame(active)
            assert (f.time.iloc[1:].values>f.end.iloc[:-1].values).all()
            for case in ['kd','screen']:
                part=[]
                for ctrl in ['hold','hard','shifted','permuted']:
                    part.append(dict(sample=name,cost=mode,arm=case,control=ctrl,**blocks((f[case]-f[ctrl]).values,f.day.values)))
                floor=0
                for k,r in enumerate(sorted(part,key=lambda x:x['p'])):
                    floor=max(floor,min(1.,r['p']*(len(part)-k)));r['holm']=floor
                table.extend(part)
    pd.DataFrame(rows).to_csv(R17/'matched.csv',index=False)
    pd.DataFrame(table).to_csv(R17/'matched_tests.csv',index=False)
    print('checks completed',len(rows))
if __name__=='__main__':run()
