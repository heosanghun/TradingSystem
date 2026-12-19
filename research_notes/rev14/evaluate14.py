from models14 import *
import sys
sys.path.insert(0,str(V13.parent/'rev11'))
from inference11 import paired_daily,episodes,concentration,daily
def metric(v):
    eq=np.r_[1.,np.cumprod(1+v)]
    scale=v.mean()*np.sqrt(8760)
    sd=v.std(ddof=1);dn=np.sqrt(np.minimum(v,0).dot(np.minimum(v,0))/len(v))
    return dict(cum_return_pct=(eq[-1]-1)*100,cagr_pct=(eq[-1]**(8760/len(v))-1)*100,
                sharpe=scale/sd if sd>1e-12 else 0.,sortino=scale/dn if dn>1e-12 else 0.,
                mdd_pct=100*(eq/np.maximum.accumulate(eq)-1).min())
def funnel(t):
    if not len(t):return dict(n=0)
    d=t[t.teacher>=0]
    group=lambda a:np.where(a==0,0,np.where(a<=2,1,2))
    t0=group(d.teacher);s=group(d.student)
    ret=dict(n=len(d),correct=int((t0==s).sum()),exact=int((d.teacher==d.student).sum()),proposed=int((s>0).sum()),
             accepted=int((d.accepted>0).sum()),cancelled=int((d.status=='cancelled_exit').sum()),
             activated=int(d.activated.sum()),sent=int(d.sent.sum()),sold=int(d.sold.sum()),
             rejected=int((d.status=='relative_stop').sum()),unsure=int((d.status=='ambiguous').sum()))
    for i,name in enumerate(['hold','immediate','wait']):
        m=t0==i
        ret[name]=int(m.sum())
        ret[name+'_hits']=int((m&(s==i)).sum())
        ret[name+'_proposed']=int((s==i).sum())
        ret[name+'_fills']=int(((s==i)&d.sold).sum())
        ret[name+'_through']=int((m&(s==i)&d.sold).sum())
        ret[name+'_precision']=float((t0[s==i]==i).mean()) if (s==i).any() else None
        ret[name+'_recall']=float((s[m]==i).mean()) if m.any() else None
    return ret
def evaluate(name):
    ix,u=load_data(name)
    out=R/name;out.mkdir(exist_ok=True)
    sums=[];tests=[];traces=[];wins=[]
    for mode in ('standard','stress'):
        panel={};pnl={}
        for tag in ['parent',*ARMS,'teacher','fixed_band','no_stop']:
            arm='kd' if tag in ['fixed_band','no_stop'] else tag
            pol=None if tag=='parent' else predictor(ix,u,arm,True)
            x=replay(ix,u,pol,mode,gate=tag!='no_stop',fixed=tag=='fixed_band',exit_hours=24 if name in ('extra','proxy','future') else 2)
            v=panel[tag]=x['net']
            if tag=='parent':
                np.testing.assert_array_equal(v,u[mode+'_net'])
                btc=pd.Series(x['balances'][:,1]*u['spot']>=10,index=ix).resample('D').max()
                base=daily(pd.Series(v,index=ix))
            log=x['orders'];dec=x['reviews'];val=daily(pd.Series(v,index=ix))
            up=btc&(base>0);down=btc&(base<0)
            def capture(sel):return 100*val[sel].sum()/base[sel].sum() if sel.any() else None
            prefix=mode+'_'+tag
            if tag!='parent':
                traces.append(dict(cost=mode,arm=tag,**funnel(dec)))
                if len(dec):dec.to_csv(out/(prefix+'_trace.csv'),index=False)
            if tag in ['kd','parent','hard','fixed_band']:
                log.to_csv(out/(prefix+'_fills.csv'),index=False)
                x['requests'].to_csv(out/(prefix+'_orders.csv'),index=False)
                pd.DataFrame(np.c_[x['balances'],x['target'],x['funding']],index=ix,columns='cash btc pair nav target funding'.split()).to_parquet(out/(prefix+'_nav.parquet'))
            if name=='paper' and tag in ['kd','hard','parent']:
                for start in pd.date_range(ix[0],periods=21,freq='MS'):
                    mask=(ix>=start)&(ix<start+pd.DateOffset(months=7))
                    wins.append(dict(cost=mode,arm=tag,start=start,**concentration(v[mask],ix[mask],episodes(x['held'][mask]),'')))
            sums.append(dict(cost=mode,arm=tag,**metric(v),fees=log.fee.sum(),impact=log.slippage.sum(),cost_usdt=log.fee.sum()+log.slippage.sum(),
                funding=x['funding'].sum(),up_capture=capture(up),loss_capture=capture(down)))
        frame=pd.DataFrame(panel,index=ix)
        frame.to_parquet(out/(mode+'_net.parquet'))
        if name!='nov':
            for block in [7,30,60]:
                for family,arms in [('primary',['hard','permuted','shifted']),('secondary',['parent','unbalanced','fixed_band','no_stop'])]:
                    for row in paired_daily(frame,[('kd',k) for k in arms],block):
                        tests.append(dict(cost=mode,family=family,**row))
        print(name,mode,'replayed',flush=True)
    for k,rows in [('metrics',sums),('tests',tests),('funnel',traces),('windows',wins)]:
        if rows:pd.DataFrame(rows).to_csv(out/(k+'.csv'),index=False)
    c=pd.DataFrame(sums)
    if tests:
        s=pd.DataFrame(tests).query("family=='primary' and block==30")
        m=s.query("cost=='standard'")
        assert len(m)==6
        passed=bool((m.holm<.05).all() and (m.low>0).all() and (s.gap>0).all())
        diffs=[]
        for mode in ['standard','stress']:
            p=c[c.cost==mode].set_index('arm');cols=list(metric(frame.kd.values))
            d=(p.loc['kd',cols]-p.loc['parent',cols]).to_dict()
            diffs.append(dict(cost=mode,count=sum(z>1e-10 for z in d.values()),**d))
        (out/'verdict.json').write_text(json.dumps(dict(kd_test=passed,above_parent=all(x['count']==5 for x in diffs),gaps=diffs,live=False),indent=2))
    print(c.query("cost=='standard' and arm in ['parent','kd','hard']").iloc[:,:7].round(4).to_string(index=False),flush=True)
if __name__=='__main__':
    verify()
    for n in sys.argv[1:] or ['paper','check','extra','proxy','nov']:evaluate(n)
