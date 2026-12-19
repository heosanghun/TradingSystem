from model15 import *
from cash15 import simulate
def study(name,inputs=None):
    ix,u=inputs if inputs is not None else load_data(name)
    out=OUT/name;out.mkdir(exist_ok=True)
    summary=[];test=[];audit=[];windows=[];pairs=[]
    for mode in ['standard','stress']:
        panel={}
        for label in ['parent','early','kd','hard','shifted','permuted','teacher','kd_base','none','only','cycle']:
            arm='kd' if label=='kd_base' else label
            sleeve=dict(parent='base',kd_base='base',none='none',cycle='cycle',only='only').get(label,'early')
            pol=policy15(ix,u,arm,label=='kd') if arm in ['kd','hard','permuted','shifted','teacher'] else None
            print(name,mode,label,flush=True)
            try:a=simulate(ix,u,pol,mode,sleeve=sleeve,exit_hours=last_hours(name))
            except AssertionError as ex:
                import traceback
                if 'assert pair==0' not in traceback.extract_tb(ex.__traceback__)[-1].line:raise
                summary.append(dict(cost=mode,arm=label,status='liquidation_failed'));continue
            x=panel[label]=a['net'];b=a['balances'];q=a['reviews']
            if label=='parent':
                np.testing.assert_array_equal(x,u[mode+'_net'])
                base=daily(pd.Series(x,index=ix))
                btc=pd.Series(b[:,1]*u['spot']>=10,index=ix).resample('D').max()
            val=daily(pd.Series(x,index=ix))
            def capture(mask):return 100*val[mask].sum()/base[mask].sum() if mask.any() else None
            summary.append(dict(cost=mode,arm=label,status='ok',**report(a),up=capture(btc&(base>0)),down=capture(btc&(base<0)),
                               hedge_hours=(b[:,2]>0).sum(),direction_hours=(b[:,1]*u['spot']>=10).sum()))
            prefix=mode+'_'+label
            if len(q):q.to_csv(out/(prefix+'_trace.csv'),index=False)
            if label=='kd':audit.append(dict(cost=mode,**funnel(q)))
            if label in ['kd','parent','hard','early','cycle','only']:
                a['orders'].to_csv(out/(prefix+'_fills.csv'),index=False)
                a['requests'].to_csv(out/(prefix+'_orders.csv'),index=False)
                pd.DataFrame(np.c_[b,a['target'],a['funding']],index=ix,columns='cash btc pair nav target funding'.split()).to_parquet(out/(prefix+'_nav.parquet'))
            if name in ['paper','future','extra','check']:
                for start in pd.date_range(ix[0],ix[-1],freq='MS'):
                    end=start+pd.DateOffset(months=7)
                    if end>ix[-1]+pd.Timedelta(hours=1):break
                    m=(ix>=start)&(ix<end)
                    windows.append(dict(cost=mode,arm=label,start=start,**concentration(x[m],ix[m],episodes(a['held'][m]),'')))
        frame=pd.DataFrame(panel,index=ix)
        frame.to_parquet(out/(mode+'_net.parquet'))
        for treat,controls in [('kd',['hard','permuted','shifted']),('kd',['parent','early']),('early',['parent']),('only',['none'])]:
            if not set([treat]+controls)<=set(frame):continue
            for block in [7,30,60]:
                for t in paired_daily(frame[[treat,*controls]],[(treat,c) for c in controls],block):
                    test.append(dict(cost=mode,**t))
        if 'kd' in panel:
            for year,g in frame.groupby(frame.index.year):
                for col in g:pairs.append(dict(cost=mode,year=year,arm=col,**metric(g[col].values)))
    for file,z in zip(['summary','tests','funnel','windows','years'],[summary,test,audit,windows,pairs]):
        if z:pd.DataFrame(z).to_csv(out/(file+'.csv'),index=False)
    print('DONE',name,flush=True)
if __name__=='__main__':
    check()
    for name in sys.argv[1:] or ['paper','check','extra','proxy','nov']:
        assert name in ['paper','check','extra','proxy','nov']
        study(name)
