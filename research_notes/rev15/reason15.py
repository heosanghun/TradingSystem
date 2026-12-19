"""Diagnostic use of historical dates only. No study models import this module."""
from common15 import *
def cause():
    check()
    ix,u=load_data('paper')
    rows=[];history=[];costs=[];counter=[]
    event=(ix>=pd.Timestamp('2022-03-01',tz='UTC'))&(ix<pd.Timestamp('2022-03-07',tz='UTC'))
    def run(pol,gate=True):
        try:return replay(ix,u,pol,mode,gate=gate),False
        except AssertionError as ex:
            import traceback
            line=traceback.extract_tb(ex.__traceback__)[-1].line
            if 'assert pair==0' not in line:raise
            copy=u.copy(); copy[mode+'_parent']=u[mode+'_parent'].copy();copy[mode+'_parent'][-3:]=0
            return replay(ix,copy,pol,mode,gate=gate),True
    for mode in ['standard','stress']:
        stored=pd.read_parquet(R/'paper'/(mode+'_net.parquet'))
        orig=predictor(ix,u,'shifted')
        prior=replay(ix,u,None,mode)
        np.testing.assert_array_equal(prior['net'],stored.parent)
        for tag in ['parent','kd','shifted','skip_march','only_march','first_trim_only','suppress_repeat','off_stop']:
            def decide(i,x):
                a=orig(i,x)
                if (tag=='skip_march' and event[i]) or (tag=='only_march' and not event[i]) or (tag=='first_trim_only' and event[i] and ix[i].day>1) or (tag=='suppress_repeat' and x[-5]<.9*x[-1]):
                    a['student']=0
                return a
            policy=None if tag=='parent' else predictor(ix,u,'kd') if tag=='kd' else decide
            print(mode,tag,flush=True)
            a,extended=run(policy,gate=tag!='off_stop')
            if tag in stored:np.testing.assert_array_equal(a['net'],stored[tag].values)
            d=report(a);nav=a['balances'][:,-1]
            draw=nav/np.maximum.accumulate(nav)-1
            rows.append(dict(cost=mode,arm=tag,extended=extended,**d,net_usdt=nav[-1]-1e6,low_hour=ix[draw.argmin()],march_pct=100*np.expm1(np.log1p(a['net'][event]).sum())))
            if tag in ['shifted','kd']:
                s=a['reviews'].query('sold==True').copy()
                s['arm']=tag;s['cost']=mode;history.append(s)
                if tag=='shifted':
                    a['orders'].to_csv(OUT/f'{mode}_shift_orders.csv',index=False)
                    for pos in s.itertuples():
                        j=pos.i
                        def remove(i,x):
                            t=orig(i,x)
                            if i==j:t['student']=0
                            return t
                        print(j,flush=True)
                        z,ext=run(remove)
                        counter.append(dict(cost=mode,extended=ext,excluded=pos.decision,**report(z)))
            if tag=='shifted':
                data=pd.DataFrame({'relative_log_points':100*(np.log1p(a['net'])-np.log1p(prior['net'])),'dollar_delta':np.diff(np.r_[0,nav-prior['balances'][:,-1]])},index=ix)
                m=data.resample('MS').sum();m['cost']=mode;costs.append(m.reset_index())
                assert abs(m.dollar_delta.sum()-(nav[-1]-prior['balances'][-1,-1]))<1e-6
    df=pd.DataFrame(rows)
    for name,t in [('ablation',df),('actions',pd.concat(history)),('monthly_gap',pd.concat(costs)),('leave_one',pd.DataFrame(counter))]:
        t.to_csv(OUT/(name+'.csv'),index=False)
    print(df.query('cost=="standard"').round(4).to_string(index=False),flush=True)
    r0=stored # last mode
    tests=[]
    for mode in ['standard','stress']:
        p=pd.read_parquet(R/'paper'/(mode+'_net.parquet'))
        for b in [7,30,60]:
            for t in paired_daily(p[['shifted','parent','kd']],[('shifted','parent'),('shifted','kd')],b):
                tests.append(dict(cost=mode,**t))
    pd.DataFrame(tests).to_csv(OUT/'shift_tests.csv',index=False)
if __name__=='__main__':cause()
