"""Read Git objects as data only. No execution of archived code or pickle."""
import csv,io,subprocess,hashlib,json,pickletools,struct
from pathlib import Path
import pandas as pd,numpy as np
H=Path(__file__).resolve().parent;P=H.parents[1];F=P.parent/'TradingSystem_final'
R=H/'results';R.mkdir(exist_ok=True)
def git(*args):return subprocess.check_output(['git','-C',str(P),*args]).decode('utf-8-sig')
def sha(b):return hashlib.sha256(b).hexdigest()
def trace():
    rows=[];paths=[]
    for c in git('log','--all','--diff-filter=AM','--format=%H','--','ledger/numbers.csv').splitlines():
        s=git('show',c+':ledger/numbers.csv')
        for v in csv.DictReader(io.StringIO(s)):
            if v['number_id'].startswith(('T6.6_','T6.7_')):
                rows.append(dict(snapshot=c[:7],**v))
    d=pd.DataFrame(rows);d.to_csv(R/'git_ledger.csv',index=False)
    t=d[d.number_id.str.contains('PROPOSED')].pivot_table(index=['snapshot','git_commit'],columns='number_id',values='value',aggfunc='first')
    print('ledger commits and distinct values',d.snapshot.nunique(),len(t.drop_duplicates()))
    for c in ['b3d2b91','afd05d9','8d098f7','891ef86']:
        for f in ['scripts/run_study3.py','src/ts/eval/backtester.py','src/ts/study3/student_model.py','src/ts/eval/walk_forward.py']:
            src=git('show',c+':'+f);paths.append([c,f,sha(src.encode()),'run_decisions' in src,'execute_student_actions' in src])
    pd.DataFrame(paths,columns=['commit','file','sha256_utf8','next_bar_call','confidence_gate']).to_csv(R/'source_trace.csv',index=False)
    for c in ['b201a16','e2bcb22','37460d0']:
        u=t.loc[c].iloc[0]
        print(c,[(k,round(float(v),6)) for k,v in u.items() if k.endswith(('CUMRET','SHARPE'))])
    trial=t.drop_duplicates().reset_index();trial.to_csv(R/'ledger_versions.csv',index=False)
def metrics(x):
    a=np.r_[1,np.cumprod(1+x)]
    return [100*(a[-1]-1),np.sqrt(8760)*x.mean()/x.std(ddof=1) if x.std()>0 else None,100*(a/np.maximum.accumulate(a)-1).min()]
def replay():
    df=pd.read_parquet(P/'data/cache/btcusdt_1h_20200801_20231231.parquet')
    h=df.loc['2021-10':'2023-12'];n=len(h);op=h.open.to_numpy();cl=h.close.to_numpy()
    def atr(frame):
        prev=frame.close.shift().fillna(frame.close)
        tr=np.maximum.reduce([frame.high-frame.low,(frame.high-prev).abs(),(frame.low-prev).abs()])
        return pd.Series(tr,index=frame.index).ewm(alpha=1/14,adjust=False).mean()
    rates=cl/np.r_[op[0],cl[:-1]]-1
    def model(w,pre):
        if pre:
            ar=atr(df).shift().loc[h.index].values;vol=df.volume.shift().loc[h.index].values
        else:
            ar=atr(h).shift().fillna(atr(h).iloc[0]).values;vol=h.volume.shift().fillna(h.volume.iloc[0]).values
        cost=np.zeros(n);gross=w*rates;capital=1e6
        for i,j in enumerate(abs(np.diff(np.r_[0,w]))):
            impact=.02 if vol[i]<=1e-8 else min(.02,.05*j*capital/op[i]/vol[i])
            cost[i]=j*(.0005+.1*ar[i]/op[i]+impact)
            capital*=max(.0001,1+gross[i]-cost[i])
        return gross,cost,np.maximum(-.9999,gross-cost)
    archives=[('b3d2b91',F/'runs/_prev_b3d2b91'),('8d098f7',F/'runs'),('891ef86',P/'runs')]
    log=[];store={};records=[]
    for key,b in archives:
        p=b/'study3/student_oos_predictions.npz';z=np.load(p,allow_pickle=False)
        meta=json.loads((b/'study3/metrics.json').read_text())
        ix=np.load(b/'study3/student_oos_hidden.npz')['timestamps_ns']
        np.testing.assert_array_equal(ix,h.index.as_unit('ns').asi8)
        for phase in [1,2]:
            r=z[f'phase{phase}_net_returns']
            m=metrics(r);saved=meta[f'proposed_phase{phase}_table_6_{5+phase}']
            for value,k in zip(m,['cum_return_pct','sharpe','mdd_pct']):
                if value is not None:np.testing.assert_allclose(value,saved[k],atol=1e-8,rtol=0)
            records.append([key,phase,sha(p.read_bytes()),meta['config_sha256'],*m])
            store[key+'_P'+str(phase)]=r
        paths={'archived':z['student_weights']}
        if 'student_action_probs' in z:
            prob=z['student_action_probs'];a=prob.argmax(axis=1);th=meta['action_confidence_threshold']
            assert meta['action_smoothing_span']==1
            np.testing.assert_array_equal(a,z['student_ungated_actions'])
            idx=np.maximum.accumulate(np.where(prob.max(axis=1)>=th,np.arange(1,n+1),0))
            np.testing.assert_array_equal((np.r_[2,a][idx]-2)*.5,paths['archived'])
            paths['same_prob_no_gate']=(a-2)*.5
        for label,v in paths.items():
            w=np.r_[0,v[:-1]]
            gross,cost,r=model(w,False)
            if label=='archived':np.testing.assert_allclose(r,z['phase2_net_returns'],atol=1e-12,rtol=0)
            _,_,pre=model(w,True)
            log.append([key,label,sum(v!=0),sum(np.diff(np.r_[0,v])!=0),abs(np.diff(np.r_[0,w])).sum(),metrics(gross)[0],cost.sum()*100,*metrics(r),metrics(pre)[0]])
            store[key+'_'+label+'_decision']=v
            store[key+'_'+label+'_net']=r
    for pre in [False,True]:
        g,c,r=model(np.ones(n),pre)
        print('hold, prehistory',pre,c[0]*1e4,metrics(r))
    df=pd.DataFrame(log,columns='run rule noncash changes turnover gross_pct sum_cost_rates_pct net_pct sharpe mdd warm_net'.split())
    print(df.round(5).to_string(index=False))
    df.to_csv(R/'gate.csv',index=False);pd.DataFrame(store,index=h.index).to_parquet(R/'legacy_recovered.parquet')
    pd.DataFrame(records,columns='run phase sha256 config cum sharpe mdd'.split()).to_csv(R/'legacy_runs.csv',index=False)
    folds=np.array_split(np.arange(n),5)
    pd.DataFrame([[k+1,h.index[x[0]],h.index[x[-1]],x[0],n-1-x[-1]] for k,x in enumerate(folds)],columns=['fold','begin','end','earlier','later_in_train']).to_csv(R/'fold_leak.csv',index=False)
def eswa():
    paths=[];base=P.parent/'ESWARegime'
    for k,p in enumerate(sorted(base.rglob('trading_results.pkl'))):
        ops=[(o.name,v) for o,v,_ in pickletools.genops(p.read_bytes())]
        i=next(j for j,(_,v) in enumerate(ops) if v=='portfolio_values')
        j=next(j for j,(_,v) in enumerate(ops) if v=='metrics')
        nav=np.array([v for a,v in ops[i:j] if a=='BINFLOAT'])
        ts=[v for a,v in ops[:i] if a=='LONG1' and v>10**14]
        dates=pd.to_datetime(ts,unit='ns' if ts[0]>10**17 else 'us')
        m=[struct.unpack('<d',v)[0] for a,v in ops[j:] if a=='SHORT_BINBYTES' and len(v)==8]
        assert len(m)==6 and len(nav) in [len(dates),len(dates)+1],(len(nav),len(ts),m)
        paths.append([str(p.relative_to(base)),sha(p.read_bytes()),dates[0],dates[-1],len(nav),100*(nav[-1]/nav[0]-1),m[0]*100,m[2]])
        pd.DataFrame(dict(timestamp=dates,nav=nav[-len(dates):])).to_csv(R/f'eswa_{k}.csv',index=False)
    t=pd.DataFrame(paths,columns='path sha256 begin end points realized_pct stored_pct stored_sharpe'.split())
    print(t.iloc[:,2:].to_string(index=False));t.to_csv(R/'eswa_summary.csv',index=False)
if __name__=='__main__':trace();replay();eswa()

