"""Independent exact representation replay; not a learned-student result."""
from audit14 import *
def relay(ix,u):
    schedule=keys(ix)
    def decide(i,x):
        key=schedule[i]
        if key=='off':return dict(student=0,teacher=-1,confidence=0.,missing=True,ambiguous=False,key=key)
        v=predict(key,observed(u,i,x))
        action=int(v.argmax());gap=float(np.sort(v)[-1]-np.sort(v)[-2])
        return dict(student=action,teacher=-1,confidence=gap,missing=False,ambiguous=bool(action and gap<.05),key=key)
    return decide
def check(name):
    ix,u=load_data(name);rows=[]
    for mode in ('standard','stress'):
        a=replay(ix,u,relay(ix,u),mode,exit_hours=24 if name in ('extra','proxy','future') else 2)
        np.testing.assert_array_equal(a['net'],pd.read_parquet(R/name/(mode+'_net.parquet')).teacher.values)
        d=a['reviews']
        if not len(d):continue
        original=pd.read_csv(R/name/(mode+'_teacher_trace.csv'))
        assert (d.student==original.student).all() and (d.missing | (d.student==original.teacher)).all() and (d.status==original.status).all()
        t=d[~d.missing & (d.student>0)].copy()
        if not len(t):continue
        t['action_type']=np.where(t.student<=2,'now','wait')
        t['cost']=mode;t['sample']=name
        t['ratio']=np.nan
        for j,e in t[t.sold].iterrows():
            k=e.due
            cash,qty,_,eq=a['balances'][k]
            requested=round(qty*1e5)-math.floor(e.target*eq/u['spot'][k]*1e5)
            t.loc[j,'ratio']=e.filled_qty*1e5/requested
            assert pd.Timestamp(e.first_fill)>pd.Timestamp(e.decision)+pd.Timedelta(hours=DELAY[e.student])
        rows.append(t)
    return rows
if __name__=='__main__':
    frames=[]
    for n in ['paper','check','extra','proxy','nov']:frames.extend(check(n))
    d=pd.concat(frames,ignore_index=True)
    d.to_csv(B/'trace.csv',index=False)
    print(d.query('cost=="standard"').groupby(['sample','action_type','status']).size())
    print('minimum share',d.ratio.min())
