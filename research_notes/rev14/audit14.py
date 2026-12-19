"""Audit on a common shadow path. Compact representation is exact compilation, NOT a learned student."""
from compress14 import small
from evaluate14 import *
B=R/'compiled';B.mkdir(exist_ok=True)
def compile_teacher(key):
    source=read_model(key)
    # Flatten trees in their original order. Keep float64 thresholds and leaf outputs.
    pack={};orig=0
    for h in ['mean','delay']:
        all_t=source[h];n=sum(map(len,all_t));orig+=sum(v.nbytes for v in all_t)
        assert n<2**31
        offset=0;roots=[];cols=[];bounds=[];left=[];right=[];leaves=[]
        for a in all_t:
            roots.append(offset)
            for f,v,l,r,p,q in a:
                cols.append(f);bounds.append(v if f>=0 else 0.)
                if f<0:
                    left.append(len(leaves));right.append(-1);leaves.append([p,q])
                else:
                    left.append(int(l)+offset);right.append(int(r)+offset)
            offset+=len(a)
        for k,x,dt in [('root',roots,'i4'),('col',cols,'i1'),('v',bounds,'f8'),('l',left,'i4'),('r',right,'i4'),('y',leaves,'f8')]:
            pack[h+k]=np.array(x,dtype=dt)
    np.savez_compressed(B/(key+'.npz'),**pack)
    return orig,sum(a.nbytes for a in pack.values())
@lru_cache(None)
def packed(key):
    with np.load(B/(key+'.npz')) as z:return dict(z)
def predict(key,x):
    z=packed(key)
    x=x.astype('float32');ans=[]
    for h in ['mean','delay']:
        roots,f,v,l,r,y=[z[h+k] for k in ['root','col','v','l','r','y']]
        values=np.zeros(2)
        for j in roots:
            while f[j]>=0:j=l[j] if float(x[f[j]])<=v[j] else r[j]
            values+=y[l[j]]
        ans.append(values/len(roots))
    return soft(reconstruct(ans[0][None,:],ans[1][None,:]))[0]
def audit():
    verify()
    for f,h in json.loads((D/'lock.json').read_text()).items():assert sha(D/f)==h,f
    f=pd.read_csv(R/'folds.csv').dropna()
    assert (pd.to_datetime(f.last_outcome,utc=True)<pd.to_datetime(f.cut,utc=True)).all()
    sizes=[(key,*compile_teacher(key)) for key in f.key.unique()]
    pd.DataFrame(sizes,columns=['key','orig','packed']).to_csv(B/'memory.csv',index=False)
    print('raw bytes',np.array([s[1:] for s in sizes]).sum(0),flush=True)
    checks=[];common=[];execs=[]
    for name in ['paper','check','extra','proxy','nov']:
        ix,u=load_data(name);k=keys(ix);eh=24 if name in ('extra','proxy') else 2
        for mode in ['standard','stress']:
            v=replay(ix,u,None,mode,exit_hours=eh)
            np.testing.assert_array_equal(v['net'],u[mode+'_net'])
            # Observe all student variants on identical reference review states.
            other=small(ix,u,'compact',False)
            def sample(i,x):
                if k[i]!='off':
                    a=observed(u,i,x);model=read_model(k[i]);p=teacher(model,a);q=predict(k[i],a)
                    np.testing.assert_array_equal(p,q)
                    common.append([name,mode,ix[i],int(p.argmax()),int(q.argmax()),*[int(student(model,a,b).argmax()) for b in ['kd','unbalanced']],other(i,x)['student']])
                return dict(student=0,teacher=0,missing=False,ambiguous=False)
            replay(ix,u,sample,mode,exit_hours=eh)
            a=replay(ix,u,predictor(ix,u,'kd',False),mode,exit_hours=eh)
            np.testing.assert_array_equal(a['net'],pd.read_parquet(R/name/(mode+'_net.parquet')).kd)
            assert np.allclose(a['balances'][:,-1],1e6*np.cumprod(1+a['net']),atol=1e-5,rtol=0)
            orders=a['requests'];fills=a['orders'].query("leg=='btc'")
            if len(fills):
                merged=fills.merge(orders,on=['hour','minute','side'],how='left',validate='one_to_one')
                assert merged.submitted_at.notna().all() and (merged.submitted_at<merged.settled_at).all()
                np.testing.assert_array_equal(merged.requested_x,merged.requested_y)
            for row in a['reviews'].itertuples():
                if not row.activated:continue
                target=row.target;before=row.before
                j=row.due+1;price=u['spot'][j-1];cash,qty,_,nav=a['balances'][j-1]
                want=round(qty*1e5)-math.floor(target*nav/price*1e5)
                assert abs(a['target'][j-1]-target)<1e-10
                if row.sold:assert pd.Timestamp(row.first_fill)>pd.Timestamp(row.decision)+pd.Timedelta(hours=DELAY[row.accepted])
                execs.append([name,mode,row.i,row.accepted,row.sent,row.sold,before-target,row.band,want*1e-5,row.filled_qty,row.filled_qty/max(want*1e-5,1e-12)])
            for cut in (len(ix)//3,len(ix)//2,len(ix)-100):
                short={a:b[:cut] for a,b in u.items()}
                b=replay(ix[:cut],short,predictor(ix[:cut],short,'kd',False),mode,terminal=False,exit_hours=eh)
                for field in ('net','target','balances'):np.testing.assert_array_equal(a[field][:cut],b[field])
                checks.append([name,mode,cut])
            if len(orders):
                i,j=orders.iloc[0][['hour','minute']].astype(int)
                changed=dict(u);changed['tape']=u['tape'].copy();changed['tape'][i,j,1]*=1.00001
                b=replay(ix,changed,predictor(ix,changed,'kd',False),mode,exit_hours=eh)
                assert b['requests'].iloc[0].requested==orders.iloc[0].requested
        print('passed',name,flush=True)
    pd.DataFrame(execs,columns='sample cost i action sent sold gap band wanted filled share'.split()).to_csv(R/'execution.csv',index=False)
    pd.DataFrame(common,columns='sample cost hour teacher compiled kd unbalanced compact'.split()).to_csv(R/'common.csv',index=False)
    (R/'cuts.json').write_text(json.dumps(checks))
if __name__=='__main__':audit()
