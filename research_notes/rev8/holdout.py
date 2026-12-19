"""Local, end-of-period replay only. Never sends an order or downloads a file."""
from hybrid import goal
from common8 import *
import argparse
def frozen():
    manifest=json.loads((HERE/'freeze.json').read_text())
    for rel,digest in manifest['files'].items():
        require(sha(HERE/rel)==digest,'file changed '+rel)
    check7()
    return manifest
def scores(x,idx):
    import torch
    from ts.study3.student_model import Student1DCNN
    torch.set_num_threads(2)
    weights=json.loads((RES/'inference.json').read_text())['weights']
    require(x.shape==(len(idx),6,100) and np.isfinite(x).all(),'bad window')
    out=pd.DataFrame(index=idx)
    for k in [0,2,3,4]:
        for j in range(3):
            name=f'S{k}_s{j}_f9'
            path=RUN/f'study3/{name}.npz'
            require(weights[name]==[sha(path.with_suffix(ext)) for ext in ['.pt','.npz','.json']],'checkpoint changed')
            net=Student1DCNN(input_dim=6,llm_dim=128)
            net.load_state_dict(torch.load(path.with_suffix('.pt'),map_location='cpu',weights_only=True))
            net.eval()
            with np.load(path) as z:
                data=((x-z['mean'][0])/z['std'][0]).astype('float32')
            with torch.inference_mode():
                out[f'S{k}_s{j}']=np.concatenate([net.act_online(b)[1].numpy() for b in torch.from_numpy(data).split(256)])@A
    require(np.isfinite(out.values).all() and np.abs(out.values).max()<=1.00001,'bad output')
    return out

def evaluate(history,x,tape,frame):
    idx=frame.index
    require(history.index.is_unique and history.index.is_monotonic_increasing and
       history.index[-1]==idx[0]-pd.Timedelta(hours=1) and len(history)>=8760,'bad history')
    require(idx.equals(pd.date_range(idx[0],periods=len(idx),freq='h',tz='UTC')) and
        idx[0].hour==0 and len(idx)%24==0 and idx[0]>=pd.Timestamp('2024-01-01',tz='UTC'),'invalid clock')
    require(tape.shape==(len(idx),60,2) and np.isfinite(tape).all() and tape.min()>=0 and
        ((tape[:,:,0]==0)==(tape[:,:,1]==0)).all(),'invalid tape')
    c=pd.concat([history,frame.close])
    require(np.isfinite(c).all() and c.min()>0,'prices')
    pred=scores(x,idx)
    plans={f'S{k}':target(c,idx,pred.filter(like=f'S{k}_').mean(axis=1)) for k in [0,2,3,4]}
    plans['hybrid']=goal(c,idx,pred)
    plans['off']=target(c,idx,frame.close*0)
    rows=[];daily=pd.DataFrame(index=idx)
    for name,w in plans.items():
        for scenario in ['standard','stress']:
            m,r,_=replay(frame,tape,w,scenario,continuous=True)
            rows.append(dict(model=name,scenario=scenario,**m))
            daily[name+'_'+scenario]=r
    return pd.DataFrame(rows),daily,pred

def load(months,folder):
    frames=[];windows=[];tapes=[];sources={}
    for t in months:
        q=folder/(t.strftime('%Y-%m')+'.npz')
        with np.load(q,allow_pickle=False) as a:
            idx=pd.date_range(t,periods=t.days_in_month*24,freq='h')
            require(int(a['missing'])==0 and len(str(a['sha']))==64,'incomplete '+q.name)
            frames.append(pd.DataFrame({'close':a['close']},index=idx))
            require(a['windows'].shape==(len(idx),6,100) and a['minute'].shape==(len(idx),60,2),'shape')
            windows.append(a['windows']);tapes.append(a['minute'])
            sources[q.name]=[sha(q),str(a['sha'])]
    return pd.concat(frames),np.concatenate(windows),np.concatenate(tapes),sources

def main(mode):
    m=frozen()
    if mode=='holdout':
        require(pd.Timestamp.now(tz='UTC')>=pd.Timestamp(m['end_exclusive']),'test period has not ended')
        out=RES/'holdout_2027'
        require(not out.exists(),'holdout already recorded')
    _,_,history=get_data()
    if mode=='test':
        frame,x,tape,_=load(pd.date_range('2024-01-01',periods=7,freq='MS',tz='UTC'),SEVEN/'market')
        history=history.loc[:'2023-12']
    else:
        root=HERE/'local_market'
        frame,x,tape,sources=load(pd.date_range(m['start'],periods=12,freq='MS'),root)
        bridge,_,_,extra=load(pd.date_range('2026-11-01',periods=2,freq='MS',tz='UTC'),root)
        history=pd.concat([history.loc[:'2026-10'],bridge.close])
        require(frame.index[-1]+pd.Timedelta(hours=1)==pd.Timestamp(m['end_exclusive']),'end')
    df,net,pred=evaluate(history,x,tape,frame)
    if mode=='test':
        stored=pd.read_parquet(RES/'scores.parquet').loc[frame.index,pred.columns]
        np.testing.assert_allclose(pred,stored,atol=1e-6,rtol=0)
        ref=pd.concat([pd.read_csv(RES/'metrics.csv').query('arm=="rev7"'),pd.read_csv(RES/'hybrid.csv').assign(model='hybrid')])
        for _,row in df.iterrows():
            a=ref[(ref.model==row.model)&(ref.period=='extension')&(ref.scenario==row.scenario)].iloc[0]
            for key in SPEC['goal']:np.testing.assert_allclose(a[key],row[key],atol=1e-6,rtol=0)
        print('historical integration test passed',len(frame),len(df),'future test NOT run')
        return
    from rev7.verify import paired
    report={'inputs':{**sources,**extra},'manifest':sha(HERE/'freeze.json')}
    for k in ['S0','S4','hybrid']:
        report[k]=paired(net['S3_standard'].values,net[k+'_standard'].values)
    out.mkdir()
    df.to_csv(out/'metrics.csv',index=False);net.to_parquet(out/'returns.parquet')
    (out/'audit.json').write_text(json.dumps(report,indent=2))
    print(df.round(4).to_string(index=False))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['test','holdout'],default='test',nargs='?')
    main(parser.parse_args().mode)
