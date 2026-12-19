from base import *
import torch
from ts.study3.student_model import Student1DCNN

def main():
    torch.set_num_threads(3)
    btc=bars()
    win=np.concatenate([np.load(p)["windows"][:,0] for p in sorted((REV/'data/cache/seconds/binance_vision').glob('????-??.npz'))])
    offset=btc.index.get_loc('2020-10-01 00:00')
    assert len(win)==len(btc)-offset
    all_data=[]
    reports=[]
    with torch.inference_mode():
        for f in split_folds(btc.index,CFG):
            print('Replaying',f.number,flush=True)
            ids=np.r_[f.val,f.test]
            for seed in range(3):
                key=f"S3_s{seed}_f{f.number}"
                file=RUN/'study3'/(key+'.npz')
                with np.load(file) as ck, np.load(RUN/'teacher'/f'HGNN_s{seed}_f{f.number}.npz') as teacher:
                    model=Student1DCNN(input_dim=6,llm_dim=128)
                    model.load_state_dict(torch.load(file.with_suffix('.pt'),map_location='cpu',weights_only=True))
                    model.eval()
                    x=((win[ids-offset]-ck['mean'][0])/ck['std'][0]).astype('float32')
                    prob=np.concatenate([model.act_online(block)[1].numpy() for block in torch.from_numpy(x).split(256)])
                    target=prob@A
                    held=execute(target[len(f.val):],A,float(ck['band']))
                    assert np.array_equal(held,ck['weights']), (key, np.count_nonzero(held!=ck['weights']))
                    assert np.array_equal(teacher['time'][-len(ids):],btc.index[ids].as_unit('ns').asi8+3600*10**9)
                    assert np.allclose(teacher['p_teacher']@A,teacher['w_star'],atol=2e-6)
                    train=teacher['w_star'][:len(f.train)-24]
                    reports.append(dict(fold=f.number,seed=seed,band=float(ck['band']),teacher_train_mean=train.mean(),
                      teacher_train_pos=(train>0).mean(),teacher_train_neg=(train<0).mean(),teacher_train_cash_prob=teacher['p_teacher'][:len(train),2].mean()))
                    frame=pd.DataFrame(dict(seed=seed,fold=f.number,split=['val']*len(f.val)+['test']*len(f.test),
                            time=btc.index[ids],teacher=teacher['w_star'][-len(ids):],z=target,**{f'p{i}':p for i,p in enumerate(prob.T)}))
                    all_data.append(frame)
    pd.concat(all_data).to_parquet(OUT/'scores.parquet',index=False)
    pd.DataFrame(reports).to_csv(OUT/'train_profiles.csv',index=False)
    print('All 27 saved paths reproduced.')
if __name__=='__main__': main()
