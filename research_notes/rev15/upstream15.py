"""As-of reconstruction given the saved historical S2/S3 scores."""
from common15 import *
import prepare14 as src
from data11 import kd
def main():
    check()
    ix,u=src.inputs12('paper')
    old,ref=load_data('paper')
    assert old.equals(ix)
    bars,_,prices=src.get_data()
    scores=pd.read_parquet(HOME.parent/'rev8/results/scores.parquet')
    prior=json.loads((src.RES12/'past_rate.json').read_text())
    rows=[]
    for cut in (3633,11766,13225,19683):
        end=ix[cut-1];idx=ix[:cut]
        archive=src.goal(prices.loc[:end],idx,scores.loc[idx]).values
        features=src.hourly_features(bars.loc[:end,kd.COLS]).loc[idx].values
        np.testing.assert_allclose(features,u['obs'][:cut],atol=1e-10,rtol=0)
        np.testing.assert_allclose(archive,u['archived'][:cut],atol=1e-10,rtol=0)
        small={k:a[:cut] for k,a in u.items()}
        small.update(archived=archive,obs=features)
        for mode in ['standard','stress']:
            z=src.run12(idx,small,'hard',True,mode,prior=prior,netting=True,terminal=False)
            np.testing.assert_array_equal(z['target'],ref[mode+'_parent'][:cut])
            np.testing.assert_array_equal(z['net'],ref[mode+'_net'][:cut])
            rows.append(dict(end=end,mode=mode,hours=cut,exact=True))
    pd.DataFrame(rows).to_csv(OUT/'upstream.csv',index=False)
    print('upstream',len(rows),'passed')
if __name__=='__main__':main()
