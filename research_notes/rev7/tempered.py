"""Post-selection sensitivity experiment. Use half-strength S3, fixed in both periods."""
from mix import make
from engine import *
def target(prices,index,s):
    return make(prices,index,0.5*s).votes12_equal.rename('half_s3')
def main():
    prices,sets=market()
    pred=pd.read_parquet(OUT/'pred.parquet').mean(axis=1)
    rows=[]
    for period,(f,tape) in sets.items():
        w=target(prices,f.index,pred.loc[f.index])
        w.to_frame().to_parquet(OUT/f'{period}_half_targets.parquet')
        for sc in ('base','standard','stress'):
            m,r,log=replay(f,tape,w,sc,record=True,continuous=True)
            rows.append(dict(model='half_s3',period=period,scenario=sc,**m))
            if sc=='base':
                pd.Series(r,index=f.index,name='half_s3').to_frame().to_parquet(OUT/f'{period}_half_returns.parquet')
                log.to_csv(OUT/f'{period}_half_s3_trades.csv',index=False)
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'half.csv',index=False)
    print(df.iloc[:,:8].round(5).to_string(index=False))
if __name__=='__main__':main()
