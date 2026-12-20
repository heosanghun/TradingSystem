from run21 import *
from itertools import product
if __name__=='__main__':
    if (H/'seal.json').exists():raise RuntimeError('sealed')
    ix,u=e.load_data('paper')
    s=signals(ix,u);rows=[]
    for b,g,a,c in product([.15,.25],[.15,.25,.35],[.10,.20],[False,True]):
        for mode,arm in [('standard','kd'),('standard','direct'),('stress','kd'),('stress','direct')]:
            x=one(ix,u,'paper',mode,s,arm,rule='blend',amplitude=a,beta=b,gamma=g,center=c)
            m=metrics(x['net'])
            rows.append([b,g,a,c,mode,arm,*m])
        print(b,g,a,c,np.round(rows[-4][6:11],3),np.round(rows[-2][6:11],3),round(rows[-4][6]-rows[-3][6],3),flush=True)
        pd.DataFrame(rows,columns='beta gamma amplitude center mode arm cum cagr sharpe sortino mdd ex_top5 ex_top90'.split()).to_csv(R/'blend.csv',index=False)

