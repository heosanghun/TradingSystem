from pathlib import Path
import sys
HOME=Path(__file__).resolve().parent
V14=HOME.parent/'rev14'
OUT=HOME/'results';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(V14))
from evaluate14 import *
def check():
    verify()
    for filename in ('lock.json','forward_lock.json'):
        for p,digest in json.loads((V14/filename).read_text()).items():
            assert sha(V14/p)==digest,p
def last_hours(sample):return 24 if sample in ('extra','proxy','future') else 2
def report(a):
    o=a['orders']
    return dict(**metric(a['net']),fees=o.fee.sum(),impact=o.slippage.sum(),funding=a['funding'].sum(),fills=len(o),
                trims=int(a['reviews'].sold.sum()) if len(a['reviews']) else 0)
