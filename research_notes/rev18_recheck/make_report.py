from pathlib import Path
import pandas as pd
m=pd.read_csv('monthly.csv')
s=m[m['mode']=='standard']
table='\n'.join(f"| {x.month} | {x['0000']:.4f} | {x['1101']:.4f} | {x['1110']:.4f} | {x['1111']:.4f} | {x.basis_net:.4f} | {x.funding:.4f} |" for _,x in s[s.flip].iterrows())
report="# Rev18.1 월별 대조표\n\n| 월 | 0000 | 1101 | 1110 | 1111 | basis_net | funding |\n|---|---:|---:|---:|---:|---:|---:|\n"+table+"\n"
Path('draft.md').write_text(report,encoding='utf-8')

