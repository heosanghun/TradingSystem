import pymupdf as pdf
import re,sys
from pathlib import Path
path=Path('manuscript/TradingSystem_v2_Review.pdf') if len(sys.argv)==1 else Path(sys.argv[1])
Path('artifacts').mkdir(exist_ok=True)
d=pdf.open(path)
print(len(d))
bad=[]
for i,p in enumerate(d,1):
    words=p.get_text('words')
    if not words:print(i,'blank');continue
    body=[w for w in words if not 788<w[1]<799]
    if not body:print('empty',i);continue
    y=max(t[3] for t in body)
    if y>770 or (i!=1 and not re.search(r'검토용\s*\d+\s*/',p.get_text())) or len(words)<33 or any('�' in t[4] for t in words):
        print(i,len(words),round(y),p.get_text()[-85:].replace('\n',' '));bad.append(i)
    if i in [1,6,10,15,22,43,45,50,60,63,100] or i in bad:
        p.get_pixmap(matrix=pdf.Matrix(.72,.72)).save('artifacts/print'+str(i)+'.png')
print('check',bad)
if bad:raise SystemExit(1)
