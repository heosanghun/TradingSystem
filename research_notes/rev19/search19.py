import offline
from legacy19 import *
from collections import defaultdict
def scan():
    folders=[P.parent/'ESWARegime',P.parent/'Trading/results',P.parent/'Trading/2_ESWARegime',P/'_gh_refs/1_Multimodal-Trading-System',P/'_gh_refs/2_ESWARegime',P/'runs',F/'runs',P/'ledger',F/'ledger',P/'collab',P/'doc',P/'docs']
    import os,re
    hits=[];logs=[]
    for d in folders:
        count=0;paths=0;relevant=0
        for path,dirs,files in os.walk(d):
            dirs[:]=[x for x in dirs if x not in ('.git','.venv','node_modules','__pycache__')]
            for f in files:
                x=Path(path)/f
                if x.suffix.lower() not in ('.txt','.csv','.json','.md','.log','.py','.tex','.yaml','.tsv'):continue
                paths+=1
                if x.stat().st_size>20000000:continue
                data=x.read_bytes();count+=1
                txt=data.decode('utf-8-sig',errors='ignore')
                for key,vals in [('P1',[89.3,1.89,16.2]),('P2',[25.4,.92,24.0])]:
                    def found(v):
                        return any(re.search(r'(?<![0-9.])'+re.escape(str(k).rstrip('0').rstrip('.'))+r'(?:\.0+|0*)(?![0-9.])',txt) for k in [v,round(v/100,6)])
                    if all(found(v) for v in vals):
                        hits.append([str(x.relative_to(P.parent)),key,sha(data)]);relevant+=1
        logs.append([str(d.relative_to(P.parent)),paths,count,relevant])
    pd.DataFrame(hits,columns=['path','screen','sha256']).to_csv(R/'signature_candidates.csv',index=False)
    pd.DataFrame(logs,columns=['root','files','checked','candidates']).to_csv(R/'signature_scope.csv',index=False)
    print(sum(a[2] for a in logs),len(hits))
    print([x[0].split('\\')[-1] for x in hits][:24])
if __name__=='__main__':scan()

