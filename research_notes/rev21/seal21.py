from forward21 import H,sha
import json,os
if __name__=='__main__':
    files=list(H.glob('*.py'))+[H/'protocol.json']+[p for p in (H/'results').rglob('*') if p.is_file()]
    for v in ('rev20','rev19','rev17','rev16','rev15','rev14','rev13','rev12','rev11','rev10'):
        base=H.parent/v
        files+=list(base.glob('*.py'))+list(base.glob('*.json'))
    for n in ('paper','check','extra','proxy','nov'):files.append(H.parent/'rev14/results'/(n+'.npz'))
    files=[p for p in files if p.name!='status.json']
    assert (H/'results/primary.csv').exists()
    digest={os.path.relpath(p,H).replace('\\','/'):sha(p) for p in sorted(set(files))}
    with (H/'seal.json').open('x') as f:json.dump(digest,f,indent=2)
    print(len(digest),sha(H/'seal.json'))

